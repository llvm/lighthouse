"""Shared tensor-level online-attention fusion transforms."""

from mlir import ir
from mlir.dialects import transform
from mlir.dialects.transform import structured, tensor
import lighthouse.transform as lh_transform
from lighthouse.pipeline.helper import match
from lighthouse.dialects.transform import transform_ext

#: Marks the chunk forall created for split-K attention.
SPLIT_FORALL_ATTR_NAME = "__split_reduction_forall__"


def transform_to_flash_attention(
    anytype,
    func,
    reduction_tile,
    num_chunks: int | None = None,
    unroll_merge: bool = False,
) -> ir.Operation:
    """Fold the attention chain into the tiled row-max loop.

    After generalization: ``s = Q@K^T * scale``, ``m = max(s)``,
    ``p = exp(s-m)``, ``o = p@V``, ``l = sum(p)``, and ``out = o/l``.
    Fuse the row sum and P@V separately, each with its own online correction.
    Assumes finite V and finite or -inf scores; the output normalization must
    preserve the fully-masked-row guard. All--inf row masks are rewritten using
    the running/final maximum before sinking score producers.

    `reduction_tile` is a vector where the leading parallel dimensions are
    zero, e.g. `[0, 0, ..., tile_size]`.
    The caller is responsible for running ``remove-dead-values`` when needed.

    With ``num_chunks``, first split the key axis into that many parallel
    chunks (``split_dependent_reductions``, flash-decoding): an ``scf.forall``
    over the chunks computes partial max/sum/P@V and a merge epilogue combines
    them. The score producers are fused into the forall and every chunk then
    gets the online fusion below. Inside a workgroup forall, follow with
    ``transform_ext.hoist_split_forall`` to make the chunks a grid dimension.
    """
    if num_chunks is not None:
        return _split_then_fuse(
            anytype, func, reduction_tile, num_chunks, unroll_merge
        )
    return _fuse_online(anytype, func, reduction_tile)


def _attention_handles(anytype, func):
    """Handles to (max R1, exp E, row-sum R2, P@V R2) in `func`."""
    reductions = transform_ext.filter_reduction_ops(
        lh_transform.match_op(func, "linalg.generic")
    )
    sum_op = transform_ext.extract_handle(reductions, -1)
    arith_max_op = transform_ext.extract_handle(
        lh_transform.match_op(func, ["arith.maximumf", "arith.maxnumf"]),
        0,
        silenceable=True,
    )
    max_op = transform.get_parent_op(anytype, arith_max_op, op_name="linalg.generic")
    contraction_ops = transform_ext.filter_contraction_ops(
        structured.structured_match(
            anytype, func, ops=["linalg.generic", "linalg.batch_matmul"]
        )
    )
    pv_op = transform_ext.extract_handle(contraction_ops, 1, silenceable=True)
    exp_op = transform_ext.extract_handle(
        lh_transform.match_op(func, "math.exp"), 0, silenceable=True
    )
    p_op = transform.get_parent_op(anytype, exp_op, op_name="linalg.generic")
    return max_op, p_op, sum_op, pv_op


def _split_then_fuse(
    anytype, func, reduction_tile, num_chunks, unroll_merge=False
) -> ir.Operation:
    """Split-K attention: parallel chunks, each fused into an online loop."""
    max_op, p_op, sum_op, pv_op = _attention_handles(anytype, func)
    max_producers = transform_ext.filter_by_name(
        transform_ext.trace_producers(max_op, scope=func),
        ["linalg.generic", "linalg.transpose"],
    )
    forall, chunk_max, *_ = transform_ext.split_dependent_reductions(
        max_op,
        p_op,
        transform.merge_handles([sum_op, pv_op]),
        num_chunks,
        unroll_merge=unroll_merge,
    )
    # Compute the scores of a chunk inside it instead of materializing all of S.
    # Fusion may rebuild the forall (adding a shared output), so continue with
    # the handle it returns rather than re-matching.
    _, forall = structured.structured_fuse_into_containing_op(
        anytype, anytype, producer_op=max_producers, containing_op=forall
    )
    # Then the fills those producers read (e.g. the score init), so that the
    # online fusion below finds them inside the chunk and fuses them per tile
    # instead of leaving full-width buffers in the enclosing workgroup.
    fills = transform_ext.filter_by_name(
        transform_ext.trace_producers(chunk_max, scope=func), ["linalg.fill"]
    )
    _, forall = structured.structured_fuse_into_containing_op(
        anytype, anytype, producer_op=fills, containing_op=forall
    )
    transform.annotate(forall, SPLIT_FORALL_ATTR_NAME)
    # Canonicalization drops the unused shared output that the producer fusion
    # adds for S, so the chunk scores are not written back.
    lh_transform.cleanup(func)
    forall = structured.structured_match(
        anytype, func, op_attrs={SPLIT_FORALL_ATTR_NAME: ir.UnitAttr.get()}
    )
    _fuse_online(anytype, forall, reduction_tile)
    return func


def _fuse_online(anytype, func, reduction_tile) -> ir.Operation:
    """The sequential (single-loop) online-attention fusion inside `func`."""
    # Match the necessary op handles. Number of reduction and elementwise loops
    # can vary due to possible prologue/epilogue and P mask generation.

    # Match sum reduction as the final reduction op.
    reductions = transform_ext.filter_reduction_ops(
        lh_transform.match_op(func, "linalg.generic")
    )
    sum_op = transform_ext.extract_handle(reductions, -1)

    # Match max reduction op. Assumes there's only one arith.max* op.
    arith_max_op = transform_ext.extract_handle(
        lh_transform.match_op(func, ["arith.maximumf", "arith.maxnumf"]),
        0,
        silenceable=True,
    )
    max_op = transform.get_parent_op(anytype, arith_max_op, op_name="linalg.generic")
    # Keep track of the producers of the max reduction.
    max_producers = transform_ext.trace_producers(max_op, scope=func)
    max_producers = transform_ext.filter_by_name(
        max_producers,
        ["linalg.generic", "linalg.transpose"],
    )

    # Match P@V contraction, assuming it's the second contraction op.
    linalg_ops = structured.structured_match(
        anytype, func, ops=["linalg.generic", "linalg.batch_matmul"]
    )
    contraction_ops = transform_ext.filter_contraction_ops(linalg_ops)
    pv_op = transform_ext.extract_handle(contraction_ops, 1, silenceable=True)

    # Match P op as the loop with exp.
    exp_op = transform_ext.extract_handle(
        lh_transform.match_op(func, "math.exp"), 0, silenceable=True
    )
    p_op = transform.get_parent_op(anytype, exp_op, op_name="linalg.generic")

    # Tile max loop, only the final reduction dimension.
    _, [reduction_loop], _ = lh_transform.tile(max_op, tile_sizes=reduction_tile)
    transform.annotate(reduction_loop, transform_ext.REDUCTION_LOOP_ATTR_NAME)

    # Fuse the row sum first. P@V still needs the original exp term.
    reduction_loop = transform_ext.fuse_dependent_reduction_ops(
        p_op, sum_op, reduction_loop
    )

    # Reacquire the exp term after the first fusion consumes its handle.
    exp_op = transform_ext.extract_handle(
        lh_transform.match_op(func, "math.exp"), -1, silenceable=True
    )
    p_op = transform.get_parent_op(anytype, exp_op, op_name="linalg.generic")

    # Keep track of V producers.
    anyvalue = transform.AnyValueType.get()
    v_op = transform.get_defining_op(
        anytype,
        transform.get_operand(anyvalue, pv_op, [1]),
    )
    v_producers = transform_ext.trace_producers(v_op, scope=func)
    v_producers = transform.merge_handles([v_op, v_producers])
    v_producers = transform_ext.filter_by_name(
        v_producers,
        ["linalg.generic", "linalg.transpose"],
    )

    # Fuse P@V contraction into the reduction loop.
    reduction_loop = transform_ext.fuse_dependent_reduction_ops(
        p_op, pv_op, reduction_loop
    )
    reduction_loop = transform_ext.rewrite_attention_row_mask(reduction_loop)
    transform.apply_dce(func)
    transform.apply_cse(func)

    def fuse_fill_producers_to_loop(target, parent_loop):
        """Fuses all elementwise producer ops of `target` into `parent_loop`."""
        producers = transform_ext.trace_producers(target, scope=func)
        elemwise_producers = transform_ext.filter_elementwise(producers)
        elemwise_producers = transform_ext.filter_by_name(
            elemwise_producers,
            "linalg.fill",
        )
        _, fused_loop = structured.structured_fuse_into_containing_op(
            anytype,
            anytype,
            producer_op=elemwise_producers,
            containing_op=parent_loop,
        )
        return fused_loop

    # Fuse all V/max_op producers into the reduction loop.
    # TODO Implement a generic producer fuser.
    all_producers = transform.merge_handles(
        [v_producers, max_producers], deduplicate=True
    )
    with lh_transform.foreach(all_producers) as producer:
        # A fusion can expose a slice hidden behind a reshape. Bubble it up
        # before fusing that producer so it has a use inside the reduction loop.
        with ir.InsertionPoint(transform.apply_patterns(reduction_loop).patterns):
            tensor.apply_patterns_tensor_bubble_up_extract_slice()
        _, reduction_loop = structured.structured_fuse_into_containing_op(
            anytype,
            anytype,
            producer_op=producer,
            containing_op=reduction_loop,
        )
        transform.apply_dce(func)
        transform.yield_()

    # Fuse fills only once every max producer is in the loop.
    reduction_loop = structured.structured_match(
        anytype,
        func,
        op_attrs={transform_ext.REDUCTION_LOOP_ATTR_NAME: ir.UnitAttr.get()},
    )
    max_op = transform.get_parent_op(
        anytype,
        transform_ext.extract_handle(
            lh_transform.match_op(func, ["arith.maximumf", "arith.maxnumf"]), 0
        ),
        op_name="linalg.generic",
    )
    fuse_fill_producers_to_loop(max_op, reduction_loop)

    transform.apply_cse(func)
    lh_transform.cleanup(func)

    # Clean up, e.g. remove singleton batch dims to get 2D matmul ops.
    with ir.InsertionPoint(transform.apply_patterns(func).patterns):
        structured.apply_patterns_linalg_fold_unit_extent_dims_via_slices()
        tensor.apply_patterns_tensor_reassociative_reshape_folding()
        structured.apply_patterns_linalg_swap_extract_slice_with_fill()
        tensor.apply_patterns_tensor_fold_tensor_empty(fold_single_use_only=True)
        tensor.apply_patterns_tensor_merge_consecutive_insert_extract_slice()

    lh_transform.cleanup(func)
    return func


def enable_fastmath_optimizations(target: ir.Value[transform.AnyOpType]) -> None:
    """Enable the XeGPU vectorizer's floating-point optimizations.

    Allow native approximate math for unflagged exponentials, sines, and
    cosines. Mark correction quotients with `reassoc,arcp` to permit exp(a-b)
    simplification. Preserve fast-math flags already chosen by the payload.

    Change vector maximum reductions to maxnum reductions. This permits a
    cheaper SPIR-V lowering.
    FIXME: But this ignores NaN operands and may choose either sign for a zero
    result, so callers must accept those semantics.
    We cannot use `fast` in case `-inf` occurs in the P scores.
    """
    no_fastmath = ir.Attribute.parse("#arith.fastmath<none>")
    fast = transform.param_constant(
        transform.AnyParamType.get(), ir.Attribute.parse("#arith.fastmath<afn>")
    )
    unmarked = match(
        target,
        ops=["math.exp", "math.sin", "math.cos"],
        op_attrs={"fastmath": no_fastmath},
    )
    transform.annotate(unmarked, "fastmath", param=fast)

    quotient_flags = transform.param_constant(
        transform.AnyParamType.get(),
        ir.Attribute.parse("#arith.fastmath<reassoc,arcp>"),
    )
    reduction_loop = match(
        target,
        ops=["scf.for"],
        op_attrs={transform_ext.REDUCTION_LOOP_ATTR_NAME: ir.UnitAttr.get()},
    )
    with lh_transform.foreach(reduction_loop) as loop:
        # Handle zero or multiple reduction loops gracefully.
        correction_divs = match(
            loop,
            ops=["arith.divf"],
            op_attrs={"fastmath": no_fastmath},
        )
        transform.annotate(correction_divs, "fastmath", param=quotient_flags)
        transform.yield_()

    maximum = ir.Attribute.parse("#vector.kind<maximumf>")
    maxnum = transform.param_constant(
        transform.AnyParamType.get(), ir.Attribute.parse("#vector.kind<maxnumf>")
    )
    maximum_reductions = match(
        target,
        ops=["vector.multi_reduction"],
        op_attrs={"kind": maximum},
    )
    transform.annotate(maximum_reductions, "kind", param=maxnum)
