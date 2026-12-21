"""Generate MLIR transform schedule that tiles the payload for WG and reduction dims."""

from mlir import ir
from mlir.dialects import transform
from mlir.dialects.transform import structured, tensor
import lighthouse.transform as lh_transform
from lighthouse.pipeline.helper import (
    apply_registered_pass,
    match,
)
from lighthouse.schedule import schedule_boilerplate
from lighthouse.dialects.transform import transform_ext
from .attention_fusion import transform_to_flash_attention
from .lowering_common import get_payload_func
from lighthouse.dialects.transform.transform_ext.utils.subgraph_analysis import (
    SUBGRAPH_ANCHOR_ATTR_NAME,
    SUBGRAPH_ID_ATTR_NAME,
    SUBGRAPH_KIND_ATTR_NAME,
)


def _subgraph_anchors(func: ir.Value, kind: str) -> ir.Value:
    """Match the anchors of the subgraphs of `kind` tagged by `tag_subgraphs`."""
    return match(
        func,
        op_attrs={
            SUBGRAPH_KIND_ATTR_NAME: ir.StringAttr.get(kind),
            SUBGRAPH_ANCHOR_ATTR_NAME: ir.UnitAttr.get(),
        },
    )


def _tile_subgraph(
    anchor: ir.Value,
    producers: ir.Value,
    consumers: ir.Value,
    wg_tile: list | ir.Value,
) -> ir.Value:
    """Tile the anchor into an scf.forall and fuse its subgraph into it.

    Both producers and consumers must be supplied in program order, as returned
    by get_subgraph_ops. This helper reverses producers before fusing them so
    their consumers are fused first, including all users of shared producers.
    Consumers of the anchor are then fused forward in the supplied order.
    Returns the workgroup loop.
    """
    anytype = transform.AnyOpType.get()
    _, wg_loop = structured.TileUsingForallOp(anchor, tile_sizes=wg_tile).results
    _, wg_loop = structured.structured_fuse_into_containing_op(
        anytype,
        anytype,
        producer_op=transform_ext.reverse_handles(producers),
        containing_op=wg_loop,
    )
    return transform_ext.fuse_forall_epilogue(wg_loop, consumers)


def apply_subgraph_tiling(
    func: ir.Operation,
    force_wg_tile: list[int] | None = None,
    force_k_tile: int | None = None,
    device: str | None = None,
    force_wg_subtile: list[int] | None = None,
    force_reduction_tile: list[int] | None = None,
    split_k: int | None = None,
) -> ir.Operation:
    """Partition and tile Linalg computations into XeGPU workgroup kernels.

    Reshape preparation, cast normalization and shared-producer isolation run
    before annotation-only tagging or tiling.
    Embedding lookups are reserved as standalone kernels and require in-range
    token IDs because XeVM does not lower their assertions. Attention
    is claimed before reductions so softmax stays with its contractions.
    Normalization reductions are claimed before GEMM to materialize their
    outputs once, including when shared by multiple projections.
    GEMM subgraphs then claim their epilogue chains; the
    remaining elementwise ops form separate subgraphs. Pure elementwise graphs
    are also supported. Fails silenceably if a linalg op is left unpartitioned.
    Explicit tile overrides are intended for single-subgraph payloads.
    """

    func = _prepare_iteration_spaces(func)
    # Expansion can reintroduce singleton loops. Fold them before interpreting
    # GEMM tiles as (M, N); cleanup also folds reshaped accumulator fills.
    with ir.InsertionPoint(transform.apply_patterns(func).patterns):
        structured.apply_patterns_linalg_fold_unit_extent_dims_via_reshapes()
        structured.apply_patterns_linalg_swap_extract_slice_with_fill()
    lh_transform.cleanup(func)
    kinds = ["checked_embedding", "attention", "reduction", "gemm", "elementwise"]
    func = transform_ext.prepare_subgraphs(func, kinds)
    transform_ext.tag_subgraphs(func, kinds)

    with lh_transform.foreach(_subgraph_anchors(func, "checked_embedding")) as anchor:
        leading = transform_ext.get_leading_unit_tile_sizes(anchor)
        width = transform.param_constant(
            transform.AnyParamType.get(),
            ir.IntegerAttr.get(ir.IntegerType.get_signless(64), 256),
        )
        sizes = transform.merge_handles([leading, width])
        tiled, wg_loop = structured.TileUsingForallOp(anchor, tile_sizes=sizes).results
        transform_ext.rewrite_checked_embedding(tiled)
        # We currently cannot lower cf.asserts to xegpu so we remove them here.
        transform_ext.remove_asserts(wg_loop)
        transform.apply_dce(wg_loop)
        transform.yield_()

    with lh_transform.foreach(_subgraph_anchors(func, "reduction")) as anchor:
        producers, _ = transform_ext.get_subgraph_ops(anchor)
        reduction = transform_ext.filter_reduction_ops(producers)
        reduction = transform_ext.extract_handle(reduction, 0, silenceable=True)
        wg_tile, _, reduction_tile = transform_ext.infer_xegpu_reduction_params(
            reduction,
            force_wg_tile=force_wg_tile,
            force_reduction_tile=force_reduction_tile,
        )
        id = transform_ext.get_named_attribute(anchor, SUBGRAPH_ID_ATTR_NAME)
        producers = transform_ext.filter_by_name(
            transform_ext.trace_producers(
                anchor, scope=func, subgraph=id, order="reverse-topological"
            ),
            ["linalg.generic", "linalg.fill", "linalg.transpose"],
        )
        _, wg_loop = structured.TileUsingForallOp(anchor, tile_sizes=wg_tile).results
        _, wg_loop = structured.structured_fuse_into_containing_op(
            transform.AnyOpType.get(),
            transform.AnyOpType.get(),
            producer_op=producers,
            containing_op=wg_loop,
        )
        lh_transform.cleanup(wg_loop)
        wg_loop = transform_ext.fuse_elementwise_region(wg_loop)
        lh_transform.cleanup(wg_loop)
        if force_wg_subtile is not None and sum(force_wg_subtile) > 0:
            generic_ops = match(wg_loop, ops={"linalg.generic"})
            leaf = transform_ext.extract_handle(
                transform_ext.filter_elementwise(generic_ops), -1, silenceable=True
            )
            lh_transform.tile(
                leaf,
                tile_sizes=force_wg_subtile,
                fuse_producers=True,
                use_forall=False,
                apply_cleanup=False,
            )
            lh_transform.cleanup(wg_loop)
        _tile_reduction_body(wg_loop, reduction_tile)
        transform.yield_()
    transform.apply_dce(func)

    with lh_transform.foreach(_subgraph_anchors(func, "gemm")) as anchor:
        producers, consumers = transform_ext.get_subgraph_ops(anchor)
        matmul_op = transform_ext.filter_contraction_ops(
            transform.merge_handles([anchor, producers])
        )
        params = transform_ext.infer_xegpu_gemm_params(
            matmul_op,
            force_wg_tile=force_wg_tile,
            force_k_tile=force_k_tile,
            device=device,
        )
        wg_m = transform_ext.get_param_dict_entry(params, "wg_m")
        wg_n = transform_ext.get_param_dict_entry(params, "wg_n")
        k_tile = transform_ext.get_param_dict_entry(params, "k_tile")

        wg_loop = _tile_subgraph(anchor, producers, consumers, [wg_m, wg_n])

        # Fuse elementwise operand producers into the K loop, leaving the
        # accumulator initialization outside it.
        anytype = transform.AnyOpType.get()
        anyvalue = transform.AnyValueType.get()
        wg_matmul = transform_ext.filter_contraction_ops(
            match(wg_loop, ops={"linalg.matmul", "linalg.generic"})
        )
        input_producers = []
        for index in (0, 1):
            producer = transform.get_defining_op(
                anytype, transform.get_operand(anyvalue, wg_matmul, [index])
            )
            input_producers.extend(
                [
                    producer,
                    transform_ext.trace_producers(
                        producer, scope=wg_loop, order="reverse-topological"
                    ),
                ]
            )
        operand_producers = transform_ext.filter_elementwise(
            transform_ext.filter_by_name(
                transform.merge_handles(input_producers, deduplicate=True),
                ["linalg.generic", "linalg.transpose"],
            )
        )
        _, k_loop = structured.TileUsingForOp(wg_matmul, sizes=[0, 0, k_tile]).results
        _, k_loop = structured.structured_fuse_into_containing_op(
            anytype,
            anytype,
            producer_op=operand_producers,
            containing_op=k_loop,
        )
        k_loop = transform_ext.fuse_elementwise_region(k_loop)
        generic_contractions = transform_ext.filter_contraction_ops(
            match(k_loop, ops={"linalg.generic"})
        )
        with lh_transform.foreach(generic_contractions) as generic:
            # Fused arithmetic may have no named equivalent; keep it generic.
            sequence = transform.SequenceOp(
                transform.FailurePropagationMode.Suppress, [], generic
            )
            with ir.InsertionPoint(sequence.body):
                structured.structured_specialize(anytype, sequence.bodyTarget)
                transform.yield_()
            transform.yield_()
        wg_loop = transform_ext.fold_scalar_or_splat_constant(wg_loop)
        lh_transform.cleanup(wg_loop)
        transform.yield_()
    transform.apply_dce(func)

    with lh_transform.foreach(_subgraph_anchors(func, "elementwise")) as anchor:
        producers, consumers = transform_ext.get_subgraph_ops(anchor)
        wg_tile, _ = transform_ext.infer_xegpu_elementwise_params(anchor)
        wg_loop = _tile_subgraph(anchor, producers, consumers, wg_tile)
        wg_loop = transform_ext.fold_scalar_or_splat_constant(wg_loop)
        lh_transform.cleanup(wg_loop)
        transform.yield_()

    attention_ids = transform_ext.get_named_attribute(
        _subgraph_anchors(func, "attention"), SUBGRAPH_ID_ATTR_NAME
    )
    with lh_transform.foreach(attention_ids) as id:
        apply_attention_tiling(
            func,
            subgraph=id,
            force_wg_tile=force_wg_tile,
            force_reduction_tile=force_reduction_tile,
            split_k=split_k,
        )
        transform.yield_()
    func = apply_registered_pass(func, "remove-dead-values")

    transform_ext.clear_subgraph_tags(func)
    func = transform_ext.split_concat_output(func)
    lh_transform.cleanup(func)
    return func


def _tile_reduction_body(wg_loop, reduction_tile):
    """Tile a normalization kernel's output and reductions within its WG."""
    anytype = transform.AnyOpType.get()

    def fuse_producers(target, loop):
        # A preceding reduction and its producers belong to a different loop.
        producers = transform_ext.filter_by_name(
            transform_ext.filter_elementwise(
                transform_ext.trace_producers(
                    target, scope=wg_loop, stop_at_reductions=True
                )
            ),
            "linalg.generic",
        )
        _, loop = structured.structured_fuse_into_containing_op(
            anytype, anytype, producer_op=producers, containing_op=loop
        )
        return loop

    generic_ops = match(wg_loop, ops={"linalg.generic"})
    leaf = transform_ext.extract_handle(
        transform_ext.filter_elementwise(generic_ops), -1, silenceable=True
    )
    reductions = transform_ext.reverse_handles(
        transform_ext.filter_reduction_ops(generic_ops)
    )
    res = structured.TileUsingForOp(leaf, sizes=reduction_tile).results
    loop = fuse_producers(res[0], res[1])
    transform_ext.sink_extract_slice_into_loop(loop)
    with lh_transform.foreach(reductions) as reduction:
        tiled, loops, _ = lh_transform.tile(
            reduction,
            tile_sizes=reduction_tile,
            fuse_producers=False,
            use_forall=False,
            apply_cleanup=False,
        )
        fuse_producers(tiled, loops[0])
        transform.apply_dce(wg_loop)
        transform.yield_()


def _prepare_iteration_spaces(func):
    """Prepare linalg iteration spaces for subgraph tagging and WG tiling.

    Fold reshape boundaries into linalg loops so WG producer fusion can reach
    and tile the producing computation. Keep concat-only singleton axes out
    of the resulting iteration spaces.
    """
    func = transform_ext.fold_unit_dims_through_concat(func)
    lh_transform.cleanup(func)
    for i in range(3):
        # Alternate expansion with empty-tensor folding and canonicalization
        # to expose further reshape folds.
        func = transform_ext.fold_reshape_ops_by_expansion(
            func, preserve_input_unit_dims=True
        )
        with ir.InsertionPoint(transform.apply_patterns(func).patterns):
            tensor.apply_patterns_tensor_fold_tensor_empty(fold_single_use_only=False)
        lh_transform.cleanup(func)
    return func


def apply_attention_tiling(
    func: ir.Operation,
    subgraph: ir.Value,
    force_wg_tile: list[int] | None = None,
    force_reduction_tile: list[int] | None = None,
    split_k: int | None = None,
) -> ir.Operation:
    """Tile attention, including causal score producers, into one WG kernel.

    With `split_k`, it becomes two kernels: per-chunk partials over
    (WG grid, chunk), then a merge (plus the epilogue) over the WG grid.

    Shapes must already be prepared. Matching and initial
    fusion are restricted to its members; online fusion stays inside the WG.
    No full score or mask tensor is stored, and mask indices retain global
    query/key offsets.
    """
    anytype = transform.AnyOpType.get()

    def attention_ops(names):
        return transform_ext.match_subgraph(func, subgraph, names, role="body")

    # Find the subtract and exp reduction loops and fuse them.
    subf_op = transform_ext.extract_handle(
        attention_ops("arith.subf"),
        0,
        silenceable=True,
    )
    subf_loop = transform.get_parent_op(anytype, subf_op, op_name="linalg.generic")
    exp_op = transform_ext.extract_handle(
        attention_ops("math.exp"),
        0,
        silenceable=True,
    )
    exp_loop = transform.get_parent_op(anytype, exp_op, op_name="linalg.generic")
    fused = transform_ext.fuse_elementwise_op(subf_loop, exp_loop)
    transform.annotate(fused, SUBGRAPH_ID_ATTR_NAME, param=subgraph)

    lh_transform.cleanup(func)

    # Move the normalizing divide past @V to form the deferred-divide chain.
    contraction_ops = transform_ext.filter_contraction_ops(
        attention_ops("linalg.generic")
    )
    pv_contraction = transform_ext.extract_handle(contraction_ops, -1, silenceable=True)
    contraction, normalization = transform_ext.sink_normalization_past_contraction(
        pv_contraction
    )
    transform.annotate(contraction, SUBGRAPH_ID_ATTR_NAME, param=subgraph)
    transform.annotate(normalization, SUBGRAPH_ID_ATTR_NAME, param=subgraph)
    lh_transform.cleanup(func)

    # Move the uniform softmax scale from K onto Q: Q is loaded once per WG,
    # whereas K is reloaded in every reduction iteration.
    qk_contraction = transform_ext.extract_handle(
        transform_ext.filter_contraction_ops(attention_ops("linalg.generic")),
        0,
        silenceable=True,
    )
    transform_ext.move_contraction_scale_to_lhs(qk_contraction)
    lh_transform.cleanup(func)

    # Apply WG tiling.
    linalg_ops = attention_ops(["linalg.generic", "linalg.batch_matmul"])
    leaf_linalg_op = transform_ext.extract_handle(linalg_ops, -1, silenceable=True)
    wg_tile, _sg_tile, reduction_tile, _d_head = (
        transform_ext.infer_xegpu_attention_params(
            leaf_linalg_op,
            force_wg_tile=force_wg_tile,
            force_reduction_tile=force_reduction_tile,
        )
    )
    # A shared producer must follow every consumer, not merely its nearest one.
    producers = transform_ext.filter_by_name(
        transform_ext.trace_producers(
            leaf_linalg_op,
            scope=func,
            subgraph=subgraph,
            order="reverse-topological",
        ),
        [
            "linalg.generic",
            "linalg.batch_matmul",
            "linalg.transpose",
            "linalg.fill",
        ],
    )
    _, wg_loop = structured.TileUsingForallOp(
        leaf_linalg_op, tile_sizes=wg_tile
    ).results
    with lh_transform.foreach(producers) as producer:
        # A fusion can expose a slice hidden behind a collapse. Bubble it up
        # before fusing that producer so it has a use inside the workgroup loop.
        with ir.InsertionPoint(transform.apply_patterns(wg_loop).patterns):
            tensor.apply_patterns_tensor_bubble_up_extract_slice()
        structured.structured_fuse_into_containing_op(
            anytype, anytype, producer_op=producer, containing_op=wg_loop
        )
        transform.yield_()
    # Do not let CSE reuse dead outer producers instead of their fused copies.
    transform.apply_dce(func)
    lh_transform.cleanup(func)

    wg_loop = transform_to_flash_attention(
        anytype, wg_loop, reduction_tile, num_chunks=split_k, unroll_merge=True
    )
    if split_k is not None:
        # Chunks become a grid dimension of a partials kernel; the merge and
        # the epilogue form a second kernel over the original WG grid.
        _partials, wg_loop = transform_ext.hoist_split_forall(wg_loop)
        # Slices of a shared tensor.empty become per-WG empties, which
        # empty-tensor elimination then backs by the partials buffer instead
        # of a private allocation.
        with ir.InsertionPoint(transform.apply_patterns(func).patterns):
            tensor.apply_patterns_tensor_fold_tensor_empty(
                fold_single_use_only=False
            )
        lh_transform.cleanup(func)
    consumers = transform_ext.match_subgraph(func, subgraph, role="epilogue")
    wg_loop = transform_ext.fuse_forall_epilogue(wg_loop, consumers)

    # Inline splat-constant generic inputs (e.g. masked-select zero) as
    # scalars so they are not vectorized into reads of constant tensors.
    transform_ext.fold_scalar_or_splat_constant(wg_loop)
    lh_transform.cleanup(func)

    # Write the result through an expanded view of the output memref so the GQA
    # collapse_shape leaves the write path and bufferization elides the output
    # buffer + copy.
    func = transform_ext.expand_output_destination(func)
    lh_transform.cleanup(func)

    return func


def wg_tiling_schedule(
    wg_tile: list[int] | None = None,
    k_tile: int | None = None,
    reduction_tile: list[int] | None = None,
    payload_func_name: str | None = None,
    wg_subtile: list[int] | None = None,
    device: str | None = None,
    split_k: int | None = None,
) -> ir.Module:
    """Tile for workgroup parallelism and reduction; overrides assume one subgraph.

    `split_k` splits attention's key axis into that many chunks: one kernel
    computes per-chunk partials over (WG grid, chunk), a second merges them.
    """

    with schedule_boilerplate() as (schedule, named_seq):
        op_names = ["linalg.generic", "linalg.matmul"]
        payload_func = get_payload_func(
            named_seq.bodyTarget,
            op_name=op_names,
            func_name=payload_func_name,
        )
        payload_func = apply_subgraph_tiling(
            payload_func,
            force_wg_tile=wg_tile,
            force_k_tile=k_tile,
            force_wg_subtile=wg_subtile,
            force_reduction_tile=reduction_tile,
            device=device,
            split_k=split_k,
        )
        payload_func = transform_ext.expand_output_destination(payload_func)
        lh_transform.cleanup(payload_func)

        # Fold unit dimensions.
        # Generalize named ops so unit dims in transpose ops are folded too.
        structured.structured_generalize(
            transform.AnyOpType.get(),
            lh_transform.match_op(payload_func, "linalg.transpose").results[0],
        )
        with ir.InsertionPoint(transform.apply_patterns(payload_func).patterns):
            structured.apply_patterns_linalg_fold_unit_extent_dims_via_slices()
            tensor.apply_patterns_tensor_reassociative_reshape_folding()
        lh_transform.cleanup(payload_func)

        transform.yield_()

    return schedule
