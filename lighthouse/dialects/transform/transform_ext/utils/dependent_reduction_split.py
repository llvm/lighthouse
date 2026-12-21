"""Split an ``R1 -> E -> R2...`` chain into parallel chunks plus a merge.

This is the parallel (split-K, "flash-decoding") counterpart of
``fuse_dependent_reduction_ops``. The reduction axis of extent ``K`` is cut into
``C`` chunks of ``K / C``. An ``scf.forall`` over the chunks evaluates a clone of
the whole chain on each chunk, so chunk ``c`` produces partial results::

    m_c = R1(x_c)            l_c = sum_k E(x_c, m_c)       O_c = sum_k E(x_c, m_c) V_c

The chunk-local ops keep the shapes and form of the originals, so the
sequential online fusion can still be applied inside each chunk.

After the forall, the partials are merged with the same correction factor the
sequential fusion uses, with the chunk's R1 as the old and the global R1 as the
new accumulator::

    m  = combine_c m_c                          (R1's own combiner)
    f_c = term(m) / term(m_c)                   (exp(m_c - m) for softmax)
    R2 = sum_c f_c * R2_c

``term`` is E evaluated with its data inputs replaced by neutral elements; the
separability of E makes the data factor cancel. For recognized softmax the
factor is ``exp(m_c - m)``, and zero for an empty (all ``-inf``) chunk.

A row mask ``all_k(x == -inf)`` over a max R1's own input equals
``R1 == -inf``. Such masks read between E and R2 become ``false`` inside a chunk
(a masked row has only empty chunks, which the merge drops) and ``m == -inf``
after the merge, so the full score tensor is no longer needed.

Merging assumes R1's combiner tolerates being applied once per chunk to its
init: idempotent ``max``/``min`` combiners accept any init, ``addf`` needs a
zero init. R2 inits are zero (checked by the fusion legality).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

from mlir import ir
from mlir.dialects import arith, linalg, math, scf, tensor

from lighthouse.dialects.transform.transform_ext.utils import ir_rewrite as irr
from lighthouse.dialects.transform.transform_ext.utils import attention_row_mask
from lighthouse.dialects.transform.transform_ext.utils import (
    dependent_reduction_legality as legality,
)
from lighthouse.dialects.transform.transform_ext.utils.dependent_reduction_fusion import (
    _CorrectionPlan,
    _clone_generic_with_operands,
    _emit_correction_term,
    _tile_slice,
    plan_correction_factor,
)
from lighthouse.utils.mlir import (
    indexing_maps,
    linalg_inputs,
    linalg_outputs,
    num_loops,
    op_users,
    opview,
    reduction_dims,
)

FusionRejected = legality.FusionRejected

__all__ = ["SplitResult", "split_dependent_reductions"]

# Combiners for which applying R1's init once per chunk is harmless.
_IDEMPOTENT_COMBINERS = (
    arith.MaximumFOp,
    arith.MinimumFOp,
    arith.MaxNumFOp,
    arith.MinNumFOp,
)


@dataclass
class SplitResult:
    forall: ir.OpView
    chunk_r1: ir.OpView
    chunk_e: ir.OpView
    chunk_r2s: list[ir.OpView]
    merge_ops: list[ir.OpView]


def _parallel(rank: int) -> ir.ArrayAttr:
    return ir.ArrayAttr.get(
        [ir.Attribute.parse("#linalg.iterator_type<parallel>")] * rank
    )


def _iterators(kinds: list[str]) -> ir.ArrayAttr:
    return ir.ArrayAttr.get(
        [ir.Attribute.parse(f"#linalg.iterator_type<{kind}>") for kind in kinds]
    )


def _dims_map(n_dims: int, dims: list[int]) -> ir.AffineMapAttr:
    return ir.AffineMapAttr.get(
        ir.AffineMap.get(n_dims, 0, [ir.AffineDimExpr.get(d) for d in dims])
    )


def _check_reduction_shape(op: ir.OpView, name: str) -> int:
    """One innermost reduction dim, an identity-projection output, pure maps."""
    if not isinstance(op, linalg.GenericOp):
        raise FusionRejected(f"{name} is not a linalg.generic")
    if len(op.results) != 1:
        raise FusionRejected(f"{name} does not have exactly one result")
    red = reduction_dims(op)
    if len(red) != 1 or red[0] != num_loops(op) - 1:
        raise FusionRejected(f"{name} needs exactly one innermost reduction dim")
    out_map = indexing_maps(op)[len(linalg_inputs(op))]
    expected = ir.AffineMap.get(
        num_loops(op), 0, [ir.AffineDimExpr.get(i) for i in range(num_loops(op) - 1)]
    )
    if out_map != expected:
        raise FusionRejected(f"{name} output map is not the identity projection")
    for imap in indexing_maps(op):
        if not all(isinstance(e, ir.AffineDimExpr) for e in imap.results):
            raise FusionRejected(f"{name} has a non-dim affine expr: {imap}")
    for value in (*op.operands, *op.results):
        if isinstance(value.type, ir.ShapedType) and not value.type.has_static_shape:
            raise FusionRejected(f"{name} has a dynamic shape: {value.type}")
    return red[0]


def _r1_combiner(r1: ir.OpView):
    body = r1.regions[0].blocks[0]
    reduced, combiners = legality._match_reduction([body.arguments[-1]], 0)
    if len(combiners) != 1:
        raise FusionRejected("R1's region does not match a single-combiner reduction")
    combiner = combiners[0].opview
    if isinstance(combiner, _IDEMPOTENT_COMBINERS):
        return reduced, combiner
    if isinstance(combiner, arith.AddFOp) and legality._is_defined_as_zero(
        linalg_outputs(r1)[0]
    ):
        return reduced, combiner
    raise FusionRejected(
        f"R1's combiner {combiner.operation.name} cannot be merged across chunks "
        f"(needs max/min, or addf with a zero init)"
    )


def _check_after(anchor: ir.Operation, user: ir.Operation, what: str) -> None:
    ancestor = legality._ancestor_in_block(user, anchor.block)
    if ancestor is None or not anchor.is_before_in_block(ancestor):
        raise FusionRejected(f"a user of {what} precedes the last R2: {user.name}")


def _prepare_consumer(e, r2):
    from lighthouse.dialects.transform.transform_ext.ops.fuse_dependent_reduction_ops import (
        _prepare_consumer as prepare,
    )

    return prepare(e, r2)


def _check_legal_split(
    r1: ir.OpView, e: ir.OpView, r2s: list[ir.OpView], num_chunks: int
) -> tuple[int, int, list[_CorrectionPlan]]:
    """Return (E dim carrying the reduction, extent, correction plan per R2)."""
    if num_chunks < 1:
        raise FusionRejected("the number of chunks must be positive")
    if not r2s:
        raise FusionRejected("at least one consumer reduction R2 is required")
    if any(r2.operation.block != r1.operation.block for r2 in r2s):
        raise FusionRejected("R1 and the R2s are not all in the same block")
    r1_red = _check_reduction_shape(r1, "R1")
    _r1_combiner(r1)
    if not isinstance(e, linalg.GenericOp) or len(e.results) != 1:
        raise FusionRejected("E is not a single-result linalg.generic")
    if reduction_dims(e):
        raise FusionRejected("E is not all-parallel")
    block = r1.operation.block
    if any(op.operation.block != block for op in (e, *r2s)):
        raise FusionRejected("R1, E and the R2s are not all in the same block")

    r1_as_e, _ = legality.collect_r1_as_elementwise_inputs(r1, e)
    if not r1_as_e:
        raise FusionRejected("E does not consume R1's result")
    body_args = e.regions[0].blocks[0].arguments
    legality.check_elementwise_separability(e, [body_args[i] for i in r1_as_e])

    extent = None
    e_dim = None
    plans = []
    chains = []
    for original_r2 in r2s:
        _check_reduction_shape(original_r2, "R2")
        # Inline any elementwise path E -> ... -> R2 (e.g. a mask) into a
        # temporary R2 for analysis only, exactly like the sequential fusion.
        candidate, chain = _prepare_consumer(e, original_r2)
        chains.append(chain)
        try:
            plan, dim, r2_extent = _check_r2(
                r1, e, candidate if candidate is not None else original_r2, r1_as_e
            )
        finally:
            if candidate is not None:
                candidate.operation.erase()
        plans.append(plan)
        if e_dim is not None and dim != e_dim:
            raise FusionRejected("the R2s reduce different axes of E")
        e_dim = dim
        if extent is not None and r2_extent != extent:
            raise FusionRejected("the R2s have different reduction extents")
        extent = r2_extent

    if legality._static_loop_ranges(r1)[r1_red] != extent:
        raise FusionRejected("R1 and R2 reduction extents differ")
    if legality._static_loop_ranges(e)[e_dim] != extent:
        raise FusionRejected("E's extent along the reduced axis differs")
    if extent % num_chunks != 0:
        raise FusionRejected(
            f"{num_chunks} chunks do not evenly divide the reduction extent {extent}"
        )
    for index in r1_as_e:
        if any(
            expr.position == e_dim for expr in indexing_maps(e)[index].results
        ):
            raise FusionRejected("R1's result is not broadcast along E's reduced axis")
    legality.check_inner_reduction_against_elementwise(
        r1, e, e_dim, {r1.results[0]}
    )

    anchor = r2s[-1].operation
    chain_ops = {op.operation for chain in chains for op in chain}
    r2_ops = {r2.operation for r2 in r2s}
    for user in op_users(r1.results[0]):
        if user != e.operation:
            _check_after(anchor, user, "R1")
    for user in op_users(e.results[0]):
        if user not in r2_ops and user not in chain_ops:
            _check_after(anchor, user, "E")
    for op in chain_ops:
        for user in op_users(op.results[0]):
            if user not in r2_ops and user not in chain_ops:
                raise FusionRejected(
                    f"an op between E and R2 has another user: {user.name}"
                )
    for r2 in r2s:
        for user in op_users(r2.results[0]):
            _check_after(anchor, user, "an R2")
    return e_dim, extent, plans, chains


def _check_r2(r1, e, r2, r1_as_e):
    """Check one (possibly chain-inlined) R2; return (plan, E dim, extent)."""
    r2_red = _check_reduction_shape(r2, "R2")
    r2_e = legality.find_r2_elementwise_operand(r2, e)
    legality._check_r2_inputs(r1, e, r2, r2_e)
    dim = legality.find_elementwise_dim_for_r2_reduction_dim(e, r2, r2_e, r2_red)
    r2_extent = legality._static_loop_ranges(r2)[r2_red]
    contribution, combiners = legality._match_reduction(
        [r2.regions[0].blocks[0].arguments[-1]], 0
    )
    if len(combiners) != 1 or not isinstance(combiners[0].opview, arith.AddFOp):
        raise FusionRejected("R2's combiner is not a single arith.addf")
    legality._check_r2_body_pattern(r2, r2_e, contribution, combiners[0])
    if not legality._is_defined_as_zero(linalg_outputs(r2)[0]):
        raise FusionRejected("R2's init is not zero")
    r2_type = ir.ShapedType(r2.results[0].type).element_type
    if not isinstance(r2_type, legality._SUPPORTED_FLOAT_TYPES):
        raise FusionRejected(f"R2's element type {r2_type} is not supported")
    e_type = ir.ShapedType(e.results[0].type).element_type
    compute = irr.wider_float_type(e_type, r2_type)
    if compute is None:
        raise FusionRejected("E and R2 element types have no common widening")
    legality._check_correction_body(e, r1_as_e, compute)
    return plan_correction_factor(r1, e, r2), dim, r2_extent


def _row_masks(r1, combiner_info, chains) -> set:
    """Chain inputs that are ``all_k(x == -inf)`` over a max R1's input ``x``."""
    _, combiner = combiner_info
    if not isinstance(combiner, (arith.MaximumFOp, arith.MaxNumFOp)):
        return set()
    if len(linalg_inputs(r1)) != 1:
        return set()
    scores = linalg_inputs(r1)[0]
    masks = set()
    for chain in chains:
        for op in chain:
            for value in linalg_inputs(op):
                producer = attention_row_mask._producer(value)
                if producer is None:
                    continue
                mask_scores = attention_row_mask._mask_scores(producer)
                if mask_scores is not None and mask_scores == scores:
                    masks.add(value)
    return masks


def _program_order(a, b) -> int:
    if a.operation == b.operation:
        return 0
    return -1 if a.operation.is_before_in_block(b.operation) else 1


def _result_axis(op, dim: int) -> int:
    """The axis of `op`'s result indexed by loop dim `dim`."""
    out_map = indexing_maps(op)[len(linalg_inputs(op))]
    for axis, expr in enumerate(out_map.results):
        if isinstance(expr, ir.AffineDimExpr) and expr.position == dim:
            return axis
    raise FusionRejected(f"{op.operation.name} result does not carry dim d{dim}")


def _chain_dim(op, axis_of) -> int:
    """The loop dim of a chain op that reads the chunked axis of its producer."""
    dims = set()
    for value, imap in zip(linalg_inputs(op), indexing_maps(op)):
        if value in axis_of:
            expr = imap.results[axis_of[value]]
            if not isinstance(expr, ir.AffineDimExpr):
                raise FusionRejected("a chain op reads E through a non-dim map")
            dims.add(expr.position)
    if len(dims) != 1:
        raise FusionRejected("a chain op does not read exactly one chunked axis")
    if reduction_dims(op):
        raise FusionRejected("an op between E and R2 is not all-parallel")
    return dims.pop()


def _input_slices(op, chunk_dim, offset, size, replaced):
    """Slice every input along `chunk_dim`, substituting values in `replaced`."""
    inputs = []
    for value, imap in zip(linalg_inputs(op), indexing_maps(op)):
        if value in replaced:
            inputs.append(replaced[value])
            continue
        sliced = _tile_slice(value, imap, chunk_dim, offset, size)
        splat = _splat_constant(value)
        if splat is not None and sliced.type != value.type:
            # A smaller splat keeps the value recognizable (e.g. a mask's zero).
            sliced.owner.erase()
            sliced_type = _sliced_type(value, imap, chunk_dim, size)
            sliced = arith.constant(
                sliced_type, ir.DenseElementsAttr.get_splat(sliced_type, splat)
            )
        inputs.append(sliced)
    return inputs


def _splat_constant(value):
    owner = value.owner
    if not isinstance(owner, ir.Operation) and not isinstance(owner, ir.OpView):
        return None
    op = opview(owner)
    if not isinstance(op, arith.ConstantOp):
        return None
    attr = op.value
    if isinstance(attr, ir.DenseElementsAttr) and attr.is_splat:
        return attr.get_splat_value()
    return None


def _sliced_type(value, imap, chunk_dim, size):
    shaped = ir.RankedTensorType(value.type)
    shape = list(shaped.shape)
    for axis, expr in enumerate(imap.results):
        if isinstance(expr, ir.AffineDimExpr) and expr.position == chunk_dim:
            shape[axis] = size
    return ir.RankedTensorType.get(shape, shaped.element_type)


def _partial_insert(value, dest, iv):
    shape = list(ir.ShapedType(value.type).shape)
    tensor.ParallelInsertSliceOp(
        value,
        dest,
        [iv],
        [],
        [],
        [ir.ShapedType.get_dynamic_size()] + [0] * len(shape),
        [1] + shape,
        [1] * (len(shape) + 1),
    )


def _merge_r1(r1, partial, combiner_info):
    """``m = combine_c partial[c, ...]`` starting from R1's init."""
    reduced, combiner = combiner_info
    result_type = ir.RankedTensorType(r1.results[0].type)
    rank = result_type.rank
    n = rank + 1
    op = linalg.GenericOp(
        result_tensors=[result_type],
        inputs=[partial],
        outputs=[linalg_outputs(r1)[0]],
        indexing_maps=ir.ArrayAttr.get(
            [_dims_map(n, [rank, *range(rank)]), _dims_map(n, list(range(rank)))]
        ),
        iterator_types=_iterators(["parallel"] * rank + ["reduction"]),
    )
    element = result_type.element_type
    body = op.regions[0].blocks.append(element, element)
    carried = r1.regions[0].blocks[0].arguments[-1]
    with ir.InsertionPoint(body):
        value_map = {reduced: body.arguments[0], carried: body.arguments[1]}
        cloned = irr.clone_op_with_map(combiner, value_map, result_type=element)
        linalg.yield_([cloned.results[0]])
    return op


def _merge_factor(e, plan, r2, accumulator_indices, m, m_partial, num_chunks):
    """``f[c, ...] = term(m) / term(m_c)`` over the chunk and factor dims."""
    n = len(plan.factor_dims) + 1
    compute = plan.compute_type
    r2_shape = list(ir.ShapedType(r2.results[0].type).shape)
    init = tensor.empty(
        [num_chunks] + [r2_shape[d] for d in plan.factor_dims], compute
    )
    acc_maps = [ir.AffineMapAttr(a).value for a in list(plan.factor_maps)[:-1]]
    new_maps = [_dims_map(n, [e.position + 1 for e in a.results]) for a in acc_maps]
    old_maps = [
        _dims_map(n, [0] + [e.position + 1 for e in a.results]) for a in acc_maps
    ]
    count = len(accumulator_indices)
    op = linalg.GenericOp(
        result_tensors=[init.type],
        inputs=[m] * count + [m_partial] * count,
        outputs=[init],
        indexing_maps=ir.ArrayAttr.get(
            new_maps + old_maps + [_dims_map(n, list(range(n)))]
        ),
        iterator_types=_parallel(n),
    )
    m_type = ir.ShapedType(m.type).element_type
    body = op.regions[0].blocks.append(*[m_type] * (2 * count), compute)
    args = list(body.arguments)
    with ir.InsertionPoint(body):
        new = [irr.cast_float(a, compute) for a in args[:count]]
        old = [irr.cast_float(a, compute) for a in args[count : 2 * count]]
        if plan.guard_softmax:
            zero = arith.constant(compute, ir.FloatAttr.get(compute, 0.0))
            ninf = arith.constant(compute, ir.FloatAttr.get(compute, float("-inf")))
            empty = arith.cmpf(arith.CmpFPredicate.OEQ, old[0], ninf)
            factor = math.exp(arith.subf(old[0], new[0]))
            linalg.yield_([arith.select(empty, zero, factor)])
        else:
            term_new = irr.cast_float(
                _emit_correction_term(e, list(zip(accumulator_indices, new)), plan),
                compute,
            )
            term_old = irr.cast_float(
                _emit_correction_term(e, list(zip(accumulator_indices, old)), plan),
                compute,
            )
            linalg.yield_([arith.divf(term_new, term_old)])
    return op


def _merge_r2(r2, partial, factor, plan):
    """``R2 = sum_c partial[c, ...] * f[c, factor dims]`` from R2's zero init."""
    result_type = ir.RankedTensorType(r2.results[0].type)
    rank = result_type.rank
    n = rank + 1
    op = linalg.GenericOp(
        result_tensors=[result_type],
        inputs=[partial, factor],
        outputs=[linalg_outputs(r2)[0]],
        indexing_maps=ir.ArrayAttr.get(
            [
                _dims_map(n, [rank, *range(rank)]),
                _dims_map(n, [rank, *plan.factor_dims]),
                _dims_map(n, list(range(rank))),
            ]
        ),
        iterator_types=_iterators(["parallel"] * rank + ["reduction"]),
    )
    element = result_type.element_type
    body = op.regions[0].blocks.append(element, plan.compute_type, element)
    with ir.InsertionPoint(body):
        f = irr.cast_float(body.arguments[1], element)
        out = body.arguments[2]
        term = arith.mulf(body.arguments[0], f)
        if plan.guard_softmax:
            # An empty (all -inf) chunk has a NaN partial (exp(-inf - -inf)) and
            # a zero factor; like an empty tile online, it contributes nothing.
            # Guard the term, not the sum, so the body stays a plain `out + x`
            # reduction that the vectorizer recognizes.
            zero = arith.constant(element, ir.FloatAttr.get(element, 0.0))
            empty = arith.cmpf(arith.CmpFPredicate.OEQ, f, zero)
            term = arith.select(empty, zero, term)
        linalg.yield_([arith.addf(out, term)])
    return op


def _chunk_slices(partial, num_chunks):
    """The rank-reduced ``partial[c, ...]`` for every chunk ``c``."""
    shaped = ir.RankedTensorType(partial.type)
    shape = list(shaped.shape)[1:]
    result_type = ir.RankedTensorType.get(shape, shaped.element_type)
    return [
        tensor.extract_slice(
            result_type,
            partial,
            [],
            [],
            [],
            static_offsets=[c] + [0] * len(shape),
            static_sizes=[1] + shape,
            static_strides=[1] * (len(shape) + 1),
        )
        for c in range(num_chunks)
    ]


def _merge_r1_unrolled(r1, slices, combiner_info):
    """``m = combine(init, m_0, ..., m_{C-1})`` as one elementwise op."""
    reduced, combiner = combiner_info
    result_type = ir.RankedTensorType(r1.results[0].type)
    rank = result_type.rank
    identity = _dims_map(rank, list(range(rank)))
    op = linalg.GenericOp(
        result_tensors=[result_type],
        inputs=slices,
        outputs=[linalg_outputs(r1)[0]],
        indexing_maps=ir.ArrayAttr.get([identity] * (len(slices) + 1)),
        iterator_types=_parallel(rank),
    )
    element = result_type.element_type
    body = op.regions[0].blocks.append(*[element] * (len(slices) + 1))
    carried = r1.regions[0].blocks[0].arguments[-1]
    with ir.InsertionPoint(body):
        acc = body.arguments[-1]
        for arg in body.arguments[:-1]:
            value_map = {reduced: arg, carried: acc}
            acc = irr.clone_op_with_map(combiner, value_map, result_type=element)
            acc = acc.results[0]
        linalg.yield_([acc])
    return op


def _merge_factor_unrolled(e, plan, r2, accumulator_indices, m, m_slices):
    """One op yielding ``f_c = term(m) / term(m_c)`` for every chunk."""
    n = len(plan.factor_dims)
    compute = plan.compute_type
    r2_shape = list(ir.ShapedType(r2.results[0].type).shape)
    shape = [r2_shape[d] for d in plan.factor_dims]
    inits = [tensor.empty(shape, compute) for _ in m_slices]
    acc_maps = [ir.AffineMapAttr(a).value for a in list(plan.factor_maps)[:-1]]
    maps = [_dims_map(n, [e.position for e in a.results]) for a in acc_maps]
    count = len(accumulator_indices)
    inputs = [m] * count
    for m_c in m_slices:
        inputs += [m_c] * count
    op = linalg.GenericOp(
        result_tensors=[init.type for init in inits],
        inputs=inputs,
        outputs=inits,
        indexing_maps=ir.ArrayAttr.get(
            maps * (len(m_slices) + 1) + [_dims_map(n, list(range(n)))] * len(inits)
        ),
        iterator_types=_parallel(n),
    )
    m_type = ir.ShapedType(m.type).element_type
    body = op.regions[0].blocks.append(
        *[m_type] * len(inputs), *[compute] * len(inits)
    )
    args = list(body.arguments)
    with ir.InsertionPoint(body):
        new = [irr.cast_float(a, compute) for a in args[:count]]
        factors = []
        for c in range(len(m_slices)):
            start = count * (c + 1)
            old = [irr.cast_float(a, compute) for a in args[start : start + count]]
            if plan.guard_softmax:
                zero = arith.constant(compute, ir.FloatAttr.get(compute, 0.0))
                ninf = arith.constant(compute, ir.FloatAttr.get(compute, float("-inf")))
                empty = arith.cmpf(arith.CmpFPredicate.OEQ, old[0], ninf)
                factor = math.exp(arith.subf(old[0], new[0]))
                factors.append(arith.select(empty, zero, factor))
            else:
                term_new = irr.cast_float(
                    _emit_correction_term(e, list(zip(accumulator_indices, new)), plan),
                    compute,
                )
                term_old = irr.cast_float(
                    _emit_correction_term(e, list(zip(accumulator_indices, old)), plan),
                    compute,
                )
                factors.append(arith.divf(term_new, term_old))
        linalg.yield_(factors)
    return op


def _merge_r2_unrolled(r2, p_slices, factors, plan):
    """``R2 = init + sum_c p_c * f_c`` as one elementwise op."""
    result_type = ir.RankedTensorType(r2.results[0].type)
    rank = result_type.rank
    identity = _dims_map(rank, list(range(rank)))
    factor_map = _dims_map(rank, list(plan.factor_dims))
    op = linalg.GenericOp(
        result_tensors=[result_type],
        inputs=list(p_slices) + list(factors),
        outputs=[linalg_outputs(r2)[0]],
        indexing_maps=ir.ArrayAttr.get(
            [identity] * len(p_slices) + [factor_map] * len(factors) + [identity]
        ),
        iterator_types=_parallel(rank),
    )
    element = result_type.element_type
    count = len(p_slices)
    body = op.regions[0].blocks.append(
        *[element] * count, *[plan.compute_type] * count, element
    )
    args = list(body.arguments)
    with ir.InsertionPoint(body):
        acc = args[-1]
        for p, f in zip(args[:count], args[count : 2 * count]):
            f = irr.cast_float(f, element)
            term = arith.mulf(p, f)
            if plan.guard_softmax:
                zero = arith.constant(element, ir.FloatAttr.get(element, 0.0))
                empty = arith.cmpf(arith.CmpFPredicate.OEQ, f, zero)
                term = arith.select(empty, zero, term)
            acc = arith.addf(acc, term)
        linalg.yield_([acc])
    return op


def split_dependent_reductions(
    rewriter,
    r1: ir.OpView,
    e: ir.OpView,
    r2s: list[ir.OpView],
    num_chunks: int,
    unroll_merge: bool = False,
) -> SplitResult:
    """Rewrite the chain into a chunked ``scf.forall`` and a merge epilogue.

    By default the merge reduces over a leading chunk dimension. With
    `unroll_merge`, it is instead elementwise over per-chunk slices, which keeps
    the merge's vectors at the partials' rank (2-D tiles on GPUs).
    """
    r2s = sorted(r2s, key=functools.cmp_to_key(_program_order))
    e_dim, extent, plans, chains = _check_legal_split(r1, e, r2s, num_chunks)
    chunk = extent // num_chunks
    r1_red = reduction_dims(r1)[0]
    r1_as_e, _ = legality.collect_r1_as_elementwise_inputs(r1, e)
    combiner_info = _r1_combiner(r1)
    index = ir.IndexType.get()

    anchor = r2s[-1].operation
    with anchor.location, ir.InsertionPoint(anchor):
        partial_values = [r1.results[0]] + [r2.results[0] for r2 in r2s]
        destinations = []
        for value in partial_values:
            shaped = ir.ShapedType(value.type)
            destinations.append(
                tensor.empty([num_chunks, *shaped.shape], shaped.element_type)
            )
        forall = scf.ForallOp([0], [num_chunks], [1], destinations)
        body = forall.regions[0].blocks[0]
        iv = body.arguments[0]
        with ir.InsertionPoint(body):
            offset = arith.muli(iv, arith.constant(index, chunk))
            chunk_r1 = _clone_generic_with_operands(
                r1,
                _input_slices(r1, r1_red, offset, chunk, {}),
                [linalg_outputs(r1)[0]],
                [r1.results[0].type],
            )
            e_init = linalg_outputs(e)[0]
            e_out_map = indexing_maps(e)[len(linalg_inputs(e))]
            e_slice = _tile_slice(e_init, e_out_map, e_dim, offset, chunk)
            chunk_e = _clone_generic_with_operands(
                e,
                _input_slices(e, e_dim, offset, chunk, {r1.results[0]: chunk_r1.results[0]}),
                [e_slice],
                [e_slice.type],
            )
            # E's result axis carrying the reduction, followed through the chain.
            replaced = {e.results[0]: chunk_e.results[0]}
            masks = _row_masks(r1, combiner_info, chains)
            for mask in masks:
                # Inside a chunk the row mask is `false`: a masked row has only
                # empty (all -inf) chunks, which the merge drops; otherwise the
                # select keeps p unchanged.
                mask_type = ir.RankedTensorType(mask.type)
                replaced[mask] = arith.constant(
                    mask_type,
                    ir.DenseElementsAttr.get_splat(
                        mask_type, ir.BoolAttr.get(False)
                    ),
                )
            axis_of = {e.results[0]: _result_axis(e, e_dim)}
            for chain in chains:
                for op in chain:
                    if op.results[0] in replaced:
                        continue  # shared by several R2s: clone once
                    dim = _chain_dim(op, axis_of)
                    out_map = indexing_maps(op)[len(linalg_inputs(op))]
                    out_slice = _tile_slice(
                        linalg_outputs(op)[0], out_map, dim, offset, chunk
                    )
                    cloned = _clone_generic_with_operands(
                        op,
                        _input_slices(op, dim, offset, chunk, replaced),
                        [out_slice],
                        [out_slice.type],
                    )
                    replaced[op.results[0]] = cloned.results[0]
                    axis_of[op.results[0]] = _result_axis(op, dim)
            chunk_r2s = []
            for r2 in r2s:
                chunk_r2s.append(
                    _clone_generic_with_operands(
                        r2,
                        _input_slices(
                            r2, reduction_dims(r2)[0], offset, chunk, replaced
                        ),
                        [linalg_outputs(r2)[0]],
                        [r2.results[0].type],
                    )
                )
            parallel = scf.InParallelOp()
            if not parallel.regions[0].blocks:
                parallel.regions[0].blocks.append()
            with ir.InsertionPoint(parallel.regions[0].blocks[0]):
                chunk_results = [chunk_r1.results[0]] + [
                    op.results[0] for op in chunk_r2s
                ]
                for value, dest in zip(chunk_results, body.arguments[1:]):
                    _partial_insert(value, dest, iv)

        partials = list(forall.results)
        merge_ops = []
        if unroll_merge:
            m_slices = _chunk_slices(partials[0], num_chunks)
            merged_r1 = _merge_r1_unrolled(r1, m_slices, combiner_info)
        else:
            merged_r1 = _merge_r1(r1, partials[0], combiner_info)
        merge_ops.append(merged_r1)
        m = merged_r1.results[0]
        merged = []
        for r2, plan, partial in zip(r2s, plans, partials[1:]):
            if unroll_merge:
                factor = _merge_factor_unrolled(e, plan, r2, r1_as_e, m, m_slices)
                merged_r2 = _merge_r2_unrolled(
                    r2,
                    _chunk_slices(partial, num_chunks),
                    list(factor.results),
                    plan,
                )
                merge_ops += [factor, merged_r2]
                merged.append(merged_r2)
                continue
            factor = _merge_factor(e, plan, r2, r1_as_e, m, partials[0], num_chunks)
            merged_r2 = _merge_r2(r2, partial, factor.results[0], plan)
            merge_ops += [factor, merged_r2]
            merged.append(merged_r2)

        # E's other users (e.g. a softmax divide) read the full E at the final R1.
        r2_ops = {r2.operation for r2 in r2s}
        other_users = [u for u in op_users(e.results[0]) if u not in r2_ops]
        if other_users:
            late_e = e.operation.clone()
            for i, operand in enumerate(late_e.operands):
                if operand == r1.results[0]:
                    late_e.operands[i] = m
            for use in list(e.results[0].uses):
                owner = use.owner
                owner = owner.operation if isinstance(owner, ir.OpView) else owner
                if owner not in r2_ops:
                    owner.operands[use.operand_number] = late_e.results[0]

        if masks:
            empty = attention_row_mask._compare_maximum(m)
            for mask in masks:
                for use in list(mask.uses):
                    owner = use.owner
                    owner = owner.operation if isinstance(owner, ir.OpView) else owner
                    ancestor = legality._ancestor_in_block(owner, anchor.block)
                    if ancestor is not None and anchor.is_before_in_block(ancestor):
                        owner.operands[use.operand_number] = empty

    for r2, merged_r2 in zip(r2s, merged):
        rewriter.replace_op(r2, list(merged_r2.results))
    # The chain ops are dead now; erase them consumers first, then E.
    erased = set()
    for op in reversed([op for chain in chains for op in chain]):
        if op.operation not in erased:
            erased.add(op.operation)
            rewriter.erase_op(op)
    rewriter.erase_op(e)
    rewriter.replace_op(r1, [m])
    return SplitResult(forall, chunk_r1, chunk_e, chunk_r2s, merge_ops)
