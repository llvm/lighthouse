"""Hoist a split-K chunk forall out of a workgroup forall into two kernels.

After ``split_dependent_reductions`` runs inside a workgroup (WG) forall, each
WG iteration contains a nested chunk ``scf.forall`` followed by the merge::

    W = scf.forall (g...) in (G...) shared_outs(out) {
      pre ops                                   // e.g. Q/K/V tile slices
      F = scf.forall (c) in (C) shared_outs(p_j : [C, local_j]) { chunk }
      merge + epilogue ops reading F's results
      in_parallel { parallel_insert_slice final into out[g...] }
    }

A GPU kernel is one WG forall, so the nested F has no correct mapping (its
iterations would land on threads of one workgroup). This rewrite makes the
chunk a grid dimension and the merge a second kernel::

    P = scf.forall (g..., c) in (G..., C) shared_outs(P_j : [G..., C, local_j]) {
      pre ops; chunk body
      in_parallel { parallel_insert_slice partial_j into P_j[g..., c, 0...] }
    }
    M = scf.forall (g...) in (G...) shared_outs(out) {
      F_j := extract_slice P_j[g..., 0...] : [C, local_j]
      merge + epilogue ops
      in_parallel { as in W }
    }

The partials make one round trip through global memory, which is the cost of
split-K (flash-decoding). Both foralls must be normalized (lower bound 0,
step 1) with static bounds.
"""

from __future__ import annotations

from mlir import ir
from mlir.dialects import scf, tensor

from lighthouse.dialects.transform.transform_ext.utils.dependent_reduction_legality import (
    FusionRejected,
)
from lighthouse.utils.mlir import opview

__all__ = ["hoist_split_forall"]


def _static_grid(loop) -> list[int]:
    lbs, ubs, steps = (list(a) for a in (
        loop.staticLowerBound, loop.staticUpperBound, loop.staticStep
    ))
    if any(ir.ShapedType.is_dynamic_size(v) for v in lbs + ubs + steps):
        raise FusionRejected("the forall has dynamic bounds")
    if any(lb != 0 for lb in lbs) or any(step != 1 for step in steps):
        raise FusionRejected("the forall is not normalized (lb 0, step 1)")
    return ubs


def _clone_into(op, values):
    """Clone `op` at the current insertion point, remapping nested uses too."""
    cloned = op.operation.clone()

    def remap(inner):
        for i, operand in enumerate(inner.operands):
            if operand in values:
                inner.operands[i] = values[operand]
        return ir.WalkResult.ADVANCE

    cloned.walk(remap)
    values.update(zip(op.results, cloned.results))
    return cloned


def _offsets_operands(ivs):
    return [iv for iv in ivs], [ir.ShapedType.get_dynamic_size()] * len(ivs)


def hoist_split_forall(rewriter, wg) -> tuple[ir.OpView, ir.OpView]:
    """Rewrite `wg` (see module docstring); return (partial forall, merge forall)."""
    wg = opview(wg)
    if not isinstance(wg, scf.ForallOp):
        raise FusionRejected("expected an scf.forall")
    grid = _static_grid(wg)
    rank = len(grid)
    body = wg.regions[0].blocks[0]
    ops = list(body.operations)
    inner = [op for op in ops if isinstance(opview(op), scf.ForallOp)]
    if len(inner) != 1:
        raise FusionRejected("expected exactly one nested chunk forall")
    chunk = opview(inner[0])
    (num_chunks,) = _static_grid(chunk)
    chunk_body = chunk.regions[0].blocks[0]
    chunk_iv = chunk_body.arguments[0]
    chunk_outs = list(chunk_body.arguments[1:])
    wg_ivs = list(body.arguments[:rank])
    wg_outs = list(body.arguments[rank:])
    split_at = ops.index(chunk.operation)

    # The chunk body may use its shared outputs only as insert destinations.
    chunk_terminator = opview(list(chunk_body.operations)[-1])
    inserts = [opview(op) for op in chunk_terminator.regions[0].blocks[0].operations]
    for out in chunk_outs:
        for use in out.uses:
            owner = use.owner.operation if isinstance(use.owner, ir.OpView) else use.owner
            if owner.name != "tensor.parallel_insert_slice":
                raise FusionRejected("a chunk shared output is read inside the chunk")
    # The pre ops must not depend on the WG outputs (only the epilogue may).
    for op in ops[:split_at]:
        if any(operand in wg_outs for operand in op.operands):
            raise FusionRejected("an op before the chunk forall reads the WG output")
    insert_of = {}
    for insert in inserts:
        dest = insert.dest
        offsets = list(insert.static_offsets)
        if dest not in chunk_outs or offsets[0] != ir.ShapedType.get_dynamic_size():
            raise FusionRejected("unexpected chunk insert")
        if list(insert.offsets)[0] != chunk_iv or any(o != 0 for o in offsets[1:]):
            raise FusionRejected("chunk inserts must write whole partials at [c, 0...]")
        insert_of[dest] = insert

    with wg.location, ir.InsertionPoint(wg.operation):
        # Kernel 1: partials over (grid..., chunk).
        globals_ = []
        for out in chunk_outs:
            shaped = ir.RankedTensorType(out.type)
            globals_.append(
                tensor.empty(grid + list(shaped.shape), shaped.element_type)
            )
        partial = scf.ForallOp(
            [0] * (rank + 1), grid + [num_chunks], [1] * (rank + 1), globals_
        )
        p_body = partial.regions[0].blocks[0]
        p_ivs = list(p_body.arguments[: rank + 1])
        values = dict(zip(wg_ivs, p_ivs[:rank]))
        values[chunk_iv] = p_ivs[rank]
        with ir.InsertionPoint(p_body):
            for op in ops[:split_at]:
                _clone_into(opview(op), values)
            for op in list(chunk_body.operations)[:-1]:
                _clone_into(opview(op), values)
            parallel = scf.InParallelOp()
            if not parallel.regions[0].blocks:
                parallel.regions[0].blocks.append()
            with ir.InsertionPoint(parallel.regions[0].blocks[0]):
                for out, dest in zip(chunk_outs, p_body.arguments[rank + 1 :]):
                    insert = insert_of[out]
                    local = list(ir.RankedTensorType(out.type).shape)[1:]
                    source = values.get(insert.source, insert.source)
                    tensor.ParallelInsertSliceOp(
                        source,
                        dest,
                        p_ivs,
                        [],
                        [],
                        [ir.ShapedType.get_dynamic_size()] * (rank + 1)
                        + [0] * len(local),
                        [1] * (rank + 1) + local,
                        [1] * (rank + 1 + len(local)),
                    )

        # Kernel 2: the merge and epilogue, one WG per original grid point.
        merge = scf.ForallOp(
            [0] * rank, grid, [1] * rank, list(wg.outputs), mapping=wg.mapping
        )
        m_body = merge.regions[0].blocks[0]
        m_ivs = list(m_body.arguments[:rank])
        values = dict(zip(wg_ivs, m_ivs))
        values.update(zip(wg_outs, m_body.arguments[rank:]))
        with ir.InsertionPoint(m_body):
            for result, out, full in zip(chunk.results, chunk_outs, partial.results):
                shape = list(ir.RankedTensorType(out.type).shape)
                values[result] = tensor.extract_slice(
                    result.type,
                    full,
                    m_ivs,
                    [],
                    [],
                    static_offsets=[ir.ShapedType.get_dynamic_size()] * rank
                    + [0] * len(shape),
                    static_sizes=[1] * rank + shape,
                    static_strides=[1] * (rank + len(shape)),
                )
            for i, op in enumerate(ops):
                if i == split_at:
                    continue
                view = opview(op)
                if isinstance(view, scf.InParallelOp):
                    terminator = scf.InParallelOp()
                    if not terminator.regions[0].blocks:
                        terminator.regions[0].blocks.append()
                    with ir.InsertionPoint(terminator.regions[0].blocks[0]):
                        for inner_op in view.regions[0].blocks[0].operations:
                            _clone_into(opview(inner_op), values)
                    continue
                _clone_into(view, values)

    for name, attribute in wg.operation.attributes.items():
        if name not in (
            "operandSegmentSizes",
            "staticLowerBound",
            "staticUpperBound",
            "staticStep",
            "mapping",
        ):
            merge.operation.attributes[name] = attribute
    rewriter.replace_op(wg, list(merge.results))
    return partial, merge
