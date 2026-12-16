"""Temporary static-tensor subset of MLIR's reshape-by-expansion patterns."""

from bisect import insort
from math import prod

from mlir import ir
from mlir.dialects import arith, ext, linalg, tensor, transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from lighthouse.dialects.transform.transform_ext import TransformExtensionDialect
from lighthouse.dialects.transform.transform_ext.ops.filter_elementwise import (
    is_elementwise,
)
from lighthouse.utils.mlir import indexing_maps, opview


def _producer(value):
    return opview(value.owner) if isinstance(value, ir.OpResult) else None


def _groups(reshape):
    return [[int(dim) for dim in group] for group in reshape.reassociation]


def _feeds_broadcast(value):
    worklist, visited = [value], set()
    while worklist:
        current = worklist.pop()
        if current in visited:
            continue
        visited.add(current)
        for use in current.uses:
            user = opview(use.owner)
            if isinstance(user, (tensor.CollapseShapeOp, tensor.ExpandShapeOp)):
                worklist.append(user.result)
            elif isinstance(user, linalg.GenericOp) and is_elementwise(user):
                if not indexing_maps(user)[use.operand_number].is_permutation:
                    return True
                worklist.extend(user.results)
    return False


def _build_reshape_expansion_plan(generic, operand_number, reshape) -> tuple:
    maps = indexing_maps(generic)
    transpose = isinstance(generic, linalg.TransposeOp)
    outputs = [generic.init] if transpose else generic.outputs
    rank = maps[0].n_dims
    if (
        not outputs
        or not all(isinstance(v.type, ir.RankedTensorType) for v in outputs)
        or any(not m.is_projected_permutation or m.n_symbols for m in maps)
        or not maps[operand_number].results
        or any(op.regions for op in generic.regions[0].blocks[0].operations)
    ):
        return None

    extents = [None] * rank
    for value, m in zip(generic.operands, maps):
        ty = value.type
        if not isinstance(ty, ir.RankedTensorType):
            if isinstance(ty, ir.ShapedType) or m.results:
                return None
            continue
        if ty.encoding is not None or any(size <= 0 for size in ty.shape):
            return None
        for expr, size in zip(m.results, ty.shape):
            dim = expr.position
            if extents[dim] is not None and extents[dim] != size:
                return None
            extents[dim] = size
    if any(size is None for size in extents):
        return None

    expanded_type = (
        reshape.src.type
        if isinstance(reshape, tensor.CollapseShapeOp)
        else reshape.result.type
    )
    if expanded_type.encoding is not None or any(s <= 0 for s in expanded_type.shape):
        return None
    shapes = [[size] for size in extents]
    for expr, group in zip(maps[operand_number].results, _groups(reshape)):
        shape = [expanded_type.shape[i] for i in group]
        if prod(shape) != extents[expr.position]:
            return None
        shapes[expr.position] = shape
    if all(len(shape) == 1 for shape in shapes):
        return None

    loop_groups = []
    num_loops = 0
    for shape in shapes:
        loop_groups.append(list(range(num_loops, num_loops + len(shape))))
        num_loops += len(shape)
    return maps, shapes, loop_groups, num_loops


def _expand(value, shape, groups, created):
    ty = value.type
    if not isinstance(ty, ir.RankedTensorType) or list(ty.shape) == shape:
        return value
    expanded_type = ir.RankedTensorType.get(shape, ty.element_type)
    producer = _producer(value)
    if (
        isinstance(producer, tensor.CollapseShapeOp)
        and producer.src.type == expanded_type
        and _groups(producer) == groups
    ):
        return producer.src
    expanded = tensor.ExpandShapeOp(expanded_type, value, groups, [], shape)
    created.append(expanded.operation)
    return expanded.result


def _rewrite(generic, reshape, plan, rewriter):
    """Rewrite generic in the expanded iteration space.

    Return the created candidate ops in block order; they are inserted
    immediately before the erased generic.
    """
    maps, shapes, loop_groups, num_loops = plan
    created = []
    with generic.location, ir.InsertionPoint(generic):
        operands, new_maps, reassociations = [], [], []
        for value, m in zip(generic.operands, maps):
            shape, groups, exprs = [], [], []
            for expr in m.results:
                sizes = shapes[expr.position]
                groups.append(list(range(len(shape), len(shape) + len(sizes))))
                shape.extend(sizes)
                exprs.extend(
                    ir.AffineExpr.get_dim(d) for d in loop_groups[expr.position]
                )
            operands.append(_expand(value, shape, groups, created))
            new_maps.append(ir.AffineMapAttr.get(ir.AffineMap.get(num_loops, 0, exprs)))
            reassociations.append(groups)

        expanded = opview(generic.operation.clone())
        created.append(expanded.operation)
        for i, value in enumerate(operands):
            expanded.operands[i] = value
        if isinstance(generic, linalg.TransposeOp):
            input_dims = list(new_maps[0].value.results)
            expanded.attributes["permutation"] = ir.DenseI64ArrayAttr.get(
                [input_dims.index(expr) for expr in new_maps[1].value.results]
            )
        else:
            expanded.attributes["indexing_maps"] = ir.ArrayAttr.get(new_maps)
            expanded.attributes["iterator_types"] = ir.ArrayAttr.get(
                [it for it, shape in zip(generic.iterator_types, shapes) for _ in shape]
            )
        num_inputs = len(generic.operands) - len(generic.results)
        for result, output in zip(expanded.results, operands[num_inputs:]):
            result.set_type(output.type)

        # An original index denotes the linearized coordinate, not just the
        # first of the expanded loop dimensions.
        for index in list(expanded.regions[0].blocks[0].operations):
            if not isinstance(index, linalg.IndexOp):
                continue
            dim = int(index.dim)
            with ir.InsertionPoint(index):
                coord = linalg.IndexOp(loop_groups[dim][0]).result
                for new_dim, size in zip(loop_groups[dim][1:], shapes[dim][1:]):
                    stride = arith.ConstantOp(ir.IndexType.get(), size)
                    coord = arith.AddIOp(
                        arith.MulIOp(coord, stride.result).result,
                        linalg.IndexOp(new_dim).result,
                    ).result
                rewriter.replace_op(index, [coord])

        replacements = []
        for i, (old, new) in enumerate(zip(generic.results, expanded.results)):
            if old.type == new.type:
                replacements.append(new)
            else:
                collapsed = tensor.CollapseShapeOp(
                    old.type, new, reassociations[num_inputs + i]
                )
                replacements.append(collapsed.result)

    if isinstance(reshape, tensor.ExpandShapeOp):
        result_number = reshape.src.result_number
        rewriter.replace_op(reshape, [expanded.results[result_number]])
    rewriter.replace_op(generic, replacements)
    return created


def _fold_all(root, rewriter, *, preserve_input_unit_dims=False):
    """Repeatedly fold the first foldable candidate in walk order.

    In a single-block region, resume at the rewritten producer and recheck
    earlier candidates skipped because of downstream broadcasts. In a
    multi-block region, restart the scan because users of a rewritten result
    can precede its definition in walk order.
    """
    candidates = []

    def visit(operation):
        if operation.name in (
            "linalg.generic",
            "linalg.transpose",
            "tensor.expand_shape",
        ):
            candidates.append(operation)
        return ir.WalkResult.ADVANCE

    root.walk(visit)

    def inside(operation):
        # Operation hashes depend on mutable operands, so avoid sets of ops.
        parent = operation.parent
        while parent is not None:
            if parent.operation == root.operation:
                return True
            parent = parent.parent
        return False

    def try_fold(position):
        """Return (resume position or None, skipped for a broadcast)."""
        candidate = candidates[position].opview
        skipped = False
        if isinstance(candidate, (linalg.GenericOp, linalg.TransposeOp)):
            inputs = (
                [candidate.input]
                if isinstance(candidate, linalg.TransposeOp)
                else candidate.inputs
            )
            for i, value in enumerate(inputs):
                reshape = _producer(value)
                if not isinstance(reshape, tensor.CollapseShapeOp):
                    continue
                if (
                    preserve_input_unit_dims
                    and isinstance(reshape.src, ir.BlockArgument)
                    and opview(reshape.src.owner.owner).operation.name == "func.func"
                    and all(
                        sum(reshape.src.type.shape[d] != 1 for d in group) <= 1
                        for group in _groups(reshape)
                    )
                    and _feeds_broadcast(reshape.result)
                ):
                    skipped = True
                    continue
                plan = _build_reshape_expansion_plan(candidate, i, reshape)
                if plan is not None:
                    return replace(position, candidate, reshape, plan), skipped
            return None, skipped
        generic = _producer(candidate.src)
        # Do not rewrite a producer outside the requested container.
        if not isinstance(
            generic, (linalg.GenericOp, linalg.TransposeOp)
        ) or not inside(generic.operation):
            return None, skipped
        i = len(generic.operands) - len(generic.results) + candidate.src.result_number
        plan = _build_reshape_expansion_plan(generic, i, candidate)
        if plan is None:
            return None, skipped
        return replace(position, generic, candidate, plan), skipped

    def replace(position, generic, reshape, plan):
        producer = generic.operation
        if isinstance(reshape, tensor.ExpandShapeOp):
            # Delete first so the producer index stays valid in either order.
            # Search nearby predecessors first on large straight-line graphs.
            del candidates[position]
            for i in range(position - 1, -1, -1):
                if candidates[i] == producer:
                    position = i
                    break
            else:
                position = candidates.index(producer, position)
        resume = 0 if len(producer.block.region.blocks) > 1 else position
        created = _rewrite(generic, reshape, plan, rewriter)
        candidates[position : position + 1] = created
        return resume

    position = 0
    # Sorted positions of candidates that skipped a broadcast input.
    deferred = []
    recheck = []
    while True:
        if recheck:
            current = recheck.pop(0)
        elif position < len(candidates):
            current = position
            position += 1
        else:
            return
        resume, skipped = try_fold(current)
        if resume is not None:
            deferred = [d for d in deferred if d < resume]
            recheck = list(deferred)
            position = resume
        elif skipped and current not in deferred:
            insort(deferred, current)
        elif not skipped and current in deferred:
            deferred.remove(current)


class FoldReshapeOpsByExpansionOp(
    TransformExtensionDialect.Operation, name="fold_reshape_ops_by_expansion"
):
    """Fold tensor reshapes into linalg loop dimensions without body fusion.

    This op is a temporary extension of the upstream pattern collection of the
    same name.

    Within one func.func or builtin.module, greedily fold collapse_shape inputs
    and expand_shape results of linalg.generic and linalg.transpose. All legal
    matches are accepted, including shared producers; collapsed results preserve
    other users. Transposes stay named and their permutations are expanded.

    preserve_input_unit_dims (default False) avoids adding loops for singleton
    dimensions of broadcast inputs. For example, a function argument [1,S,D]
    may be collapsed to [S,D] and broadcast over a linalg output [B,H,S,D].
    Normally, folding that collapse expands the loop nest to [B,H,1,S,D] with a
    spurious singleton loop. With this option, the collapse op is not folded
    and we retain the original four-dimensional loop nest [B,H,S,D].

    When this option is enabled, only skip collapses that remove size-1
    dimensions from function arguments feeding a broadcast. Look through
    pointwise ops and reshapes to find such uses, stopping at contractions and
    reductions. Other reshape folds proceed normally. Function argument shapes
    are unchanged; no input data is copied.

    Supports positive static, unencoded tensors, projected-permutation indexing
    maps, scalar inputs and region-free bodies (including linalg.index).
    Dynamic/encoded tensors, non-projected maps, other named ops, nested scalar
    regions and the native pad patterns are not implemented and are left unchanged.
    Run canonicalization afterwards to clean up introduced reshapes.

    Consumes the container handle and invalidates nested handles. Reacquire
    payload handles through the returned container after this transform.
    """

    target: ext.Operand[transform.AnyOpType]
    preserve_input_unit_dims: ir.IntegerAttr = ext.attribute(
        default_factory=lambda: ir.IntegerAttr.get(ir.IntegerType.get_signless(1), 0)
    )
    result: ext.Result[transform.AnyOpType[()]] = ext.infer_result()

    @classmethod
    def attach_interface_impls(cls, context=None):
        cls.TransformOpInterfaceModel.attach(cls.OPERATION_NAME, context=context)
        cls.MemoryEffectsOpInterfaceModel.attach(cls.OPERATION_NAME, context=context)

    class TransformOpInterfaceModel(transform.TransformOpInterface):
        @staticmethod
        def apply(op, rewriter, results, state) -> DiagnosedSilenceableFailure:
            targets = [target.operation for target in state.get_payload_ops(op.target)]
            if len(targets) != 1 or targets[0].name not in (
                "func.func",
                "builtin.module",
            ):
                op.operation.location.emit_error(
                    "fold_reshape_ops_by_expansion expects one func.func or builtin.module"
                )
                return DiagnosedSilenceableFailure.SilenceableFailure
            _fold_all(
                targets[0],
                rewriter,
                preserve_input_unit_dims=op.preserve_input_unit_dims.value,
            )
            results.set_ops(op.result, targets)
            return DiagnosedSilenceableFailure.Success

        @staticmethod
        def allow_repeated_handle_operands(_op) -> bool:
            return False

    class MemoryEffectsOpInterfaceModel(ir.MemoryEffectsOpInterface):
        @staticmethod
        def get_effects(op):
            return (
                transform.consumes_handle(op.op_operands)
                + transform.produces_handle(op.results)
                + transform.modifies_payload()
            )


def fold_reshape_ops_by_expansion(
    target: ir.Value[transform.AnyOpType],
    *,
    preserve_input_unit_dims: bool = False,
) -> ir.Value[transform.AnyOpType]:
    """Expand iteration spaces, optionally retaining broadcast input unit views."""
    return FoldReshapeOpsByExpansionOp(
        target=target,
        preserve_input_unit_dims=ir.IntegerAttr.get(
            ir.IntegerType.get_signless(1), int(preserve_input_unit_dims)
        ),
    ).result
