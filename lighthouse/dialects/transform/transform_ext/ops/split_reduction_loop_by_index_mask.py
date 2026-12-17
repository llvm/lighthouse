import math

from mlir import ir
from mlir.dialects import arith, ext, transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from lighthouse.dialects.transform.transform_ext import TransformExtensionDialect
from lighthouse.utils.mlir import (
    defining_op,
    dim_position,
    indexing_maps,
    linalg_loop_dim_sizes,
    opview,
)


class SplitReductionLoopByIndexMaskOp(
    TransformExtensionDialect.Operation, name="split_reduction_loop_by_index_mask"
):
    """
    Split a flash-attention reduction loop by an index mask predicate.

    The target is an ``scf.for`` with index-typed bounds whose body contains
    top-level ``linalg.generic`` ops. One of them must compute the mask with an
    ``arith.cmpi`` (``sge``, ``sgt``, ``sle`` or ``slt``) whose operands are
    linear in the loop induction variable ``k`` with coefficient +1 or -1, plus
    loop-invariant integers and iteration indices of the generic. Indices may
    be traced through ``linalg.index``, ``affine.apply``, integer arithmetic,
    lossless signed casts, and all-parallel ``linalg.generic`` producers.
    For example, the causal mask ``row + q >= col + k`` is linear in ``k``.
    Tracing stops at potentially narrowing casts because wraparound can make
    the predicate non-monotone.

    The predicate then holds for a whole tile on a contiguous range of
    iterations, called visible, and fails for a whole tile on another range,
    called masked. The loop is split into:

    * a visible loop, where the compare is replaced by ``true``;
    * a partial loop with the original body;
    * a masked range, which is skipped when the mask sets every score of the
      online-softmax maximum reduction to ``-inf``.

    For coefficient -1 the order is visible, partial, masked; for +1 it is
    masked, partial, visible. Split points are rounded to iteration boundaries
    and computed before the loops, so the bounds become dynamic. A loop that
    starts at a split point is normalized to start at zero, which keeps its
    lower bound static, e.g. for prefetch insertion.

    Skipping relies on the online-softmax contract of the loop: for a tile where
    every score is ``-inf`` the guarded update must be the identity. The skip
    is proven by evaluating the loop body with the compare set to ``false`` and
    checking that the maximum reduction input is ``-inf``. ``x + (-inf)`` is
    taken as ``-inf``, which assumes the unmasked scores are not ``+inf`` or
    NaN. If the skip cannot be proven, the masked range stays in the partial
    loop.

    The cloned loops keep the attributes of the target. If the target does not
    match, it is left unchanged and returned as the only loop.

    Args:
        target: Handle to one ``scf.for`` op. Consumed.

    Returns:
        loops: The resulting loops in program order.
    """

    target: ext.Operand[transform.AnyOpType]
    loops: ext.Result[transform.AnyOpType[()]] = ext.infer_result()

    @classmethod
    def attach_interface_impls(cls, context=None):
        cls.TransformOpInterfaceModel.attach(cls.OPERATION_NAME, context=context)
        cls.MemoryEffectsOpInterfaceModel.attach(cls.OPERATION_NAME, context=context)

    class TransformOpInterfaceModel(transform.TransformOpInterface):
        @staticmethod
        def apply(
            op: "SplitReductionLoopByIndexMaskOp",
            rewriter: transform.TransformRewriter,
            results: transform.TransformResults,
            state: transform.TransformState,
        ) -> DiagnosedSilenceableFailure:
            targets = state.get_payload_ops(op.target)
            if len(targets) != 1 or opview(targets[0]).operation.name != "scf.for":
                op.operation.location.emit_error(
                    "cannot split the reduction loop: expected exactly one scf.for"
                )
                return DiagnosedSilenceableFailure.SilenceableFailure
            loop = opview(targets[0])
            results.set_ops(op.loops, _split_loop(loop))
            return DiagnosedSilenceableFailure.Success

        @staticmethod
        def allow_repeated_handle_operands(
            _op: "SplitReductionLoopByIndexMaskOp",
        ) -> bool:
            return False

    class MemoryEffectsOpInterfaceModel(ir.MemoryEffectsOpInterface):
        @staticmethod
        def get_effects(op: ir.Operation):
            return (
                transform.consumes_handle(op.op_operands)
                + transform.produces_handle(op.results)
                + transform.modifies_payload()
            )


def split_reduction_loop_by_index_mask(
    target: ir.Value[transform.AnyOpType],
) -> ir.Value[transform.AnyOpType]:
    """snake_case wrapper to create SplitReductionLoopByIndexMaskOp."""
    return SplitReductionLoopByIndexMaskOp(target=target).loops


#: Key of the induction variable term in a linear form. Other keys are
#: ``("dim", position)`` for an iteration index of the mask generic,
#: ``("val", value)`` for a loop-invariant integer, and ``_CONST``.
_IV = "iv"
_CONST = "const"


def _lin_add(a: dict, b: dict, scale: int = 1) -> dict:
    out = dict(a)
    for key, coeff in b.items():
        out[key] = out.get(key, 0) + scale * coeff
    return {key: coeff for key, coeff in out.items() if coeff != 0}


def _lin_scale(a: dict, scale: int) -> dict:
    return {key: coeff * scale for key, coeff in a.items() if coeff * scale != 0}


def _lin_constant(a: dict) -> int | None:
    """The value of `a` if it is a constant, else None."""
    if all(key == _CONST for key in a):
        return a.get(_CONST, 0)
    return None


def _is_integer(value: ir.Value) -> bool:
    return isinstance(value.type, (ir.IntegerType, ir.IndexType))


def _integer_constant(value: ir.Value) -> int | None:
    op = defining_op(value)
    if op is None or op.name != "arith.constant" or not _is_integer(value):
        return None
    return ir.IntegerAttr(op.attributes["value"]).value


def _is_lossless_index_cast(src: ir.Type, dst: ir.Type) -> bool:
    """Require the signed value to survive on both 32- and 64-bit index targets."""
    if isinstance(src, ir.IndexType) and isinstance(dst, ir.IntegerType):
        return dst.width >= 64
    if isinstance(src, ir.IntegerType) and isinstance(dst, ir.IndexType):
        return src.width <= 32
    return False


class _Tracer:
    """Express integer values as linear forms over the mask generic's indices."""

    def __init__(self, loop: ir.OpView):
        self.iv = loop.induction_variable
        self.outer_blocks = []
        parent = loop.operation
        while parent.parent is not None:
            self.outer_blocks.append(parent.block)
            parent = parent.parent

    def _defined_outside(self, value: ir.Value) -> bool:
        if isinstance(value, ir.BlockArgument):
            block = value.owner
        else:
            block = defining_op(value).block
        return any(block == outer for outer in self.outer_blocks)

    def trace(self, value: ir.Value, generic, dim_map) -> dict | None:
        if value == self.iv:
            return {_IV: 1}
        constant = _integer_constant(value)
        if constant is not None:
            return {_CONST: constant} if constant else {}
        if isinstance(value, ir.BlockArgument):
            owner = value.owner.owner
            if generic is not None and owner == generic.operation:
                return self._trace_generic_input(value, generic, dim_map)
        if self._defined_outside(value):
            return {("val", value): 1} if _is_integer(value) else None
        op = defining_op(value)
        if op is None:
            return None
        name = op.name
        operands = list(op.operands)
        if name == "linalg.index":
            if dim_map is None:
                return None
            return dim_map[ir.IntegerAttr(op.attributes["dim"]).value]
        if name == "arith.extsi" or (
            name == "arith.index_cast"
            and _is_lossless_index_cast(operands[0].type, value.type)
        ):
            return self.trace(operands[0], generic, dim_map)
        if name in ("arith.addi", "arith.subi", "arith.muli"):
            lhs = self.trace(operands[0], generic, dim_map)
            rhs = self.trace(operands[1], generic, dim_map)
            if lhs is None or rhs is None:
                return None
            if name == "arith.addi":
                return _lin_add(lhs, rhs)
            if name == "arith.subi":
                return _lin_add(lhs, rhs, -1)
            if (factor := _lin_constant(rhs)) is not None:
                return _lin_scale(lhs, factor)
            if (factor := _lin_constant(lhs)) is not None:
                return _lin_scale(rhs, factor)
            return None
        if name == "affine.apply":
            amap = ir.AffineMapAttr(op.attributes["map"]).value
            args = [self.trace(v, generic, dim_map) for v in operands]
            if any(a is None for a in args) or len(amap.results) != 1:
                return None
            return _eval_affine(
                amap.results[0], args[: amap.n_dims], args[amap.n_dims :]
            )
        return None

    def _trace_generic_input(self, arg: ir.BlockArgument, generic, dim_map):
        """Trace a generic input block argument into its producer's yield."""
        position = arg.arg_number
        if position >= len(generic.inputs):
            return None
        operand = generic.inputs[position]
        if not isinstance(operand.type, ir.RankedTensorType):
            return self.trace(operand, None, None)
        producer = defining_op(operand)
        if (
            producer is None
            or producer.name != "linalg.generic"
            or len(producer.results) != 1
            or "reduction" in str(producer.attributes["iterator_types"])
        ):
            return None
        tensor_dims = [
            _eval_affine(expr, dim_map, [])
            for expr in indexing_maps(generic)[position].results
        ]
        out_map = indexing_maps(producer)[-1]
        producer_dims = [None] * out_map.n_dims
        for tensor_dim, expr in enumerate(out_map.results):
            pos = dim_position(expr)
            if pos is None:
                return None
            producer_dims[pos] = tensor_dims[tensor_dim]
        if any(d is None for d in producer_dims):
            return None
        producer = opview(producer)
        yielded = list(producer.regions[0].blocks[0].operations)[-1].operands[0]
        return self.trace(yielded, producer, producer_dims)


def _eval_affine(expr: ir.AffineExpr, dims, symbols) -> dict | None:
    if isinstance(expr, ir.AffineDimExpr):
        return dims[expr.position] if dims is not None else None
    if isinstance(expr, ir.AffineSymbolExpr):
        return symbols[expr.position]
    if isinstance(expr, ir.AffineConstantExpr):
        return {_CONST: expr.value} if expr.value else {}
    if isinstance(expr, (ir.AffineAddExpr, ir.AffineMulExpr)):
        lhs = _eval_affine(expr.lhs, dims, symbols)
        rhs = _eval_affine(expr.rhs, dims, symbols)
        if lhs is None or rhs is None:
            return None
        if isinstance(expr, ir.AffineAddExpr):
            return _lin_add(lhs, rhs)
        if (factor := _lin_constant(rhs)) is not None:
            return _lin_scale(lhs, factor)
        if (factor := _lin_constant(lhs)) is not None:
            return _lin_scale(rhs, factor)
    return None


#: Normalize ``lhs pred rhs`` to ``D >= 0``: the sign applied to ``lhs - rhs``
#: and the constant added.
_PREDICATES = {
    "sge": (1, 0),
    "sgt": (1, -1),
    "sle": (-1, 0),
    "slt": (-1, -1),
}


class _IndexMask:
    """A mask compare ``iv_coeff * k + E + sum(c_d * d) >= 0``."""

    def __init__(self, cmpi, iv_coeff, invariant, dmin, dmax):
        #: The arith.cmpi op computing the predicate.
        self.cmpi = cmpi
        #: The coefficient of the induction variable, +1 or -1.
        self.iv_coeff = iv_coeff
        #: The loop-invariant part ``E`` as a linear form of values and a constant.
        self.invariant = invariant
        #: Bounds of the iteration index part over the generic's iteration space.
        self.dmin = dmin
        self.dmax = dmax


def _match_index_mask(tracer: _Tracer, generic, cmpi) -> _IndexMask | None:
    names = ["eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"]
    try:
        predicate = names[ir.IntegerAttr(cmpi.attributes["predicate"]).value]
    except (ValueError, IndexError):
        return None
    if predicate not in _PREDICATES:
        return None
    sign, offset = _PREDICATES[predicate]

    num_dims = indexing_maps(generic)[0].n_dims
    identity = [{("dim", d): 1} for d in range(num_dims)]
    lhs = tracer.trace(cmpi.operands[0], generic, identity)
    rhs = tracer.trace(cmpi.operands[1], generic, identity)
    if lhs is None or rhs is None:
        return None
    form = _lin_add(_lin_scale(_lin_add(lhs, rhs, -1), sign), {_CONST: offset})

    iv_coeff = form.get(_IV, 0)
    if iv_coeff not in (1, -1):
        return None
    sizes = linalg_loop_dim_sizes(generic)
    dmin = dmax = 0
    invariant = {}
    for key, coeff in form.items():
        if key == _IV:
            continue
        if isinstance(key, tuple) and key[0] == "dim":
            size = sizes[key[1]]
            if size is None:
                return None
            dmin += min(0, coeff * (size - 1))
            dmax += max(0, coeff * (size - 1))
        else:
            invariant[key] = coeff
    return _IndexMask(cmpi, iv_coeff, invariant, dmin, dmax)


def _walk(op: ir.Operation):
    """Yield the ops nested in `op` in pre-order."""
    for region in op.regions:
        for block in region.blocks:
            for nested in block.operations:
                nested = opview(nested).operation
                yield nested
                yield from _walk(nested)


def _body_generics(loop: ir.OpView) -> list[ir.OpView]:
    return [
        opview(op)
        for op in loop.body.operations
        if opview(op).operation.name == "linalg.generic"
    ]


def _find_index_mask(loop: ir.OpView) -> _IndexMask | None:
    """Return the only index mask compare in the loop body, if any."""
    tracer = _Tracer(loop)
    masks = []
    for generic in _body_generics(loop):
        for op in generic.regions[0].blocks[0].operations:
            op = opview(op).operation
            if op.name != "arith.cmpi":
                continue
            mask = _match_index_mask(tracer, generic, op)
            if mask is not None:
                masks.append(mask)
    return masks[0] if len(masks) == 1 else None


def _float_constant(value: ir.Value) -> float | None:
    op = defining_op(value)
    if op is None or op.name != "arith.constant":
        return None
    attr = op.attributes["value"]
    # A splat tensor constant can feed a generic input, e.g. the select
    # operands of a mask before they are folded to scalars.
    if isinstance(attr, ir.DenseElementsAttr) and attr.is_splat:
        attr = attr.get_splat_value()
    if isinstance(attr, ir.FloatAttr):
        return attr.value
    if isinstance(attr, ir.IntegerAttr):
        return attr.value
    return None


def _evaluate_scalar(op: ir.Operation, known: dict):
    """Fold `op` given known operand values; return its value or None."""
    name = op.name
    operands = [known[v] if v in known else _float_constant(v) for v in op.operands]
    if name == "arith.constant":
        return _float_constant(op.results[0])
    if name == "arith.select":
        if operands[0] is None:
            return None
        return operands[1] if operands[0] else operands[2]
    if name in ("arith.extf", "arith.truncf"):
        return operands[0]
    if name == "arith.uitofp" and operands[0] is not None:
        return float(bool(operands[0]))
    if name == "arith.addf":
        if -math.inf in operands:
            return -math.inf
        if None not in operands:
            return operands[0] + operands[1]
        return None
    if name == "math.log" and operands[0] == 0.0:
        return -math.inf
    return None


def _masked_tile_is_skippable(loop: ir.OpView, mask: _IndexMask) -> bool:
    """Whether a fully masked tile feeds only -inf to the max reduction."""
    known_tensors = {}
    max_inputs = []
    for generic in _body_generics(loop):
        body = generic.regions[0].blocks[0]
        body_ops = [opview(op).operation for op in body.operations]
        if "reduction" in str(generic.attributes["iterator_types"]) and any(
            op.name in ("arith.maximumf", "arith.maxnumf") for op in body_ops
        ):
            max_inputs.append(generic.inputs[0])
        known = {}
        for arg, operand in zip(body.arguments, generic.inputs):
            if operand in known_tensors:
                known[arg] = known_tensors[operand]
            elif (constant := _float_constant(operand)) is not None:
                known[arg] = constant
        for op in body_ops[:-1]:
            if op == mask.cmpi:
                value = False
            elif len(op.results) == 1:
                value = _evaluate_scalar(op, known)
            else:
                value = None
            if value is not None:
                known[op.results[0]] = value
        for result, yielded in zip(generic.results, body_ops[-1].operands):
            if yielded in known:
                known_tensors[result] = known[yielded]
    return len(max_inputs) == 1 and known_tensors.get(max_inputs[0]) == -math.inf


def _emit_invariant(mask: _IndexMask, offset: int) -> ir.Value:
    """Emit ``E + offset`` as an index value at the insertion point."""
    index = ir.IndexType.get()
    total = arith.constant(index, mask.invariant.get(_CONST, 0) + offset)
    for key, coeff in mask.invariant.items():
        if key == _CONST:
            continue
        value = key[1]
        if not isinstance(value.type, ir.IndexType):
            value = arith.index_cast(index, value)
        if coeff != 1:
            value = arith.muli(value, arith.constant(index, coeff))
        total = arith.addi(total, value)
    return total


def _align(threshold, lower, loop: ir.OpView) -> ir.Value:
    """First iteration at or above `threshold`, clamped to [lower, ub]."""
    lb, ub, step = loop.lowerBound, loop.upperBound, loop.step
    index = ir.IndexType.get()
    distance = arith.maxsi(arith.subi(threshold, lb), arith.constant(index, 0))
    # Ceil division of non-negative values, avoiding a ceildivsi lowering.
    rounded = arith.subi(arith.addi(distance, step), arith.constant(index, 1))
    first = arith.addi(lb, arith.muli(arith.divsi(rounded, step), step))
    return arith.minsi(arith.maxsi(first, lower), ub)


def _make_visible(loop: ir.OpView, cmpi_index: int) -> None:
    """Replace the mask compare in `loop` by ``true``."""
    cmpi = [op for op in _walk(loop.operation) if op.name == "arith.cmpi"][cmpi_index]
    with ir.InsertionPoint(cmpi), cmpi.location:
        true = arith.constant(ir.IntegerType.get_signless(1), 1)
    cmpi.results[0].replace_all_uses_with(true)
    cmpi.erase()


def _set_bounds(loop: ir.OpView, lower: ir.Value, upper: ir.Value, inits=None):
    """Set the loop range and inits, normalizing a split lower bound to zero.

    The bounds are emitted at the current insertion point. A loop starting at a
    computed split point iterates over ``[0, upper - lower)`` and rebuilds the
    induction variable at the start of its body, so the lower bound stays static.
    """
    if lower != loop.lowerBound:
        upper = arith.subi(upper, lower)
        offset, lower = lower, arith.constant(ir.IndexType.get(), 0)
        iv = loop.induction_variable
        with ir.InsertionPoint.at_block_begin(loop.body):
            shifted = arith.addi(iv, offset)
        iv.replace_all_uses_except(shifted, shifted.owner.operation)
    loop.operation.operands[0] = lower
    loop.operation.operands[1] = upper
    for i, value in enumerate(inits or []):
        loop.operation.operands[3 + i] = value


def _split_loop(loop: ir.OpView) -> list[ir.Operation]:
    if not isinstance(loop.induction_variable.type, ir.IndexType):
        return [loop.operation]
    mask = _find_index_mask(loop)
    if mask is None:
        return [loop.operation]
    skip = _masked_tile_is_skippable(loop, mask)
    cmpi_index = [
        i
        for i, op in enumerate(
            o for o in _walk(loop.operation) if o.name == "arith.cmpi"
        )
        if op == mask.cmpi
    ][0]

    lb, ub = loop.lowerBound, loop.upperBound
    with ir.InsertionPoint(loop), loop.location:
        if mask.iv_coeff == -1:
            # Visible iff k <= E + dmin; masked iff k >= E + dmax + 1.
            split_v = _align(_emit_invariant(mask, mask.dmin + 1), lb, loop)
            split_m = ub
            if skip:
                split_m = _align(_emit_invariant(mask, mask.dmax + 1), split_v, loop)
            visible = opview(loop.operation.clone(ip=ir.InsertionPoint(loop)))
            _set_bounds(visible, lb, split_v)
            _set_bounds(loop, split_v, split_m, visible.results)
            loops = [visible, loop]
        else:
            # Masked iff k < -(E + dmax); visible iff k >= -(E + dmin).
            neg_one = arith.constant(ir.IndexType.get(), -1)
            split_m = lb
            if skip:
                end = arith.muli(_emit_invariant(mask, mask.dmax), neg_one)
                split_m = _align(end, lb, loop)
            start = arith.muli(_emit_invariant(mask, mask.dmin), neg_one)
            split_v = _align(start, split_m, loop)
            visible = opview(loop.operation.clone(ip=ir.InsertionPoint(loop)))
            visible.operation.move_after(loop.operation)
            _set_bounds(loop, split_m, split_v)
            _set_bounds(visible, split_v, ub, loop.results)
            for old, new in zip(loop.results, visible.results):
                old.replace_all_uses_except(new, visible.operation)
            loops = [loop, visible]
    _make_visible(visible, cmpi_index)
    return [lp.operation for lp in loops]
