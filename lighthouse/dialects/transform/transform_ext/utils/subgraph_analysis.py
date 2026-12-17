"""Partition a function body into tagged subgraphs.

A subgraph is a set of ops that is lowered together, e.g. into one workgroup
kernel. Every op of a subgraph carries its kind and a function-unique id, and
exactly one op, the anchor, is marked as the op to tile. The remaining members
are either producers of the anchor (fused into its loop) or consumers of it
(fused forward into its loop).

Matchers run in a fixed order and only claim untagged ops, so the more
demanding kinds (e.g. GEMMs) take precedence over generic elementwise groups.
They never modify IR. An optional claim predicate lets preparation reserve
candidate groups without attaching attributes; tagging uses the same matchers
after preparation has isolated shared producers.
"""

from collections.abc import Callable, Iterable
from heapq import heappop, heappush

from mlir import ir
from mlir.dialects import linalg, tensor

from lighthouse.dialects.transform.transform_ext.ops.filter_elementwise import (
    is_elementwise,
)
from lighthouse.dialects.transform.transform_ext.ops.filter_reduction_ops import (
    is_reduction_op,
)
from lighthouse.dialects.transform.transform_ext.ops.rewrite_checked_embedding import (
    match_checked_embedding,
)
from lighthouse.utils.mlir import indexing_maps, opview
from lighthouse.dialects.transform.transform_ext.ops.filter_contraction_ops import (
    is_contraction_op,
)
from lighthouse.dialects.transform.transform_ext.utils.ir_rewrite import (
    _ancestor_in_block,
)

SUBGRAPH_KIND_ATTR_NAME = "transform_ext.subgraph_kind"
SUBGRAPH_ID_ATTR_NAME = "transform_ext.subgraph_id"
SUBGRAPH_ANCHOR_ATTR_NAME = "transform_ext.subgraph_anchor"
SUBGRAPH_EPILOGUE_ATTR_NAME = "transform_ext.subgraph_epilogue"

_DATA_MOVEMENT_OPS = (
    tensor.ExpandShapeOp,
    tensor.CollapseShapeOp,
    tensor.ExtractSliceOp,
    tensor.ConcatOp,
)


def subgraph_id(op: ir.Operation | ir.OpView) -> int | None:
    # Avoid opview(): building an OpView is expensive and this runs per op.
    attrs = op.operation.attributes
    if SUBGRAPH_ID_ATTR_NAME not in attrs:
        return None
    return ir.IntegerAttr(attrs[SUBGRAPH_ID_ATTR_NAME]).value


def is_tagged(op: ir.Operation | ir.OpView) -> bool:
    return subgraph_id(op) is not None


def tag(ops: Iterable, anchor, kind: str, id: int) -> None:
    ops = [opview(op).operation for op in ops]
    anchor = opview(anchor).operation
    i64 = ir.IntegerType.get_signless(64)
    for op in ops:
        attrs = opview(op).operation.attributes
        attrs[SUBGRAPH_KIND_ATTR_NAME] = ir.StringAttr.get(kind)
        attrs[SUBGRAPH_ID_ATTR_NAME] = ir.IntegerAttr.get(i64, id)
    anchor.attributes[SUBGRAPH_ANCHOR_ATTR_NAME] = ir.UnitAttr.get()
    if kind == "attention":
        consumers = _forward_closure(anchor, ops)[1:]
        # A plain result reshape is handled by reshaping the destination.
        # A transpose/layout epilogue must instead be fused into the WG.
        if any(
            consumer.name not in ("tensor.expand_shape", "tensor.collapse_shape")
            for consumer in consumers
        ):
            for consumer in consumers:
                consumer.attributes[SUBGRAPH_EPILOGUE_ATTR_NAME] = ir.UnitAttr.get()


def clear_tags(op: ir.Operation | ir.OpView) -> None:
    def clear(nested):
        attrs = nested.attributes
        for name in (
            SUBGRAPH_KIND_ATTR_NAME,
            SUBGRAPH_ID_ATTR_NAME,
            SUBGRAPH_ANCHOR_ATTR_NAME,
            SUBGRAPH_EPILOGUE_ATTR_NAME,
        ):
            if name in attrs:
                del attrs[name]
        return ir.WalkResult.ADVANCE

    opview(op).operation.walk(clear)


def _producer(value: ir.Value) -> ir.Operation | None:
    owner = value.owner
    if isinstance(owner, ir.OpView):
        return owner.operation
    if isinstance(owner, ir.Operation):
        return owner
    return None


def _users(op: ir.Operation) -> list[ir.Operation]:
    return [use.owner.operation for result in op.results for use in result.uses]


def _is_linalg(op: ir.Operation) -> bool:
    return op.name.startswith("linalg.")


def _is_elementwise_linalg(op: ir.Operation) -> bool:
    return _is_linalg(op) and is_elementwise(op)


def _is_gemm_contraction(op: ir.Operation, block_ops, is_claimed) -> bool:
    """Recognize contractions supported by the fixed (M, N, K) tiling path.

    A row-indexed RHS must be a fusable broadcast of shared 2D weights;
    independently varying per-row weights are batched matvecs, not 2D GEMMs.
    """
    if isinstance(op.opview, linalg.MatmulOp):
        return True
    if not isinstance(op.opview, linalg.GenericOp):
        return False
    generic = op.opview
    if (
        len(generic.inputs) != 2
        or len(generic.outputs) != 1
        or not linalg.isa_contraction_op(generic)
    ):
        return False
    m, n, k = (ir.AffineExpr.get_dim(i) for i in range(3))
    maps = indexing_maps(generic)
    if maps == [
        ir.AffineMap.get(3, 0, [m, k]),
        ir.AffineMap.get(3, 0, [k, n]),
        ir.AffineMap.get(3, 0, [m, n]),
    ]:
        return True
    if maps != [
        ir.AffineMap.get(3, 0, [m, k]),
        ir.AffineMap.get(3, 0, [m, k, n]),
        ir.AffineMap.get(3, 0, [m, n]),
    ]:
        return False

    broadcast = _producer(generic.inputs[1])
    if (
        broadcast is None
        or broadcast not in block_ops
        or is_claimed(broadcast)
        or not isinstance(broadcast.opview, linalg.GenericOp)
        or not _is_elementwise_linalg(broadcast)
    ):
        return False
    broadcast = broadcast.opview
    if len(broadcast.inputs) != 1 or len(broadcast.outputs) != 1:
        return False
    b, r, c = (ir.AffineExpr.get_dim(i) for i in range(3))
    if indexing_maps(broadcast) != [
        ir.AffineMap.get(3, 0, [r, c]),
        ir.AffineMap.get(3, 0, [b, r, c]),
    ]:
        return False
    body = broadcast.regions[0].blocks[0]
    operations = list(body.operations)
    return (
        len(operations) == 1
        and isinstance(operations[0], linalg.YieldOp)
        and list(operations[0].operands) == [body.arguments[0]]
    )


def _match_gemm(
    op: ir.Operation, block_ops, is_claimed=is_tagged
) -> list[tuple[list, ir.Operation]]:
    """Match the GEMM subgraph rooted at op in the operation block.

    Starting from an unclaimed named or equivalent generic GEMM, collect its single-use
    elementwise epilogue chain and use the last op of that chain as the
    anchor. If there is no such epilogue, the matmul itself is the anchor.
    Also collect elementwise producers such as fills, transposes and
    broadcasts, without cloning operations or redirecting uses.

    Extend the subgraph through elementwise epilogue branches and
    expand_shape ops that leave the trailing dimension unchanged. At a join,
    other inputs must be available before the root matmul, or computable by
    local elementwise ops from available inputs. This keeps parallel
    projections separate and assigns their join to the last available
    branch, before the next GEMM. Leave collapse_shape consumers outside
    to avoid tile-local reshape copies during bufferization.

    Args:
        op: Candidate named or generic contraction operation.
        block_ops: Operations of the block, in program order.
        is_claimed: Predicate identifying operations unavailable for matching.
            Defaults to checking existing subgraph tags.

    Returns:
        A list of matched subgraphs as (members, anchor) tuples, where members
        contains the collected operations and anchor is the linalg operation
        to tile. Contains one tuple if a match is found, otherwise an empty
        list. Members are not necessarily in program order.
    """
    if is_claimed(op) or not _is_gemm_contraction(op, block_ops, is_claimed):
        return []
    members = [op]
    member_set = {op}
    anchor = op

    order = {value: i for i, value in enumerate(block_ops)}
    root_position = order[op]

    def available_input(value):
        producer = _producer(value)
        if (
            producer is None
            or producer in member_set
            or producer not in order
            or order[producer] <= root_position
        ):
            return True
        if not is_claimed(producer) and _is_elementwise_linalg(producer):
            inputs = (
                producer.opview.inputs
                if isinstance(producer.opview, linalg.GenericOp)
                else producer.operands[:-1]
            )
            return all(available_input(operand) for operand in inputs)
        return False

    def available(user):
        inputs = (
            user.opview.inputs
            if isinstance(user.opview, linalg.GenericOp)
            else user.operands
        )
        return all(available_input(value) for value in inputs)

    while len(anchor.results) == 1:
        uses = list(anchor.results[0].uses)
        if len(uses) != 1:
            break
        user = uses[0].owner.operation
        if (
            user not in order
            or is_claimed(user)
            or not _is_elementwise_linalg(user)
            or not available(user)
        ):
            break
        members.append(user)
        member_set.add(user)
        anchor = user

    # Visit only users of members, in block order so joins see all earlier
    # branches before deciding whether their inputs are available.
    pending = []
    seen = set()
    anchor_position = order[anchor]

    def enqueue_users(member):
        for user in _users(member):
            position = order.get(user)
            if position is not None and position > anchor_position and user not in seen:
                seen.add(user)
                heappush(pending, position)

    for member in members:
        enqueue_users(member)
    while pending:
        user = block_ops[heappop(pending)]
        if is_claimed(user):
            continue
        if _is_elementwise_linalg(user) and isinstance(user.opview, linalg.GenericOp):
            eligible = True
        elif isinstance(user.opview, tensor.ExpandShapeOp):
            # Only reshape token dimensions; head/column splitting remains a
            # separate subgraph (e.g. projection -> RoPE).
            groups = [
                [int(dim) for dim in group] for group in user.opview.reassociation
            ]
            eligible = groups[-1] == [max(dim for group in groups for dim in group)]
        else:
            eligible = False
        if eligible and available(user):
            members.append(user)
            member_set.add(user)
            enqueue_users(user)

    worklist = list(members)
    while worklist:
        current = worklist.pop()
        for value in current.operands:
            producer = _producer(value)
            if (
                producer is None
                or producer not in order
                or producer in member_set
                or is_claimed(producer)
                or not _is_elementwise_linalg(producer)
            ):
                continue
            members.append(producer)
            member_set.add(producer)
            worklist.append(producer)
    return [(members, anchor)]


def _forward_closure(root: ir.Operation, members: list) -> list:
    members = set(members)
    reached = [root]
    visited = {root}
    worklist = [root]
    while worklist:
        for user in _users(worklist.pop()):
            if user in members and user not in visited:
                visited.add(user)
                reached.append(user)
                worklist.append(user)
    return reached


def _match_elementwise(
    op: ir.Operation, block_ops: list, is_claimed=is_tagged
) -> list[tuple[list, ir.Operation]]:
    """Match the elementwise subgraph containing op in the operation block.

    Find the seed's connected component of unclaimed elementwise linalg ops
    and their downstream reshapes, slices and concats within block_ops.
    Data movement ops without an unclaimed elementwise linalg producer are
    excluded, so shared input views do not merge independent computations.

    The anchor is the first linalg op in block order from which all linalg
    members are reachable through producer-to-consumer edges. Its consumers
    can then be fused forward into its tiled loop. If no such anchor exists,
    use a linalg sink that depends on all linalg members, allowing
    its producers to be fused backward. Otherwise match from the seed and stop
    at joins with another unclaimed producer.

    Args:
        op: Operation whose component to match.
        block_ops: Operations of the block, in program order.
        is_claimed: Predicate identifying operations unavailable for matching.
            Defaults to checking existing subgraph tags.

    Returns:
        A list of matched subgraphs as (members, anchor) tuples, where members
        contains the subgraph operations in program order and anchor is the
        linalg operation to tile. Contains one tuple if a match is found,
        otherwise an empty list.
    """

    if is_claimed(op) or not (
        _is_elementwise_linalg(op) or isinstance(op.opview, _DATA_MOVEMENT_OPS)
    ):
        return []

    order = {o: i for i, o in enumerate(block_ops)}
    component_set: set[ir.Operation] = set()
    rejected: set[ir.Operation] = set()

    def is_candidate(value: ir.Operation) -> bool:
        # A view is eligible only if it can trace back to unclaimed linalg
        # computation through other eligible views.
        pending = [value]
        seen = {value}
        while pending:
            current = pending.pop()
            if current in component_set:
                return True
            if current in rejected or current not in order or is_claimed(current):
                continue
            if _is_elementwise_linalg(current):
                return True
            if isinstance(current.opview, _DATA_MOVEMENT_OPS):
                for producer in map(_producer, current.operands):
                    if producer is not None and producer not in seen:
                        seen.add(producer)
                        pending.append(producer)
        rejected.add(value)
        return False

    if not is_candidate(op):
        return []
    component_set.add(op)
    worklist = [op]
    while worklist:
        current = worklist.pop()
        neighbors = _users(current) + [
            p for p in map(_producer, current.operands) if p is not None
        ]
        for neighbor in neighbors:
            if neighbor not in component_set and is_candidate(neighbor):
                component_set.add(neighbor)
                worklist.append(neighbor)
    component = sorted(component_set, key=order.__getitem__)
    linalg_ops = [o for o in component if _is_linalg(o)]
    for anchor in linalg_ops:
        reached = _forward_closure(anchor, component)
        if all(o in reached for o in linalg_ops):
            return [(component, anchor)]
    if len(component) == len(linalg_ops):
        for anchor in reversed(linalg_ops):
            reached = {anchor}
            for candidate in reversed(linalg_ops):
                if any(user in reached for user in _users(candidate)):
                    reached.add(candidate)
            if len(reached) == len(linalg_ops):
                return [(component, anchor)]
    if op not in linalg_ops:
        return []
    members = {op}
    for candidate in component:
        producers = {
            producer
            for producer in map(_producer, candidate.operands)
            if producer in component_set
        }
        if producers & members and producers <= members:
            members.add(candidate)
    return [([candidate for candidate in component if candidate in members], op)]


def _match_reduction(
    op: ir.Operation, block_ops: list, is_claimed=is_tagged
) -> list[tuple[list, ir.Operation]]:
    """Match the reduction subgraph rooted at op in the operation block.

    Starting from an unclaimed non-contraction generic reduction, follow consumers through
    elementwise ops and further non-contraction generic reductions. Absorb
    eligible producers only when all their users are already in the subgraph,
    except that fills may be shared and isolated later during preparation.

    This groups normalization computations without absorbing shared input
    materializations: a preceding residual also used after normalization
    stays outside, while its normalization-only square/cast chain stays inside.
    Require a single elementwise sink and no external users of other members,
    except fills. The sink is the anchor.

    Args:
        op: Candidate linalg.generic operation with a reduction iterator.
        block_ops: Operations of the block, in program order.
        is_claimed: Predicate identifying operations unavailable for matching.
            Defaults to checking existing subgraph tags.

    Returns:
        A list of matched subgraphs as (members, anchor) tuples, where members
        contains the subgraph operations in program order and anchor is the
        elementwise sink to tile. Contains one tuple if a match is found,
        otherwise an empty list.
    """
    if (
        is_claimed(op)
        or not isinstance(op.opview, linalg.GenericOp)
        or not is_reduction_op(op)
        or is_contraction_op(op)
    ):
        return []

    block_set = set(block_ops)

    def candidate(value):
        return (
            value in block_set
            and not is_claimed(value)
            and (
                _is_elementwise_linalg(value)
                or (
                    isinstance(value.opview, linalg.GenericOp)
                    and is_reduction_op(value)
                    and not is_contraction_op(value)
                )
            )
        )

    # Inspect only reachable consumers, not every operation for each reduction.
    members = {op}
    worklist = [op]
    while worklist:
        for user in _users(worklist.pop()):
            if user not in members and candidate(user):
                members.add(user)
                worklist.append(user)
    changed = True
    while changed:
        changed = False
        for current in members.copy():
            for value in current.operands:
                producer = _producer(value)
                if (
                    producer is not None
                    and producer not in members
                    and candidate(producer)
                    and (
                        all(user in members for user in _users(producer))
                        or isinstance(producer.opview, linalg.FillOp)
                    )
                ):
                    members.add(producer)
                    changed = True
    sinks = [
        member for member in members if not any(u in members for u in _users(member))
    ]
    if len(sinks) != 1 or not _is_elementwise_linalg(sinks[0]):
        return []
    anchor = sinks[0]
    if any(
        u not in members
        for member in members
        if member != anchor and not isinstance(member.opview, linalg.FillOp)
        for u in _users(member)
    ):
        return []
    order = {value: i for i, value in enumerate(block_ops)}
    members = sorted(members, key=order.__getitem__)
    return [(members, anchor)]


def _contains(op, names):
    found = False

    def visit(inner):
        nonlocal found
        if inner.name in names:
            found = True
            return ir.WalkResult.INTERRUPT
        return ir.WalkResult.ADVANCE

    op.walk(visit)
    return found


def _match_attention(root, block_ops, is_claimed=is_tagged):
    """Match the attention subgraph rooted at root in the operation block.

    Starting from an unclaimed QK contraction, collect downstream linalg ops
    and reshape, slice and transpose operations, stopping at linalg.matmul.
    Recognize QK-softmax-PV attention by requiring exactly two contractions
    and the maximum and exponential operations used by softmax.

    Require a single, single-result sink and no external users of other
    members. Absorb input setup such as casts, broadcasts, fills and constants,
    but stop at projection results and RoPE arithmetic so they can be matched
    separately. The anchor is the sink, or its producer after tracing backwards
    through trailing data movement ops.

    Args:
        root: Candidate QK contraction, represented by linalg.generic or
            linalg.batch_matmul.
        block_ops: Operations of the block, in program order.
        is_claimed: Predicate identifying operations unavailable for matching.
            Defaults to checking existing subgraph tags.

    Returns:
        A list of matched subgraphs as (members, anchor) tuples, where members
        contains the subgraph operations in program order and anchor is the
        operation to tile. Contains one tuple if a match is found, otherwise
        an empty list.
    """
    if (
        is_claimed(root)
        or root.name not in ("linalg.generic", "linalg.batch_matmul")
        or not is_contraction_op(root)
    ):
        return []
    movement = {
        "tensor.expand_shape",
        "tensor.collapse_shape",
        "tensor.extract_slice",
        "tensor.insert_slice",
        "linalg.transpose",
    }
    order = {value: i for i, value in enumerate(block_ops)}
    members, worklist = {root}, [root]
    while worklist:
        for user in _users(worklist.pop()):
            if (
                user in order
                and user not in members
                and not is_claimed(user)
                and (
                    (_is_linalg(user) and user.name != "linalg.matmul")
                    or user.name in movement
                )
            ):
                members.add(user)
                worklist.append(user)
    if sum(is_contraction_op(o) for o in members) != 2:
        return []
    if not any(_contains(o, {"math.exp"}) for o in members) or not any(
        _contains(o, {"arith.maximumf", "arith.maxnumf"}) for o in members
    ):
        return []
    sinks = [o for o in members if not any(u in members for u in _users(o))]
    if len(sinks) != 1 or len(sinks[0].results) != 1:
        return []
    sink = sinks[0]
    if any(u not in members for o in members if o != sink for u in _users(o)):
        return []

    def prologue(op):
        if is_claimed(op):
            return False
        if op.name in movement or op.name in (
            "tensor.empty",
            "arith.constant",
            "linalg.fill",
        ):
            return True
        if not _is_elementwise_linalg(op):
            return False
        if _contains(op, {"arith.addf", "arith.subf", "arith.negf"}):
            return False

        def from_matmul(value):
            producer = _producer(value)
            while producer is not None and producer.name in (
                "tensor.expand_shape",
                "tensor.collapse_shape",
            ):
                producer = _producer(producer.operands[0])
            return producer is not None and isinstance(producer.opview, linalg.MatmulOp)

        if any(from_matmul(value) for value in op.operands):
            return False
        return not _contains(op, {"arith.mulf"}) or len(op.opview.inputs) <= 1

    worklist = list(members)
    while worklist:
        current = worklist.pop()
        operands = []

        def captures(inner):
            operands.extend(inner.operands)
            return ir.WalkResult.ADVANCE

        current.walk(captures)
        for value in operands:
            producer = _producer(value)
            if (
                producer is not None
                and producer in order
                and producer not in members
                and prologue(producer)
            ):
                members.add(producer)
                worklist.append(producer)
    members = sorted(members, key=order.__getitem__)
    member_set = set(members)
    anchor = sink
    while anchor.name in movement:
        source = _producer(anchor.operands[0])
        if source is None or source not in member_set:
            break
        anchor = source
    return [(members, anchor)]


def _match_checked_embedding(op, _block_ops, is_claimed=is_tagged):
    """Reserve each supported checked lookup as a standalone subgraph."""
    if is_claimed(op) or match_checked_embedding(op) is None:
        return []
    if op.results[0].type.shape[-1] % 256:
        return []
    return [([op], op)]


SUBGRAPH_MATCHERS: dict[str, Callable] = {
    "checked_embedding": _match_checked_embedding,
    "attention": _match_attention,
    "reduction": _match_reduction,
    "gemm": _match_gemm,
    "elementwise": _match_elementwise,
}


def tag_subgraphs(block: ir.Block, kinds: Iterable[str]) -> list[ir.Operation]:
    """Tag the subgraphs of `kinds` (in order) among the ops of `block`.

    Only attributes are changed. Shared producers must have been isolated by
    preparation. Returns unsupported/shared ops without tagging if isolation is
    needed; otherwise returns the linalg ops left untagged."""
    block_ops = [op.operation for op in block.operations]
    claimed = {op for op in block_ops if is_tagged(op)}
    groups = []
    for kind in kinds:
        for op in block_ops:
            if op in claimed:
                continue
            for members, anchor in SUBGRAPH_MATCHERS[kind](
                op, block_ops, claimed.__contains__
            ):
                shared = (
                    shared_producers(members, anchor) if kind != "elementwise" else []
                )
                if shared:
                    return shared
                groups.append((members, anchor, kind))
                claimed.update(members)
    next_id = 1 + max(
        (subgraph_id(o) or 0 for o in block.operations),
        default=0,
    )
    for members, anchor, kind in groups:
        tag(members, anchor, kind, next_id)
        next_id += 1
    return [
        o.operation
        for o in block.operations
        if _is_linalg(o.operation) and not is_tagged(o)
    ]


def shared_producers(members: list, anchor: ir.Operation) -> list[ir.Operation]:
    """External-use members feeding the anchor or its forward consumers.

    The anchor and forward consumers may expose additional results; those uses
    do not request producer recomputation.
    """
    consumers = set(_forward_closure(anchor, members))
    member_set = set(members)
    return [
        op
        for op in members
        if op not in consumers
        and any(
            _ancestor_in_block(user, anchor.block) not in member_set
            for user in _users(op)
        )
    ]


def subgraph_members(anchor: ir.Operation) -> tuple[list, list]:
    """Return the (producers, consumers) of a subgraph anchor in program order.

    Producers are the linalg members the anchor depends on, consumers are the
    members that depend on the anchor. Other members, e.g. reshapes feeding the
    anchor, stay outside of the anchor's loop."""
    id = subgraph_id(anchor)
    members = [
        o.operation
        for o in anchor.block.operations
        if o.operation != anchor and subgraph_id(o) == id
    ]
    consumers = _forward_closure(anchor, members + [anchor])[1:]
    reached = {anchor}
    for o in reversed(members):
        if any(u in reached for u in _users(o)):
            reached.add(o)
    producers = [o for o in members if o in reached and _is_linalg(o)]
    order = {o: i for i, o in enumerate(members)}
    consumers.sort(key=order.__getitem__)
    return producers, consumers


__all__ = [
    "SUBGRAPH_ANCHOR_ATTR_NAME",
    "SUBGRAPH_ID_ATTR_NAME",
    "SUBGRAPH_KIND_ATTR_NAME",
    "SUBGRAPH_MATCHERS",
    "clear_tags",
    "is_tagged",
    "shared_producers",
    "subgraph_id",
    "subgraph_members",
    "tag_subgraphs",
]
