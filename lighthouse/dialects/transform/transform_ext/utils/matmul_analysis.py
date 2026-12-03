"""Analysis helpers for inferring matmul shape and XeGPU parameters."""

import math

from mlir import ir
from mlir.dialects import arith, linalg, memref, scf, tensor, vector, xegpu

from lighthouse.utils.mlir import defining_op, dim_position, indexing_maps


def _source_shape(value: ir.Value) -> list[int] | None:
    """Global shape feeding `value`, excluding fixed, dropped interior dims."""
    op = defining_op(value)
    seen: set[ir.Operation] = set()
    while op is not None and op not in seen:
        seen.add(op)
        if isinstance(op.opview, vector.TransferReadOp):
            read = op.opview
            shape = list(ir.ShapedType(read.base.type).shape)
            results = list(read.permutation_map.value.results)
            if all(isinstance(expr, ir.AffineDimExpr) for expr in results):
                kept = [expr.position for expr in results]
                dropped = [i for i in range(len(shape)) if i not in kept]
                if (
                    kept == sorted(set(kept))
                    and dropped
                    and all(
                        0 < i < len(shape) - 1
                        and isinstance(read.indices[i].owner, arith.ConstantOp)
                        for i in dropped
                    )
                ):
                    return [shape[i] for i in kept]
            return shape
        if len(op.operands) == 0:
            break
        op = defining_op(op.operands[0])
    return None


def _matmul_shape_and_transpose(
    contract: ir.OpView,
) -> tuple[tuple[int, int, int], bool, bool]:
    """Infer (M, N, K) plus transpose_a/transpose_b from a vector.contract.

    The iteration space is (M, N, K); M and N are the two output dims and K is
    the remaining (reduction) dim. A transpose shows up as a reversed indexing
    map: the A/B operand lists the reduction dim before/after the output dim
    that a plain matmul would place the other way around.
    """
    maps_attr = contract.attributes["indexing_maps"]
    a_map = ir.AffineMapAttr(maps_attr[0]).value
    b_map = ir.AffineMapAttr(maps_attr[1]).value
    c_map = ir.AffineMapAttr(maps_attr[2]).value

    a_dims = [dim_position(r) for r in a_map.results]
    b_dims = [dim_position(r) for r in b_map.results]
    out_dims = [dim_position(r) for r in c_map.results]
    m_dim, n_dim = out_dims[0], out_dims[1]
    k_dim = next(d for d in range(a_map.n_dims) if d not in out_dims)

    lhs, rhs = contract.operands[0], contract.operands[1]
    a_shape = _source_shape(lhs)
    b_shape = _source_shape(rhs)
    if a_shape is None or b_shape is None:
        raise ValueError("Could not infer global shape of contract operands")

    dim_size: dict[int, int] = {}
    for dims, shape in ((a_dims, a_shape), (b_dims, b_shape)):
        if len(shape) == len(dims):
            for i, d in enumerate(dims):
                if d is not None:
                    dim_size[d] = shape[i]
            continue

        # A vector.shape_cast may collapse several global dimensions into one
        # parallel iteration dimension (e.g. batch and sequence into M). The
        # reduction dimension remains the first or last physical dimension,
        # according to its position in the contraction indexing map.
        if len(shape) < len(dims) or len(dims) != 2:
            raise ValueError(
                "Could not map vector.contract indexing dimensions to operand "
                f"shape {shape}"
            )
        reduction_position = dims.index(k_dim)
        reduction_axis = 0 if reduction_position == 0 else len(shape) - 1
        dim_size[k_dim] = shape[reduction_axis]
        parallel_dim = next(d for d in dims if d != k_dim)
        dim_size[parallel_dim] = math.prod(
            extent for i, extent in enumerate(shape) if i != reduction_axis
        )

    shape = (dim_size[m_dim], dim_size[n_dim], dim_size[k_dim])
    transpose_a = a_dims == [k_dim, m_dim]
    transpose_b = b_dims == [n_dim, k_dim]
    return shape, transpose_a, transpose_b


def _root_memref_shape(value: ir.Value) -> list[int]:
    """Shape of the root memref backing `value`.

    Walks through subviews and casts to recover global shapes for workgroup
    tiles. Preserves rank-reduced 3D views of a fixed interior dimension that
    span the other source dimensions.
    """
    op = defining_op(value)
    seen: set[ir.Operation] = set()
    while op is not None and op not in seen:
        seen.add(op)
        if not isinstance(op.opview, (memref.SubViewOp, memref.CastOp)):
            break
        if len(op.operands) == 0:
            break
        if isinstance(op.opview, memref.SubViewOp):
            source_shape = list(ir.ShapedType(op.operands[0].type).shape)
            result_shape = list(ir.ShapedType(value.type).shape)
            if (
                len(source_shape) == 3
                and len(result_shape) == 2
                and list(op.opview.static_sizes)
                == [source_shape[0], 1, source_shape[2]]
                and result_shape == [source_shape[0], source_shape[2]]
                and op.opview.static_offsets[1] != ir.ShapedType.get_dynamic_size()
            ):
                return result_shape
        value = op.operands[0]
        op = defining_op(value)
    return list(ir.ShapedType(value.type).shape)


def _xegpu_operand_source(value: ir.Value) -> tuple[list[int] | None, bool]:
    """Global source tile shape feeding an xegpu.dpas operand.

    Walks from the operand to the xegpu.create_nd_tdesc it is loaded from and
    reports whether a vector.transpose sits in between (i.e. the tile is stored
    transposed relative to how the dpas consumes it). The returned shape is the
    global matmul operand shape, not the small per-dpas tile.
    """
    transposed = False
    op = defining_op(value)
    seen: set[ir.Operation] = set()
    while op is not None and op not in seen:
        seen.add(op)
        if isinstance(op.opview, vector.TransposeOp):
            transposed = True
        if isinstance(op.opview, xegpu.CreateNdDescOp):
            return _root_memref_shape(op.operands[0]), transposed
        if len(op.operands) == 0:
            break
        op = defining_op(op.operands[0])
    return None, transposed


def _dpas_shape_and_transpose(
    dpas: ir.OpView,
) -> tuple[tuple[int, int, int], bool, bool]:
    """Infer (M, N, K) plus transpose_a/transpose_b from an xegpu.dpas op.

    The dpas consumes A as [M, K] and B as [K, N]. Each operand is traced back
    to the create_nd_tdesc it loads from; a vector.transpose in between means
    the source tile is stored transposed.
    """
    a_shape, transpose_a = _xegpu_operand_source(dpas.operands[0])
    b_shape, transpose_b = _xegpu_operand_source(dpas.operands[1])
    if a_shape is None or b_shape is None:
        raise ValueError("Could not infer global shape of dpas operands")

    # A source is [K, M] when transposed, else [M, K]. The parallel
    # dimension may still be expanded (e.g. [batch, sequence, K]).
    m, k = (
        (math.prod(a_shape[1:]), a_shape[0])
        if transpose_a
        else (math.prod(a_shape[:-1]), a_shape[-1])
    )
    # B source is [N, K] when transposed, else [K, N].
    n = math.prod(b_shape[:-1]) if transpose_b else math.prod(b_shape[1:])
    return (m, n, k), transpose_a, transpose_b


def _first_producer_of_type(
    value: ir.Value, op_type: type[ir.OpView]
) -> ir.Operation | None:
    """Find local operand plumbing, stopping at computations and rank changes."""
    if value is None or isinstance(value, ir.BlockArgument):
        return None
    op = defining_op(value)
    if op is None:
        return None
    if isinstance(op.opview, op_type):
        return op
    if isinstance(
        op.opview,
        (tensor.ExtractSliceOp, tensor.CastOp, linalg.TransposeOp, linalg.BroadcastOp),
    ):
        return _first_producer_of_type(op.operands[0], op_type)
    return None


def _linalg_matmul_operand_shape(value: ir.Value) -> tuple[list[int], bool]:
    """Global operand shape in matmul orientation plus its transpose flag.

    Returns:
    shape: The global shape of the operand in matmul orientation.
    transposed: A boolean indicating if the operand is transposed.
    """
    transposed = _first_producer_of_type(value, linalg.TransposeOp) is not None
    slice_op = _first_producer_of_type(value, tensor.ExtractSliceOp)
    if slice_op is not None:
        source = slice_op.operands[0]
        shape = list(ir.ShapedType(source.type).shape)
        # If the transpose sits between the slice and the matmul, reverse the shape.
        if transposed and _first_producer_of_type(source, linalg.TransposeOp) is None:
            shape.reverse()
    else:
        shape = list(ir.ShapedType(value.type).shape)
    return shape, transposed


def _linalg_matmul_shape_and_transpose(
    matmul: ir.OpView,
) -> tuple[tuple[int, int, int], bool, bool]:
    """Infer (M, N, K) plus transpose_a/transpose_b from a linalg.matmul op.

    A transpose shows up as a linalg.transpose in the producer chain of the
    corresponding input operand.
    """
    a_shape, transpose_a = _linalg_matmul_operand_shape(matmul.inputs[0])
    b_shape, transpose_b = _linalg_matmul_operand_shape(matmul.inputs[1])
    m, k = a_shape
    _, n = b_shape
    return (m, n, k), transpose_a, transpose_b


# Canonical linalg.matmul operand maps over loops (m=d0, n=d1, k=d2): A reads
# [m, k], B reads [k, n]. Any other dims mean a transposed or broadcast operand.
_MATMUL_A_DIMS = [0, 2]
_MATMUL_B_DIMS = [2, 1]


def _reject_broadcast_matmul(matmul: ir.OpView) -> None:
    """Raise if `matmul` operand is produced by a linalg.broadcast op."""
    for operand in matmul.inputs:
        if _first_producer_of_type(operand, linalg.BroadcastOp) is not None:
            raise ValueError(
                "linalg.matmul has a linalg.broadcast producer, which the tile-size "
                "analysis does not support"
            )


def _reject_transposed_matmul(matmul: ir.OpView) -> None:
    """Raise if `matmul` has non-identity (transposed) input indexing maps."""
    maps = [ir.AffineMapAttr(m).value for m in matmul.attributes["indexing_maps"]]
    a_dims = [dim_position(r) for r in maps[0].results]
    b_dims = [dim_position(r) for r in maps[1].results]
    if a_dims != _MATMUL_A_DIMS or b_dims != _MATMUL_B_DIMS:
        raise ValueError(
            "linalg.matmul has non-identity (transposed) input indexing maps, which "
            "the tile-size analysis does not support"
        )


def _generic_contraction_b_weight(generic: linalg.GenericOp) -> ir.Value:
    """2D [K, N] weight read by a generic GEMM contraction's B operand.

    B is either indexed as [k, n] directly or as [m, k, n] through an identity
    broadcast generic of a shared 2D weight, as accepted by GEMM subgraph
    matching.
    """
    m, n, k = (ir.AffineExpr.get_dim(i) for i in range(3))
    maps = indexing_maps(generic)
    a_map, b_map, c_map = (
        ir.AffineMap.get(3, 0, dims) for dims in ([m, k], [k, n], [m, n])
    )
    if maps == [a_map, b_map, c_map]:
        weight = generic.inputs[1]
    elif maps == [a_map, ir.AffineMap.get(3, 0, [m, k, n]), c_map]:
        broadcast = defining_op(generic.inputs[1])
        if broadcast is not None and isinstance(broadcast.opview, linalg.GenericOp):
            bcast = broadcast.opview
            batch, row, col = (ir.AffineExpr.get_dim(i) for i in range(3))
            maps = [
                ir.AffineMap.get(3, 0, [row, col]),
                ir.AffineMap.get(3, 0, [batch, row, col]),
            ]
            if (
                len(bcast.inputs) == 1
                and len(bcast.outputs) == 1
                and indexing_maps(bcast) == maps
                and ir.ShapedType(bcast.inputs[0].type).rank == 2
            ):
                body = bcast.regions[0].blocks[0]
                ops = list(body.operations)
                if (
                    len(ops) == 1
                    and isinstance(ops[0], linalg.YieldOp)
                    and list(ops[0].operands) == [body.arguments[0]]
                ):
                    weight = bcast.inputs[0]
                    return weight
        raise ValueError("generic GEMM B operand must be a broadcast 2D weight")
    else:
        raise ValueError("unsupported generic GEMM contraction indexing maps")
    if ir.ShapedType(weight.type).rank != 2:
        raise ValueError("generic GEMM B operand must be a 2D weight")
    return weight


def _generic_contraction_shape_and_transpose(
    generic: linalg.GenericOp,
) -> tuple[tuple[int, int, int], bool, bool]:
    """Infer (M, N, K) plus transpose_a/transpose_b from an untiled generic GEMM.

    Generic contractions are only analyzed before WG tiling, so operand types
    are the global shapes. Transposes are linalg.transpose producers of A and
    of the 2D B weight.
    """
    if (
        len(generic.inputs) != 2
        or len(generic.outputs) != 1
        or not linalg.isa_contraction_op(generic)
        or ir.ShapedType(generic.inputs[0].type).rank != 2
        or ir.ShapedType(generic.outputs[0].type).rank != 2
    ):
        raise ValueError("unsupported generic GEMM contraction")
    transpose_a = (
        _first_producer_of_type(generic.inputs[0], linalg.TransposeOp) is not None
    )
    weight = _generic_contraction_b_weight(generic)
    transpose_b = _first_producer_of_type(weight, linalg.TransposeOp) is not None
    m, k = ir.ShapedType(generic.inputs[0].type).shape
    _, n = ir.ShapedType(generic.outputs[0].type).shape
    return (m, n, k), transpose_a, transpose_b


def analyze_matmul_op(op: ir.OpView) -> tuple[tuple[int, int, int], bool, bool]:
    """Infer (M, N, K) and transpose_a/transpose_b from a matmul-like anchor op.

    Supports linalg.matmul, untiled generic GEMM contractions, vector.contract
    and xegpu.dpas anchor ops; other op kinds will be added later.
    """
    if isinstance(op, linalg.MatmulOp):
        _reject_broadcast_matmul(op)
        return _linalg_matmul_shape_and_transpose(op)
    elif isinstance(op, linalg.GenericOp):
        return _generic_contraction_shape_and_transpose(op)
    elif isinstance(op, vector.ContractionOp):
        return _matmul_shape_and_transpose(op)
    elif isinstance(op, xegpu.DpasOp):
        return _dpas_shape_and_transpose(op)
    raise NotImplementedError(f"unsupported anchor op '{op.operation.name}'")


def analyze_wg_k_tile_size(op: ir.OpView) -> tuple[int, ...] | None:
    """Infer the workgroup and reduction tile size applied to a matmul anchor op.

    Returns a tuple (wg_tile, k_tile) where k_tile can be None if not determined.
    """
    wg_tile = None
    k_tile = None
    if isinstance(op, linalg.MatmulOp):
        if not isinstance(op.parent.opview, scf.ForallOp) and not (
            isinstance(op.parent.opview, scf.ForOp)
            and isinstance(op.parent.parent.opview, scf.ForallOp)
        ):
            # target is not within a scf.forall loop, so it's not workgroup tiled
            return None, None
        _reject_broadcast_matmul(op)
        _reject_transposed_matmul(op)
        # Assume we are in WG loop or WG-k loop nest
        m, k = list(ir.ShapedType(op.inputs[0].type).shape)
        _, n = list(ir.ShapedType(op.inputs[1].type).shape)
        wg_tile = (m, n)
        if isinstance(op.parent.opview, scf.ForOp):
            k_tile = k
    elif isinstance(op, linalg.GenericOp):
        if isinstance(op.parent.opview, (scf.ForallOp, scf.ForOp)):
            raise ValueError("tiled generic GEMM contractions are not supported")
        return None, None
    elif isinstance(op, vector.ContractionOp):
        # Assume we are in WG loop or WG-k loop nest. The accumulator carries
        # the (M, N) tile; the reduction dim gives the K tile.
        maps_attr = op.attributes["indexing_maps"]
        a_map = ir.AffineMapAttr(maps_attr[0]).value
        c_map = ir.AffineMapAttr(maps_attr[2]).value
        a_dims = [dim_position(r) for r in a_map.results]
        out_dims = [dim_position(r) for r in c_map.results]
        k_dim = next(d for d in range(a_map.n_dims) if d not in out_dims)

        acc_shape = list(ir.ShapedType(op.operands[2].type).shape)
        wg_tile = (acc_shape[0], acc_shape[1])
        if isinstance(op.parent.opview, scf.ForOp):
            # index() handles a transposed operand where K precedes M.
            a_shape = list(ir.ShapedType(op.operands[0].type).shape)
            k_tile = a_shape[a_dims.index(k_dim)]
    elif isinstance(op, xegpu.DpasOp):
        # dpas consumes A as [M, K] and acc as [M, N] regardless of how the
        # source tiles are stored, so shapes read off directly.
        acc_shape = list(ir.ShapedType(op.operands[2].type).shape)
        wg_tile = (acc_shape[0], acc_shape[1])
        if isinstance(op.parent.opview, scf.ForOp):
            k_tile = list(ir.ShapedType(op.operands[0].type).shape)[1]
    else:
        raise ValueError(f"unsupported anchor op '{op.operation.name}'")
    return wg_tile, k_tile
