"""Legality helpers for the whole-tensor attention rewrites A1-A4."""

from __future__ import annotations

from mlir import ir
from mlir.dialects import linalg

from lighthouse.utils.mlir import (
    defining_op,
    indexing_maps,
    linalg_inputs,
    linalg_outputs,
    opview,
    reduction_dims,
)


class AlgebraRejected(Exception):
    """The algebraic rewrite is not legal for this payload."""


def is_transposed_rank2(op):
    """Return whether op is a rank-2 (d1,d0) linalg.transpose."""
    if not isinstance(op, linalg.TransposeOp):
        return False
    try:
        shaped = ir.ShapedType(op.input.type)
    except (TypeError, ValueError):
        return False
    permutation = op.permutation
    return shaped.rank == 2 and list(permutation) == [1, 0]


def check_fold_transpose(matmul):
    """Check A1 for a named matmul whose RHS is a rank-2 transpose."""
    if not isinstance(matmul, linalg.MatmulOp):
        raise AlgebraRejected("A1 requires a linalg.matmul")
    inputs = linalg_inputs(matmul)
    if len(inputs) != 2:
        raise AlgebraRejected("A1 requires exactly two matmul operands")

    producer_op = defining_op(inputs[1])
    if producer_op is None:
        raise AlgebraRejected("A1 requires the RHS to be produced by linalg.transpose")
    producer = opview(producer_op)
    if not is_transposed_rank2(producer):
        raise AlgebraRejected("A1 requires the RHS to be a rank-2 linalg.transpose")

    lhs_type = ir.ShapedType(inputs[0].type)
    rhs_type = ir.ShapedType(producer.input.type)
    output_type = ir.ShapedType(linalg_outputs(matmul)[0].type)
    if not (lhs_type.has_static_shape and rhs_type.has_static_shape):
        raise AlgebraRejected("A1 requires static input shapes")
    if lhs_type.shape[1] != rhs_type.shape[1]:
        raise AlgebraRejected("A1 requires matching matmul reduction dimensions")
    if (
        output_type.shape[0] != lhs_type.shape[0]
        or output_type.shape[1] != rhs_type.shape[0]
    ):
        raise AlgebraRejected("A1's transpose and matmul shapes are inconsistent")


def check_scale_reduction_invariant(contraction, scale_index):
    """A2/A4 legality: scale_map must not contain the reduction dimension."""
    if not isinstance(contraction, linalg.GenericOp):
        raise AlgebraRejected("A2/A4 require a linalg.generic contraction")
    red_dims = reduction_dims(contraction)
    if len(red_dims) != 1:
        raise AlgebraRejected("A2/A4 require exactly one contraction reduction dimension")
    maps = indexing_maps(contraction)
    if not 0 <= scale_index < len(linalg_inputs(contraction)):
        raise AlgebraRejected("A2/A4 scale operand index is out of range")
    scale_map = maps[scale_index]
    red_dim = red_dims[0]
    if any(
        isinstance(expr, ir.AffineDimExpr) and expr.position == red_dim
        for expr in scale_map.results
    ):
        raise AlgebraRejected(
            f"A2/A4 scale varies along contraction reduction dimension d{red_dim}"
        )
