"""Whole-tensor algebraic rewrites used to prepare attention for fusion."""

from mlir import ir
from mlir.dialects import arith, ext, linalg, math, transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from lighthouse.dialects.transform.transform_ext import TransformExtensionDialect
from lighthouse.dialects.transform.transform_ext.utils.algebra_legality import (
    AlgebraRejected,
    check_fold_transpose,
)
from lighthouse.dialects.transform.transform_ext.utils.ir_rewrite import (
    clone_op_deep_with_map,
)
from lighthouse.utils.mlir import (
    defining_op,
    linalg_inputs,
    linalg_outputs,
    opview,
)
from lighthouse.dialects.transform.transform_ext.ops.move_contraction_scale_to_lhs import (
    move_contraction_scale_to_lhs as move_contraction_scale_to_lhs_op,
)
from lighthouse.dialects.transform.transform_ext.ops.sink_normalization_past_contraction import (
    sink_normalization_past_contraction as sink_normalization_past_contraction_op,
)


class FoldTransposeIntoMatmulOp(
    TransformExtensionDialect.Operation, name="fold_transpose_into_matmul"
):
    """A1: fold a rank-2 linalg.transpose into a linalg.matmul indexing map."""

    matmul: ext.Operand[transform.AnyOpType]
    rewritten_matmul: ext.Result[transform.AnyOpType[()]] = ext.infer_result()

    @classmethod
    def attach_interface_impls(cls, context=None):
        cls.TransformOpInterfaceModel.attach(cls.OPERATION_NAME, context=context)
        cls.MemoryEffectsOpInterfaceModel.attach(cls.OPERATION_NAME, context=context)

    class TransformOpInterfaceModel(transform.TransformOpInterface):
        @staticmethod
        def apply(op, rewriter, results, state):
            targets = list(state.get_payload_ops(op.matmul))
            if len(targets) != 1:
                op.operation.location.emit_error(
                    "fold_transpose_into_matmul requires exactly one matmul"
                )
                return DiagnosedSilenceableFailure.SilenceableFailure
            matmul = opview(targets[0])
            try:
                check_fold_transpose(matmul)
            except AlgebraRejected as error:
                op.operation.location.emit_error(str(error))
                return DiagnosedSilenceableFailure.SilenceableFailure

            rhs_transpose = opview(defining_op(linalg_inputs(matmul)[1]))
            original_k = rhs_transpose.input
            lhs = linalg_inputs(matmul)[0]
            fill = linalg_outputs(matmul)[0]
            with ir.InsertionPoint(matmul), matmul.location:
                maps = ir.ArrayAttr.get(
                    [
                        ir.AffineMapAttr.get(
                            ir.AffineMap.get(
                                3,
                                0,
                                [ir.AffineDimExpr.get(0), ir.AffineDimExpr.get(2)],
                            )
                        ),
                        ir.AffineMapAttr.get(
                            ir.AffineMap.get(
                                3,
                                0,
                                [ir.AffineDimExpr.get(1), ir.AffineDimExpr.get(2)],
                            )
                        ),
                        ir.AffineMapAttr.get(
                            ir.AffineMap.get(
                                3,
                                0,
                                [ir.AffineDimExpr.get(0), ir.AffineDimExpr.get(1)],
                            )
                        ),
                    ]
                )
                rewritten = linalg.matmul(
                    lhs,
                    original_k,
                    outs=[fill],
                    indexing_maps=maps,
                )

            rewriter.replace_op(matmul, [rewritten])
            if not list(rhs_transpose.results[0].uses):
                rewriter.erase_op(rhs_transpose)
            results.set_ops(op.rewritten_matmul, [rewritten.owner])
            return DiagnosedSilenceableFailure.Success

        @staticmethod
        def allow_repeated_handle_operands(_op):
            return False

    class MemoryEffectsOpInterfaceModel(ir.MemoryEffectsOpInterface):
        @staticmethod
        def get_effects(op):
            return (
                transform.only_reads_handle(op.op_operands)
                + transform.produces_handle(op.results)
                + transform.modifies_payload()
            )


def fold_transpose_into_matmul(
    matmul: ir.Value[transform.AnyOpType],
) -> ir.Value[transform.AnyOpType]:
    return FoldTransposeIntoMatmulOp(matmul=matmul).rewritten_matmul


class ExpToExp2Op(
    TransformExtensionDialect.Operation, name="exp_to_exp2"
):
    """A3: rewrite exp(x) to exp2(x * log2(e)) in a linalg generic."""

    elementwise: ext.Operand[transform.AnyOpType]
    rewritten_elementwise: ext.Result[transform.AnyOpType[()]] = ext.infer_result()

    @classmethod
    def attach_interface_impls(cls, context=None):
        cls.TransformOpInterfaceModel.attach(cls.OPERATION_NAME, context=context)
        cls.MemoryEffectsOpInterfaceModel.attach(cls.OPERATION_NAME, context=context)

    class TransformOpInterfaceModel(transform.TransformOpInterface):
        @staticmethod
        def apply(op, rewriter, results, state):
            targets = list(state.get_payload_ops(op.elementwise))
            if len(targets) != 1:
                op.operation.location.emit_error(
                    "exp_to_exp2 requires exactly one elementwise op"
                )
                return DiagnosedSilenceableFailure.SilenceableFailure
            generic = opview(targets[0])
            if not isinstance(generic, linalg.GenericOp):
                op.operation.location.emit_error("exp_to_exp2 requires a linalg.generic")
                return DiagnosedSilenceableFailure.SilenceableFailure

            src_block = generic.regions[0].blocks[0]
            exp_ops = [
                opview(inner)
                for inner in src_block.operations
                if isinstance(opview(inner), math.ExpOp)
            ]
            if len(exp_ops) != 1:
                op.operation.location.emit_error(
                    "exp_to_exp2 requires exactly one math.exp in the generic body"
                )
                return DiagnosedSilenceableFailure.SilenceableFailure

            inputs = list(generic.inputs)
            outputs = list(generic.outputs)
            maps = list(generic.indexing_maps)
            with ir.InsertionPoint(generic), generic.location:
                rewritten = linalg.GenericOp(
                    result_tensors=[r.type for r in generic.results],
                    inputs=inputs,
                    outputs=outputs,
                    indexing_maps=ir.ArrayAttr.get(maps),
                    iterator_types=generic.iterator_types,
                )
                block = rewritten.regions[0].blocks.append(
                    *[arg.type for arg in src_block.arguments]
                )
                value_map = dict(
                    zip(src_block.arguments, list(block.arguments), strict=True)
                )
                exp = exp_ops[0]
                element_type = exp.result.type
                if isinstance(element_type, ir.F16Type):
                    log2e = 1.4426950408889634
                elif isinstance(element_type, ir.F32Type):
                    log2e = 1.4426950408889634
                elif isinstance(element_type, ir.F64Type):
                    log2e = 1.4426950408889634
                else:
                    op.operation.location.emit_error(
                        "exp_to_exp2 requires a floating-point exp"
                    )
                    return DiagnosedSilenceableFailure.SilenceableFailure

                with ir.InsertionPoint(block):
                    for inner in src_block.operations:
                        inner_view = opview(inner)
                        if inner_view.operation == exp.operation:
                            x = value_map.get(exp.operands[0], exp.operands[0])
                            c = arith.constant(element_type, log2e)
                            scaled = arith.mulf(x, c)
                            result = math.exp2(scaled)
                            value_map[exp.results[0]] = result
                            continue
                        if isinstance(inner_view, linalg.YieldOp):
                            yielded = [
                                value_map.get(v, v) for v in inner_view.operands
                            ]
                            linalg.yield_(yielded)
                            continue
                        clone_op_deep_with_map(inner_view, value_map)

            for name in generic.operation.attributes:
                if name not in ("indexing_maps", "iterator_types", "operandSegmentSizes"):
                    rewritten.operation.attributes[name] = generic.operation.attributes[name]
            rewriter.replace_op(generic, list(rewritten.results))
            results.set_ops(op.rewritten_elementwise, [rewritten.operation])
            return DiagnosedSilenceableFailure.Success

        @staticmethod
        def allow_repeated_handle_operands(_op):
            return False

    class MemoryEffectsOpInterfaceModel(ir.MemoryEffectsOpInterface):
        @staticmethod
        def get_effects(op):
            return (
                transform.only_reads_handle(op.op_operands)
                + transform.produces_handle(op.results)
                + transform.modifies_payload()
            )


def exp_to_exp2(
    elementwise: ir.Value[transform.AnyOpType],
) -> ir.Value[transform.AnyOpType]:
    return ExpToExp2Op(elementwise=elementwise).rewritten_elementwise


def move_scale_to_lhs(
    contraction: ir.Value[transform.AnyOpType],
) -> ir.Value[transform.AnyOpType]:
    """A2 wrapper around the existing core lemma implementation."""
    return move_contraction_scale_to_lhs_op(contraction)


def sink_normalization(
    contraction: ir.Value[transform.AnyOpType],
) -> tuple[ir.Value[transform.AnyOpType], ir.Value[transform.AnyOpType]]:
    """A4 wrapper around the existing core lemma implementation."""
    return sink_normalization_past_contraction_op(contraction)
