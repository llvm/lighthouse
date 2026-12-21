import sys

from mlir import ir
from mlir.dialects import ext, transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from lighthouse.dialects.transform.transform_ext import TransformExtensionDialect
from lighthouse.dialects.transform.transform_ext.utils.dependent_reduction_legality import (
    FusionRejected,
)
from lighthouse.dialects.transform.transform_ext.utils.dependent_reduction_split import (
    split_dependent_reductions as apply_split,
)


class SplitDependentReductionsOp(
    TransformExtensionDialect.Operation, name="split_dependent_reductions"
):
    """Parallel (split-K) version of ``fuse_dependent_reduction_ops``.

    Cut the shared reduction axis of an untiled ``R1 -> E -> R2...`` chain into
    ``num_chunks`` chunks. An ``scf.forall`` over the chunks runs a clone of the
    chain on each chunk and writes per-chunk partial R1 and R2 results; a merge
    epilogue combines the R1 partials with R1's combiner and sums the R2
    partials rescaled by the dependent-reduction correction factor
    ``term(R1) / term(R1_chunk)`` (``exp(m_c - m)`` for softmax).

    The chunk-local ops keep the original form, so ``fuse_dependent_reduction_ops``
    can afterwards turn each chunk into an online loop (flash-decoding).

    All consumer reductions of E must be passed together, in program order, as
    every one of them has to be split with the same chunks. Each R2 must read E
    directly. An illegal chain causes a silenceable failure.

    Args:
        r1: Handle to the producer reduction ``R1`` (untiled linalg.generic).
        elementwise_op: Handle to the elementwise term ``E``.
        reduction_ops: Handle to the consumer reductions ``R2`` (one or more).
        num_chunks: Number of parallel chunks; must divide the reduction extent.
        unroll_merge: Emit the merge elementwise over per-chunk slices instead
            of as reductions over a chunk dimension (for GPU kernels).
    Returns:
        Handles to the forall, the chunk R1, the chunk E, the chunk R2s and the
        merge ops.
    """

    r1: ext.Operand[transform.AnyOpType]
    elementwise_op: ext.Operand[transform.AnyOpType]
    reduction_ops: ext.Operand[transform.AnyOpType]
    num_chunks: ir.IntegerAttr = ext.attribute()
    unroll_merge: ir.IntegerAttr = ext.attribute()
    forall: ext.Result[transform.AnyOpType[()]] = ext.infer_result()
    chunk_r1: ext.Result[transform.AnyOpType[()]] = ext.infer_result()
    chunk_elementwise: ext.Result[transform.AnyOpType[()]] = ext.infer_result()
    chunk_reductions: ext.Result[transform.AnyOpType[()]] = ext.infer_result()
    merge_ops: ext.Result[transform.AnyOpType[()]] = ext.infer_result()

    @classmethod
    def attach_interface_impls(cls, context=None):
        cls.TransformOpInterfaceModel.attach(cls.OPERATION_NAME, context=context)
        cls.MemoryEffectsOpInterfaceModel.attach(cls.OPERATION_NAME, context=context)

    class TransformOpInterfaceModel(transform.TransformOpInterface):
        @staticmethod
        def apply(op, rewriter, results, state) -> DiagnosedSilenceableFailure:
            r1s = [o.opview for o in state.get_payload_ops(op.r1)]
            es = [o.opview for o in state.get_payload_ops(op.elementwise_op)]
            r2s = [o.opview for o in state.get_payload_ops(op.reduction_ops)]
            if len(r1s) != 1 or len(es) != 1:
                print(
                    "split_dependent_reductions: requires exactly one R1 and one E",
                    file=sys.stderr,
                )
                return DiagnosedSilenceableFailure.SilenceableFailure
            try:
                split = apply_split(
                    rewriter,
                    r1s[0],
                    es[0],
                    r2s,
                    op.num_chunks.value,
                    unroll_merge=bool(op.unroll_merge.value),
                )
            except FusionRejected as rejected:
                print(
                    f"split_dependent_reductions: cannot split the chain -- {rejected}",
                    file=sys.stderr,
                )
                return DiagnosedSilenceableFailure.SilenceableFailure
            results.set_ops(op.forall, [split.forall])
            results.set_ops(op.chunk_r1, [split.chunk_r1])
            results.set_ops(op.chunk_elementwise, [split.chunk_e])
            results.set_ops(op.chunk_reductions, split.chunk_r2s)
            results.set_ops(op.merge_ops, split.merge_ops)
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


def split_dependent_reductions(
    r1: ir.Value[transform.AnyOpType],
    elementwise_op: ir.Value[transform.AnyOpType],
    reduction_ops: ir.Value[transform.AnyOpType],
    num_chunks: int,
    unroll_merge: bool = False,
) -> tuple[ir.Value[transform.AnyOpType], ...]:
    """Return (forall, chunk R1, chunk E, chunk R2s, merge ops) handles."""
    op = SplitDependentReductionsOp(
        r1=r1,
        elementwise_op=elementwise_op,
        reduction_ops=reduction_ops,
        num_chunks=ir.IntegerAttr.get(ir.IntegerType.get_signless(64), num_chunks),
        unroll_merge=ir.IntegerAttr.get(ir.IntegerType.get_signless(64), int(unroll_merge)),
    )
    return (
        op.forall,
        op.chunk_r1,
        op.chunk_elementwise,
        op.chunk_reductions,
        op.merge_ops,
    )
