import sys

from mlir import ir
from mlir.dialects import ext, transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from lighthouse.dialects.transform.transform_ext import TransformExtensionDialect
from lighthouse.dialects.transform.transform_ext.utils.dependent_reduction_legality import (
    FusionRejected,
)
from lighthouse.dialects.transform.transform_ext.utils.split_forall_hoisting import (
    hoist_split_forall as apply_hoist,
)


class HoistSplitForallOp(
    TransformExtensionDialect.Operation, name="hoist_split_forall"
):
    """Turn a WG forall holding a split-K chunk forall into two kernels.

    The chunk dimension becomes an extra grid dimension of a first forall that
    writes the per-chunk partials to global tensors; a second forall over the
    original grid runs the merge and the rest of the WG body. See
    ``utils/split_forall_hoisting.py``.

    Args:
        target: Handle to the workgroup ``scf.forall``.
    Returns:
        Handles to the partial (kernel 1) and merge (kernel 2) foralls.
    """

    target: ext.Operand[transform.AnyOpType]
    partial: ext.Result[transform.AnyOpType[()]] = ext.infer_result()
    merge: ext.Result[transform.AnyOpType[()]] = ext.infer_result()

    @classmethod
    def attach_interface_impls(cls, context=None):
        cls.TransformOpInterfaceModel.attach(cls.OPERATION_NAME, context=context)
        cls.MemoryEffectsOpInterfaceModel.attach(cls.OPERATION_NAME, context=context)

    class TransformOpInterfaceModel(transform.TransformOpInterface):
        @staticmethod
        def apply(op, rewriter, results, state) -> DiagnosedSilenceableFailure:
            targets = list(state.get_payload_ops(op.target))
            if len(targets) != 1:
                print("hoist_split_forall: requires exactly one forall", file=sys.stderr)
                return DiagnosedSilenceableFailure.SilenceableFailure
            try:
                partial, merge = apply_hoist(rewriter, targets[0])
            except FusionRejected as rejected:
                print(f"hoist_split_forall: {rejected}", file=sys.stderr)
                return DiagnosedSilenceableFailure.SilenceableFailure
            results.set_ops(op.partial, [partial.operation])
            results.set_ops(op.merge, [merge.operation])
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


def hoist_split_forall(
    target: ir.Value[transform.AnyOpType],
) -> tuple[ir.Value[transform.AnyOpType], ir.Value[transform.AnyOpType]]:
    """Return (partial forall, merge forall) handles."""
    op = HoistSplitForallOp(target=target)
    return op.partial, op.merge
