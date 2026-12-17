from mlir import ir
from mlir.dialects import ext, transform, gpu
from mlir.dialects.transform import DiagnosedSilenceableFailure

from lighthouse.dialects.transform.transform_ext import TransformExtensionDialect

_PLACEHOLDER_SYM_NAME = "__transform_ext_dedup_key__"


def _structural_key(gpu_module: ir.Operation) -> str:
    """Return the module's IR without its symbol name or locations.

    Two modules with the same key are structurally identical, including their
    kernel names, signatures, bodies and attributes such as targets.
    """
    sym_name = gpu_module.attributes["sym_name"]
    gpu_module.attributes["sym_name"] = ir.StringAttr.get(_PLACEHOLDER_SYM_NAME)
    try:
        # Local scope numbers SSA values from zero in each module.
        return gpu_module.get_asm(
            enable_debug_info=False,
            print_generic_op_form=True,
            use_local_scope=True,
        )
    finally:
        gpu_module.attributes["sym_name"] = sym_name


class DeduplicateGpuModulesOp(
    TransformExtensionDialect.Operation, name="deduplicate_gpu_modules"
):
    """Merge structurally identical `gpu.module`s containing only `gpu.func`s.

    `gpu-kernel-outlining` creates one `gpu.module` per launch, so repeated
    layers produce many identical kernels. Modules with other top-level ops
    are kept distinct because globals can own independent storage.

    Compare the full IR of eligible modules except for their own symbol names
    and locations. Keep the first copy, redirect all symbol references (such as
    `gpu.launch_func @dup::@kernel`) to it, and erase the duplicates.

    Returns the target modules.
    """

    target: ext.Operand[transform.AnyOpType]
    updated: ext.Result[transform.AnyOpType[()]] = ext.infer_result()

    @classmethod
    def attach_interface_impls(cls, ctx=None):
        cls.TransformOpInterfaceModel.attach(cls.OPERATION_NAME, context=ctx)
        cls.MemoryEffectsOpInterfaceModel.attach(cls.OPERATION_NAME, context=ctx)

    class TransformOpInterfaceModel(transform.TransformOpInterface):
        @staticmethod
        def apply(op, rewriter, results, state) -> DiagnosedSilenceableFailure:
            targets = list(state.get_payload_ops(op.target))
            for target in targets:
                kept: dict[str, str] = {}
                duplicates: list[tuple[ir.Operation, str]] = []
                for child in target.regions[0].blocks[0].operations:
                    if not isinstance(child, gpu.GPUModuleOp):
                        continue
                    if not all(
                        isinstance(member, gpu.GPUFuncOp)
                        for member in child.bodyRegion.blocks[0].operations
                    ):
                        continue
                    child = child.operation
                    name = ir.StringAttr(child.attributes["sym_name"]).value
                    key = _structural_key(child)
                    if key in kept:
                        duplicates.append((child, kept[key]))
                    else:
                        kept[key] = name

                for dup, new_name in duplicates:
                    old_name = ir.StringAttr(dup.attributes["sym_name"]).value
                    ir.SymbolTable.replace_all_symbol_uses(old_name, new_name, target)
                    rewriter.erase_op(dup)

            results.set_ops(op.updated, targets)
            return DiagnosedSilenceableFailure.Success

        @staticmethod
        def allow_repeated_handle_operands(_op) -> bool:
            return False

    class MemoryEffectsOpInterfaceModel(ir.MemoryEffectsOpInterface):
        @staticmethod
        def get_effects(op):
            return (
                transform.only_reads_handle(op.op_operands)
                + transform.produces_handle(op.results)
                + transform.modifies_payload()
            )


def deduplicate_gpu_modules(
    target: ir.Value[transform.AnyOpType],
) -> ir.Value:
    """snake_case wrapper to create a DeduplicateGpuModulesOp."""
    return DeduplicateGpuModulesOp(target=target).updated
