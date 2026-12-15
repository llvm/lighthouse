from collections.abc import Sequence

from mlir import ir
from mlir.dialects import ext, transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from lighthouse.dialects.transform.transform_ext import TransformExtensionDialect


def _select_prefetch_layout(
    shape: tuple[int, int], tiles: list[tuple[int, int]], num_subgroups: int
) -> tuple[tuple[int, int], tuple[int, int]]:
    for rows, cols in tiles:
        grid = (shape[0] // rows, shape[1] // cols)
        if grid[0] * grid[1] <= num_subgroups:
            return grid, (rows, cols)

    # Even the largest legal instruction needs multiple sends per subgroup.
    # Distribute a divisor of its grid; WG-to-SG lowering emits the repeats.
    rows, cols = tiles[-1]
    nr, nc = shape[0] // rows, shape[1] // cols
    grids = (
        (r, c)
        for r in range(1, nr + 1)
        for c in range(1, nc + 1)
        if nr % r == 0 and nc % c == 0 and r * c <= num_subgroups
    )
    return max(grids, key=lambda g: (g[0] * g[1], -abs(g[0] - g[1]))), (rows, cols)


class InferXeGPUPrefetchTileOp(
    TransformExtensionDialect.Operation, name="infer_xegpu_prefetch_tile"
):
    """Select a 2D prefetch tile for a static data shape and XeGPU device.

    The shape may be supplied as one parameter containing two integers or as
    two scalar parameters. The optional minimum is a heuristic constraint on
    the number of subgroup threads, not a hardware requirement. When the
    launch's subgroup count is supplied, the returned grid fits that launch
    and covers the entire shape, repeating the tile per subgroup if needed.
    """

    shape: Sequence[ext.Operand[transform.AnyParamType]]
    num_subgroups: ext.Operand[transform.AnyParamType] | None = None
    device: ir.StringAttr = ext.attribute(default_factory=lambda: ir.StringAttr.get(""))
    min_threads: ir.IntegerAttr = ext.attribute(
        default_factory=lambda: ir.IntegerAttr.get(ir.IntegerType.get_signless(64), 0)
    )
    rows: ext.Result[transform.AnyParamType[()]] = ext.infer_result()
    cols: ext.Result[transform.AnyParamType[()]] = ext.infer_result()
    grid_rows: ext.Result[transform.AnyParamType[()]] = ext.infer_result()
    grid_cols: ext.Result[transform.AnyParamType[()]] = ext.infer_result()

    @classmethod
    def attach_interface_impls(cls, ctx=None):
        cls.TransformOpInterfaceModel.attach(cls.OPERATION_NAME, context=ctx)
        cls.MemoryEffectsOpInterfaceModel.attach(cls.OPERATION_NAME, context=ctx)

    class TransformOpInterfaceModel(transform.TransformOpInterface):
        @staticmethod
        def apply(
            op: "InferXeGPUPrefetchTileOp",
            _rewriter: transform.TransformRewriter,
            results: transform.TransformResults,
            state: transform.TransformState,
        ) -> DiagnosedSilenceableFailure:
            from lighthouse.schedule.xegpu.matmul_costmodel import (
                generate_prefetch_tiles_for_shape,
            )
            from lighthouse.schedule.xegpu.xegpu_specs import XeGPUSpecs

            attrs = []
            for handle in op.shape:
                for attr in state.get_params(handle):
                    if isinstance(attr, ir.ArrayAttr):
                        attrs.extend(ir.ArrayAttr(attr))
                    else:
                        attrs.append(attr)
            if len(attrs) != 2 or not all(isinstance(a, ir.IntegerAttr) for a in attrs):
                op.location.emit_error("infer_xegpu_prefetch_tile: expected a 2D shape")
                return DiagnosedSilenceableFailure.DefiniteFailure
            shape = (ir.IntegerAttr(attrs[0]).value, ir.IntegerAttr(attrs[1]).value)
            if any(dim <= 0 for dim in shape) or op.min_threads.value < 0:
                op.location.emit_error(
                    "infer_xegpu_prefetch_tile: shape must be positive and "
                    "min_threads must be non-negative"
                )
                return DiagnosedSilenceableFailure.DefiniteFailure

            num_subgroups = None
            if op.num_subgroups is not None:
                counts = state.get_params(op.num_subgroups)
                if (
                    len(counts) != 1
                    or not isinstance(counts[0], ir.IntegerAttr)
                    or counts[0].value <= 0
                ):
                    op.location.emit_error(
                        "infer_xegpu_prefetch_tile: expected a positive subgroup count"
                    )
                    return DiagnosedSilenceableFailure.DefiniteFailure
                num_subgroups = counts[0].value

            try:
                specs = XeGPUSpecs.get(op.device.value or "B70")
                tiles = generate_prefetch_tiles_for_shape(
                    shape, specs, min_nb_threads=op.min_threads.value or None
                )
            except ValueError as e:
                op.location.emit_error(f"infer_xegpu_prefetch_tile: {e}")
                return DiagnosedSilenceableFailure.DefiniteFailure
            if not tiles:
                op.location.emit_error(
                    f"infer_xegpu_prefetch_tile: no valid tiles for shape {shape}"
                )
                return DiagnosedSilenceableFailure.DefiniteFailure

            i64 = ir.IntegerType.get_signless(64)
            grid, tile = _select_prefetch_layout(
                shape, tiles, num_subgroups or specs.max_nb_threads
            )
            for result, value in zip(op.results, (*tile, *grid)):
                results.set_params(result, [ir.IntegerAttr.get(i64, value)])
            return DiagnosedSilenceableFailure.Success

        @staticmethod
        def allow_repeated_handle_operands(_op: "InferXeGPUPrefetchTileOp") -> bool:
            return False

    class MemoryEffectsOpInterfaceModel(ir.MemoryEffectsOpInterface):
        @staticmethod
        def get_effects(op: ir.Operation):
            return (
                transform.only_reads_handle(op.op_operands)
                + transform.produces_handle(op.results)
                + transform.only_reads_payload()
            )


def infer_xegpu_prefetch_layout(
    shape: ir.Value[transform.AnyParamType] | Sequence[ir.Value],
    num_subgroups: ir.Value[transform.AnyParamType] | None = None,
    device: str | None = None,
    min_threads: int = 0,
) -> tuple[list[ir.Value], list[ir.Value]]:
    """Return the subgroup grid and the instruction tile, both in row/column order."""
    i64 = ir.IntegerType.get_signless(64)
    op = InferXeGPUPrefetchTileOp(
        shape=list(shape) if isinstance(shape, (list, tuple)) else [shape],
        num_subgroups=num_subgroups,
        device=ir.StringAttr.get(device or ""),
        min_threads=ir.IntegerAttr.get(i64, min_threads),
    )
    return [op.grid_rows, op.grid_cols], [op.rows, op.cols]


def infer_xegpu_prefetch_tile(
    shape: ir.Value[transform.AnyParamType] | Sequence[ir.Value],
    device: str | None = None,
    min_threads: int = 0,
) -> tuple[ir.Value, ir.Value]:
    """Return scalar row and column parameters for a prefetch tile."""
    _, (rows, cols) = infer_xegpu_prefetch_layout(
        shape, device=device, min_threads=min_threads
    )
    return rows, cols
