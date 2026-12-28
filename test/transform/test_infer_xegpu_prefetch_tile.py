# RUN: %PYTHON %s | FileCheck %s

"""Tests for shape-based XeGPU prefetch tile inference."""

from mlir import ir
from mlir.dialects import transform

import lighthouse.dialects as lh_dialects
import lighthouse.transform as lh_transform
from lighthouse.dialects.transform import transform_ext
from lighthouse.schedule.builders import schedule_boilerplate

PAYLOAD = """
module {
  func.func @main() { return }
}
"""


def run(
    name,
    shape,
    min_threads=0,
    device=None,
    expect_failure=False,
    packed_shape=False,
    num_subgroups=None,
):
    print(f"Test: {name}", flush=True)
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        payload = ir.Module.parse(PAYLOAD)
        i64 = ir.IntegerType.get_signless(64)
        with schedule_boilerplate() as (schedule, named_seq):
            func = lh_transform.match_op(named_seq.bodyTarget, "func.func")
            shape_attrs = [ir.IntegerAttr.get(i64, dim) for dim in shape]
            if packed_shape:
                shape_params = [
                    transform.ParamConstantOp(
                        transform.AnyParamType.get(), ir.ArrayAttr.get(shape_attrs)
                    ).param
                ]
            else:
                shape_params = [
                    transform.ParamConstantOp(transform.AnyParamType.get(), attr).param
                    for attr in shape_attrs
                ]
            if num_subgroups is None:
                rows, cols = transform_ext.infer_xegpu_prefetch_tile(
                    shape_params, min_threads=min_threads, device=device
                )
            else:
                count = transform.ParamConstantOp(
                    transform.AnyParamType.get(), ir.IntegerAttr.get(i64, num_subgroups)
                ).param
                grid, (rows, cols) = transform_ext.infer_xegpu_prefetch_layout(
                    shape_params, num_subgroups=count, device=device
                )
                transform.annotate(func, "grid_rows", param=grid[0])
                transform.annotate(func, "grid_cols", param=grid[1])
            transform.annotate(func, "rows", param=rows)
            transform.annotate(func, "cols", param=cols)
            transform.yield_()
        try:
            schedule.body.operations[0].apply(payload.operation)
        except ValueError as error:
            if not expect_failure:
                raise
            print("failed:", error)
            return
        assert not expect_failure, "Expected prefetch tile inference to fail"
        print(payload)


# CHECK-LABEL: Test: attention_1b
# CHECK-DAG: rows = 8 : i64
# CHECK-DAG: cols = 16 : i64
run("attention_1b", [64, 64])

# CHECK-LABEL: Test: packed_shape
# CHECK-DAG: rows = 8 : i64
# CHECK-DAG: cols = 16 : i64
run("packed_shape", [64, 64], packed_shape=True)

# CHECK-LABEL: Test: attention_3b
# CHECK-DAG: rows = 8 : i64
# CHECK-DAG: cols = 16 : i64
run("attention_3b", [32, 128], device="B70")

# The same shape on a 16-subgroup launch uses a 4x4 grid (not the 8B default).
# CHECK-LABEL: Test: sixteen_subgroups
# CHECK-DAG: cols = 32 : i64
# CHECK-DAG: rows = 8 : i64
# CHECK-DAG: grid_cols = 4 : i64
# CHECK-DAG: grid_rows = 4 : i64
run("sixteen_subgroups", [32, 128], num_subgroups=16)

# Two subgroups cannot cover this block in one instruction each. Distribute
# two 32x32 tiles and let each subgroup repeat its instruction across columns.
# CHECK-LABEL: Test: repeated_tiles
# CHECK-DAG: cols = 32 : i64
# CHECK-DAG: rows = 32 : i64
# CHECK-DAG: grid_cols = 2 : i64
# CHECK-DAG: grid_rows = 1 : i64
run("repeated_tiles", [32, 128], num_subgroups=2)

# A small tile may use fewer threads when no minimum is requested.
# CHECK-LABEL: Test: small_tile
# CHECK-DAG: rows = 8 : i64
# CHECK-DAG: cols = 16 : i64
run("small_tile", [16, 32])

# The requested minimum is capped by the number of tiles available.
# CHECK-LABEL: Test: small_tile_with_minimum
# CHECK-DAG: rows = 8 : i64
# CHECK-DAG: cols = 16 : i64
run("small_tile_with_minimum", [16, 32], min_threads=16)

# CHECK-LABEL: Test: no_candidate
# CHECK: infer_xegpu_prefetch_tile: no valid tiles for shape (7, 32)
run("no_candidate", [7, 32], min_threads=16, expect_failure=True)

# CHECK-LABEL: Test: invalid_shape
# CHECK: infer_xegpu_prefetch_tile: shape must be positive
run("invalid_shape", [0, 64], expect_failure=True)

# CHECK-LABEL: Test: invalid_device
# CHECK: infer_xegpu_prefetch_tile: Unknown device name
run("invalid_device", [64, 64], device="unknown", expect_failure=True)
