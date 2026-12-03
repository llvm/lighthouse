# RUN: %PYTHON %s | FileCheck %s

"""Test for the infer_xegpu_gemm_params transform op on a global GEMM."""

from mlir import ir
from mlir.dialects import transform

import lighthouse.dialects as lh_dialects
import lighthouse.transform as lh_transform
from lighthouse.dialects.transform import transform_ext
from lighthouse.schedule.builders import schedule_boilerplate
from lighthouse.dialects.transform.transform_ext.utils.matmul_analysis import (
    analyze_matmul_op,
)
from lighthouse.schedule.xegpu.matmul_constraints import check_constraints
from lighthouse.schedule.xegpu.matmul_costmodel import generate_configs
from lighthouse.schedule.xegpu.xegpu_specs import XeGPUSpecs

# Global (untiled) GEMM: M=512, N=8192, K=1024, no transpose.
GEMM_PAYLOAD = """
module {
  func.func @payload(%arg0: tensor<512x8192xf32>, %arg1: tensor<512x1024xf16>,
                     %arg2: tensor<1024x8192xf16>) -> tensor<512x8192xf32> {
    %3 = linalg.matmul ins(%arg1, %arg2 : tensor<512x1024xf16>, tensor<1024x8192xf16>)
        outs(%arg0 : tensor<512x8192xf32>) -> tensor<512x8192xf32>
    return %3 : tensor<512x8192xf32>
  }
}
"""

# Global (untiled) GEMM with transposed A (fed through a linalg.transpose):
# M=512, N=512, K=1024.
GEMM_TRANSPOSE_A_PAYLOAD = """
module {
  func.func @payload(%arg0: tensor<512x512xf32>, %arg1: tensor<1024x512xf16>,
                     %arg2: tensor<1024x512xf16>) -> tensor<512x512xf32> {
    %at = tensor.empty() : tensor<512x1024xf16>
    %t = linalg.transpose ins(%arg1 : tensor<1024x512xf16>)
        outs(%at : tensor<512x1024xf16>) permutation = [1, 0]
    %3 = linalg.matmul ins(%t, %arg2 : tensor<512x1024xf16>, tensor<1024x512xf16>)
        outs(%arg0 : tensor<512x512xf32>) -> tensor<512x512xf32>
    return %3 : tensor<512x512xf32>
  }
}
"""


def build_schedule():
    with schedule_boilerplate() as (sched, named_seq):
        mm = lh_transform.match_op(named_seq.bodyTarget, "linalg.matmul")
        params = transform_ext.infer_xegpu_gemm_params(mm)
        transform.annotate(mm, "xegpu_params", param=params)
        transform.yield_()
    return sched


def run(name, payload_str):
    print(f"Test: {name}", flush=True)
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        payload = ir.Module.parse(payload_str)
        sched = build_schedule()
        sched.body.operations[0].apply(payload.operation)
        print(payload)


# CHECK-LABEL: Test: infer_xegpu_gemm_params
# CHECK: linalg.matmul {xegpu_params = {
# CHECK-DAG: layer_kind = "matmul"
# CHECK-DAG: m = 512 : i64
# CHECK-DAG: n = 8192 : i64
# CHECK-DAG: k = 1024 : i64
# CHECK-DAG: wg_m = 256 : i64
# CHECK-DAG: wg_n = 256 : i64
# CHECK-DAG: sg_m = 16 : i64
# CHECK-DAG: sg_n = 128 : i64
# CHECK-DAG: k_tile = 16 : i64
# CHECK-DAG: load_a_m = 8 : i64
# CHECK-DAG: load_a_k = 16 : i64
# CHECK-DAG: load_b_k = 16 : i64
# CHECK-DAG: load_b_n = 16 : i64
# CHECK-DAG: prefetch_a_m = 8 : i64
# CHECK-DAG: prefetch_a_k = 16 : i64
# CHECK-DAG: prefetch_b_k = 8 : i64
# CHECK-DAG: prefetch_b_n = 16 : i64
# CHECK-DAG: prefetch_a_nb = 1 : i64
# CHECK-DAG: prefetch_b_nb = 1 : i64
# CHECK-DAG: transpose_a = 0 : i64
# CHECK-DAG: transpose_b = 0 : i64
run("infer_xegpu_gemm_params", GEMM_PAYLOAD)

# CHECK-LABEL: Test: infer_xegpu_gemm_params_transpose_a
# CHECK: linalg.matmul {xegpu_params = {
# CHECK-DAG: layer_kind = "matmul"
# CHECK-DAG: m = 512 : i64
# CHECK-DAG: n = 512 : i64
# CHECK-DAG: k = 1024 : i64
# CHECK-DAG: wg_m = 128 : i64
# CHECK-DAG: wg_n = 128 : i64
# CHECK-DAG: sg_m = 16 : i64
# CHECK-DAG: sg_n = 32 : i64
# CHECK-DAG: k_tile = 16 : i64
# CHECK-DAG: load_a_m = 16 : i64
# CHECK-DAG: load_a_k = 16 : i64
# CHECK-DAG: load_b_k = 16 : i64
# CHECK-DAG: load_b_n = 16 : i64
# CHECK-DAG: prefetch_a_m = 8 : i64
# CHECK-DAG: prefetch_a_k = 16 : i64
# CHECK-DAG: prefetch_b_k = 8 : i64
# CHECK-DAG: prefetch_b_n = 16 : i64
# CHECK-DAG: prefetch_a_nb = 1 : i64
# CHECK-DAG: prefetch_b_nb = 1 : i64
# CHECK-DAG: transpose_a = 1 : i64
# CHECK-DAG: transpose_b = 0 : i64
run("infer_xegpu_gemm_params_transpose_a", GEMM_TRANSPOSE_A_PAYLOAD)


MERGED_HEADS_PAYLOAD = """
module {
  func.func @payload(%x: tensor<4x4x128x64xf16>, %w: tensor<256x128xf16>,
                    %init: tensor<256x128xf32>) -> tensor<256x128xf32> {
    %slice = tensor.extract_slice %x[0,0,0,0] [2,4,128,64] [1,1,1,1]
      : tensor<4x4x128x64xf16> to tensor<2x4x128x64xf16>
    %empty = tensor.empty() : tensor<2x128x4x64xf16>
    %t = linalg.transpose ins(%slice : tensor<2x4x128x64xf16>)
      outs(%empty : tensor<2x128x4x64xf16>) permutation = [0,2,1,3]
    %merged = tensor.collapse_shape %t [[0,1],[2,3]]
      : tensor<2x128x4x64xf16> into tensor<256x256xf16>
    %out = linalg.matmul ins(%merged, %w : tensor<256x256xf16>, tensor<256x128xf16>)
      outs(%init : tensor<256x128xf32>) -> tensor<256x128xf32>
    return %out : tensor<256x128xf32>
  }
}
"""

with ir.Context(), ir.Location.unknown():
    lh_dialects.register_and_load()
    computed = MERGED_HEADS_PAYLOAD.replace(
        "    %out = linalg.matmul",
        """    %computed = linalg.generic {
        indexing_maps = [affine_map<(m,k)->(m,k)>, affine_map<(m,k)->(m,k)>],
        iterator_types = ["parallel", "parallel"]}
        ins(%merged : tensor<256x256xf16>)
        outs(%merged : tensor<256x256xf16>) {
      ^bb0(%in: f16, %out: f16):
        %neg = arith.negf %in : f16
        linalg.yield %neg : f16
    } -> tensor<256x256xf16>
    %out = linalg.matmul""",
    ).replace("ins(%merged, %w", "ins(%computed, %w")
    for payload in (MERGED_HEADS_PAYLOAD, computed):
        module = ir.Module.parse(payload)
        assert module.operation.verify()
        matmul = next(
            op
            for op in module.body.operations[0].body.blocks[0].operations
            if op.operation.name == "linalg.matmul"
        )
        assert analyze_matmul_op(matmul) == ((256, 128, 256), False, False)
print("Head-merged GEMM inference stops at the rank-changing view")
# CHECK: Head-merged GEMM inference stops at the rank-changing view

specs = XeGPUSpecs.get("B70")
for shape, transpose_a, transpose_b in (
    ((512, 512, 1024), True, False),
    ((8, 128256, 2048), False, True),
    ((8, 128256, 4096), False, True),
):
    configs = generate_configs(
        *shape, specs, transpose_a=transpose_a, transpose_b=transpose_b
    )
    assert configs
    assert all(check_constraints(params, specs) for _, params in configs)
print("Transposed and tiny-row GEMM candidates satisfy constraints")
# CHECK: Transposed and tiny-row GEMM candidates satisfy constraints
