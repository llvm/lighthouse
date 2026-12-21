# RUN: %PYTHON %s | FileCheck %s

"""Whole-tensor rewrites for attention algebra."""

from mlir import ir
from mlir.dialects import transform

import lighthouse.dialects as lh_dialects
from lighthouse.dialects.transform import transform_ext
from lighthouse.schedule.builders import schedule_boilerplate


TRANSPOSE_MATMUL = """
#id = affine_map<(d0, d1) -> (d0, d1)>
func.func @a1(%q: tensor<256x64xf32>, %k: tensor<256x64xf32>) -> tensor<256x256xf32> {
  %empty_t = tensor.empty() : tensor<64x256xf32>
  %kt = linalg.transpose ins(%k : tensor<256x64xf32>)
      outs(%empty_t : tensor<64x256xf32>) permutation = [1, 0]
  %empty = tensor.empty() : tensor<256x256xf32>
  %zero = arith.constant 0.000000e+00 : f32
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<256x256xf32>)
      -> tensor<256x256xf32>
  %o = linalg.matmul ins(%q, %kt : tensor<256x64xf32>, tensor<64x256xf32>)
      outs(%init : tensor<256x256xf32>) -> tensor<256x256xf32>
  return %o : tensor<256x256xf32>
}
"""

EXP_GENERIC = """
#rowcol = affine_map<(d0, d1) -> (d0, d1)>
func.func @a3(%x: tensor<256x256xf32>) -> tensor<256x256xf32> {
  %empty = tensor.empty() : tensor<256x256xf32>
  %e = linalg.generic {indexing_maps = [#rowcol, #rowcol],
                       iterator_types = ["parallel", "parallel"]}
      ins(%x : tensor<256x256xf32>) outs(%empty : tensor<256x256xf32>) {
  ^bb0(%in: f32, %out: f32):
    %v = math.exp %in : f32
    linalg.yield %v : f32
  } -> tensor<256x256xf32>
  return %e : tensor<256x256xf32>
}
"""


def apply(source: str, transform_name: str) -> ir.Module:
    payload = ir.Module.parse(source)
    with schedule_boilerplate() as (schedule, sequence):
        handle = transform.structured.MatchOp(
            transform.AnyOpType.get(),
            sequence.bodyTarget,
            ops=["linalg.matmul"] if transform_name == "a1" else ["linalg.generic"],
        ).results[0]
        if transform_name == "a1":
            transform_ext.fold_transpose_into_matmul(handle)
        else:
            transform_ext.exp_to_exp2(handle)
        transform.yield_([])
    schedule.body.operations[0].apply(payload.operation)
    assert payload.operation.verify()
    return payload


with ir.Context(), ir.Location.unknown():
    lh_dialects.register_and_load()

    a1 = apply(TRANSPOSE_MATMUL, "a1")
    print(a1)

# A1 removes the transpose and supplies the transpose as a matmul indexing map.
# CHECK-LABEL: func.func @a1
# CHECK-NOT: linalg.transpose
# CHECK: linalg.matmul
# CHECK-SAME: indexing_maps
# CHECK: return

with ir.Context(), ir.Location.unknown():
    lh_dialects.register_and_load()

    a3 = apply(EXP_GENERIC, "a3")
    print(a3)

# A3 rewrites exp to exp2(x * log2(e)).
# CHECK-LABEL: func.func @a3
# CHECK-NOT: math.exp
# CHECK: arith.constant 1.442695
# CHECK: arith.mulf
# CHECK: math.exp2
