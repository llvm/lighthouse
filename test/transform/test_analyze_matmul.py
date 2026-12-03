# RUN: %PYTHON %s | FileCheck %s

"""Tests for analyze_matmul_op across the supported anchor op kinds."""

from mlir import ir

import lighthouse.dialects as lh_dialects
from lighthouse.dialects.transform.transform_ext.utils.matmul_analysis import (
    analyze_matmul_op,
)


# Plain linalg.matmul with transposed B.
MATMUL_GLOBAL = """
module {
  func.func @payload(%arg0: tensor<2048x4096xf32>, %arg1: tensor<2048x8192xf16>,
                     %arg2: tensor<4096x8192xf16>) -> tensor<2048x4096xf32> {
    %bt = tensor.empty() : tensor<8192x4096xf16>
    %t = linalg.transpose ins(%arg2 : tensor<4096x8192xf16>)
        outs(%bt : tensor<8192x4096xf16>) permutation = [1, 0]
    %mm = linalg.matmul ins(%arg1, %t : tensor<2048x8192xf16>, tensor<8192x4096xf16>)
        outs(%arg0 : tensor<2048x4096xf32>) -> tensor<2048x4096xf32>
    return %mm : tensor<2048x4096xf32>
  }
}
"""

# Workgroup-tiled linalg.matmul with transposed B.
MATMUL_WG_TILED = """
module {
  func.func @payload(%arg0: tensor<2048x4096xf32>, %arg1: tensor<2048x8192xf16>,
                     %arg2: tensor<4096x8192xf16>) -> tensor<2048x4096xf32> {
    %4 = scf.forall (%arg3, %arg4) = (0, 0) to (2048, 4096) step (128, 256)
        shared_outs(%arg5 = %arg0) -> (tensor<2048x4096xf32>) {
      %sa = tensor.extract_slice %arg1[%arg3, 0] [128, 8192] [1, 1]
          : tensor<2048x8192xf16> to tensor<128x8192xf16>
      %sb = tensor.extract_slice %arg2[%arg4, 0] [256, 8192] [1, 1]
          : tensor<4096x8192xf16> to tensor<256x8192xf16>
      %sbt = tensor.empty() : tensor<8192x256xf16>
      %sc = tensor.extract_slice %arg5[%arg3, %arg4] [128, 256] [1, 1]
          : tensor<2048x4096xf32> to tensor<128x256xf32>
      %t = linalg.transpose ins(%sb : tensor<256x8192xf16>)
          outs(%sbt : tensor<8192x256xf16>) permutation = [1, 0]
      %mm = linalg.matmul ins(%sa, %t : tensor<128x8192xf16>, tensor<8192x256xf16>)
          outs(%sc : tensor<128x256xf32>) -> tensor<128x256xf32>
      scf.forall.in_parallel {
        tensor.parallel_insert_slice %mm into %arg5[%arg3, %arg4] [128, 256] [1, 1]
            : tensor<128x256xf32> into tensor<2048x4096xf32>
      }
    }
    return %4 : tensor<2048x4096xf32>
  }
}
"""

# Workgroup-tiled linalg.matmul where B is transposed before being sliced
# (transpose -> extract_slice -> matmul), so the slice source is already in
# matmul [K, N] orientation.
MATMUL_WG_TILED_TRANSPOSE_FIRST = """
module {
  func.func @payload(%arg0: tensor<2048x4096xf32>, %arg1: tensor<2048x8192xf16>,
                     %arg2: tensor<4096x8192xf16>) -> tensor<2048x4096xf32> {
    %bt = tensor.empty() : tensor<8192x4096xf16>
    %t = linalg.transpose ins(%arg2 : tensor<4096x8192xf16>)
        outs(%bt : tensor<8192x4096xf16>) permutation = [1, 0]
    %4 = scf.forall (%arg3, %arg4) = (0, 0) to (2048, 4096) step (128, 256)
        shared_outs(%arg5 = %arg0) -> (tensor<2048x4096xf32>) {
      %sa = tensor.extract_slice %arg1[%arg3, 0] [128, 8192] [1, 1]
          : tensor<2048x8192xf16> to tensor<128x8192xf16>
      %sbt = tensor.extract_slice %t[0, %arg4] [8192, 256] [1, 1]
          : tensor<8192x4096xf16> to tensor<8192x256xf16>
      %sc = tensor.extract_slice %arg5[%arg3, %arg4] [128, 256] [1, 1]
          : tensor<2048x4096xf32> to tensor<128x256xf32>
      %mm = linalg.matmul ins(%sa, %sbt : tensor<128x8192xf16>, tensor<8192x256xf16>)
          outs(%sc : tensor<128x256xf32>) -> tensor<128x256xf32>
      scf.forall.in_parallel {
        tensor.parallel_insert_slice %mm into %arg5[%arg3, %arg4] [128, 256] [1, 1]
            : tensor<128x256xf32> into tensor<2048x4096xf32>
      }
    }
    return %4 : tensor<2048x4096xf32>
  }
}
"""

# the global memrefs; the B indexing map (d1, d2) marks it as transposed.
VECTOR_CONTRACT = """
#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d1, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
module {
  func.func @main(%arg0: memref<4096x8192xbf16>,
                  %arg2: memref<1024x8192xbf16>) -> vector<256x256xf32> {
    %pad = arith.constant 0.0 : bf16
    %cst = arith.constant dense<0.0> : vector<256x256xf32>
    %c0 = arith.constant 0 : index
    %a = vector.transfer_read %arg2[%c0, %c0], %pad {in_bounds = [true, true]}
        : memref<1024x8192xbf16>, vector<256x16xbf16>
    %b = vector.transfer_read %arg0[%c0, %c0], %pad {in_bounds = [true, true]}
        : memref<4096x8192xbf16>, vector<256x16xbf16>
    %c = vector.contract {indexing_maps = [#map, #map1, #map2],
        iterator_types = ["parallel", "parallel", "reduction"],
        kind = #vector.kind<add>} %a, %b, %cst
        : vector<256x16xbf16>, vector<256x16xbf16> into vector<256x256xf32>
    return %c : vector<256x256xf32>
  }
}
"""

# A batch/sequence pair is flattened into M before vectorization, then a
# leading unit dimension is removed with vector.shape_cast. The source memref
# shape therefore has one more dimension than the contraction indexing map.
VECTOR_CONTRACT_COLLAPSED_M = """
#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d1, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
module {
  func.func @main(%a: memref<4x512x2048xbf16>,
                  %b: memref<2048x2048xbf16>) -> vector<256x256xf32> {
    %pad = arith.constant 0.0 : bf16
    %cst = arith.constant dense<0.0> : vector<256x256xf32>
    %c0 = arith.constant 0 : index
    %batch = arith.constant 0 : index
    %seq = arith.constant 0 : index
    %k = arith.constant 0 : index
    %av = vector.transfer_read %a[%batch, %seq, %k], %pad
        {in_bounds = [true, true, true]}
        : memref<4x512x2048xbf16>, vector<1x256x16xbf16>
    %a2 = vector.shape_cast %av
        : vector<1x256x16xbf16> to vector<256x16xbf16>
    %bv = vector.transfer_read %b[%c0, %c0], %pad
        {in_bounds = [true, true]}
        : memref<2048x2048xbf16>, vector<256x16xbf16>
    %c = vector.contract {indexing_maps = [#map, #map1, #map2],
        iterator_types = ["parallel", "parallel", "reduction"],
        kind = #vector.kind<add>} %a2, %bv, %cst
        : vector<256x16xbf16>, vector<256x16xbf16> into vector<256x256xf32>
    return %c : vector<256x256xf32>
  }
}
"""

# A single sequence position is read across all batches. The dropped sequence
# dimension must not contribute to M.
VECTOR_CONTRACT_SLICED_M = """
#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d1, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
module {
  func.func @main(%a: memref<8x256x128xbf16>, %b: memref<512x128xbf16>,
                  %position: index) -> vector<8x256xf32> {
    %pad = arith.constant 0.0 : bf16
    %cst = arith.constant dense<0.0> : vector<8x256xf32>
    %c0 = arith.constant 0 : index
    %c255 = arith.constant 255 : index
    %av = vector.transfer_read %a[%c0, %c255, %c0], %pad
        {in_bounds = [true, true], permutation_map = #map}
        : memref<8x256x128xbf16>, vector<8x32xbf16>
    %bv = vector.transfer_read %b[%c0, %c0], %pad
        {in_bounds = [true, true]}
        : memref<512x128xbf16>, vector<256x32xbf16>
    %c = vector.contract {indexing_maps = [#map, #map1, #map2],
        iterator_types = ["parallel", "parallel", "reduction"],
        kind = #vector.kind<add>} %av, %bv, %cst
        : vector<8x32xbf16>, vector<256x32xbf16> into vector<8x256xf32>
    return %c : vector<8x256xf32>
  }
}
"""

VECTOR_CONTRACT_DYNAMIC_POSITION = VECTOR_CONTRACT_SLICED_M.replace(
    "%a[%c0, %c255, %c0]", "%a[%c0, %position, %c0]"
)

# xegpu.dpas at the xegpu level: operands trace back to create_nd_tdesc of the
# global memrefs; the B operand goes through a vector.transpose.
XEGPU_DPAS = """
module {
  func.func @main(%arg0: memref<4096x8192xbf16>,
                  %arg1: memref<1024x8192xbf16>) -> vector<256x256xf32> {
    %cst = arith.constant dense<0.0> : vector<256x256xf32>
    %c0 = arith.constant 0 : index
    %ta = xegpu.create_nd_tdesc %arg1 : memref<1024x8192xbf16>
        -> !xegpu.tensor_desc<256x16xbf16, #xegpu.block_tdesc_attr<boundary_check = false>>
    %tb = xegpu.create_nd_tdesc %arg0 : memref<4096x8192xbf16>
        -> !xegpu.tensor_desc<256x16xbf16, #xegpu.block_tdesc_attr<boundary_check = false>>
    %a = xegpu.load_nd %ta[%c0, %c0]
        : !xegpu.tensor_desc<256x16xbf16, #xegpu.block_tdesc_attr<boundary_check = false>>
        -> vector<256x16xbf16>
    %b = xegpu.load_nd %tb[%c0, %c0]
        : !xegpu.tensor_desc<256x16xbf16, #xegpu.block_tdesc_attr<boundary_check = false>>
        -> vector<256x16xbf16>
    %bt = vector.transpose %b, [1, 0] : vector<256x16xbf16> to vector<16x256xbf16>
    %d = xegpu.dpas %a, %bt, %cst
        : vector<256x16xbf16>, vector<16x256xbf16>, vector<256x256xf32>
        -> vector<256x256xf32>
    return %d : vector<256x256xf32>
  }
}
"""

# Rank-preserving subviews may retain the batch/sequence dimensions even
# though their descriptor and DPAS operand are two-dimensional.
XEGPU_DPAS_COLLAPSED_M = XEGPU_DPAS.replace(
    "memref<1024x8192xbf16>", "memref<4x256x8192xbf16>"
).replace(
    "    %ta = xegpu.create_nd_tdesc %arg1 : memref<4x256x8192xbf16>",
    "    %view = memref.subview %arg1[0,0,0] [1,256,8192] [1,1,1] "
    ": memref<4x256x8192xbf16> to memref<256x8192xbf16, strided<[8192,1]>>\n"
    "    %ta = xegpu.create_nd_tdesc %view "
    ": memref<256x8192xbf16, strided<[8192,1]>>",
)

XEGPU_DPAS_SLICED_M = """
module {
  func.func @main(%a: memref<8x256x128xbf16>,
                  %b: memref<512x128xbf16>) -> vector<8x256xf32> {
    %cst = arith.constant dense<0.0> : vector<8x256xf32>
    %c0 = arith.constant 0 : index
    %view = memref.subview %a[0, 255, 0] [8, 1, 128] [1, 1, 1]
      : memref<8x256x128xbf16>
      to memref<8x128xbf16, strided<[32768, 1], offset: 32640>>
    %ta = xegpu.create_nd_tdesc %view
      : memref<8x128xbf16, strided<[32768, 1], offset: 32640>>
      -> !xegpu.tensor_desc<8x32xbf16, #xegpu.block_tdesc_attr<boundary_check = false>>
    %tb = xegpu.create_nd_tdesc %b : memref<512x128xbf16>
      -> !xegpu.tensor_desc<256x32xbf16, #xegpu.block_tdesc_attr<boundary_check = false>>
    %av = xegpu.load_nd %ta[%c0, %c0]
      : !xegpu.tensor_desc<8x32xbf16, #xegpu.block_tdesc_attr<boundary_check = false>>
      -> vector<8x32xbf16>
    %bv = xegpu.load_nd %tb[%c0, %c0]
      : !xegpu.tensor_desc<256x32xbf16, #xegpu.block_tdesc_attr<boundary_check = false>>
      -> vector<256x32xbf16>
    %bt = vector.transpose %bv, [1, 0] : vector<256x32xbf16> to vector<32x256xbf16>
    %d = xegpu.dpas %av, %bt, %cst
      : vector<8x32xbf16>, vector<32x256xbf16>, vector<8x256xf32>
      -> vector<8x256xf32>
    return %d : vector<8x256xf32>
  }
}
"""

XEGPU_DPAS_DYNAMIC_POSITION = (
    XEGPU_DPAS_SLICED_M.replace(
        "%b: memref<512x128xbf16>)", "%b: memref<512x128xbf16>, %position: index)"
    )
    .replace("%a[0, 255, 0]", "%a[0, %position, 0]")
    .replace("offset: 32640", "offset: ?")
)

GENERIC_BROADCAST_CONTRACTION = """
module {
  func.func @payload(%a: tensor<8x64xf32>, %weight: tensor<512x64xf32>,
                     %out: tensor<8x512xf32>) -> tensor<8x512xf32> {
    %bt = tensor.empty() : tensor<64x512xf32>
    %t = linalg.transpose ins(%weight : tensor<512x64xf32>)
        outs(%bt : tensor<64x512xf32>) permutation = [1, 0]
    %empty = tensor.empty() : tensor<8x64x512xf32>
    %b = linalg.generic {
      indexing_maps = [affine_map<(m,k,n)->(k,n)>, affine_map<(m,k,n)->(m,k,n)>],
      iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%t : tensor<64x512xf32>) outs(%empty : tensor<8x64x512xf32>) {
    ^bb0(%x: f32, %o: f32):
      linalg.yield %x : f32
    } -> tensor<8x64x512xf32>
    %c = linalg.generic {
      indexing_maps = [affine_map<(m,n,k)->(m,k)>,
                       affine_map<(m,n,k)->(m,k,n)>,
                       affine_map<(m,n,k)->(m,n)>],
      iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%a, %b : tensor<8x64xf32>, tensor<8x64x512xf32>)
      outs(%out : tensor<8x512xf32>) {
    ^bb0(%x: f32, %y: f32, %acc: f32):
      %p = arith.mulf %x, %y : f32
      %sum = arith.addf %acc, %p : f32
      linalg.yield %sum : f32
    } -> tensor<8x512xf32>
    return %c : tensor<8x512xf32>
  }
}
"""

GENERIC_ROW_DEPENDENT_CONTRACTION = """
module {
  func.func @payload(%a: tensor<8x64xf32>, %b: tensor<8x64x512xf32>,
                     %out: tensor<8x512xf32>) -> tensor<8x512xf32> {
    %c = linalg.generic {
      indexing_maps = [affine_map<(m,n,k)->(m,k)>,
                       affine_map<(m,n,k)->(m,k,n)>,
                       affine_map<(m,n,k)->(m,n)>],
      iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%a, %b : tensor<8x64xf32>, tensor<8x64x512xf32>)
      outs(%out : tensor<8x512xf32>) {
    ^bb0(%x: f32, %y: f32, %acc: f32):
      %p = arith.mulf %x, %y : f32
      %sum = arith.addf %acc, %p : f32
      linalg.yield %sum : f32
    } -> tensor<8x512xf32>
    return %c : tensor<8x512xf32>
  }
}
"""


def find_op(op: ir.Operation, name: str):
    """First op named `name` in `op`'s nested regions, or None."""
    for region in op.regions:
        for block in region.blocks:
            for child in block.operations:
                if child.operation.name == name:
                    return child
                found = find_op(child.operation, name)
                if found is not None:
                    return found
    return None


def run(name: str, payload_text: str, anchor_name: str):
    print("Test:", name, flush=True)
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        module = ir.Module.parse(payload_text)
        anchor = find_op(module.operation, anchor_name)
        shape, transpose_a, transpose_b = analyze_matmul_op(anchor)
        print(
            f"shape={shape} transpose_a={transpose_a} transpose_b={transpose_b}",
            flush=True,
        )


# CHECK-LABEL: Test: linalg_matmul_global
# CHECK: shape=(2048, 4096, 8192) transpose_a=False transpose_b=True
run("linalg_matmul_global", MATMUL_GLOBAL, "linalg.matmul")

# CHECK-LABEL: Test: linalg_matmul
# CHECK: shape=(2048, 4096, 8192) transpose_a=False transpose_b=True
run("linalg_matmul", MATMUL_WG_TILED, "linalg.matmul")

# CHECK-LABEL: Test: linalg_matmul_transpose_first
# CHECK: shape=(2048, 4096, 8192) transpose_a=False transpose_b=True
run("linalg_matmul_transpose_first", MATMUL_WG_TILED_TRANSPOSE_FIRST, "linalg.matmul")

# CHECK-LABEL: Test: generic_broadcast_contraction
# CHECK: shape=(8, 512, 64) transpose_a=False transpose_b=True
print("Test: generic_broadcast_contraction", flush=True)
with ir.Context(), ir.Location.unknown():
    lh_dialects.register_and_load()
    module = ir.Module.parse(GENERIC_BROADCAST_CONTRACTION)
    generic = list(module.body.operations[0].body.blocks[0].operations)[-2]
    shape, transpose_a, transpose_b = analyze_matmul_op(generic)
    print(f"shape={shape} transpose_a={transpose_a} transpose_b={transpose_b}")

# CHECK-LABEL: Test: unsupported_generic_weights
# CHECK: generic GEMM B operand must be a broadcast 2D weight
# CHECK-NEXT: generic GEMM B operand must be a broadcast 2D weight
print("Test: unsupported_generic_weights", flush=True)
non_identity_broadcast = GENERIC_BROADCAST_CONTRACTION.replace(
    "linalg.yield %x : f32",
    "%neg = arith.negf %x : f32\n      linalg.yield %neg : f32",
)
for source in (GENERIC_ROW_DEPENDENT_CONTRACTION, non_identity_broadcast):
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        module = ir.Module.parse(source)
        generic = list(module.body.operations[0].body.blocks[0].operations)[-2]
        try:
            analyze_matmul_op(generic)
        except ValueError as error:
            print(error)
        else:
            raise AssertionError("expected unsupported weights to be rejected")

# CHECK-LABEL: Test: vector_contract
# CHECK: shape=(1024, 4096, 8192) transpose_a=False transpose_b=True
run("vector_contract", VECTOR_CONTRACT, "vector.contract")

# CHECK-LABEL: Test: vector_contract_collapsed_m
# CHECK: shape=(2048, 2048, 2048) transpose_a=False transpose_b=True
run("vector_contract_collapsed_m", VECTOR_CONTRACT_COLLAPSED_M, "vector.contract")

# CHECK-LABEL: Test: vector_contract_sliced_m
# CHECK: shape=(8, 512, 128) transpose_a=False transpose_b=True
run("vector_contract_sliced_m", VECTOR_CONTRACT_SLICED_M, "vector.contract")

# CHECK-LABEL: Test: vector_contract_dynamic_position
# CHECK: shape=(2048, 512, 128) transpose_a=False transpose_b=True
run(
    "vector_contract_dynamic_position",
    VECTOR_CONTRACT_DYNAMIC_POSITION,
    "vector.contract",
)

# CHECK-LABEL: Test: xegpu_dpas
# CHECK: shape=(1024, 4096, 8192) transpose_a=False transpose_b=True
run("xegpu_dpas", XEGPU_DPAS, "xegpu.dpas")

# CHECK-LABEL: Test: xegpu_dpas_collapsed_m
# CHECK: shape=(1024, 4096, 8192) transpose_a=False transpose_b=True
run("xegpu_dpas_collapsed_m", XEGPU_DPAS_COLLAPSED_M, "xegpu.dpas")

# CHECK-LABEL: Test: xegpu_dpas_sliced_m
# CHECK: shape=(8, 512, 128) transpose_a=False transpose_b=True
run("xegpu_dpas_sliced_m", XEGPU_DPAS_SLICED_M, "xegpu.dpas")

# CHECK-LABEL: Test: xegpu_dpas_dynamic_position
# CHECK: shape=(2048, 512, 128) transpose_a=False transpose_b=True
run("xegpu_dpas_dynamic_position", XEGPU_DPAS_DYNAMIC_POSITION, "xegpu.dpas")
