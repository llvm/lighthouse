# RUN: %PYTHON %s | FileCheck %s

"""Subgraph tagging and per-subgraph workgroup tiling."""

import numpy as np
from mlir import ir
from mlir.dialects import transform
from mlir.passmanager import PassManager

import lighthouse.dialects as lh_dialects
import lighthouse.transform as lh_transform
from lighthouse.dialects.transform import transform_ext
from lighthouse.dialects.transform.transform_ext.utils import subgraph_analysis as sa
from lighthouse.dialects.transform.transform_ext.utils.subgraph_analysis import (
    SUBGRAPH_ANCHOR_ATTR_NAME,
    SUBGRAPH_ID_ATTR_NAME,
    SUBGRAPH_KIND_ATTR_NAME,
)
from lighthouse.execution.runner import Runner
from lighthouse.ingress.mlir_gen import (
    generate_gpu_matmul_payload,
    generate_gpu_mlp_payload,
)
from lighthouse.pipeline.helper import match
from lighthouse.schedule import schedule_boilerplate
from lighthouse.schedule.xegpu import cleanup_schedule
from lighthouse.schedule.xegpu.wg_tiling_schedule import apply_subgraph_tiling


# Two GEMMs share the accumulator fill. The first has a ReLU epilogue, the
# second feeds a token reshape + elementwise DAG fused into its epilogue.
SOURCE = """
#id2 = affine_map<(m,n)->(m,n)>
#id3 = affine_map<(b,s,d)->(b,s,d)>
func.func @payload(%x: tensor<256x128xf32>, %w1: tensor<128x256xf32>,
                   %w2: tensor<128x256xf32>, %r1: memref<256x256xf32>,
                   %r2: memref<4x64x256xf32>) {
  %zero = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<256x256xf32>
  %init = linalg.fill ins(%zero : f32) outs(%e : tensor<256x256xf32>) -> tensor<256x256xf32>
  %mm1 = linalg.matmul ins(%x, %w1 : tensor<256x128xf32>, tensor<128x256xf32>)
                       outs(%init : tensor<256x256xf32>) -> tensor<256x256xf32>
  %relu = linalg.generic {indexing_maps=[#id2,#id2],
      iterator_types=["parallel","parallel"]}
    ins(%mm1 : tensor<256x256xf32>) outs(%e : tensor<256x256xf32>) {
  ^bb0(%a: f32, %o: f32):
    %m = arith.maximumf %a, %zero : f32
    linalg.yield %m : f32
  } -> tensor<256x256xf32>
  %mm2 = linalg.matmul ins(%x, %w2 : tensor<256x128xf32>, tensor<128x256xf32>)
                       outs(%init : tensor<256x256xf32>) -> tensor<256x256xf32>
  %heads = tensor.expand_shape %mm2 [[0,1],[2]] output_shape [4,64,256]
    : tensor<256x256xf32> into tensor<4x64x256xf32>
  %e3 = tensor.empty() : tensor<4x64x256xf32>
  %neg = linalg.generic {indexing_maps=[#id3,#id3],
      iterator_types=["parallel","parallel","parallel"]}
    ins(%heads : tensor<4x64x256xf32>) outs(%e3 : tensor<4x64x256xf32>) {
  ^bb0(%a: f32, %o: f32):
    %n = arith.negf %a : f32
    linalg.yield %n : f32
  } -> tensor<4x64x256xf32>
  %sum = linalg.generic {indexing_maps=[#id3,#id3,#id3],
      iterator_types=["parallel","parallel","parallel"]}
    ins(%neg, %heads : tensor<4x64x256xf32>, tensor<4x64x256xf32>)
    outs(%e3 : tensor<4x64x256xf32>) {
  ^bb0(%a: f32, %b: f32, %o: f32):
    %s = arith.mulf %a, %b : f32
    linalg.yield %s : f32
  } -> tensor<4x64x256xf32>
  bufferization.materialize_in_destination %relu in restrict writable %r1
    : (tensor<256x256xf32>, memref<256x256xf32>) -> ()
  bufferization.materialize_in_destination %sum in restrict writable %r2
    : (tensor<4x64x256xf32>, memref<4x64x256xf32>) -> ()
  return
}
"""

REDUCTION = SOURCE.replace(
    "  return\n",
    """  %re = tensor.empty() : tensor<4x64xf32>
  %red = linalg.reduce ins(%sum : tensor<4x64x256xf32>)
    outs(%re : tensor<4x64xf32>) dimensions = [2]
    (%in: f32, %acc: f32) {
      %r = arith.addf %in, %acc : f32
      linalg.yield %r : f32
    }
  return
""",
)

NORMALIZED = SOURCE.replace(
    "  %mm1 = linalg.matmul",
    """  %ne = tensor.empty() : tensor<256x128xf32>
  %square = linalg.generic {indexing_maps=[#id2,#id2],
      iterator_types=["parallel","parallel"]}
    ins(%x : tensor<256x128xf32>) outs(%ne : tensor<256x128xf32>) {
  ^bb0(%a: f32, %o: f32):
    %v = arith.mulf %a, %a : f32
    linalg.yield %v : f32
  } -> tensor<256x128xf32>
  %se = tensor.empty() : tensor<256xf32>
  %si = linalg.fill ins(%zero : f32) outs(%se : tensor<256xf32>) -> tensor<256xf32>
  %norm_sum = linalg.generic {
      indexing_maps=[#id2,affine_map<(m,n)->(m)>],
      iterator_types=["parallel","reduction"]}
    ins(%square : tensor<256x128xf32>) outs(%si : tensor<256xf32>) {
  ^bb0(%a: f32, %acc: f32):
    %v = arith.addf %a, %acc : f32
    linalg.yield %v : f32
  } -> tensor<256xf32>
  %norm = linalg.generic {
      indexing_maps=[#id2,affine_map<(m,n)->(m)>,#id2],
      iterator_types=["parallel","parallel"]}
    ins(%x, %norm_sum : tensor<256x128xf32>, tensor<256xf32>)
    outs(%ne : tensor<256x128xf32>) {
  ^bb0(%a: f32, %s: f32, %o: f32):
    %scale = math.rsqrt %s : f32
    %v = arith.mulf %a, %scale : f32
    linalg.yield %v : f32
  } -> tensor<256x128xf32>
  %mm1 = linalg.matmul""",
).replace("ins(%x, %w", "ins(%norm, %w")

SOFTMAX = """
#id = affine_map<(m,n)->(m,n)>
#row = affine_map<(m,n)->(m)>
func.func @payload(%x: tensor<64x64xf32>, %out: memref<64x64xf32>) {
  %neg_inf = arith.constant 0xFF800000 : f32
  %zero = arith.constant 0.0 : f32
  %rows = tensor.empty() : tensor<64xf32>
  %full = tensor.empty() : tensor<64x64xf32>
  %max_init = linalg.fill ins(%neg_inf : f32) outs(%rows : tensor<64xf32>) -> tensor<64xf32>
  %max = linalg.generic {indexing_maps=[#id,#row], iterator_types=["parallel","reduction"]}
    ins(%x : tensor<64x64xf32>) outs(%max_init : tensor<64xf32>) {
  ^bb0(%a: f32, %acc: f32):
    %v = arith.maximumf %a, %acc : f32
    linalg.yield %v : f32
  } -> tensor<64xf32>
  %exp = linalg.generic {indexing_maps=[#id,#row,#id], iterator_types=["parallel","parallel"]}
    ins(%x, %max : tensor<64x64xf32>, tensor<64xf32>) outs(%full : tensor<64x64xf32>) {
  ^bb0(%a: f32, %m: f32, %o: f32):
    %v = arith.subf %a, %m : f32
    %e = math.exp %v : f32
    linalg.yield %e : f32
  } -> tensor<64x64xf32>
  %sum_init = linalg.fill ins(%zero : f32) outs(%rows : tensor<64xf32>) -> tensor<64xf32>
  %sum = linalg.generic {indexing_maps=[#id,#row], iterator_types=["parallel","reduction"]}
    ins(%exp : tensor<64x64xf32>) outs(%sum_init : tensor<64xf32>) {
  ^bb0(%a: f32, %acc: f32):
    %v = arith.addf %a, %acc : f32
    linalg.yield %v : f32
  } -> tensor<64xf32>
  %result = linalg.generic {indexing_maps=[#id,#row,#id], iterator_types=["parallel","parallel"]}
    ins(%exp, %sum : tensor<64x64xf32>, tensor<64xf32>) outs(%full : tensor<64x64xf32>) {
  ^bb0(%a: f32, %s: f32, %o: f32):
    %v = arith.divf %a, %s : f32
    linalg.yield %v : f32
  } -> tensor<64x64xf32>
  bufferization.materialize_in_destination %result in restrict writable %out
    : (tensor<64x64xf32>, memref<64x64xf32>) -> ()
  return
}
"""


def operations(module, prefix):
    found = []

    def visit(op):
        if op.name.startswith(prefix):
            found.append(op)
        return ir.WalkResult.ADVANCE

    module.operation.walk(visit)
    return found


def describe(op):
    attrs = op.attributes
    if SUBGRAPH_ID_ATTR_NAME not in attrs:
        return f"{op.name} untagged"
    kind = ir.StringAttr(attrs[SUBGRAPH_KIND_ATTR_NAME]).value
    id = ir.IntegerAttr(attrs[SUBGRAPH_ID_ATTR_NAME]).value
    anchor = " anchor" if SUBGRAPH_ANCHOR_ATTR_NAME in attrs else ""
    roles = [r for r in ("producer", "consumer") if f"test.{r}" in attrs]
    return f"{op.name} {kind} {id}{anchor}" + "".join(f" {r}" for r in roles)


def run(source, build):
    module = ir.Module.parse(source)
    with schedule_boilerplate() as (schedule, sequence):
        func = lh_transform.match_op(sequence.bodyTarget, "func.func").results[0]
        build(func)
        transform.yield_([])
    schedule.body.operations[0].apply(module.operation)
    assert module.operation.verify()
    return module


def tag_and_mark(func):
    func = transform_ext.prepare_subgraphs(func, kinds=["gemm", "elementwise"])
    transform_ext.tag_subgraphs(func, kinds=["gemm", "elementwise"])
    anchors = match(func, op_attrs={SUBGRAPH_ANCHOR_ATTR_NAME: ir.UnitAttr.get()})
    with lh_transform.foreach(anchors) as anchor:
        producers, consumers = transform_ext.get_subgraph_ops(anchor)
        transform.annotate(producers, "test.producer")
        transform.annotate(consumers, "test.consumer")
        transform.yield_()


def test_tagging():
    module = run(SOURCE, tag_and_mark)
    for op in operations(module, "linalg.") + operations(module, "tensor.expand"):
        if op.name != "linalg.yield":
            print(describe(op))


# CHECK-LABEL: test_tagging
# Preparation isolates the shared fill; tagging only assigns ownership.
# CHECK-NEXT: linalg.fill gemm 1 producer
# CHECK-NEXT: linalg.fill gemm 2 producer
# CHECK-NEXT: linalg.matmul gemm 1 producer
# CHECK-NEXT: linalg.generic gemm 1 anchor
# CHECK-NEXT: linalg.matmul gemm 2 anchor
# The token reshape and DAG are fused forward into the GEMM loop.
# CHECK-NEXT: linalg.generic gemm 2 consumer
# CHECK-NEXT: linalg.generic gemm 2 consumer
# CHECK-NEXT: tensor.expand_shape gemm 2 consumer


def test_phase_separation():
    kinds = ["attention", "reduction", "gemm", "elementwise"]
    shared_epilogue = (
        SOURCE.replace(
            "%r2: memref<4x64x256xf32>) {",
            "%r2: memref<4x64x256xf32>) -> tensor<4x64x256xf32> {",
        )
        .replace(
            "  %mm1 = linalg.matmul",
            """  %be = tensor.empty() : tensor<4x64x256xf32>
  %bias = linalg.fill ins(%zero : f32)
    outs(%be : tensor<4x64x256xf32>) -> tensor<4x64x256xf32>
  %mm1 = linalg.matmul""",
        )
        .replace(
            "indexing_maps=[#id3,#id3,#id3]",
            "indexing_maps=[#id3,#id3,#id3,#id3]",
        )
        .replace(
            "ins(%neg, %heads : tensor<4x64x256xf32>, tensor<4x64x256xf32>)",
            """ins(%neg, %heads, %bias : tensor<4x64x256xf32>,
        tensor<4x64x256xf32>, tensor<4x64x256xf32>)""",
        )
        .replace("%b: f32, %o: f32", "%b: f32, %bias_value: f32, %o: f32")
        .replace(
            "%s = arith.mulf %a, %b : f32",
            "%product = arith.mulf %a, %b : f32\n"
            "    %s = arith.addf %product, %bias_value : f32",
        )
        .replace("  return\n", "  return %bias : tensor<4x64x256xf32>\n")
    )
    for source in (SOURCE, NORMALIZED, shared_epilogue):
        module = ir.Module.parse(source)
        func = module.body.operations[0]
        block = func.body.blocks[0]
        before = str(module)
        original_ops = [op.operation for op in block.operations]
        original_operands = [tuple(op.operands) for op in original_ops]
        for matcher in sa.SUBGRAPH_MATCHERS.values():
            for op in original_ops:
                matcher(op, original_ops)
        assert str(module) == before
        assert [op.operation for op in block.operations] == original_ops
        assert [tuple(op.operands) for op in original_ops] == original_operands

        with schedule_boilerplate() as (schedule, sequence):
            target = lh_transform.match_op(sequence.bodyTarget, "func.func")
            transform_ext.prepare_subgraphs(target, kinds)
            transform.yield_([])
        schedule.body.operations[0].apply(module.operation)
        assert module.operation.verify()
        assert "transform_ext.subgraph_" not in str(module)
        if source == shared_epilogue:
            returned_bias = list(block.operations)[-1].operands[0]
            assert len(list(returned_bias.uses)) == 1, (
                "Epilogue-only producers must preserve their external users"
            )
        prepared = str(module)
        prepared_ops = [op.operation for op in block.operations]
        prepared_operands = [tuple(op.operands) for op in prepared_ops]
        schedule.body.operations[0].apply(module.operation)
        assert str(module) == prepared, "Preparation must be idempotent"

        assert not sa.tag_subgraphs(block, kinds)
        assert [op.operation for op in block.operations] == prepared_ops
        assert [tuple(op.operands) for op in prepared_ops] == prepared_operands
        tagged = str(module)
        assert not sa.tag_subgraphs(block, kinds)
        assert str(module) == tagged, "Tagging must be idempotent"
        sa.clear_tags(func)
        assert str(module) == prepared

    module = ir.Module.parse(SOURCE)
    before = str(module)
    assert sa.tag_subgraphs(module.body.operations[0].body.blocks[0], kinds)
    assert str(module) == before, "Missing isolation must not trigger cloning"
    print(
        "Matching is read-only; preparation is explicit; tagging only adds attributes"
    )


# CHECK-LABEL: test_phase_separation
# CHECK-NEXT: Matching is read-only; preparation is explicit; tagging only adds attributes


def test_untagged():
    try:
        run(
            REDUCTION, lambda f: transform_ext.tag_subgraphs(f, ["gemm", "elementwise"])
        )
    except Exception:
        print("Reduction left untagged: tagging failed")


# CHECK-LABEL: test_untagged
# CHECK-NEXT: Reduction left untagged: tagging failed


def tile(func):
    apply_subgraph_tiling(func, force_wg_tile=[128, 128], force_k_tile=32)


def test_tiling():
    module = run(SOURCE, apply_subgraph_tiling)
    loops = [op for op in operations(module, "scf.forall") if op.name == "scf.forall"]
    print(f"{len(loops)} workgroup loops")
    for loop in loops:
        names = sorted(
            {op.name for op in operations(loop, "linalg.")} - {"linalg.yield"}
        )
        print(", ".join(names))
    tagged = [
        o for o in operations(module, "") if SUBGRAPH_ID_ATTR_NAME in o.attributes
    ]
    assert not tagged, "subgraph tags must be cleared"


# CHECK-LABEL: test_tiling
# CHECK-NEXT: 2 workgroup loops
# CHECK-NEXT: linalg.fill, linalg.generic, linalg.matmul
# CHECK-NEXT: linalg.fill, linalg.generic, linalg.matmul


def test_numerics(source=SOURCE):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(256, 128)).astype(np.float32)
    w1 = rng.normal(size=(128, 256)).astype(np.float32)
    w2 = rng.normal(size=(128, 256)).astype(np.float32)
    normalized = (
        x if source == SOURCE else x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True))
    )
    heads = (normalized @ w2).reshape(4, 64, 256)
    expected = [np.maximum(normalized @ w1, 0), -heads * heads]
    module = run(source, apply_subgraph_tiling)
    PassManager.parse(
        "builtin.module(empty-tensor-to-alloc-tensor,"
        "one-shot-bufferize{bufferize-function-boundaries "
        "function-boundary-type-conversion=identity-layout-map},"
        "scf-forall-to-for,buffer-deallocation-pipeline,"
        "convert-linalg-to-loops,expand-strided-metadata,lower-affine,"
        "convert-scf-to-cf,convert-math-to-llvm)"
    ).run(module.operation)
    Runner.make_function_callable(module, "payload")
    PassManager.parse(
        "builtin.module(finalize-memref-to-llvm,convert-to-llvm,"
        "reconcile-unrealized-casts)"
    ).run(module.operation)
    outputs = [np.empty_like(e) for e in expected]
    Runner(module).execute("payload", [x, w1, w2, *outputs])
    for output, reference in zip(outputs, expected):
        np.testing.assert_allclose(output, reference, rtol=1e-5, atol=1e-5)
    print("Tiled subgraphs match NumPy")


# CHECK-LABEL: test_numerics
# CHECK-NEXT: Tiled subgraphs match NumPy


def test_converging_elementwise_branches():
    source = """
#id = affine_map<(i,j)->(i,j)>
func.func @payload(%x: tensor<512x512xf32>, %out: memref<512x512xf32>) {
  %empty = tensor.empty() : tensor<512x512xf32>
  %positive = linalg.generic {indexing_maps=[#id,#id],
      iterator_types=["parallel","parallel"]}
    ins(%x : tensor<512x512xf32>) outs(%empty : tensor<512x512xf32>) {
  ^bb0(%a: f32, %o: f32):
    %zero = arith.constant 0.0 : f32
    %v = arith.maximumf %a, %zero : f32
    linalg.yield %v : f32
  } -> tensor<512x512xf32>
  %negative = linalg.generic {indexing_maps=[#id,#id],
      iterator_types=["parallel","parallel"]}
    ins(%x : tensor<512x512xf32>) outs(%empty : tensor<512x512xf32>) {
  ^bb0(%a: f32, %o: f32):
    %zero = arith.constant 0.0 : f32
    %slope = arith.constant 0.01 : f32
    %v = arith.minimumf %a, %zero : f32
    %scaled = arith.mulf %v, %slope : f32
    linalg.yield %scaled : f32
  } -> tensor<512x512xf32>
  %sum = linalg.generic {indexing_maps=[#id,#id,#id],
      iterator_types=["parallel","parallel"]}
    ins(%positive, %negative : tensor<512x512xf32>, tensor<512x512xf32>)
    outs(%empty : tensor<512x512xf32>) {
  ^bb0(%a: f32, %b: f32, %o: f32):
    %v = arith.addf %a, %b : f32
    linalg.yield %v : f32
  } -> tensor<512x512xf32>
  bufferization.materialize_in_destination %sum in restrict writable %out
    : (tensor<512x512xf32>, memref<512x512xf32>) -> ()
  return
}
"""
    module = run(source, apply_subgraph_tiling)
    loops = [op for op in operations(module, "scf.forall") if op.name == "scf.forall"]
    assert len(loops) == 1, str(module)
    PassManager.parse(
        "builtin.module(empty-tensor-to-alloc-tensor,"
        "one-shot-bufferize{bufferize-function-boundaries "
        "function-boundary-type-conversion=identity-layout-map},"
        "scf-forall-to-for,buffer-deallocation-pipeline,"
        "convert-linalg-to-loops,expand-strided-metadata,lower-affine,"
        "convert-scf-to-cf,convert-math-to-llvm)"
    ).run(module.operation)
    Runner.make_function_callable(module, "payload")
    PassManager.parse(
        "builtin.module(finalize-memref-to-llvm,convert-to-llvm,"
        "reconcile-unrealized-casts)"
    ).run(module.operation)
    x = np.random.default_rng(42).normal(size=(512, 512)).astype(np.float32)
    output = np.empty_like(x)
    Runner(module).execute("payload", [x, output])
    np.testing.assert_allclose(output, np.maximum(x, 0) + 0.01 * np.minimum(x, 0))
    print("Converging elementwise branches share a loop and match NumPy")


# CHECK-LABEL: test_converging_elementwise_branches
# CHECK-NEXT: Converging elementwise branches share a loop and match NumPy


def test_mixed_reduction():
    module = run(NORMALIZED, apply_subgraph_tiling)
    loops = [op for op in operations(module, "scf.forall") if op.name == "scf.forall"]
    assert len(loops) == 3, str(module)
    assert len(operations(loops[0], "math.rsqrt")) == 1
    assert not operations(loops[0], "linalg.matmul")
    for loop in loops[1:]:
        assert not operations(loop, "math.rsqrt"), (
            "normalization must not be recomputed"
        )
    assert len(operations(module, "linalg.matmul")) == 2
    test_numerics(NORMALIZED)
    print("Shared reduction is materialized once before both GEMM consumers")


# CHECK-LABEL: test_mixed_reduction
# CHECK-NEXT: Tiled subgraphs match NumPy
# CHECK-NEXT: Shared reduction is materialized once before both GEMM consumers


def test_softmax_reductions():
    module = run(
        SOFTMAX,
        lambda func: apply_subgraph_tiling(
            func,
            force_wg_tile=[32, 0],
            force_reduction_tile=[0, 16],
        ),
    )
    loops = [op for op in operations(module, "scf.forall") if op.name == "scf.forall"]
    assert len(loops) == 1
    assert (
        len([op for op in operations(loops[0], "scf.for") if op.name == "scf.for"]) == 3
    )
    assert "in (2)" in str(loops[0])
    assert str(loops[0]).count("step %c16") == 3
    PassManager.parse(
        "builtin.module(empty-tensor-to-alloc-tensor,"
        "one-shot-bufferize{bufferize-function-boundaries "
        "function-boundary-type-conversion=identity-layout-map},"
        "scf-forall-to-for,buffer-deallocation-pipeline,"
        "convert-linalg-to-loops,expand-strided-metadata,lower-affine,"
        "convert-scf-to-cf,convert-math-to-llvm)"
    ).run(module.operation)
    Runner.make_function_callable(module, "payload")
    PassManager.parse(
        "builtin.module(finalize-memref-to-llvm,convert-to-llvm,"
        "reconcile-unrealized-casts)"
    ).run(module.operation)
    x = np.random.default_rng(42).normal(size=(64, 64)).astype(np.float32)
    output = np.empty_like(x)
    Runner(module).execute("payload", [x, output])
    exp = np.exp(x - np.max(x, axis=1, keepdims=True))
    np.testing.assert_allclose(output, exp / exp.sum(axis=1, keepdims=True), rtol=1e-5)
    print("Two reductions share one WG kernel and match NumPy")


# CHECK-LABEL: test_softmax_reductions
# CHECK-NEXT: Two reductions share one WG kernel and match NumPy


def test_shared_normalization_input():
    source = (
        NORMALIZED.replace(
            "%r2: memref<4x64x256xf32>)",
            "%r2: memref<4x64x256xf32>, %residual_out: memref<256x128xf32>)",
        )
        .replace(
            "  %ne = tensor.empty()",
            """  %residual_empty = tensor.empty() : tensor<256x128xf32>
  %residual = linalg.generic {indexing_maps=[#id2,#id2,#id2],
      iterator_types=["parallel","parallel"]}
    ins(%x, %x : tensor<256x128xf32>, tensor<256x128xf32>)
    outs(%residual_empty : tensor<256x128xf32>) {
  ^bb0(%a: f32, %b: f32, %o: f32):
    %sum = arith.addf %a, %b : f32
    linalg.yield %sum : f32
  } -> tensor<256x128xf32>
  bufferization.materialize_in_destination %residual in restrict writable %residual_out
    : (tensor<256x128xf32>, memref<256x128xf32>) -> ()
  %ne = tensor.empty()""",
        )
        .replace(
            "ins(%x : tensor<256x128xf32>)", "ins(%residual : tensor<256x128xf32>)"
        )
        .replace("ins(%x, %norm_sum", "ins(%residual, %norm_sum")
    )
    module = run(
        source,
        lambda func: transform_ext.tag_subgraphs(
            transform_ext.prepare_subgraphs(func, ["reduction", "gemm", "elementwise"]),
            ["reduction", "gemm", "elementwise"],
        ),
    )
    add = operations(module, "arith.addf")[0]
    assert (
        ir.StringAttr(add.parent.attributes[SUBGRAPH_KIND_ATTR_NAME]).value
        == "elementwise"
    )
    module = run(source, apply_subgraph_tiling)
    loops = [op for op in operations(module, "scf.forall") if op.name == "scf.forall"]
    assert len(loops) == 4, str(module)
    normalization = next(loop for loop in loops if operations(loop, "math.rsqrt"))
    assert len(operations(normalization, "arith.addf")) == 1
    assert len(operations(module, "arith.addf")) == 4  # Residual, reduction, two GEMMs.
    print("Shared residual stays outside normalization during partitioning and tiling")


# CHECK-LABEL: test_shared_normalization_input
# CHECK-NEXT: Shared residual stays outside normalization during partitioning and tiling


def test_late_bias_relu_setup():
    rng = np.random.default_rng(42)
    a = rng.integers(-3, 4, size=(256, 64)).astype(np.float32)
    b = rng.integers(-3, 4, size=(64, 256)).astype(np.float32)
    bias = rng.integers(-3, 4, size=256).astype(np.float32)
    initial = rng.integers(-3, 4, size=(256, 256)).astype(np.float32)
    for accumulate in (False, True):
        module = generate_gpu_matmul_payload(
            func_name="payload",
            M=256,
            N=256,
            K=64,
            ab_type=ir.F32Type.get(),
            c_type=ir.F32Type.get(),
            transpose_a=False,
            transpose_b=False,
            has_bias=True,
            has_relu=True,
            accumulate_c=accumulate,
        )
        cleanup = cleanup_schedule()
        cleanup.body.operations[0].apply(module.operation)
        module = run(str(module), tile)
        (loop,) = [
            op for op in operations(module, "scf.forall") if op.name == "scf.forall"
        ]
        (matmul,) = operations(module, "linalg.matmul")
        (relu,) = operations(module, "arith.maximumf")
        assert matmul.parent.name == "scf.for"
        assert relu.parent.parent == loop
        assert len(operations(module, "linalg.fill")) == len(
            operations(loop, "linalg.fill")
        ), "All fills, including shared accumulator/ReLU zeros, must fuse into the WG"
        PassManager.parse(
            "builtin.module(empty-tensor-to-alloc-tensor,"
            "one-shot-bufferize{bufferize-function-boundaries "
            "function-boundary-type-conversion=identity-layout-map},"
            "scf-forall-to-for,buffer-deallocation-pipeline,"
            "convert-linalg-to-loops,expand-strided-metadata,lower-affine,"
            "convert-scf-to-cf,convert-math-to-llvm)"
        ).run(module.operation)
        Runner.make_function_callable(module, "payload")
        PassManager.parse(
            "builtin.module(finalize-memref-to-llvm,convert-to-llvm,"
            "reconcile-unrealized-casts)"
        ).run(module.operation)
        output = initial.copy()
        Runner(module).execute("payload", [output, a, b, bias])
        expected = np.maximum(a @ b + (initial if accumulate else 0) + bias, 0)
        np.testing.assert_array_equal(output, expected)
    print("Late bias/ReLU setup fuses into one GEMM kernel and matches NumPy")


# CHECK-LABEL: test_late_bias_relu_setup
# CHECK-NEXT: Late bias/ReLU setup fuses into one GEMM kernel and matches NumPy


def test_truncated_accumulator():
    module = generate_gpu_matmul_payload(
        func_name="payload",
        M=256,
        N=256,
        K=64,
        ab_type=ir.F16Type.get(),
        c_type=ir.F32Type.get(),
        result_type=ir.F16Type.get(),
        transpose_a=False,
        transpose_b=True,
        has_bias=False,
        has_relu=False,
        accumulate_c=True,
    )
    cleanup = cleanup_schedule()
    cleanup.body.operations[0].apply(module.operation)
    module = run(str(module), tile)
    (wg,) = [op for op in operations(module, "scf.forall") if op.name == "scf.forall"]
    (k_loop,) = [op for op in operations(wg, "scf.for") if op.name == "scf.for"]
    initializer = k_loop.operands[3].owner
    assert initializer.name == "linalg.generic"
    assert initializer.parent == wg
    assert len(operations(initializer, "arith.extf")) == 1
    (matmul,) = operations(k_loop, "linalg.matmul")
    assert matmul.operands[1].owner.name == "linalg.transpose"
    assert matmul.operands[1].owner.parent == k_loop
    assert len(operations(wg, "arith.truncf")) == 1

    PassManager.parse(
        "builtin.module(empty-tensor-to-alloc-tensor,"
        "one-shot-bufferize{bufferize-function-boundaries "
        "function-boundary-type-conversion=identity-layout-map},"
        "scf-forall-to-for,buffer-deallocation-pipeline,"
        "convert-linalg-to-loops,expand-strided-metadata,lower-affine,"
        "convert-scf-to-cf,convert-math-to-llvm)"
    ).run(module.operation)
    Runner.make_function_callable(module, "payload")
    PassManager.parse(
        "builtin.module(finalize-memref-to-llvm,convert-to-llvm,"
        "reconcile-unrealized-casts)"
    ).run(module.operation)
    rng = np.random.default_rng(42)
    a = rng.integers(-2, 3, size=(256, 64)).astype(np.float16)
    b = rng.integers(-2, 3, size=(256, 64)).astype(np.float16)
    output = rng.integers(-2, 3, size=(256, 256)).astype(np.float16)
    expected = (a.astype(np.float32) @ b.astype(np.float32).T + output).astype(
        np.float16
    )
    Runner(module).execute("payload", [output, a, b])
    np.testing.assert_array_equal(output, expected)
    print("Truncated GEMM initializes the accumulator once and matches NumPy")


# CHECK-LABEL: test_truncated_accumulator
# CHECK-NEXT: Truncated GEMM initializes the accumulator once and matches NumPy


def test_mlp_accumulators():
    rng = np.random.default_rng(19)
    for layers in (1, 3):
        x = rng.integers(-1, 2, size=(256, 256)).astype(np.float32)
        weights = [
            rng.integers(-1, 2, size=(256, 256)).astype(np.float32)
            for _ in range(layers)
        ]
        biases = [
            rng.integers(-1, 2, size=256).astype(np.float32) for _ in range(layers)
        ]
        initial = rng.integers(-3, 4, size=(256, 256)).astype(np.float32)
        for accumulate in (False, True):
            module = generate_gpu_mlp_payload(
                func_name="payload",
                batch_size=256,
                input_size=256,
                output_size=256,
                hidden_layer_sizes=[256] * (layers - 1),
                ab_type=ir.F32Type.get(),
                acc_type=ir.F32Type.get(),
                bias_type=ir.F32Type.get(),
                result_type=ir.F32Type.get(),
                transpose_a=False,
                transpose_b=False,
                has_bias=True,
                has_relu=True,
                accumulate_c=accumulate,
            )
            cleanup = cleanup_schedule()
            cleanup.body.operations[0].apply(module.operation)
            module = run(str(module), tile if layers == 1 else apply_subgraph_tiling)
            loops = [
                op for op in operations(module, "scf.forall") if op.name == "scf.forall"
            ]
            assert len(loops) == layers
            for i, loop in enumerate(loops):
                (matmul,) = operations(loop, "linalg.matmul")
                k_loop = matmul.parent
                assert k_loop.name == "scf.for"
                initializer = k_loop.operands[3].owner
                assert initializer.name == (
                    "tensor.extract_slice"
                    if accumulate and i == layers - 1
                    else "linalg.fill"
                )
            PassManager.parse(
                "builtin.module(empty-tensor-to-alloc-tensor,"
                "one-shot-bufferize{bufferize-function-boundaries "
                "function-boundary-type-conversion=identity-layout-map},"
                "scf-forall-to-for,buffer-deallocation-pipeline,"
                "convert-linalg-to-loops,expand-strided-metadata,lower-affine,"
                "convert-scf-to-cf,convert-math-to-llvm)"
            ).run(module.operation)
            Runner.make_function_callable(module, "payload")
            PassManager.parse(
                "builtin.module(finalize-memref-to-llvm,convert-to-llvm,"
                "reconcile-unrealized-casts)"
            ).run(module.operation)
            output = initial.copy()
            Runner(module).execute("payload", [output, x, *weights, *biases])
            expected = x
            for i, (weight, bias) in enumerate(zip(weights, biases)):
                expected = expected @ weight
                if accumulate and i == layers - 1:
                    expected += initial
                expected += bias
                if i < layers - 1:
                    expected = np.maximum(expected, 0)
            np.testing.assert_array_equal(output, expected)
    print("MLP hidden accumulators start at zero; only the final output accumulates")


# CHECK-LABEL: test_mlp_accumulators
# CHECK-NEXT: MLP hidden accumulators start at zero; only the final output accumulates


def test_gemm_operand_casts():
    source = """
#id = affine_map<(m,n)->(m,n)>
func.func @payload(%a: tensor<256x64xf16>, %b: tensor<256x64xf16>)
    -> tensor<256x256xf16> {
  %zero = arith.constant 0.0 : f32
  %be = tensor.empty() : tensor<64x256xf16>
  %bt = linalg.transpose ins(%b : tensor<256x64xf16>)
    outs(%be : tensor<64x256xf16>) permutation = [1,0]
  %ae = tensor.empty() : tensor<256x64xf32>
  %af = linalg.generic {indexing_maps=[#id,#id],
      iterator_types=["parallel","parallel"]}
    ins(%a : tensor<256x64xf16>) outs(%ae : tensor<256x64xf32>) {
  ^bb0(%x: f16, %o: f32):
    %v = arith.extf %x : f16 to f32
    linalg.yield %v : f32
  } -> tensor<256x64xf32>
  %bfe = tensor.empty() : tensor<64x256xf32>
  %bf = linalg.generic {indexing_maps=[#id,#id],
      iterator_types=["parallel","parallel"]}
    ins(%bt : tensor<64x256xf16>) outs(%bfe : tensor<64x256xf32>) {
  ^bb0(%x: f16, %o: f32):
    %v = arith.extf %x : f16 to f32
    linalg.yield %v : f32
  } -> tensor<64x256xf32>
  %ce = tensor.empty() : tensor<256x256xf32>
  %init = linalg.fill ins(%zero : f32) outs(%ce : tensor<256x256xf32>)
    -> tensor<256x256xf32>
  %mm = linalg.matmul ins(%af, %bf : tensor<256x64xf32>, tensor<64x256xf32>)
    outs(%init : tensor<256x256xf32>) -> tensor<256x256xf32>
  %out = tensor.empty() : tensor<256x256xf16>
  %cast = linalg.generic {indexing_maps=[#id,#id],
      iterator_types=["parallel","parallel"]}
    ins(%mm : tensor<256x256xf32>) outs(%out : tensor<256x256xf16>) {
  ^bb0(%x: f32, %o: f16):
    %v = arith.truncf %x : f32 to f16
    linalg.yield %v : f16
  } -> tensor<256x256xf16>
  return %cast : tensor<256x256xf16>
}
"""
    module = run(source, tile)
    (wg_loop,) = [
        op for op in operations(module, "scf.forall") if op.name == "scf.forall"
    ]
    (matmul,) = operations(module, "linalg.matmul")
    k_loop = matmul.parent
    assert k_loop.name == "scf.for"
    assert k_loop.parent == wg_loop
    assert len(operations(k_loop, "arith.extf")) == 2
    (transpose,) = operations(module, "linalg.transpose")
    assert transpose.parent == k_loop
    assert list(transpose.results[0].type.shape) == [32, 128]
    (fill,) = operations(module, "linalg.fill")
    assert fill.parent == wg_loop
    assert k_loop.operands[3] == fill.results[0]
    (cast,) = operations(module, "arith.truncf")
    assert cast.parent.parent == wg_loop
    print("GEMM operand casts and transpose fuse into K; fill and epilogue stay out")


# CHECK-LABEL: test_gemm_operand_casts
# CHECK-NEXT: GEMM operand casts and transpose fuse into K; fill and epilogue stay out


def test_expanded_projection_cast():
    source = """
func.func @projection(%a: tensor<256x64xf32>, %b: tensor<64x256xf32>)
    -> tensor<2x128x4x64xf16> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<256x256xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<256x256xf32>)
    -> tensor<256x256xf32>
  %p = linalg.matmul ins(%a, %b : tensor<256x64xf32>, tensor<64x256xf32>)
    outs(%init : tensor<256x256xf32>) -> tensor<256x256xf32>
  %expanded = tensor.expand_shape %p [[0,1],[2,3]] output_shape [2,128,4,64]
    : tensor<256x256xf32> into tensor<2x128x4x64xf32>
  %out = tensor.empty() : tensor<2x128x4x64xf16>
  %cast = linalg.generic {
      indexing_maps = [affine_map<(a,b,c,d)->(a,b,c,d)>,
                       affine_map<(a,b,c,d)->(a,b,c,d)>],
      iterator_types = ["parallel","parallel","parallel","parallel"]}
    ins(%expanded : tensor<2x128x4x64xf32>) outs(%out : tensor<2x128x4x64xf16>) {
  ^bb0(%x: f32, %o: f16):
    %v = arith.truncf %x : f32 to f16
    linalg.yield %v : f16
  } -> tensor<2x128x4x64xf16>
  return %cast : tensor<2x128x4x64xf16>
}
"""
    unprepared = ir.Module.parse(source)
    before = str(unprepared)
    block = unprepared.body.operations[0].body.blocks[0]
    original_ops = [op.operation for op in block.operations]
    assert not sa.tag_subgraphs(block, ["gemm", "elementwise"])
    sa.clear_tags(unprepared)
    assert str(unprepared) == before
    assert [op.operation for op in block.operations] == original_ops
    (cast,) = operations(unprepared, "arith.truncf")
    assert list(cast.parent.results[0].type.shape) == [2, 128, 4, 64]
    module = run(
        source,
        lambda func: transform_ext.tag_subgraphs(
            transform_ext.prepare_subgraphs(func, ["gemm", "elementwise"]),
            ["gemm", "elementwise"],
        ),
    )
    (cast,) = operations(module, "arith.truncf")
    assert list(cast.parent.results[0].type.shape) == [256, 256]
    assert SUBGRAPH_ANCHOR_ATTR_NAME in cast.parent.attributes
    assert cast.parent.operands[0].owner.name == "linalg.matmul"
    module = run(source, tile)
    (loop,) = [op for op in operations(module, "scf.forall") if op.name == "scf.forall"]
    assert len(operations(loop, "arith.truncf")) == 1
    assert len(operations(loop, "linalg.matmul")) == 1
    assert list(loop.results[0].type.shape) == [256, 256]
    print("Expanded projection casts stay in the 2D GEMM epilogue")


# CHECK-LABEL: test_expanded_projection_cast
# CHECK-NEXT: Expanded projection casts stay in the 2D GEMM epilogue


def test_sliced_generic_contraction():
    source = """
func.func @projection(%hidden: tensor<8x128x64xbf16>,
                      %weight: tensor<512x64xbf16>,
                      %out: memref<8x1x512xbf16>) {
  %zero = arith.constant 0.0 : f32
  %slice = tensor.extract_slice %hidden[0, 127, 0] [8, 1, 64] [1, 1, 1]
      : tensor<8x128x64xbf16> to tensor<8x1x64xbf16>
  %a = tensor.collapse_shape %slice [[0, 1], [2]]
      : tensor<8x1x64xbf16> into tensor<8x64xbf16>
  %tw = tensor.empty() : tensor<64x512xbf16>
  %t = linalg.transpose ins(%weight : tensor<512x64xbf16>)
      outs(%tw : tensor<64x512xbf16>) permutation = [1, 0]
  %binit = tensor.empty() : tensor<8x64x512xbf16>
  %b = linalg.generic {
      indexing_maps = [affine_map<(m,k,n)->(k,n)>, affine_map<(m,k,n)->(m,k,n)>],
      iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%t : tensor<64x512xbf16>) outs(%binit : tensor<8x64x512xbf16>) {
  ^bb0(%x: bf16, %o: bf16):
    linalg.yield %x : bf16
  } -> tensor<8x64x512xbf16>
  %empty = tensor.empty() : tensor<8x512xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<8x512xf32>)
      -> tensor<8x512xf32>
  %contract = linalg.generic {
      indexing_maps = [affine_map<(m,n,k)->(m,k)>,
                       affine_map<(m,n,k)->(m,k,n)>,
                       affine_map<(m,n,k)->(m,n)>],
      iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%a, %b : tensor<8x64xbf16>, tensor<8x64x512xbf16>)
      outs(%init : tensor<8x512xf32>) {
  ^bb0(%x: bf16, %y: bf16, %acc: f32):
    %xf = arith.extf %x : bf16 to f32
    %yf = arith.extf %y : bf16 to f32
    %product = arith.mulf %xf, %yf : f32
    %sum = arith.addf %acc, %product : f32
    linalg.yield %sum : f32
  } -> tensor<8x512xf32>
  %outinit = tensor.empty() : tensor<8x512xbf16>
  %cast = linalg.generic {
      indexing_maps = [affine_map<(m,n)->(m,n)>, affine_map<(m,n)->(m,n)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%contract : tensor<8x512xf32>) outs(%outinit : tensor<8x512xbf16>) {
  ^bb0(%x: f32, %o: bf16):
    %v = arith.truncf %x : f32 to bf16
    linalg.yield %v : bf16
  } -> tensor<8x512xbf16>
  %expanded = tensor.expand_shape %cast [[0, 1], [2]] output_shape [8, 1, 512]
      : tensor<8x512xbf16> into tensor<8x1x512xbf16>
  bufferization.materialize_in_destination %expanded in restrict writable %out
      : (tensor<8x1x512xbf16>, memref<8x1x512xbf16>) -> ()
  return
}
"""
    module = run(
        source,
        lambda func: apply_subgraph_tiling(
            func, force_wg_tile=[8, 256], force_k_tile=32
        ),
    )
    (wg,) = [op for op in operations(module, "scf.forall") if op.name == "scf.forall"]
    (materialize,) = operations(module, "bufferization.materialize_in_destination")
    assert materialize.operands[0] == wg.results[0]
    (k_loop,) = [op for op in operations(wg, "scf.for") if op.name == "scf.for"]
    (contraction,) = operations(k_loop, "linalg.matmul")
    assert list(contraction.operands[0].type.shape) == [8, 32]
    assert list(contraction.operands[1].type.shape) == [32, 256]
    assert list(contraction.operands[2].type.shape) == [8, 256]
    assert len(operations(wg, "linalg.fill")) == 1
    assert not operations(k_loop, "linalg.fill")
    assert len(operations(wg, "arith.truncf")) == 1
    assert not any(
        list(op.results[0].type.shape) == [8, 32, 256]
        for op in operations(k_loop, "linalg.generic")
    )

    f32_source = (
        source.replace("bf16", "f32")
        .replace("    %xf = arith.extf %x : f32 to f32\n", "")
        .replace("    %yf = arith.extf %y : f32 to f32\n", "")
        .replace("arith.mulf %xf, %yf", "arith.mulf %x, %y")
        .replace("arith.truncf %x : f32 to f32", "arith.negf %x : f32")
    )
    module = run(
        f32_source,
        lambda func: apply_subgraph_tiling(
            func, force_wg_tile=[8, 256], force_k_tile=32
        ),
    )
    PassManager.parse(
        "builtin.module(empty-tensor-to-alloc-tensor,"
        "one-shot-bufferize{bufferize-function-boundaries "
        "function-boundary-type-conversion=identity-layout-map},"
        "scf-forall-to-for,buffer-deallocation-pipeline,"
        "convert-linalg-to-loops,expand-strided-metadata,lower-affine,"
        "convert-scf-to-cf,convert-math-to-llvm)"
    ).run(module.operation)
    Runner.make_function_callable(module, "projection")
    PassManager.parse(
        "builtin.module(finalize-memref-to-llvm,convert-to-llvm,"
        "reconcile-unrealized-casts)"
    ).run(module.operation)
    rng = np.random.default_rng(42)
    hidden = rng.normal(size=(8, 128, 64)).astype(np.float32)
    weight = rng.normal(size=(512, 64)).astype(np.float32)
    output = np.empty((8, 1, 512), dtype=np.float32)
    Runner(module).execute("projection", [hidden, weight, output])
    np.testing.assert_allclose(
        output[:, 0, :], -(hidden[:, -1, :] @ weight.T), rtol=1e-4, atol=1e-4
    )
    print("Sliced contraction becomes a 2D matmul and matches NumPy")


# CHECK-LABEL: test_sliced_generic_contraction
# CHECK-NEXT: Sliced contraction becomes a 2D matmul and matches NumPy


with ir.Context(), ir.Location.unknown():
    lh_dialects.register_and_load()
    for test in (
        test_tagging,
        test_phase_separation,
        test_untagged,
        test_tiling,
        test_numerics,
        test_converging_elementwise_branches,
        test_mixed_reduction,
        test_softmax_reductions,
        test_shared_normalization_input,
        test_late_bias_relu_setup,
        test_truncated_accumulator,
        test_mlp_accumulators,
        test_gemm_operand_casts,
        test_expanded_projection_cast,
        test_sliced_generic_contraction,
    ):
        print(test.__name__)
        test()
