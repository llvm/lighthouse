# RUN: %PYTHON %s | FileCheck %s

"""Compose the attention-algebra rewrites with `fuse_dependent_reduction_ops`.

  1. A1 (`fold_transpose_into_matmul`) on `Q @ transpose(K)`, then flash
     attention fusion of the scores: structure and CPU numerics.
  2. A3 (`exp_to_exp2`) applied *after* fusion to the fused E: CPU numerics.
  3. A3 applied *before* fusion: the separability analysis does not model
     `(x - m) * const`, so the fusion rejects the chain.
"""

import numpy as np
from mlir import ir
from mlir.dialects import transform
from mlir.dialects.transform import structured

import lighthouse.dialects as lh_dialects
from lighthouse import transform as lh_transform
from lighthouse.dialects.transform import transform_ext
from lighthouse.schedule.builders import schedule_boilerplate
from test_attention_mask_numerics import compile_payload
from test_dependent_reduction_legality import ATTENTION

# ATTENTION with its scores computed as `Q @ transpose(K)`.
QK_ATTENTION = ATTENTION.replace(
    "func.func @attention(%x: tensor<64x512xf32>, %v: tensor<512x128xf32>)",
    "func.func @qk_attention(%q: tensor<64x16xf32>, %k: tensor<512x16xf32>,"
    " %v: tensor<512x128xf32>)",
).replace(
    "  %p_init = tensor.empty() : tensor<64x512xf32>\n",
    """  %p_init = tensor.empty() : tensor<64x512xf32>
  %kt_init = tensor.empty() : tensor<16x512xf32>
  %kt = linalg.transpose ins(%k : tensor<512x16xf32>)
      outs(%kt_init : tensor<16x512xf32>) permutation = [1, 0]
  %s_fill = linalg.fill ins(%zero : f32) outs(%p_init : tensor<64x512xf32>)
      -> tensor<64x512xf32>
  %x = linalg.matmul ins(%q, %kt : tensor<64x16xf32>, tensor<16x512xf32>)
      outs(%s_fill : tensor<64x512xf32>) -> tensor<64x512xf32>
""",
)


def small(source: str) -> str:
    """Shrink the fixture to 4 rows, 8 keys, 3 value columns."""
    return source.replace("64", "4").replace("512", "8").replace("128", "3")


def fused_e(seq, exp_name: str):
    """The last generic containing `exp_name`: E, or its fused clone."""
    exp = transform_ext.extract_handle(
        lh_transform.match_op(seq.bodyTarget, exp_name), -1
    )
    return transform.get_parent_op(
        transform.AnyOpType.get(), exp, op_name="linalg.generic"
    )


def attention_schedule(tile_size, *, a1=False, a3_before=False, a3_after=False):
    anyop = transform.AnyOpType.get()
    with schedule_boilerplate() as (sched, seq):
        if a1:
            matmul = lh_transform.match_op(seq.bodyTarget, "linalg.matmul")
            transform_ext.fold_transpose_into_matmul(matmul)
        if a3_before:
            transform_ext.exp_to_exp2(fused_e(seq, "math.exp"))
        exp_name = "math.exp2" if a3_before else "math.exp"

        generics = lh_transform.match_op(seq.bodyTarget, "linalg.generic")
        reductions = transform_ext.filter_reduction_ops(generics)
        r1, r2a, r2b = transform.split_handle([anyop] * 3, reductions)
        _, loop = structured.TileUsingForOp(r1, sizes=[0, tile_size]).results
        transform.annotate(loop, transform_ext.REDUCTION_LOOP_ATTR_NAME)
        loop = transform_ext.fuse_dependent_reduction_ops(
            fused_e(seq, exp_name), r2a, loop
        )
        loop = transform_ext.fuse_dependent_reduction_ops(
            fused_e(seq, exp_name), r2b, loop
        )
        transform.annotate(loop, "flash_attention_loop")
        if a3_after:
            transform_ext.exp_to_exp2(fused_e(seq, "math.exp"))
        transform.yield_([])
    return sched


def reference(x, v):
    p = np.exp(x - x.max(axis=1, keepdims=True))
    return (p / p.sum(axis=1, keepdims=True)) @ v


rng = np.random.RandomState(0)
Q = rng.randn(4, 16).astype(np.float32)
K = rng.randn(8, 16).astype(np.float32)
V = rng.randn(8, 3).astype(np.float32)
X = (rng.randn(4, 8) * 4).astype(np.float32)
X[1, :5] = -np.inf  # a masked prefix exercises the -inf running max


def test_a1_then_fusion():
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        payload = ir.Module.parse(QK_ATTENTION)
        schedule = attention_schedule(32, a1=True)
        schedule.body.operations[0].apply(payload.operation)
        assert payload.operation.verify()
        print(payload)

        expected = reference(Q @ K.T, V)
        for tile_size in (1, 2, 4):
            runner, name = compile_payload(
                small(QK_ATTENTION), attention_schedule(tile_size, a1=True)
            )
            output = np.empty_like(expected)
            runner.execute(name, [Q, K, V, output])
            np.testing.assert_allclose(output, expected, rtol=3e-6, atol=1e-6)
    print("A1 then fusion matches the reference")


test_a1_then_fusion()

# CHECK-LABEL: func.func @qk_attention
# CHECK-SAME:      %[[K:[a-zA-Z0-9_]+]]: tensor<512x16xf32>
# CHECK-NOT:     linalg.transpose
# CHECK:         linalg.matmul indexing_maps = [#{{.+}}, #{{.+}}, #{{.+}}] ins(%{{.+}}, %[[K]] :
# CHECK-NOT:     linalg.transpose
# CHECK:         scf.for
# CHECK-SAME:        -> (tensor<64xf32>, tensor<64xf32>, tensor<64x128xf32>)
# CHECK:         flash_attention_loop
# CHECK: A1 then fusion matches the reference


def test_fusion_then_a3():
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        payload = ir.Module.parse(ATTENTION)
        schedule = attention_schedule(32, a3_after=True)
        schedule.body.operations[0].apply(payload.operation)
        assert payload.operation.verify()
        print(payload)

        expected = reference(X, V)
        for tile_size in (1, 2, 4):
            runner, name = compile_payload(
                small(ATTENTION), attention_schedule(tile_size, a3_after=True)
            )
            output = np.empty_like(expected)
            runner.execute(name, [X, V, output])
            np.testing.assert_allclose(output, expected, rtol=3e-6, atol=1e-6)
    print("Fusion then A3 matches the reference")


test_fusion_then_a3()

# CHECK-LABEL: func.func @attention
# CHECK:         scf.for
# CHECK:           arith.constant 1.44269502 : f32
# CHECK-NEXT:      arith.mulf
# CHECK-NEXT:      math.exp2
# CHECK:         flash_attention_loop
# CHECK: Fusion then A3 matches the reference


def test_a3_then_fusion_is_rejected():
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        payload = ir.Module.parse(ATTENTION)
        schedule = attention_schedule(32, a3_before=True)
        try:
            schedule.body.operations[0].apply(payload.operation)
        except ValueError:
            print("A3 before fusion: rejected")
        else:
            print("A3 before fusion: fused")


test_a3_then_fusion_is_rejected()

# exp2((x - m) * log2(e)) is separable, but the analysis does not propagate the
# additive form through a multiply by a constant. Apply A3 after fusion.
# CHECK: A3 before fusion: rejected
