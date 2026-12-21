# RUN: %PYTHON %s | FileCheck %s

"""Tests for `transform_ext.split_dependent_reductions`, the parallel version of
`fuse_dependent_reduction_ops`.

  1. Attention: split R1 (max), E (exp) and both R2s (sum, P@V) into an
     `scf.forall` over chunks plus a merge, then run the sequential online
     fusion inside each chunk (flash-decoding). Structure and CPU numerics.
  2. Softmax, where E has another user (the divide): numerics.
  3. Rejections: a chunk count that does not divide the extent and a
     non-separable E.
"""

import re

import numpy as np
from mlir import ir
from mlir.dialects import transform
from mlir.dialects.transform import structured
from mlir.passmanager import PassManager

import lighthouse.dialects as lh_dialects
from lighthouse import transform as lh_transform
from lighthouse.dialects.transform import transform_ext
from lighthouse.execution.runner import Runner
from lighthouse.schedule.builders import schedule_boilerplate
from test_dependent_reduction_legality import ATTENTION, SOFTMAX

ANY = transform.AnyOpType.get


def compile_payload(source, schedule=None):
    """Give the fixture an output buffer, apply `schedule`, lower to the CPU."""
    result = re.search(r"return (%\w+) : tensor<([^>]+)>", source)
    value, shape = result.groups()
    source = re.sub(
        r"\)\s*-> tensor<" + shape + r"> \{",
        f", %dest: memref<{shape}>) {{",
        source,
        count=1,
    ).replace(
        result.group(),
        f"bufferization.materialize_in_destination {value} in restrict writable "
        f"%dest : (tensor<{shape}>, memref<{shape}>) -> ()\n  return",
    )
    module = ir.Module.parse(source)
    if schedule is not None:
        schedule.body.operations[0].apply(module.operation)
    assert module.operation.verify()
    PassManager.parse(
        "builtin.module(scf-forall-to-for,empty-tensor-to-alloc-tensor,"
        "one-shot-bufferize{bufferize-function-boundaries "
        "allow-return-allocs-from-loops "
        "function-boundary-type-conversion=identity-layout-map},"
        "buffer-deallocation-pipeline,convert-linalg-to-loops,"
        "expand-strided-metadata,lower-affine,"
        "convert-scf-to-cf,convert-math-to-llvm)"
    ).run(module.operation)
    name = re.search(r"func.func @(\w+)", source).group(1)
    Runner.make_function_callable(module, name)
    PassManager.parse(
        "builtin.module(finalize-memref-to-llvm,convert-to-llvm,"
        "reconcile-unrealized-casts)"
    ).run(module.operation)
    return Runner(module), name


def exp_generic(target):
    exp = transform_ext.extract_handle(lh_transform.match_op(target, "math.exp"), -1)
    return transform.get_parent_op(ANY(), exp, op_name="linalg.generic")


def attention_schedule(num_chunks, tile_size=None):
    """Split into chunks; with `tile_size`, fuse each chunk into an online loop."""
    with schedule_boilerplate() as (sched, seq):
        generics = lh_transform.match_op(seq.bodyTarget, "linalg.generic")
        reductions = transform_ext.filter_reduction_ops(generics)
        r1, r2a, r2b = transform.split_handle([ANY()] * 3, reductions)
        r2s = transform.merge_handles([r2a, r2b])
        forall, c_r1, c_e, c_r2s, _merge = transform_ext.split_dependent_reductions(
            r1, exp_generic(seq.bodyTarget), r2s, num_chunks
        )
        transform.annotate(forall, "split_reduction_forall")
        if tile_size is not None:
            c_r2a, c_r2b = transform.split_handle([ANY()] * 2, c_r2s)
            _, loop = structured.TileUsingForOp(c_r1, sizes=[0, tile_size]).results
            transform.annotate(loop, transform_ext.REDUCTION_LOOP_ATTR_NAME)
            loop = transform_ext.fuse_dependent_reduction_ops(c_e, c_r2a, loop)
            loop = transform_ext.fuse_dependent_reduction_ops(
                exp_generic(forall), c_r2b, loop
            )
            transform.annotate(loop, "flash_decoding_loop")
        transform.yield_([])
    return sched


def softmax_schedule(num_chunks):
    with schedule_boilerplate() as (sched, seq):
        generics = lh_transform.match_op(seq.bodyTarget, "linalg.generic")
        r1, e, r2, _divide = transform.split_handle([ANY()] * 4, generics)
        transform_ext.split_dependent_reductions(r1, e, r2, num_chunks)
        transform.yield_([])
    return sched


def small(source):
    return source.replace("64", "4").replace("512", "8").replace("128", "3")


def softmax_rows(x):
    with np.errstate(invalid="ignore"):
        p = np.exp(x - x.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)


rng = np.random.RandomState(0)
X = (rng.randn(4, 8) * 4).astype(np.float32)
X[1, :5] = -np.inf  # the first chunks of row 1 are empty
X[2, 0] = 1000  # one chunk dominates
V = rng.randn(8, 3).astype(np.float32)


def test_attention():
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        payload = ir.Module.parse(ATTENTION)
        schedule = attention_schedule(4, tile_size=32)
        schedule.body.operations[0].apply(payload.operation)
        assert payload.operation.verify()
        print(payload)

        expected = softmax_rows(X) @ V
        for num_chunks, tile_size in ((1, None), (2, None), (4, None), (8, None),
                                      (2, 2), (2, 4), (4, 1), (4, 2)):
            runner, name = compile_payload(
                small(ATTENTION), attention_schedule(num_chunks, tile_size)
            )
            output = np.empty_like(expected)
            runner.execute(name, [X, V, output])
            np.testing.assert_allclose(output, expected, rtol=3e-6, atol=1e-6)
    print("Split attention matches the reference")


if __name__ == "__main__":
    test_attention()

# Four chunks of 128 keys, each an online loop over 32-key tiles.
# CHECK-LABEL: func.func @attention
# CHECK:         %[[P:.+]]:3 = scf.forall (%[[C:.+]]) in (4) shared_outs({{.+}}) -> (tensor<4x64xf32>, tensor<4x64xf32>, tensor<4x64x128xf32>)
# CHECK:           %[[OFF:.+]] = arith.muli %[[C]], %{{.+}} : index
# CHECK:           scf.for %{{.+}} = %{{.+}} to %{{.+}} step %{{.+}} iter_args({{.+}}) -> (tensor<64xf32>, tensor<64xf32>, tensor<64x128xf32>)
# CHECK:           flash_decoding_loop
# CHECK:           scf.forall.in_parallel
# CHECK-COUNT-3:     tensor.parallel_insert_slice {{.+}}[%[[C]], 0{{.*}}] [1, 64{{.*}}] [1, 1{{.*}}]
# CHECK:         split_reduction_forall
# Merge: global max, then a guarded exp(m_c - m) factor and a weighted sum per R2.
# CHECK:         %[[M:.+]] = linalg.generic {{.+}} iterator_types = ["parallel", "reduction"]} ins(%[[P]]#0 : tensor<4x64xf32>)
# CHECK:           arith.maximumf
# CHECK:         linalg.generic {{.+}} ins(%[[M]], %[[P]]#0 : tensor<64xf32>, tensor<4x64xf32>)
# CHECK:           arith.cmpf oeq
# CHECK:           math.exp
# CHECK:           arith.select
# CHECK:         linalg.generic {{.+}} ins(%[[P]]#1, %{{.+}} : tensor<4x64xf32>, tensor<4x64xf32>)
# CHECK:         linalg.generic {{.+}} ins(%[[P]]#2, %{{.+}} : tensor<4x64x128xf32>, tensor<4x64xf32>)
# CHECK: Split attention matches the reference


def test_softmax():
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        expected = softmax_rows(X)
        for num_chunks in (1, 2, 4, 8):
            runner, name = compile_payload(small(SOFTMAX), softmax_schedule(num_chunks))
            output = np.empty_like(expected)
            runner.execute(name, [X, output])
            np.testing.assert_allclose(output, expected, rtol=3e-6, atol=1e-6)
    print("Split softmax matches the reference")


if __name__ == "__main__":
    test_softmax()

# CHECK: Split softmax matches the reference


def rejected(source, schedule) -> bool:
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        payload = ir.Module.parse(source)
        try:
            sched = schedule()  # bound to a local: it must outlive apply
            sched.body.operations[0].apply(payload.operation)
        except ValueError:
            return True
        return False


SQUARED = SOFTMAX.replace("%e = math.exp %d : f32", "%e = arith.mulf %d, %d : f32")
if __name__ == "__main__":
    print(
        "3 chunks of 512 rejected:", rejected(ATTENTION, lambda: attention_schedule(3))
    )
    print("(x - m)^2 rejected:", rejected(SQUARED, lambda: softmax_schedule(2)))

# CHECK: 3 chunks of 512 rejected: True
# CHECK: (x - m)^2 rejected: True
