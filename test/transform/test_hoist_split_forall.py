# RUN: %PYTHON %s | FileCheck %s

"""`hoist_split_forall`: split-K attention as two kernels.

Rows are tiled into a workgroup forall (as the xegpu pipeline does), the key
axis is split inside it, every chunk gets the online loop, and the chunk forall
is then hoisted: kernel 1 is a forall over (row tile, chunk) writing partials,
kernel 2 a forall over row tiles doing the merge. Checked structurally and
numerically on the CPU. Targets that are not a WG forall holding exactly one
chunk forall are rejected without changing the payload.
"""

import numpy as np
from mlir import ir
from mlir.dialects import scf, transform
from mlir.dialects.transform import structured

import lighthouse.dialects as lh_dialects
from lighthouse import transform as lh_transform
from lighthouse.dialects.transform import transform_ext
from lighthouse.schedule.builders import schedule_boilerplate
from lighthouse.schedule.xegpu.attention_fusion import transform_to_flash_attention
from test_rewrite_attention_row_mask import SCORE_MASKED, SCORE_UNMASKED, operations
from test_split_attention_schedule import EXPECTED, K, Q, V
from test_split_dependent_reductions import compile_payload

ANY = transform.AnyOpType.get


def schedule(num_chunks, tile, row_tile=2, unroll_merge=False):
    with schedule_boilerplate() as (sched, seq):
        func = lh_transform.match_op(seq.bodyTarget, "func.func")
        generics = lh_transform.match_op(func, "linalg.generic")
        leaf = transform_ext.extract_handle(generics, -1)
        producers = transform_ext.filter_by_name(
            transform_ext.trace_producers(leaf, scope=func, order="reverse-topological"),
            ["linalg.generic", "linalg.fill"],
        )
        _, wg = structured.TileUsingForallOp(leaf, tile_sizes=[row_tile, 0]).results
        _, wg = structured.structured_fuse_into_containing_op(
            ANY(), ANY(), producer_op=producers, containing_op=wg
        )
        lh_transform.cleanup(func)
        transform_to_flash_attention(
            ANY(), wg, [0, tile], num_chunks=num_chunks, unroll_merge=unroll_merge
        )
        partial, merge = transform_ext.hoist_split_forall(wg)
        transform.annotate(partial, "kernel_partials")
        transform.annotate(merge, "kernel_merge")
        lh_transform.cleanup(func)
        transform.yield_([])
    return sched


def unsplit_schedule(row_tile=2):
    """A WG forall with the online loop but no chunk forall, then the hoist."""
    with schedule_boilerplate() as (sched, seq):
        func = lh_transform.match_op(seq.bodyTarget, "func.func")
        generics = lh_transform.match_op(func, "linalg.generic")
        leaf = transform_ext.extract_handle(generics, -1)
        producers = transform_ext.filter_by_name(
            transform_ext.trace_producers(leaf, scope=func, order="reverse-topological"),
            ["linalg.generic", "linalg.fill"],
        )
        _, wg = structured.TileUsingForallOp(leaf, tile_sizes=[row_tile, 0]).results
        _, wg = structured.structured_fuse_into_containing_op(
            ANY(), ANY(), producer_op=producers, containing_op=wg
        )
        lh_transform.cleanup(func)
        transform_to_flash_attention(ANY(), wg, [0, 2])
        transform_ext.hoist_split_forall(wg)
        transform.yield_([])
    return sched


def func_target_schedule():
    """The hoist applied to the function instead of a forall."""
    with schedule_boilerplate() as (sched, seq):
        func = lh_transform.match_op(seq.bodyTarget, "func.func")
        transform_ext.hoist_split_forall(func)
        transform.yield_([])
    return sched


def rejected_unchanged(source, make_schedule) -> bool:
    """Whether the hoist fails, leaving the payload as the earlier steps made it."""
    module = ir.Module.parse(source)
    sched = make_schedule()  # bound to a local: it must outlive apply
    try:
        sched.body.operations[0].apply(module.operation)
    except ValueError:
        return module.operation.verify()
    return False


def check_structure(module, num_chunks):
    loops = operations(module, "scf.forall")
    assert len(loops) == 2, len(loops)
    partial, merge = loops
    assert list(partial.staticUpperBound) == [3, num_chunks], partial.staticUpperBound
    assert list(merge.staticUpperBound) == [3], merge.staticUpperBound
    # Nothing nests: each forall is a separate kernel at function level.
    assert all(op.operation.parent.name == "func.func" for op in loops)
    # Kernel 1 holds the online loop (or the single tile); kernel 2 has no QK.
    names = []
    merge.operation.walk(lambda op: names.append(op.name) or ir.WalkResult.ADVANCE)
    assert "scf.for" not in names


with ir.Context(), ir.Location.unknown():
    lh_dialects.register_and_load()
    for name, source in (("masked", SCORE_MASKED), ("unmasked", SCORE_UNMASKED)):
        for num_chunks, tile in ((2, 2), (2, 4), (4, 1), (4, 2)):
            module = ir.Module.parse(source)
            sched = schedule(num_chunks, tile)
            sched.body.operations[0].apply(module.operation)
            assert module.operation.verify()
            check_structure(module, num_chunks)
            if (name, num_chunks, tile) == ("masked", 2, 2):
                print(module)
            # Both merge forms: reductions over a chunk dim, and unrolled
            # elementwise over per-chunk slices (what the GPU pipeline uses).
            for unroll in (False, True):
                sched = schedule(num_chunks, tile, unroll_merge=unroll)
                runner, fn = compile_payload(source, sched)
                output = np.empty_like(EXPECTED)
                runner.execute(fn, [Q, K, V, output])
                np.testing.assert_allclose(output, EXPECTED, rtol=3e-6, atol=1e-6)
        print(f"two-kernel split-K {name} attention matches the reference")

    for name, make in (("no chunk forall", unsplit_schedule), ("func target", func_target_schedule)):
        print(f"hoist of {name} rejected:", rejected_unchanged(SCORE_MASKED, make))

# CHECK-LABEL: func.func @attention
# CHECK:         %[[P:.+]]:3 = scf.forall (%[[R:.+]], %[[C:.+]]) in (3, 2) shared_outs({{.+}}) -> (tensor<3x2x2xf32>, tensor<3x2x2x3xf32>, tensor<3x2x2xf32>)
# CHECK:           scf.for
# CHECK:           scf.forall.in_parallel
# CHECK:             tensor.parallel_insert_slice {{.+}}[%[[R]], %[[C]], 0] [1, 1, 2] [1, 1, 1]
# CHECK:         } {kernel_partials}
# CHECK:         scf.forall (%[[R2:.+]]) in (3) shared_outs({{.+}}) -> (tensor<6x3xf32>)
# CHECK:           tensor.extract_slice %[[P]]#0[%[[R2]], 0, 0] [1, 2, 2] [1, 1, 1] : tensor<3x2x2xf32> to tensor<2x2xf32>
# CHECK:           arith.maximumf
# CHECK:         } {kernel_merge}
# CHECK: two-kernel split-K masked attention matches the reference
# CHECK: two-kernel split-K unmasked attention matches the reference
# CHECK: hoist of no chunk forall rejected: True
# CHECK: hoist of func target rejected: True
