# RUN: %PYTHON %s | FileCheck %s

"""`transform_to_flash_attention(..., num_chunks=C)`: split-K attention.

The xegpu attention helper splits the key axis into parallel chunks, fuses the
QK^T score producer into the chunk forall and gives every chunk the online
(flash) loop. Checked on the masked and unmasked score payloads of
`test_rewrite_attention_row_mask`, structurally and numerically on the CPU.
The IR of one configuration (masked, 2 chunks, tile 2) is checked by FileCheck.
"""

import numpy as np
from mlir import ir
from mlir.dialects import scf, transform

import lighthouse.dialects as lh_dialects
from lighthouse import transform as lh_transform
from lighthouse.schedule.builders import schedule_boilerplate
from lighthouse.schedule.xegpu.attention_fusion import transform_to_flash_attention
from lighthouse.utils.mlir import linalg_inputs, reduction_dims
from test_rewrite_attention_row_mask import SCORE_MASKED, SCORE_UNMASKED, operations
from test_split_dependent_reductions import compile_payload


def schedule(num_chunks, tile):
    with schedule_boilerplate() as (sched, seq):
        func = lh_transform.match_op(seq.bodyTarget, "func.func")
        transform_to_flash_attention(
            transform.AnyOpType.get(), func, [0, tile], num_chunks=num_chunks
        )
        transform.yield_([])
    return sched


def reference(q_full, k_full, v_full):
    x = q_full[6:12] @ k_full[:, 8:16]
    p = np.exp(x - x.max(axis=1, keepdims=True))
    return (p / p.sum(axis=1, keepdims=True)) @ v_full[8:16]


rng = np.random.RandomState(0)
Q = rng.rand(12, 4).astype(np.float32) + 0.1  # positive: -inf keys stay -inf
K = rng.randn(4, 16).astype(np.float32)
K[:, 8:12] = -np.inf  # the first four visible keys are masked out
K[:, 12] *= 3
V = rng.randn(16, 3).astype(np.float32)
EXPECTED = reference(Q, K, V)


def reads_k(op) -> bool:
    """Whether `op` reads a slice of K, the function's second argument."""
    for value in linalg_inputs(op):
        owner = value.owner
        if getattr(owner, "name", None) == "tensor.extract_slice":
            source = owner.operands[0]
            if isinstance(source, ir.BlockArgument) and source.arg_number == 1:
                return True
    return False


def check_structure(module, num_chunks, tile):
    (forall,) = operations(module, "scf.forall")
    assert isinstance(forall, scf.ForallOp)
    # A one-tile chunk needs no loop: canonicalization folds it away.
    loops = operations(module, "scf.for")
    if tile < 8 // num_chunks:
        (loop,) = loops
        assert loop.operation.parent == forall.operation
        container = loop.operation
    else:
        assert not loops
        container = forall.operation
    # Only per-tile QK^T exists; the full score matrix is never computed.
    qk = [op for op in operations(module, "linalg.generic") if reads_k(op)]
    assert len(qk) == 1 and qk[0].operation.parent == container, qk
    # Outside the forall only the merge reduces (over the chunk dimension).
    for op in operations(module, "linalg.generic"):
        if reduction_dims(op) and op.operation.parent.name == "func.func":
            assert str(linalg_inputs(op)[0].type).startswith(f"tensor<{num_chunks}x")


if __name__ == "__main__":
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        for name, source in (("masked", SCORE_MASKED), ("unmasked", SCORE_UNMASKED)):
            for num_chunks, tile in ((2, 2), (2, 4), (4, 1), (4, 2), (8, 1)):
                module = ir.Module.parse(source)
                sched = schedule(num_chunks, tile)
                sched.body.operations[0].apply(module.operation)
                assert module.operation.verify()
                check_structure(module, num_chunks, tile)
                if (name, num_chunks, tile) == ("masked", 2, 2):
                    print(module)

                runner, fn = compile_payload(source, schedule(num_chunks, tile))
                output = np.empty_like(EXPECTED)
                runner.execute(fn, [Q, K, V, output])
                np.testing.assert_allclose(output, EXPECTED, rtol=3e-6, atol=1e-6)
            print(f"split-K {name} attention matches the reference")

# The chunk forall carries max, P@V and sum partials with a leading chunk dim.
# CHECK-LABEL: func.func @attention
# CHECK-SAME:      %[[Q:[a-zA-Z0-9_]+]]: tensor<12x4xf32>, %[[K:[a-zA-Z0-9_]+]]: tensor<4x16xf32>
# CHECK:         %[[P:.+]]:3 = scf.forall (%[[C:.+]]) in (2) shared_outs({{.+}}) -> (tensor<2x6xf32>, tensor<2x6x3xf32>, tensor<2x6xf32>)
# CHECK:           scf.for {{.+}} -> (tensor<6xf32>, tensor<6xf32>, tensor<6x3xf32>)
# Only a per-tile slice of K is multiplied: QK^T is computed tile by tile.
# CHECK:             %[[KT:.+]] = tensor.extract_slice %[[K]][0, %{{.+}}] [4, 2] [1, 1] : tensor<4x16xf32> to tensor<4x2xf32>
# CHECK:             linalg.generic {{.+}} ins(%{{.+}}, %[[KT]] : tensor<6x4xf32>, tensor<4x2xf32>) outs(%{{.+}} : tensor<6x2xf32>)
# CHECK:               arith.maximumf
# CHECK:               math.exp
# CHECK:           } {__reduction_loop__}
# CHECK:           scf.forall.in_parallel
# CHECK-COUNT-3:     tensor.parallel_insert_slice {{.+}}[%[[C]], 0{{.*}}] [1, 6{{.*}}] [1, 1{{.*}}]
# CHECK:         } {__split_reduction_forall__}
# The merge reduces over the chunk dim, outside any loop.
# CHECK-NOT:     scf.for
# CHECK:         %[[M:.+]] = linalg.generic {{.+}} iterator_types = ["parallel", "reduction"]} ins(%[[P]]#0 : tensor<2x6xf32>)
# CHECK:           arith.maximumf
# CHECK:         %[[S:.+]] = linalg.generic {{.+}} ins(%[[M]], %[[P]]#0 : tensor<6xf32>, tensor<2x6xf32>)
# CHECK:           math.exp
# CHECK:         linalg.generic {{.+}} ins(%[[P]]#1, %[[S]] : tensor<2x6x3xf32>, tensor<2x6xf32>)
# CHECK:         linalg.generic {{.+}} ins(%[[P]]#2, %[[S]] : tensor<2x6xf32>, tensor<2x6xf32>)
# CHECK:           arith.divf
# CHECK-NOT:     scf.for
# CHECK:         return
# CHECK: split-K masked attention matches the reference
# CHECK: split-K unmasked attention matches the reference
