# RUN: %PYTHON %s | FileCheck %s

"""Static reshape folding preserves bodies, indexing and shared results."""

import numpy as np
from mlir import ir
from mlir.dialects import transform

import lighthouse.dialects as lh_dialects
from lighthouse import transform as lh_transform
from lighthouse.dialects.transform import transform_ext
from lighthouse.schedule.builders import schedule_boilerplate
from lighthouse.utils.mlir import indexing_maps
from test_attention_mask_numerics import compile_payload
from test_sink_normalization_producers import reshaped_source


COLLAPSE = """
func.func @contraction(%x: tensor<2x3x4xf32>, %w: tensor<4x5xf32>) -> tensor<2x3x5xf32> {
  %zero = arith.constant 0.0 : f32
  %empty_x = tensor.empty() : tensor<2x3x4xf32>
  %neg = linalg.generic {
    indexing_maps = [affine_map<(a,b,c)->(a,b,c)>, affine_map<(a,b,c)->(a,b,c)>],
    iterator_types = ["parallel", "parallel", "parallel"]}
    ins(%x : tensor<2x3x4xf32>) outs(%empty_x : tensor<2x3x4xf32>) {
  ^bb0(%xv: f32, %o: f32):
    %n = arith.negf %xv : f32
    linalg.yield %n : f32
  } -> tensor<2x3x4xf32>
  %flat = tensor.collapse_shape %neg [[0,1],[2]]
    : tensor<2x3x4xf32> into tensor<6x4xf32>
  %empty = tensor.empty() : tensor<6x5xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<6x5xf32>) -> tensor<6x5xf32>
  %out = linalg.generic {
    indexing_maps = [affine_map<(i,j,k)->(i,k)>, affine_map<(i,j,k)->(k,j)>,
                    affine_map<(i,j,k)->(i,j)>],
    iterator_types = ["parallel", "parallel", "reduction"]}
    ins(%flat, %w : tensor<6x4xf32>, tensor<4x5xf32>) outs(%init : tensor<6x5xf32>) {
  ^bb0(%a: f32, %b: f32, %c: f32):
    %m = arith.mulf %a, %b : f32
    %s = arith.addf %c, %m : f32
    linalg.yield %s : f32
  } -> tensor<6x5xf32>
  %expanded = tensor.expand_shape %out [[0,1],[2]] output_shape [2,3,5]
    : tensor<6x5xf32> into tensor<2x3x5xf32>
  return %expanded : tensor<2x3x5xf32>
}
"""

REDUCTION_COLLAPSE = COLLAPSE.replace("tensor<2x3x4xf32>", "tensor<6x2x2xf32>").replace(
    "tensor.collapse_shape %neg [[0,1],[2]]",
    "tensor.collapse_shape %neg [[0],[1,2]]",
)

EXPAND = """
func.func @indices(%x: tensor<6x4xf32>, %bias: tensor<6xf32>) -> tensor<4x2x3xf32> {
  %ten = arith.constant 10.0 : f32
  %empty = tensor.empty() : tensor<4x6xf32>
  %out:2 = linalg.generic {
    indexing_maps = [affine_map<(i,j)->(i,j)>, affine_map<(i,j)->(i)>,
                    affine_map<(i,j)->()>, affine_map<(i,j)->(j,i)>,
                    affine_map<(i,j)->(j,i)>],
    iterator_types = ["parallel", "parallel"], test.marker}
    ins(%x, %bias, %ten : tensor<6x4xf32>, tensor<6xf32>, f32)
    outs(%empty, %empty : tensor<4x6xf32>, tensor<4x6xf32>) {
  ^bb0(%a: f32, %b: f32, %t: f32, %o0: f32, %o1: f32):
    %i = linalg.index 0 : index
    %j = linalg.index 1 : index
    %ii = arith.index_cast %i : index to i64
    %ji = arith.index_cast %j : index to i64
    %if = arith.sitofp %ii : i64 to f32
    %jf = arith.sitofp %ji : i64 to f32
    %it = arith.mulf %if, %t : f32
    %ij = arith.addf %it, %jf : f32
    %ab = arith.addf %a, %b : f32
    %result = arith.addf %ab, %ij : f32
    %neg = arith.negf %a : f32
    linalg.yield %result, %neg : f32, f32
  } -> (tensor<4x6xf32>, tensor<4x6xf32>)
  %expanded = tensor.expand_shape %out#0 [[0],[1,2]] output_shape [4,2,3]
    : tensor<4x6xf32> into tensor<4x2x3xf32>
  return %expanded : tensor<4x2x3xf32>
}
"""

TRANSPOSE = """
func.func @transpose(%x: tensor<6x4xf32>) -> tensor<4x2x3xf32> {
  %empty = tensor.empty() : tensor<4x6xf32>
  %t = linalg.transpose ins(%x : tensor<6x4xf32>)
    outs(%empty : tensor<4x6xf32>) permutation = [1,0]
  %expanded = tensor.expand_shape %t [[0],[1,2]] output_shape [4,2,3]
    : tensor<4x6xf32> into tensor<4x2x3xf32>
  return %expanded : tensor<4x2x3xf32>
}
"""

TRANSPOSE_COLLAPSE = TRANSPOSE.replace(
    "(%x: tensor<6x4xf32>)", "(%input: tensor<2x3x4xf32>)"
).replace(
    "  %empty =",
    """  %x = tensor.collapse_shape %input [[0,1],[2]]
    : tensor<2x3x4xf32> into tensor<6x4xf32>
  %empty =""",
)


UNIT_INPUT = """
func.func @unit_input(%x: tensor<1x3x4xf32>) -> tensor<2x3x4xf32> {
  %flat = tensor.collapse_shape %x [[0,1],[2]]
    : tensor<1x3x4xf32> into tensor<3x4xf32>
  %empty = tensor.empty() : tensor<2x3x4xf32>
  %out = linalg.generic {
    indexing_maps = [affine_map<(b,i,j)->(i,j)>, affine_map<(b,i,j)->(b,i,j)>],
    iterator_types = ["parallel", "parallel", "parallel"]}
    ins(%flat : tensor<3x4xf32>) outs(%empty : tensor<2x3x4xf32>) {
  ^bb0(%a: f32, %o: f32):
    %neg = arith.negf %a : f32
    linalg.yield %neg : f32
  } -> tensor<2x3x4xf32>
  return %out : tensor<2x3x4xf32>
}
"""


def schedule(*, cleanup=True, preserve_input_unit_dims=False):
    with schedule_boilerplate() as (module, sequence):
        target = transform_ext.fold_reshape_ops_by_expansion(
            sequence.bodyTarget, preserve_input_unit_dims=preserve_input_unit_dims
        )
        if cleanup:
            lh_transform.cleanup(target)
        transform.yield_([])
    return module


def operations(module, name):
    found = []

    def visit(op):
        if op.name == name:
            found.append(op.opview)
        return ir.WalkResult.ADVANCE

    module.operation.walk(visit)
    return found


def apply(source, *, cleanup=True, preserve_input_unit_dims=False):
    module = ir.Module.parse(source)
    transforms = schedule(
        cleanup=cleanup, preserve_input_unit_dims=preserve_input_unit_dims
    )
    transforms.body.operations[0].apply(module.operation)
    assert module.operation.verify()
    return module


def test_structure():
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        module = apply(COLLAPSE)
        preprocess, contraction = operations(module, "linalg.generic")
        assert contraction.inputs[0] == preprocess.results[0]
        assert list(contraction.inputs[0].type.shape) == [2, 3, 4]
        assert list(contraction.results[0].type.shape) == [2, 3, 5]
        assert len(contraction.iterator_types) == 4
        assert [
            op.operation.name for op in contraction.regions[0].blocks[0].operations
        ] == ["arith.mulf", "arith.addf", "linalg.yield"]
        assert not operations(module, "tensor.collapse_shape")
        assert all(
            op.src.owner.operation.name == "tensor.empty"
            for op in operations(module, "tensor.expand_shape")
        )

        shared = (
            EXPAND.replace(
                "  return %expanded",
                "  func.call @observe(%out#0, %out#1) : "
                "(tensor<4x6xf32>, tensor<4x6xf32>) -> ()\n  return %expanded",
            )
            + "\nfunc.func private @observe(tensor<4x6xf32>, tensor<4x6xf32>)"
        )
        module = apply(shared, cleanup=False)
        (generic,) = operations(module, "linalg.generic")
        assert "test.marker" in generic.attributes
        assert len(generic.results) == 2
        assert all(list(r.type.shape) == [4, 2, 3] for r in generic.results)
        maps = indexing_maps(generic)
        assert maps[0] == ir.AffineMap.get_identity(3)
        assert [e.position for e in maps[1].results] == [0, 1]
        assert not maps[2].results
        assert [e.position for e in maps[3].results] == [2, 0, 1]
        (call,) = operations(module, "func.call")
        for i, operand in enumerate(call.operands):
            assert operand.owner.operation.name == "tensor.collapse_shape"
            assert operand.owner.src == generic.results[i]
        (ret,) = [op for op in operations(module, "func.return")]
        assert ret.operands[0] == generic.results[0]
        before = str(module)
        transforms = schedule(cleanup=False)
        transforms.body.operations[0].apply(module.operation)
        assert str(module) == before, "reshape folding must reach a fixed point"

        module = apply(REDUCTION_COLLAPSE)
        _, contraction = operations(module, "linalg.generic")
        assert list(contraction.inputs[0].type.shape) == [2, 3, 2, 2]
        assert [str(it) for it in contraction.iterator_types].count(
            "#linalg.iterator_type<reduction>"
        ) == 2
    print(
        "Reshape folding preserves contraction bodies, maps, attributes and shared results"
    )


# CHECK: Reshape folding preserves contraction bodies, maps, attributes and shared results


def test_unsupported():
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        # Dynamic operands and non-projected maps must not be partially rewritten.
        dynamic = EXPAND.replace("tensor<6x4xf32>", "tensor<?x4xf32>")
        nonprojected = EXPAND.replace(
            "affine_map<(i,j)->(i)>", "affine_map<(i,j)->(i floordiv 2)>"
        ).replace("tensor<6xf32>", "tensor<3xf32>")
        nested = EXPAND.replace(
            "    %neg = arith.negf %a : f32",
            """    %true = arith.constant true
    %neg = scf.if %true -> (f32) {
      scf.yield %a : f32
    } else {
      scf.yield %b : f32
    }""",
        )
        for source in (dynamic, nonprojected, nested):
            module = ir.Module.parse(source)
            before = str(module)
            transforms = schedule(cleanup=False)
            transforms.body.operations[0].apply(module.operation)
            assert module.operation.verify()
            assert str(module) == before
    print("Unsupported reshape candidates are unchanged")


# CHECK: Unsupported reshape candidates are unchanged


def test_named_transpose():
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        for source in (TRANSPOSE, TRANSPOSE_COLLAPSE):
            module = apply(source)
            (transpose,) = operations(module, "linalg.transpose")
            assert list(transpose.permutation) == [2, 0, 1]
            assert list(transpose.input.type.shape) == [2, 3, 4]
            assert list(transpose.results[0].type.shape) == [4, 2, 3]
            assert not operations(module, "linalg.generic")
            assert not operations(module, "tensor.collapse_shape")
    print("Expansion preserves named transposes and updates their permutations")


# CHECK: Expansion preserves named transposes and updates their permutations


def test_reversed_block_order():
    # The defining block dominates its users but comes last in walk order.
    source = """
func.func @reversed(%x: tensor<2x3x4xf32>) -> (tensor<6x4xf32>, tensor<4x2x3xf32>) {
  cf.br ^producer
^users:
  %dest = tensor.empty() : tensor<6x4xf32>
  %other = linalg.transpose ins(%t : tensor<4x6xf32>)
    outs(%dest : tensor<6x4xf32>) permutation = [1,0]
  %expanded = tensor.expand_shape %u [[0],[1,2]] output_shape [4,2,3]
    : tensor<4x6xf32> into tensor<4x2x3xf32>
  return %other, %expanded : tensor<6x4xf32>, tensor<4x2x3xf32>
^producer:
  %flat = tensor.collapse_shape %x [[0,1],[2]] : tensor<2x3x4xf32> into tensor<6x4xf32>
  %empty = tensor.empty() : tensor<4x6xf32>
  %t = linalg.transpose ins(%flat : tensor<6x4xf32>)
    outs(%empty : tensor<4x6xf32>) permutation = [1,0]
  %u = linalg.transpose ins(%flat : tensor<6x4xf32>)
    outs(%empty : tensor<4x6xf32>) permutation = [1,0]
  cf.br ^users
}
"""
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        module = apply(source, cleanup=False)
        user, first, second = operations(module, "linalg.transpose")
        (ret,) = operations(module, "func.return")
        assert ret.operands[1] == second.results[0]
        # Folding %flat into %t exposes a collapse at the already visited user.
        assert user.input == first.results[0]
        assert list(user.results[0].type.shape) == [2, 3, 4]
    print("Reshape folding handles users before producers in block order")


# CHECK: Reshape folding handles users before producers in block order


def test_input_unit_dims():
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        module = apply(UNIT_INPUT)
        (generic,) = operations(module, "linalg.generic")
        assert list(generic.inputs[0].type.shape) == [1, 3, 4]

        module = apply(UNIT_INPUT, preserve_input_unit_dims=True)
        (generic,) = operations(module, "linalg.generic")
        assert list(generic.inputs[0].type.shape) == [3, 4]
        assert len(generic.iterator_types) == 3
        (collapse,) = operations(module, "tensor.collapse_shape")
        assert generic.inputs[0] == collapse.result
        assert list(operations(module, "func.func")[0].arguments[0].type.shape) == [
            1,
            3,
            4,
        ]

        pointwise = """
  %pointwise_empty = tensor.empty() : tensor<3x4xf32>
  %pointwise = linalg.generic {
    indexing_maps = [affine_map<(i,j)->(i,j)>, affine_map<(i,j)->(i,j)>],
    iterator_types = ["parallel", "parallel"]}
    ins(%flat : tensor<3x4xf32>) outs(%pointwise_empty : tensor<3x4xf32>) {
  ^bb0(%a: f32, %o: f32):
    %neg = arith.negf %a : f32
    linalg.yield %neg : f32
  } -> tensor<3x4xf32>
"""
        through_pointwise = UNIT_INPUT.replace(
            "ins(%flat :", "ins(%pointwise :"
        ).replace("  %empty =", pointwise + "  %empty =")
        module = apply(through_pointwise, preserve_input_unit_dims=True)
        first, second = operations(module, "linalg.generic")
        assert len(first.iterator_types) == 2
        assert len(second.iterator_types) == 3

        mixed = (
            UNIT_INPUT.replace("tensor<3x4xf32>", "tensor<6x4xf32>")
            .replace("tensor<2x3x4xf32>", "tensor<2x6x4xf32>")
            .replace("1x3x4", "1x2x3x4")
            .replace("[[0,1],[2]]", "[[0,1,2],[3]]")
        )
        module = apply(mixed, preserve_input_unit_dims=True)
        (generic,) = operations(module, "linalg.generic")
        assert list(generic.inputs[0].type.shape) == [1, 2, 3, 4]

        nonbroadcast = (
            UNIT_INPUT.replace("tensor<2x3x4xf32>", "tensor<3x4xf32>")
            .replace("affine_map<(b,i,j)->(i,j)>", "affine_map<(i,j)->(i,j)>")
            .replace("affine_map<(b,i,j)->(b,i,j)>", "affine_map<(i,j)->(i,j)>")
            .replace('["parallel", "parallel", "parallel"]', '["parallel", "parallel"]')
        )
        assert str(apply(nonbroadcast, preserve_input_unit_dims=True)) == str(
            apply(nonbroadcast)
        )

        internal = (
            COLLAPSE.replace("2x3x4", "1x3x4")
            .replace("6x4", "3x4")
            .replace("6x5", "3x5")
            .replace("2x3x5", "1x3x5")
            .replace("[2,3,5]", "[1,3,5]")
        )
        assert str(apply(internal, preserve_input_unit_dims=True)) == str(
            apply(internal)
        )
        result_unit = (
            TRANSPOSE.replace("6x4", "3x4")
            .replace("4x6", "4x3")
            .replace("4x2x3", "4x1x3")
            .replace("[4,2,3]", "[4,1,3]")
        )
        assert str(apply(result_unit, preserve_input_unit_dims=True)) == str(
            apply(result_unit)
        )

        x = np.arange(12, dtype=np.float32).reshape(1, 3, 4) / 8
        for preserve in (False, True):
            runner, name = compile_payload(
                UNIT_INPUT, schedule(preserve_input_unit_dims=preserve)
            )
            output = np.empty((2, 3, 4), dtype=np.float32)
            runner.execute(name, [x, output])
            np.testing.assert_array_equal(output, np.broadcast_to(-x, (2, 3, 4)))
    print(
        "Input unit views stay external without blocking internal or result expansion"
    )


# CHECK: Input unit views stay external without blocking internal or result expansion


def test_scheduling_metadata_is_opaque():
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        source = EXPAND.replace(
            "test.marker",
            "transform_ext.subgraph_id = 7 : i64, "
            'transform_ext.subgraph_kind = "attention", transform_ext.subgraph_epilogue',
        )
        module = apply(source, cleanup=False)
        (generic,) = operations(module, "linalg.generic")
        assert list(generic.results[0].type.shape) == [4, 2, 3]
        assert "transform_ext.subgraph_epilogue" in generic.attributes
        reshapes = operations(module, "tensor.expand_shape") + operations(
            module, "tensor.collapse_shape"
        )
        assert reshapes
        assert all(
            not any(
                name in op.attributes
                for name in (
                    "transform_ext.subgraph_id",
                    "transform_ext.subgraph_kind",
                    "transform_ext.subgraph_epilogue",
                )
            )
            for op in reshapes
        )
    print("Reshape folding neither filters nor propagates scheduling metadata")


# CHECK: Reshape folding neither filters nor propagates scheduling metadata


def test_numerics():
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4) / 8
    w = np.arange(20, dtype=np.float32).reshape(4, 5) / 8
    bias = np.arange(6, dtype=np.float32) / 4
    indexed = (
        x.reshape(6, 4)
        + bias[:, None]
        + np.arange(6, dtype=np.float32)[:, None] * 10
        + np.arange(4, dtype=np.float32)[None, :]
    ).T.reshape(4, 2, 3)
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        for source, args, expected in (
            (COLLAPSE, [x, w], -x @ w),
            (REDUCTION_COLLAPSE, [x.reshape(6, 2, 2), w], -x @ w),
            (EXPAND, [x.reshape(6, 4), bias], indexed),
            (TRANSPOSE, [x.reshape(6, 4)], x.transpose(2, 0, 1)),
            (TRANSPOSE_COLLAPSE, [x], x.transpose(2, 0, 1)),
        ):
            for transformed in (False, True):
                runner, name = compile_payload(
                    source, schedule() if transformed else None
                )
                output = np.empty(expected.shape, dtype=np.float32)
                runner.execute(name, args + [output])
                np.testing.assert_allclose(output, expected, rtol=1e-6, atol=1e-6)
    print("CPU results agree before and after expansion, including linalg.index")


# CHECK: CPU results agree before and after expansion, including linalg.index


def test_normalization_schedule():
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        module = ir.Module.parse(reshaped_source())
        with schedule_boilerplate() as (transforms, sequence):
            func = lh_transform.match_op(sequence.bodyTarget, "func.func")
            func = transform_ext.fold_reshape_ops_by_expansion(func)
            lh_transform.cleanup(func)
            contractions = transform_ext.filter_contraction_ops(
                lh_transform.match_op(func, "linalg.generic")
            )
            transform_ext.sink_normalization_past_contraction(contractions)
            lh_transform.cleanup(func)
            transform.yield_([])
        transforms.body.operations[0].apply(module.operation)
        assert module.operation.verify()
        generics = operations(module, "linalg.generic")
        assert all(
            m.is_projected_permutation for op in generics for m in indexing_maps(op)
        )
        (contraction,) = [
            op for op in generics if "reduction" in str(op.iterator_types)
        ]
        assert list(contraction.results[0].type.shape) == [2, 2, 3]
        assert [
            op.operation.name for op in contraction.regions[0].blocks[0].operations
        ] == ["arith.mulf", "arith.addf", "linalg.yield"]
        assert contraction.inputs[0].owner.operation.name == "linalg.generic"
        assert any(
            op.operation.name == "arith.select"
            for op in contraction.inputs[0].owner.regions[0].blocks[0].operations
        )
    print(
        "Reshape folding before normalization sinking keeps projected maps and a separate mask"
    )


# CHECK: Reshape folding before normalization sinking keeps projected maps and a separate mask


if __name__ == "__main__":
    test_structure()
    test_unsupported()
    test_named_transpose()
    test_reversed_block_order()
    test_input_unit_dims()
    test_scheduling_metadata_is_opaque()
    test_numerics()
    test_normalization_schedule()
