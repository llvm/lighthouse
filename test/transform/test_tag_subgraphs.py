# RUN: %PYTHON %s | FileCheck %s

"""Test priority-ordered subgraph tagging."""

from mlir import ir
from mlir.dialects import transform

import lighthouse.dialects as lh_dialects
import lighthouse.transform as lh_transform
from lighthouse.dialects.transform import transform_ext
from lighthouse.dialects.transform.transform_ext.utils import subgraph_analysis as sa
from lighthouse.schedule.builders import schedule_boilerplate


PAYLOAD = """
module {
  func.func @payload(%a: tensor<128x64xf32>, %b: tensor<64x32xf32>,
                     %out: tensor<128x32xf32>) -> tensor<128x32xf32> {
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<128x32xf32>
    %init = linalg.fill ins(%zero : f32)
        outs(%empty : tensor<128x32xf32>) -> tensor<128x32xf32>
    %mm = linalg.matmul ins(%a, %b : tensor<128x64xf32>, tensor<64x32xf32>)
        outs(%init : tensor<128x32xf32>) -> tensor<128x32xf32>
    %result = linalg.generic {
        indexing_maps=[affine_map<(m,n)->(m,n)>,
                       affine_map<(m,n)->(m,n)>],
        iterator_types=["parallel","parallel"]}
      ins(%mm : tensor<128x32xf32>)
      outs(%out : tensor<128x32xf32>) {
    ^bb0(%x: f32, %y: f32):
      %relu = arith.maximumf %x, %zero : f32
      linalg.yield %relu : f32
    } -> tensor<128x32xf32>
    return %result : tensor<128x32xf32>
  }
}
"""


def test():
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        payload = ir.Module.parse(PAYLOAD)
        with schedule_boilerplate() as (schedule, named_sequence):
            func = lh_transform.match_op(named_sequence.bodyTarget, "func.func")
            assert (
                transform_ext.tag_subgraphs(func, kinds=["gemm", "elementwise"]) is None
            )
            tag_op = list(named_sequence.regions[0].blocks[0].operations)[-1]
            assert len(tag_op.results) == 0
            transform.yield_()
        schedule.body.operations[0].apply(payload.operation)
        print(payload)


# CHECK: linalg.fill {transform_ext.subgraph_id = 1 : i64, transform_ext.subgraph_kind = "gemm"}
# CHECK: linalg.matmul {transform_ext.subgraph_id = 1 : i64, transform_ext.subgraph_kind = "gemm"}
# CHECK: linalg.generic
# CHECK-SAME: attrs = {transform_ext.subgraph_anchor, transform_ext.subgraph_id = 1 : i64, transform_ext.subgraph_kind = "gemm"}


test()


def test_gemm_matching_is_local():
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        payload = ir.Module.parse(PAYLOAD)
        block = payload.body.operations[0].regions[0].blocks[0]
        ops = [op.operation for op in block.operations]
        root = next(op for op in ops if op.name == "linalg.matmul")
        expected = sa._match_gemm(root, ops, lambda _: False)
        with ir.InsertionPoint(ops[-1]):
            unrelated = {root.clone() for _ in range(128)}
        block_ops = [op.operation for op in block.operations]

        def is_claimed(op):
            assert op not in unrelated, "Inspected an unrelated GEMM"
            return False

        assert sa._match_gemm(root, block_ops, is_claimed) == expected
    print("GEMM matching only inspects connected branches")


# CHECK: GEMM matching only inspects connected branches
test_gemm_matching_is_local()


def test_handle_preservation():
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        payload = ir.Module.parse(PAYLOAD)
        with schedule_boilerplate() as (schedule, sequence):
            func = lh_transform.match_op(sequence.bodyTarget, "func.func")
            members = lh_transform.match_op(func, "linalg.generic")
            transform_ext.tag_subgraphs(func, kinds=["gemm", "elementwise"])
            transform.annotate(members, "test.preserved")
            transform.yield_()
        schedule.body.operations[0].apply(payload.operation)
        assert "test.preserved" in str(payload)
    print("Annotation-only tagging preserves existing operation handles")


# CHECK: Annotation-only tagging preserves existing operation handles

test_handle_preservation()


def test_preparation_invalidates_handles():
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        payload = ir.Module.parse(PAYLOAD)
        with schedule_boilerplate() as (schedule, sequence):
            func = lh_transform.match_op(sequence.bodyTarget, "func.func")
            members = lh_transform.match_op(func, "linalg.generic")
            transform_ext.prepare_subgraphs(func, ["gemm", "elementwise"])
            transform.annotate(members, "test.stale")
            transform.yield_()
        try:
            schedule.body.operations[0].apply(payload.operation)
        except ValueError as error:
            assert "invalidated" in str(error), str(error)
        else:
            raise AssertionError("Preparation must invalidate nested handles")
    print("Only structural preparation invalidates nested operation handles")


# CHECK: Only structural preparation invalidates nested operation handles

test_preparation_invalidates_handles()


def test_scope():
    computations = (
        """%result = linalg.matmul
          ins(%a, %b : tensor<128x64xf32>, tensor<64x32xf32>)
          outs(%init : tensor<128x32xf32>) -> tensor<128x32xf32>""",
        """%result = linalg.generic {
          indexing_maps=[affine_map<(i,j)->(i,j)>, affine_map<(i,j)->(i,j)>],
          iterator_types=["parallel","parallel"]}
          ins(%init : tensor<128x32xf32>) outs(%iter : tensor<128x32xf32>) {
        ^bb0(%x: f32, %o: f32):
          %neg = arith.negf %x : f32
          linalg.yield %neg : f32
        } -> tensor<128x32xf32>""",
    )
    for computation in computations:
        with ir.Context(), ir.Location.unknown():
            lh_dialects.register_and_load()
            payload = ir.Module.parse(
                """
func.func @payload(%a: tensor<128x64xf32>, %b: tensor<64x32xf32>,
                   %out: tensor<128x32xf32>) -> tensor<128x32xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<128x32xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<128x32xf32>)
      -> tensor<128x32xf32>
  %loop = scf.for %i = %c0 to %c2 step %c1
      iter_args(%iter = %out) -> tensor<128x32xf32> {
"""
                + computation
                + """
    scf.yield %result : tensor<128x32xf32>
  }
  return %loop : tensor<128x32xf32>
}
"""
            )
            with schedule_boilerplate() as (schedule, sequence):
                loop = lh_transform.match_op(sequence.bodyTarget, "scf.for")
                transform_ext.tag_subgraphs(loop, kinds=["gemm", "elementwise"])
                transform.yield_()
            schedule.body.operations[0].apply(payload.operation)
            assert payload.operation.verify()
            fills = []

            def visit(op):
                if op.name == "linalg.fill":
                    fills.append(op)
                return ir.WalkResult.ADVANCE

            payload.operation.walk(visit)
            assert len(fills) == 1
            assert "transform_ext.subgraph_id" not in fills[0].attributes
    print("Subgraph matching does not traverse or clone outside the target block")


# CHECK: Subgraph matching does not traverse or clone outside the target block

test_scope()


def test_multiblock_rejection():
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        payload = ir.Module.parse("""
func.func @payload(%condition: i1) {
  cf.cond_br %condition, ^then, ^else
^then:
  return
^else:
  return
}
""")
        before = str(payload)
        with schedule_boilerplate() as (schedule, sequence):
            func = lh_transform.match_op(sequence.bodyTarget, "func.func")
            transform_ext.tag_subgraphs(func, kinds=["elementwise"])
            transform.yield_()
        try:
            schedule.body.operations[0].apply(payload.operation)
        except ValueError as error:
            assert "single-block" in str(error), str(error)
        else:
            raise AssertionError("Multiple blocks must not share subgraph ids")
        assert str(payload) == before
    print("Multiblock targets fail before changing the payload")


# CHECK: Multiblock targets fail before changing the payload

test_multiblock_rejection()


def test_shared_input_views(materialize_bias=False):
    branches = []
    for name in ("q", "k"):
        branches.append(f"""
  %{name}_empty = tensor.empty() : tensor<2x3xf32>
  %{name}_neg = linalg.generic {{
      indexing_maps=[affine_map<(i,j)->(i,j)>, affine_map<(i,j)->(i,j)>],
      iterator_types=["parallel","parallel"]}}
      ins(%{name} : tensor<2x3xf32>)
      outs(%{name}_empty : tensor<2x3xf32>) {{
    ^bb0(%x: f32, %o: f32):
      %neg = arith.negf %x : f32
      linalg.yield %neg : f32
  }} -> tensor<2x3xf32>
  %{name}_flat = tensor.collapse_shape %{name}_neg [[0,1]]
      : tensor<2x3xf32> into tensor<6xf32>
  %{name}_view = tensor.expand_shape %{name}_flat [[0,1]] output_shape [2,3]
      : tensor<6xf32> into tensor<2x3xf32>
  %{name}_out = linalg.generic {{
      indexing_maps=[affine_map<(i,j)->(i,j)>, affine_map<(i,j)->(j)>,
                     affine_map<(i,j)->(i,j)>],
      iterator_types=["parallel","parallel"]}}
      ins(%{name}_view, %bias_view : tensor<2x3xf32>, tensor<3xf32>)
      outs(%{name}_empty : tensor<2x3xf32>) {{
    ^bb0(%x: f32, %b: f32, %o: f32):
      %sum = arith.addf %x, %b : f32
      linalg.yield %sum : f32
  }} -> tensor<2x3xf32>
""")
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        bias = (
            """
  %bias_empty = tensor.empty() : tensor<1x3xf32>
  %bias_value = linalg.generic {
      indexing_maps=[affine_map<(i,j)->(i,j)>, affine_map<(i,j)->(i,j)>],
      iterator_types=["parallel","parallel"]}
      ins(%bias : tensor<1x3xf32>) outs(%bias_empty : tensor<1x3xf32>) {
    ^bb0(%x: f32, %o: f32):
      %cos = math.cos %x : f32
      linalg.yield %cos : f32
  } -> tensor<1x3xf32>
"""
            if materialize_bias
            else ""
        )
        bias_source = "%bias_value" if materialize_bias else "%bias"
        payload = ir.Module.parse(
            """
func.func @payload(%q: tensor<2x3xf32>, %k: tensor<2x3xf32>,
                   %bias: tensor<1x3xf32>)
    -> (tensor<2x3xf32>, tensor<2x3xf32>) {
"""
            + bias
            + f"""
  %bias_view = tensor.collapse_shape {bias_source} [[0,1]]
      : tensor<1x3xf32> into tensor<3xf32>
"""
            + "".join(branches)
            + """
  return %q_out, %k_out : tensor<2x3xf32>, tensor<2x3xf32>
}
"""
        )
        if not materialize_bias:
            block = payload.body.operations[0].regions[0].blocks[0]
            block_ops = [op.operation for op in block.operations]
            _, _, q_neg, q_flat, q_view, q_out, *unrelated, _ = block_ops

            def is_claimed(op):
                assert op not in unrelated, "Inspected an unrelated branch"
                return False

            assert sa._match_elementwise(q_view, block_ops, is_claimed) == [
                ([q_neg, q_flat, q_view, q_out], q_neg)
            ]
        with schedule_boilerplate() as (schedule, sequence):
            func = lh_transform.match_op(sequence.bodyTarget, "func.func")
            transform_ext.tag_subgraphs(func, kinds=["elementwise"])
            transform.yield_()
        schedule.body.operations[0].apply(payload.operation)
        assert payload.operation.verify()
        ops = list(payload.body.operations[0].regions[0].blocks[0].operations)
        id_attr = "transform_ext.subgraph_id"
        generics = [op for op in ops if op.operation.name == "linalg.generic"]
        if materialize_bias:
            bias_generic, *generics = generics
            bias_id = ir.IntegerAttr(bias_generic.attributes[id_attr]).value
            assert "transform_ext.subgraph_anchor" in bias_generic.attributes
            assert ir.IntegerAttr(ops[2].attributes[id_attr]).value == bias_id
        else:
            assert id_attr not in ops[0].attributes
        ids = [ir.IntegerAttr(op.attributes[id_attr]).value for op in generics]
        assert ids[0] == ids[1] != ids[2] == ids[3]
        if materialize_bias:
            assert bias_id not in ids
        assert all(
            "transform_ext.subgraph_anchor" in op.attributes
            for op in (generics[0], generics[2])
        )
        views = [
            op
            for op in ops[(3 if materialize_bias else 1) :]
            if op.operation.name in ("tensor.collapse_shape", "tensor.expand_shape")
        ]
        assert len(views) == 4
        assert [ir.IntegerAttr(op.attributes[id_attr]).value for op in views] == [
            ids[0],
            ids[0],
            ids[2],
            ids[2],
        ]
    if materialize_bias:
        print("Shared computed values form a separate subgraph")
    else:
        print("Shared input views do not merge independent elementwise subgraphs")


# CHECK: Shared input views do not merge independent elementwise subgraphs
# CHECK: Shared computed values form a separate subgraph

test_shared_input_views()
test_shared_input_views(materialize_bias=True)


def test_contraction_is_not_reduction_root():
    payload = """
func.func @payload(%a: tensor<8x64xbf16>, %b: tensor<8x64x512xbf16>,
                   %out: tensor<8x512xf32>) -> tensor<8x512xf32> {
  %contract = linalg.generic {
      indexing_maps = [affine_map<(m,n,k)->(m,k)>,
                       affine_map<(m,n,k)->(m,k,n)>,
                       affine_map<(m,n,k)->(m,n)>],
      iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%a, %b : tensor<8x64xbf16>, tensor<8x64x512xbf16>)
      outs(%out : tensor<8x512xf32>) {
  ^bb0(%lhs: bf16, %rhs: bf16, %acc: f32):
    %af = arith.extf %lhs : bf16 to f32
    %bf = arith.extf %rhs : bf16 to f32
    %mul = arith.mulf %af, %bf : f32
    %sum = arith.addf %acc, %mul : f32
    linalg.yield %sum : f32
  } -> tensor<8x512xf32>
  %result = linalg.generic {
      indexing_maps = [affine_map<(m,n)->(m,n)>, affine_map<(m,n)->(m,n)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%contract : tensor<8x512xf32>) outs(%out : tensor<8x512xf32>) {
  ^bb0(%x: f32, %o: f32):
    %neg = arith.negf %x : f32
    linalg.yield %neg : f32
  } -> tensor<8x512xf32>
  return %result : tensor<8x512xf32>
}
"""
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        module = ir.Module.parse(payload)
        block = module.body.operations[0].regions[0].blocks[0]
        ops = [op.operation for op in block.operations]
        contraction = ops[0]
        assert sa.is_contraction_op(contraction)
        assert not sa._match_reduction(contraction, ops, lambda _: False)
        assert not sa._match_gemm(contraction, ops, lambda _: False)

        shared_rhs = payload.replace(
            "%b: tensor<8x64x512xbf16>", "%w: tensor<64x512xbf16>"
        ).replace(
            "  %contract = linalg.generic {",
            """  %empty = tensor.empty() : tensor<8x64x512xbf16>
  %b = linalg.generic {
      indexing_maps = [affine_map<(m,k,n)->(k,n)>,
                       affine_map<(m,k,n)->(m,k,n)>],
      iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%w : tensor<64x512xbf16>) outs(%empty : tensor<8x64x512xbf16>) {
  ^bb0(%x: bf16, %o: bf16):
    linalg.yield %x : bf16
  } -> tensor<8x64x512xbf16>
  %contract = linalg.generic {""",
        )
        shared_module = ir.Module.parse(shared_rhs)
        block = shared_module.body.operations[0].regions[0].blocks[0]
        ops = [op.operation for op in block.operations]
        broadcast, contraction, epilogue = ops[1:4]
        matches = sa._match_gemm(contraction, ops, lambda _: False)
        assert len(matches) == 1
        members, anchor = matches[0]
        assert broadcast in members and contraction in members
        assert epilogue in members and anchor == epilogue
        assert not sa._match_gemm(contraction, ops, lambda op: op == broadcast)

        generalized_matmul = payload.replace(
            "tensor<8x64x512xbf16>", "tensor<64x512xbf16>"
        ).replace("affine_map<(m,n,k)->(m,k,n)>", "affine_map<(m,n,k)->(k,n)>")
        matmul_module = ir.Module.parse(generalized_matmul)
        block = matmul_module.body.operations[0].regions[0].blocks[0]
        ops = [op.operation for op in block.operations]
        assert sa._match_gemm(ops[0], ops, lambda _: False)

        non_mac = shared_rhs.replace("arith.mulf %af, %bf", "arith.addf %af, %bf")
        non_mac_module = ir.Module.parse(non_mac)
        block = non_mac_module.body.operations[0].regions[0].blocks[0]
        ops = [op.operation for op in block.operations]
        assert sa.is_contraction_op(ops[2])
        assert not sa._match_gemm(ops[2], ops, lambda _: False)

        reduction_module = ir.Module.parse("""
func.func @reduction(%a: tensor<8x64xf32>, %out: tensor<8xf32>)
    -> tensor<8xf32> {
  %sum = linalg.generic {
      indexing_maps = [affine_map<(m,k)->(m,k)>, affine_map<(m,k)->(m)>],
      iterator_types = ["parallel", "reduction"]}
      ins(%a : tensor<8x64xf32>) outs(%out : tensor<8xf32>) {
  ^bb0(%x: f32, %acc: f32):
    %v = arith.addf %x, %acc : f32
    linalg.yield %v : f32
  } -> tensor<8xf32>
  %result = linalg.generic {
      indexing_maps = [affine_map<(m)->(m)>, affine_map<(m)->(m)>],
      iterator_types = ["parallel"]}
      ins(%sum : tensor<8xf32>) outs(%out : tensor<8xf32>) {
  ^bb0(%x: f32, %o: f32):
    %v = arith.negf %x : f32
    linalg.yield %v : f32
  } -> tensor<8xf32>
  return %result : tensor<8xf32>
}
""")
        block = reduction_module.body.operations[0].regions[0].blocks[0]
        ops = [op.operation for op in block.operations]
        assert not sa.is_contraction_op(ops[0])
        assert sa._match_reduction(ops[0], ops, lambda _: False)
        # Independent reductions must not be reclassified for this seed.
        with ir.InsertionPoint(ops[-1]):
            unrelated = {ops[0].clone() for _ in range(128)}
        block_ops = [op.operation for op in block.operations]

        def is_claimed(op):
            assert op not in unrelated, "Visited an unrelated reduction"
            return False

        matches = sa._match_reduction(ops[0], block_ops, is_claimed)
        assert matches == [([ops[0], ops[1]], ops[1])]
    print("Generic contractions are not reduction roots")


# CHECK: Generic contractions are not reduction roots
test_contraction_is_not_reduction_root()
