# RUN: %PYTHON %s | FileCheck %s

"""Tests for `transform_ext.split_reduction_loop_by_index_mask`.

Each payload is a reduced online-softmax max loop over 8x4 score tiles: the
query tile starts at row `%q` and iteration `%k` covers columns [k, k + 4).
"""

from mlir import ir
from mlir.dialects import transform

import lighthouse.dialects as lh_dialects
from lighthouse.dialects.transform import transform_ext
from lighthouse.schedule.builders import schedule_boilerplate

HEADER = """
#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>
#col = affine_map<(d0, d1) -> (d1)>
#scalar = affine_map<(d0, d1) -> ()>
#vec = affine_map<(d0) -> (d0)>
#off = affine_map<(d0)[s0] -> (d0 + s0)>
"""


def index_generic(name, size, offset):
    """A 1-D generic yielding ``offset + i`` as i64, as torch-mlir emits."""
    return f"""
    %{name}_init = tensor.empty() : tensor<{size}xi64>
    %{name} = linalg.generic {{indexing_maps = [#vec], iterator_types = ["parallel"]}}
        outs(%{name}_init : tensor<{size}xi64>) {{
    ^bb0(%out: i64):
      %i = linalg.index 0 : index
      %a = affine.apply #off({offset})[%i]
      %c = arith.index_cast %a : index to i64
      linalg.yield %c : i64
    }} -> tensor<{size}xi64>
"""


def compare(pred, lhs, rhs):
    """A 2-D generic comparing the row and column index vectors."""
    return f"""
    %pred_init = tensor.empty() : tensor<8x4xi1>
    %pred = linalg.generic {{indexing_maps = [#row, #col, #id],
                            iterator_types = ["parallel", "parallel"]}}
        ins({lhs}, {rhs} : tensor<8xi64>, tensor<4xi64>) outs(%pred_init : tensor<8x4xi1>) {{
    ^bb0(%r: i64, %c: i64, %out: i1):
      %p = arith.cmpi {pred}, %r, %c : i64
      linalg.yield %p : i1
    }} -> tensor<8x4xi1>
"""


def masked_max(masked_value="0xFF80", inline_constants=False, tensor_constants=False):
    """Select the bias, add it to the scores and reduce the row maximum.

    The select constants are defined outside the generic, as torch-mlir emits,
    unless `inline_constants` is set. With `tensor_constants`, they are 0-d
    splat tensors passed as generic inputs, as before scalar constant folding.
    """
    constants = f"""
      %zero = arith.constant 0.0 : bf16
      %masked = arith.constant {masked_value} : bf16"""
    maps, ins, args = "#id, #id", "%pred : tensor<8x4xi1>", "%p: i1, %out: bf16"
    if tensor_constants:
        constants = f"""
      %zero_t = arith.constant dense<0.0> : tensor<bf16>
      %masked_t = arith.constant dense<{masked_value}> : tensor<bf16>"""
        maps = "#id, #scalar, #scalar, #id"
        ins = "%pred, %zero_t, %masked_t : tensor<8x4xi1>, tensor<bf16>, tensor<bf16>"
        args = "%p: i1, %zero: bf16, %masked: bf16, %out: bf16"
    return f"""{"" if inline_constants else constants}
    %bias_init = tensor.empty() : tensor<8x4xbf16>
    %bias = linalg.generic {{indexing_maps = [{maps}], iterator_types = ["parallel", "parallel"]}}
        ins({ins}) outs(%bias_init : tensor<8x4xbf16>) {{
    ^bb0({args}):{constants if inline_constants else ""}
      %b = arith.select %p, %zero, %masked : bf16
      linalg.yield %b : bf16
    }} -> tensor<8x4xbf16>
    %biased_init = tensor.empty() : tensor<8x4xf32>
    %biased = linalg.generic {{indexing_maps = [#id, #id, #id],
                              iterator_types = ["parallel", "parallel"]}}
        ins(%scores, %bias : tensor<8x4xf32>, tensor<8x4xbf16>)
        outs(%biased_init : tensor<8x4xf32>) {{
    ^bb0(%s: f32, %b: bf16, %out: f32):
      %e = arith.extf %b : bf16 to f32
      %v = arith.addf %s, %e : f32
      linalg.yield %v : f32
    }} -> tensor<8x4xf32>
    %max = linalg.generic {{indexing_maps = [#id, #row], iterator_types = ["parallel", "reduction"]}}
        ins(%biased : tensor<8x4xf32>) outs(%acc : tensor<8xf32>) {{
    ^bb0(%s: f32, %out: f32):
      %m = arith.maximumf %s, %out : f32
      linalg.yield %m : f32
    }} -> tensor<8xf32>
"""


def loop(name, body, upper=32):
    return (
        HEADER
        + f"""
func.func @{name}(%q: index, %scores: tensor<8x4xf32>, %init: tensor<8xf32>) -> tensor<8xf32> {{
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %ub = arith.constant {upper} : index
  %r = scf.for %k = %c0 to %ub step %c4 iter_args(%acc = %init) -> (tensor<8xf32>) {{
{body}
    scf.yield %max : tensor<8xf32>
  }} {{__reduction_loop__}}
  return %r : tensor<8xf32>
}}
"""
    )


#: The manual causal mask ``q + i >= k + j``.
CAUSAL_BODY = (
    index_generic("rows", 8, "%q")
    + index_generic("cols", 4, "%k")
    + compare("sge", "%rows", "%cols")
    + masked_max()
)
CAUSAL = loop("causal", CAUSAL_BODY)

# At q = 0, k = 8 is masked but k = 128 wraps to -128 and is visible again.
NARROW = loop("narrow", CAUSAL_BODY.replace("i64", "i8"), upper=256)

#: The `is_causal` form ``(k + j) - (q + i) <= 0`` in a single generic.
IS_CAUSAL = loop(
    "is_causal",
    """
    %pred_init = tensor.empty() : tensor<8x4xi1>
    %pred = linalg.generic {indexing_maps = [#id], iterator_types = ["parallel", "parallel"]}
        outs(%pred_init : tensor<8x4xi1>) {
    ^bb0(%out: i1):
      %i = linalg.index 0 : index
      %j = linalg.index 1 : index
      %row = affine.apply #off(%q)[%i]
      %col = affine.apply #off(%k)[%j]
      %d = arith.subi %col, %row : index
      %zero = arith.constant 0 : index
      %p = arith.cmpi sle, %d, %zero : index
      linalg.yield %p : i1
    } -> tensor<8x4xi1>
"""
    + masked_max(inline_constants=True),
)

#: The reversed mask ``q + i <= k + j`` has coefficient +1 on `k`.
REVERSED = loop(
    "reversed",
    index_generic("rows", 8, "%q")
    + index_generic("cols", 4, "%k")
    + compare("sle", "%rows", "%cols")
    + masked_max(),
)

#: The causal mask with the select constants as splat tensor generic inputs.
SPLAT = loop(
    "splat",
    index_generic("rows", 8, "%q")
    + index_generic("cols", 4, "%k")
    + compare("sge", "%rows", "%cols")
    + masked_max(tensor_constants=True),
)

#: A finite masked value does not prove masked tiles are skippable.
FINITE = loop(
    "finite",
    index_generic("rows", 8, "%q")
    + index_generic("cols", 4, "%k")
    + compare("sge", "%rows", "%cols")
    + masked_max("-1.0e+04"),
)

#: The mask compares data, not indices, so the loop is unchanged.
DATA = (
    loop(
        "data",
        """
    %rows = arith.constant dense<3> : tensor<8xi64>
    %cols_init = tensor.empty() : tensor<4xi64>
    %cols = linalg.generic {indexing_maps = [#vec, #vec], iterator_types = ["parallel"]}
        ins(%rows_slice : tensor<4xi64>) outs(%cols_init : tensor<4xi64>) {
    ^bb0(%in: i64, %out: i64):
      linalg.yield %in : i64
    } -> tensor<4xi64>
"""
        + compare("sge", "%rows", "%cols")
        + masked_max(),
    )
    .replace(
        "%acc = %init) -> (tensor<8xf32>) {",
        "%acc = %init) -> (tensor<8xf32>) {\n"
        "    %rows_slice = tensor.extract_slice %init_i[%k] [4] [1]"
        " : tensor<32xi64> to tensor<4xi64>",
    )
    .replace("%init: tensor<8xf32>)", "%init: tensor<8xf32>, %init_i: tensor<32xi64>)")
)


def run(payload_str: str) -> None:
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        payload = ir.Module.parse(payload_str)
        with schedule_boilerplate() as (schedule, seq):
            target = transform.structured.MatchOp(
                transform.AnyOpType.get(), seq.bodyTarget, ops=["scf.for"]
            ).results[0]
            transform_ext.split_reduction_loop_by_index_mask(target)
            transform.yield_([])
        schedule.body.operations[0].apply(payload.operation)
        assert payload.operation.verify()
        print(payload)


run(CAUSAL)
# Tiles with k < q - 2 are visible and tiles with k >= q + 8 are masked.
# CHECK-LABEL: func.func @causal(
# CHECK-SAME:      %[[Q:[a-z0-9]+]]: index
# CHECK-DAG:     %[[C0:.+]] = arith.constant 0 : index
# CHECK-DAG:     %[[C4:.+]] = arith.constant 4 : index
# CHECK-DAG:     %[[C32:.+]] = arith.constant 32 : index
# CHECK:         arith.constant -2 : index
# CHECK:         %[[SV:.+]] = arith.minsi %{{.+}}, %[[C32]] : index
# CHECK:         arith.constant 8 : index
# CHECK:         %[[SM:.+]] = arith.minsi %{{.+}}, %[[C32]] : index
# CHECK:         %[[VIS:.+]] = scf.for %{{.+}} = %[[C0]] to %[[SV]] step %[[C4]]
# CHECK-NOT:       arith.cmpi
# CHECK:           %[[TRUE:.+]] = arith.constant true
# CHECK:           linalg.yield %[[TRUE]] : i1
# CHECK:         } {__reduction_loop__}
# CHECK:         %[[N:.+]] = arith.subi %[[SM]], %[[SV]] : index
# CHECK:         %[[PART:.+]] = scf.for %[[IV:.+]] = %{{.+}} to %[[N]] step %[[C4]] iter_args(%{{.+}} = %[[VIS]])
# CHECK-NEXT:      arith.addi %[[IV]], %[[SV]] : index
# CHECK:           arith.cmpi sge
# CHECK:         } {__reduction_loop__}
# CHECK-NEXT:    return %[[PART]]

run(NARROW)
# CHECK-LABEL: func.func @narrow(
# CHECK:         %[[UB:.+]] = arith.constant 256 : index
# CHECK-NEXT:    %[[RESULT:.+]] = scf.for %{{.+}} = %{{.+}} to %[[UB]] step
# CHECK:           arith.cmpi sge, {{.*}} : i8
# CHECK:         } {__reduction_loop__}
# CHECK-NEXT:    return %[[RESULT]]

run(IS_CAUSAL)
# CHECK-LABEL: func.func @is_causal(
# CHECK:         arith.constant -2 : index
# CHECK:         arith.constant 8 : index
# CHECK:         %[[VIS:.+]] = scf.for
# CHECK-NOT:       arith.cmpi
# CHECK:         } {__reduction_loop__}
# CHECK:         %[[PART:.+]] = scf.for {{.+}} iter_args(%{{.+}} = %[[VIS]])
# CHECK:           arith.cmpi sle
# CHECK:         } {__reduction_loop__}
# CHECK-NEXT:    return %[[PART]]

run(REVERSED)
# Tiles with k < q - 3 are masked and tiles with k >= q + 7 are visible.
# CHECK-LABEL: func.func @reversed(
# CHECK-SAME:      %[[Q:[a-z0-9]+]]: index, %{{.+}}: tensor<8x4xf32>, %[[INIT:[a-z0-9]+]]: tensor<8xf32>
# CHECK-DAG:     %[[C0:.+]] = arith.constant 0 : index
# CHECK-DAG:     %[[C4:.+]] = arith.constant 4 : index
# CHECK-DAG:     %[[C32:.+]] = arith.constant 32 : index
# CHECK:         arith.constant 3 : index
# CHECK:         %[[SM:.+]] = arith.minsi %{{.+}}, %[[C32]] : index
# CHECK:         arith.constant -7 : index
# CHECK:         %[[SV:.+]] = arith.minsi %{{.+}}, %[[C32]] : index
# CHECK:         %[[NP:.+]] = arith.subi %[[SV]], %[[SM]] : index
# CHECK:         %[[NV:.+]] = arith.subi %[[C32]], %[[SV]] : index
# CHECK:         %[[PART:.+]] = scf.for %[[IV:.+]] = %{{.+}} to %[[NP]] step %[[C4]] iter_args(%{{.+}} = %[[INIT]])
# CHECK-NEXT:      arith.addi %[[IV]], %[[SM]] : index
# CHECK:           arith.cmpi sle
# CHECK:         } {__reduction_loop__}
# CHECK:         %[[VIS:.+]] = scf.for %[[IV2:.+]] = %{{.+}} to %[[NV]] step %[[C4]] iter_args(%{{.+}} = %[[PART]])
# CHECK-NEXT:      arith.addi %[[IV2]], %[[SV]] : index
# CHECK-NOT:       arith.cmpi
# CHECK:         } {__reduction_loop__}
# CHECK-NEXT:    return %[[VIS]]

run(SPLAT)
# The -inf splat proves masked tiles skippable, so both split points are clamped.
# CHECK-LABEL: func.func @splat(
# CHECK-DAG:     %[[C32:.+]] = arith.constant 32 : index
# CHECK:         %[[SV:.+]] = arith.minsi %{{.+}}, %[[C32]] : index
# CHECK:         %[[SM:.+]] = arith.minsi %{{.+}}, %[[C32]] : index
# CHECK:         scf.for
# CHECK:         %[[N:.+]] = arith.subi %[[SM]], %[[SV]] : index
# CHECK:         scf.for %{{.+}} = %{{.+}} to %[[N]]

run(FINITE)
# The masked range stays in the partial loop.
# CHECK-LABEL: func.func @finite(
# CHECK-DAG:     %[[C4:.+]] = arith.constant 4 : index
# CHECK-DAG:     %[[C32:.+]] = arith.constant 32 : index
# CHECK:         %[[SV:.+]] = arith.minsi %{{.+}}, %[[C32]] : index
# CHECK-NOT:     arith.minsi
# CHECK:         %[[VIS:.+]] = scf.for
# CHECK-NOT:       arith.cmpi
# CHECK:         } {__reduction_loop__}
# CHECK:         %[[N:.+]] = arith.subi %[[C32]], %[[SV]] : index
# CHECK:         scf.for %[[IV:.+]] = %{{.+}} to %[[N]] step %[[C4]] iter_args(%{{.+}} = %[[VIS]])
# CHECK-NEXT:      arith.addi %[[IV]], %[[SV]] : index
# CHECK:           arith.cmpi sge

run(DATA)
# CHECK-LABEL: func.func @data(
# CHECK-NOT:     arith.minsi
# CHECK:         scf.for
# CHECK:           arith.cmpi sge
# CHECK:         } {__reduction_loop__}
# CHECK-NOT:     scf.for
# CHECK:         return
