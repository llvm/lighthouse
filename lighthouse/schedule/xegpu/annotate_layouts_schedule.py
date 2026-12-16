from mlir import ir
from mlir.dialects import transform
from mlir.dialects.transform import xegpu

from lighthouse.schedule import schedule_boilerplate
import lighthouse.transform as lh_transform
from lighthouse.dialects.transform import transform_ext

from .matmul_constraints import (
    DPAS,
    PREFETCH_INST_DATA,
)


def add_prefetch(load_op, prefetch_nb, **layout):
    anytype = transform.AnyOpType.get()
    desc_op = xegpu.insert_prefetch(
        load_op,
        nb_prefetch=prefetch_nb,
    )
    pf_ops = transform.get_consumers_of_result(anytype, desc_op, 0)
    xegpu.set_anchor_layout(pf_ops, **layout)


def annotate_ab_load(
    dpas_op, index, load_op, layout_load, layout_dpas, layout_prefetch, prefetch_nb
):
    """Annotate A/B tile load op and dpas operand and insert prefetch ops."""
    anytype = transform.AnyOpType.get()
    user = transform.get_consumers_of_result(anytype, load_op, 0)

    # transposed case
    transpose_consumer_op = transform.select(anytype, user, "vector.transpose")
    with lh_transform.foreach(transpose_consumer_op):
        # Load op loads the transposed tile and thus sg_layout and sg_data
        # dimensions must be transposed. Keep inst_data which has been
        # validated in its current orientation.
        tr_load = layout_load.copy()
        tr_load["sg_layout"] = layout_load["sg_layout"][::-1]
        tr_load["sg_data"] = layout_load["sg_data"][::-1]
        tr_load["order"] = [0, 1]
        # annotate dpas op operand
        layout_dpas_order = layout_dpas.copy()
        layout_dpas_order["order"] = [1, 0]
        xegpu.set_anchor_layout(dpas_op, index=index, **layout_dpas_order)
        xegpu.set_anchor_layout(load_op, **tr_load)
        add_prefetch(load_op, prefetch_nb, **layout_prefetch)
        transform.yield_()

    # no transpose case
    op_names = ["xegpu.dpas", "arith.truncf"]
    dpas_consumer_op = transform.select(anytype, user, op_names[0])
    for name in op_names[1:]:
        maybe_consumer = transform.select(anytype, user, name)
        dpas_consumer_op = transform.merge_handles([dpas_consumer_op, maybe_consumer])
    with lh_transform.foreach(dpas_consumer_op):
        # annotate dpas op operand
        xegpu.set_anchor_layout(dpas_op, index=index, **layout_dpas)
        xegpu.set_anchor_layout(load_op, **layout_load)
        add_prefetch(load_op, prefetch_nb, **layout_prefetch)
        transform.yield_()


def annotate_gemm(
    gpu_func_op: ir.Operation,
    dpas_op: ir.Operation,
    force_sg_tile: tuple[int, int] | None = None,
    force_wg_tile: tuple[int, int] | None = None,
    force_k_tile: int | None = None,
    force_load_tile_a: tuple[int, int] | None = None,
    force_load_tile_b: tuple[int, int] | None = None,
    force_prefetch_tile_a: tuple[int, int] | None = None,
    force_prefetch_tile_b: tuple[int, int] | None = None,
    force_prefetch_a_nb: int | None = None,
    force_prefetch_b_nb: int | None = None,
    device: str | None = None,
):
    params = transform_ext.infer_xegpu_gemm_params(
        dpas_op,
        force_wg_tile=list(force_wg_tile) if force_wg_tile is not None else None,
        force_sg_tile=list(force_sg_tile) if force_sg_tile is not None else None,
        force_k_tile=force_k_tile,
        device=device,
    )

    def int_to_param(value: int):
        anyparam = transform.AnyParamType.get()
        i64 = ir.IntegerType.get_signless(64)
        return transform.ParamConstantOp(anyparam, ir.IntegerAttr.get(i64, value)).param

    wg_m = transform_ext.get_param_dict_entry(params, "wg_m")
    wg_n = transform_ext.get_param_dict_entry(params, "wg_n")
    sg_m = transform_ext.get_param_dict_entry(params, "sg_m")
    sg_n = transform_ext.get_param_dict_entry(params, "sg_n")
    k_tile = transform_ext.get_param_dict_entry(params, "k_tile")
    load_a_m = transform_ext.get_param_dict_entry(params, "load_a_m")
    load_a_k = transform_ext.get_param_dict_entry(params, "load_a_k")
    load_b_k = transform_ext.get_param_dict_entry(params, "load_b_k")
    load_b_n = transform_ext.get_param_dict_entry(params, "load_b_n")
    prefetch_a_m = transform_ext.get_param_dict_entry(params, "prefetch_a_m")
    prefetch_a_k = transform_ext.get_param_dict_entry(params, "prefetch_a_k")
    prefetch_b_k = transform_ext.get_param_dict_entry(params, "prefetch_b_k")
    prefetch_b_n = transform_ext.get_param_dict_entry(params, "prefetch_b_n")
    prefetch_a_nb = transform_ext.get_param_dict_entry(params, "prefetch_a_nb")
    prefetch_b_nb = transform_ext.get_param_dict_entry(params, "prefetch_b_nb")
    transpose_a = transform_ext.get_param_dict_entry(params, "transpose_a")
    transpose_b = transform_ext.get_param_dict_entry(params, "transpose_b")

    if force_load_tile_a is not None:
        load_a_m, load_a_k = [int_to_param(x) for x in force_load_tile_a]
    if force_load_tile_b is not None:
        load_b_k, load_b_n = [int_to_param(x) for x in force_load_tile_b]
    if force_prefetch_tile_a is not None:
        prefetch_a_m, prefetch_a_k = [int_to_param(x) for x in force_prefetch_tile_a]
    if force_prefetch_tile_b is not None:
        prefetch_b_k, prefetch_b_n = [int_to_param(x) for x in force_prefetch_tile_b]
    if force_prefetch_a_nb is not None:
        prefetch_a_nb = int_to_param(force_prefetch_a_nb)
    if force_prefetch_b_nb is not None:
        prefetch_b_nb = int_to_param(force_prefetch_b_nb)

    # Compute sg_layout[i] = wg_i // sg_i.
    sg_layout, _ = transform_ext.compute_sg_layout([wg_m, wg_n], [sg_m, sg_n])

    # Prefetch parent tile is (wg_m, k_tile)/(k_tile, wg_n); transpose_* reverses
    # its dims when the operand is loaded transposed.
    prefetch_layout_a, _ = transform_ext.compute_sg_layout(
        [wg_m, k_tile], [prefetch_a_m, prefetch_a_k], transpose=transpose_a
    )
    prefetch_layout_b, _ = transform_ext.compute_sg_layout(
        [k_tile, wg_n], [prefetch_b_k, prefetch_b_n], transpose=transpose_b
    )

    anyvalue = transform.AnyValueType.get()
    anytype = transform.AnyOpType.get()

    # matmul matrix shapes
    sg_tile_a = [sg_m, k_tile]
    sg_tile_b = [k_tile, sg_n]
    load_tile_a = [load_a_m, load_a_k]
    load_tile_b = [load_b_k, load_b_n]
    prefetch_tile_a = [prefetch_a_m, prefetch_a_k]
    prefetch_tile_b = [prefetch_b_k, prefetch_b_n]

    load_op_a = xegpu.get_load_op(transform.get_operand(anyvalue, dpas_op, [0]))
    load_op_b = xegpu.get_load_op(transform.get_operand(anyvalue, dpas_op, [1]))

    # A tile load layout
    layout_load_a = {
        "sg_layout": sg_layout,
        "sg_data": sg_tile_a,
        "inst_data": load_tile_a,
    }
    # A tile dpas layout
    layout_dpas_a = layout_load_a.copy()
    layout_dpas_a["inst_data"] = DPAS.A_TILE
    # A tile prefetch layout
    layout_prefetch_a = {
        "sg_layout": prefetch_layout_a,
        "sg_data": prefetch_tile_a,
        "inst_data": PREFETCH_INST_DATA,
    }
    annotate_ab_load(
        dpas_op,
        0,
        load_op_a,
        layout_load_a,
        layout_dpas_a,
        layout_prefetch_a,
        prefetch_a_nb,
    )

    # B tile load layout
    layout_load_b = {
        "sg_layout": sg_layout,
        "sg_data": sg_tile_b,
        "inst_data": load_tile_b,
    }
    # B tile dpas layout
    layout_dpas_b = layout_load_b.copy()
    layout_dpas_b["inst_data"] = DPAS.B_TILE
    # B tile prefetch layout
    layout_prefetch_b = {
        "sg_layout": prefetch_layout_b,
        "sg_data": prefetch_tile_b,
        "inst_data": PREFETCH_INST_DATA,
    }
    annotate_ab_load(
        dpas_op,
        1,
        load_op_b,
        layout_load_b,
        layout_dpas_b,
        layout_prefetch_b,
        prefetch_b_nb,
    )
    # C tile layout
    output_layout = {
        "sg_layout": sg_layout,
        "sg_data": [sg_m, sg_n],
        "inst_data": DPAS.C_TILE,
    }
    # C tile dpas anchor layout
    xegpu.set_anchor_layout(dpas_op, index=2, **output_layout)

    store_op_c = lh_transform.match_op(gpu_func_op, "xegpu.store_nd")
    with lh_transform.foreach(store_op_c) as store:
        store_layout = transform_ext.infer_gemm_store_layout(
            dpas_op, store, **output_layout
        )
        transform.annotate(store, "layout", param=store_layout)
        transform.yield_()

    transform_ext.annotate_epilogue_loads(store_op_c)

    lh_transform.cleanup(gpu_func_op)

    # hoist desc ops out of reduction loop
    k_loop = transform.get_parent_op(
        anytype, dpas_op, op_name="scf.for", deduplicate=True
    )
    transform.apply_licm(k_loop)

    lh_transform.cleanup(gpu_func_op)


def annotate_reduction(
    gpu_func: ir.Operation,
    anchor_op: ir.Operation,
    force_sg_tile: tuple[int, int] | None = None,
):
    wg_tile, sg_tile, reduction_tile = transform_ext.infer_xegpu_reduction_params(
        anchor_op,
        force_sg_tile=list(force_sg_tile) if force_sg_tile is not None else None,
    )
    sg_layout, sg_data = transform_ext.compute_sg_layout(
        wg_tile, sg_tile, reduction_tile
    )
    # Annotate the first store op
    store_nd_ops = lh_transform.match_op(gpu_func, "xegpu.store_nd")
    store_op = transform_ext.extract_handle(store_nd_ops, 0, silenceable=True)
    xegpu.set_anchor_layout(store_op, sg_layout=sg_layout, sg_data=sg_data)


def annotate_attention(
    gpu_func: ir.Operation,
    anchor_op: ir.Operation,
    force_sg_tile: tuple[int, ...] | None = None,
    force_nb_prefetch: int | None = None,
    force_prefetch_tile: tuple[int, int] | None = None,
    force_q_load_tile: tuple[int, int] | None = None,
    force_v_load_tile: tuple[int, int] | None = None,
    device: str | None = None,
):
    # Convert force_sg_tile from global problem shape to local 2D problem.
    # global sg tile: [0, n, 0] -> [n, 0]
    # global sg tile: [0, 0, n] -> [n, 0]
    # global sg tile: [0, 0, 0, n, 0] -> [n, 0]
    if force_sg_tile is not None:
        force_sg_tile = list(force_sg_tile)
        while force_sg_tile and force_sg_tile[0] == 0:
            force_sg_tile = force_sg_tile[1:]
        if not force_sg_tile or force_sg_tile[-1] != 0:
            force_sg_tile.append(0)

    # Infer tile sizes as 2D vectors
    wg_tile_vec, sg_tile_vec, red_tile_vec, d_head = (
        transform_ext.infer_xegpu_attention_params(
            anchor_op, force_sg_tile=force_sg_tile
        )
    )

    anytype = transform.AnyOpType.get()

    def int_to_param(value):
        anyparam = transform.AnyParamType.get()
        i64 = ir.IntegerType.get_signless(64)
        return transform.ParamConstantOp(anyparam, ir.IntegerAttr.get(i64, value)).param

    # At xegpu level attention problem is 2D:
    # Q@K^T dpas: (wg_rows, d_head) * (d_head, red_tile) = (wg_rows, red_tile)
    # P@V dpas: (wg_rows, red_tile) * (red_tile, d_head) = (wg_rows, d_head)

    red_tile = transform_ext.extract_handle(red_tile_vec, 1)
    sg_rows = transform_ext.extract_handle(sg_tile_vec, 0)

    # K and V tiles are not distributed but shared among SGs.
    # They appear as the B operand in the Q@K^T and P@V DPAS ops.
    kv_sg_layout = [1, 1]
    # Both load the full local tile.
    v_sg_data = [red_tile, d_head]
    kv_load_sg_data = [red_tile, d_head]
    # Load K column-major so that the transpose feeding the DPAS is a no-op.
    kt_sg_data = [d_head, red_tile]
    k_load_order = [0, 1]
    # Q@K^T DPAS result tile shape
    qk_sg_data = [sg_rows, red_tile]

    # Compute output layout from tile sizes
    result_tile = transform.merge_handles([int_to_param(0), d_head])
    out_sg_layout, out_sg_data = transform_ext.compute_sg_layout(
        wg_tile_vec, sg_tile_vec, result_tile
    )

    # Annotate the final store op
    store_nd_ops = lh_transform.match_op(gpu_func, "xegpu.store_nd")
    store_op = transform_ext.extract_handle(store_nd_ops, 0, silenceable=True)
    xegpu.set_anchor_layout(store_op, sg_layout=out_sg_layout, sg_data=out_sg_data)

    # Follow the DPAS operands: auxiliary loads (e.g. a mask) can precede K or V.
    # All Q@K^T DPAS ops share the Q load ahead of the reduction loops.
    dpas_ops = lh_transform.match_op(gpu_func, "xegpu.dpas")
    qk_dpas_op = transform_ext.extract_handle(dpas_ops, 0, silenceable=True)
    anyvalue = transform.AnyValueType.get()
    q_load = xegpu.get_load_op(transform.get_operand(anyvalue, qk_dpas_op, [0]))

    q_load_inst_data = list(DPAS.A_TILE)
    if force_q_load_tile is not None:
        assert len(force_q_load_tile) == 2, "force_q_load_tile must have length 2"
        q_load_inst_data = list(force_q_load_tile)
    xegpu.set_anchor_layout(
        q_load,
        sg_layout=out_sg_layout,
        sg_data=out_sg_data,
        inst_data=q_load_inst_data,
    )

    # Load V in dpas B-operand granularity (16 reduction rows) so tiles of 16
    # keys are valid.
    v_load_inst_data = [16, 32]
    if force_v_load_tile is not None:
        assert len(force_v_load_tile) == 2, "force_v_load_tile must have length 2"
        v_load_inst_data = list(force_v_load_tile)

    # Only K/V loads have the [red_tile, d_head] prefetch shape; auxiliary
    # loads such as an external mask can have a different tile orientation.
    nb_prefetch = 1 if force_nb_prefetch is None else force_nb_prefetch
    if nb_prefetch > 0:
        prefetch_shape = [red_tile, d_head]
        if force_prefetch_tile is not None:
            assert len(force_prefetch_tile) == 2, (
                "force_prefetch_tile must have length 2"
            )
            prefetch_sg_data = [int_to_param(x) for x in force_prefetch_tile]
            prefetch_sg_layout, _ = transform_ext.compute_sg_layout(
                prefetch_shape, prefetch_sg_data
            )
        else:
            num_subgroups = transform_ext.compute_num_threads(wg_tile_vec, sg_tile_vec)
            prefetch_sg_layout, prefetch_sg_data = (
                transform_ext.infer_xegpu_prefetch_layout(
                    prefetch_shape, num_subgroups=num_subgroups, device=device
                )
            )
        prefetch_inst_data = list(prefetch_sg_data)

    # Each reduction loop holds one Q@K^T and one P@V DPAS op with their own
    # K/V loads. A causal mask can split the reduction into several loops; if
    # the reduction has a single iteration, the parent is the gpu.func itself.
    dpas_parents = transform.get_parent_op(anytype, dpas_ops, deduplicate=True)
    with lh_transform.foreach(dpas_parents) as dpas_parent:
        loop_dpas_ops = lh_transform.match_op(dpas_parent, "xegpu.dpas")
        qk_dpas_op = transform_ext.extract_handle(loop_dpas_ops, 0, silenceable=True)
        pv_dpas_op = transform_ext.extract_handle(loop_dpas_ops, 1, silenceable=True)
        k_load = xegpu.get_load_op(transform.get_operand(anyvalue, qk_dpas_op, [1]))
        v_load = xegpu.get_load_op(transform.get_operand(anyvalue, pv_dpas_op, [1]))

        xegpu.set_anchor_layout(
            k_load,
            sg_layout=kv_sg_layout,
            sg_data=kv_load_sg_data,
            order=k_load_order,
        )
        xegpu.set_anchor_layout(
            v_load,
            sg_layout=kv_sg_layout,
            sg_data=kv_load_sg_data,
            inst_data=v_load_inst_data,
        )

        # Layouts for the Q@K^T dpas:
        # Index 0: Q layout
        xegpu.set_anchor_layout(
            qk_dpas_op,
            sg_layout=out_sg_layout,
            sg_data=out_sg_data,
            index=0,
        )
        # Index 1: K^T layout
        xegpu.set_anchor_layout(
            qk_dpas_op,
            sg_layout=kv_sg_layout,
            sg_data=kt_sg_data,
            index=1,
        )
        # Index 2: QK output layout
        xegpu.set_anchor_layout(
            qk_dpas_op,
            sg_layout=out_sg_layout,
            sg_data=qk_sg_data,
            index=2,
        )

        # Layouts for the P@V dpas:
        # Index 0: QK (attention weights) layout
        xegpu.set_anchor_layout(
            pv_dpas_op,
            sg_layout=out_sg_layout,
            sg_data=qk_sg_data,
            index=0,
        )
        # Index 1: V layout
        xegpu.set_anchor_layout(
            pv_dpas_op,
            sg_layout=kv_sg_layout,
            sg_data=v_sg_data,
            index=1,
        )
        # Index 2: Output layout
        xegpu.set_anchor_layout(
            pv_dpas_op,
            sg_layout=out_sg_layout,
            sg_data=out_sg_data,
            index=2,
        )

        if nb_prefetch > 0:
            kv_loads = transform.merge_handles([k_load, v_load])
            with lh_transform.foreach(kv_loads) as load_op:
                parent_for = transform.get_parent_op(
                    anytype, load_op, op_name="scf.for", allow_empty_results=True
                )
                with lh_transform.foreach(parent_for):
                    add_prefetch(
                        load_op,
                        nb_prefetch,
                        sg_layout=prefetch_sg_layout,
                        sg_data=prefetch_sg_data,
                        inst_data=prefetch_inst_data,
                    )
                    transform.yield_()
                transform.yield_()
        transform.yield_()
    if nb_prefetch > 0:
        lh_transform.cleanup(gpu_func)


def annotate_elementwise(gpu_func: ir.Value[transform.AnyOpType]):
    """Anchor stores with shape-derived SG tiles and propagate layouts to loads."""
    # Check that the kernel does not contain contract or reduction ops.
    unsupported = lh_transform.match_op(
        gpu_func,
        ["xegpu.dpas", "vector.contract", "vector.multi_reduction", "vector.reduction"],
    )
    # Check matched op count; match_operation_empty fails on multi-op handles
    anyparam = transform.AnyParamType.get()
    num_unsupported = transform.num_associations(anyparam, unsupported)
    zero = transform.ParamConstantOp(
        anyparam, ir.IntegerAttr.get(ir.IntegerType.get_signless(64), 0)
    ).param
    transform.match_param_cmpi(num_unsupported, zero, transform.MatchCmpIPredicate.eq)

    # Check that there's at least one store op to anchor.
    stores = lh_transform.match_op(gpu_func, ["xegpu.store_nd", "xegpu.store"])
    transform_ext.extract_handle(stores, 0, silenceable=True)
    with lh_transform.foreach(stores) as store:
        wg_tile, sg_tile = transform_ext.infer_xegpu_elementwise_params(store)
        dimensions = lh_transform.foreach(
            wg_tile,
            sg_tile,
            result_types=[transform.AnyParamType.get()] * 2,
        )
        with dimensions as (wg_dim, sg_dim):
            sg_layout, sg_data = transform_ext.compute_sg_layout(
                wg_dim, sg_dim, ndims=1
            )
            transform.yield_([sg_layout[0], sg_data[0]])
        xegpu.set_anchor_layout(
            store,
            sg_layout=dimensions.results[0],
            sg_data=dimensions.results[1],
        )
        transform.yield_()
    transform_ext.annotate_epilogue_loads(stores)


def analyze_and_annotate_gpu_func(
    gpu_func_op: ir.Operation,
    sg_tile: tuple[int, int] | None = None,
    nb_prefetch: int | None = None,
    prefetch_tile: tuple[int, int] | None = None,
    q_load_tile: tuple[int, int] | None = None,
    v_load_tile: tuple[int, int] | None = None,
    wg_tile: tuple[int, int] | None = None,
    k_tile: int | None = None,
    load_tile_a: tuple[int, int] | None = None,
    load_tile_b: tuple[int, int] | None = None,
    prefetch_tile_a: tuple[int, int] | None = None,
    prefetch_tile_b: tuple[int, int] | None = None,
    prefetch_a_nb: int | None = None,
    prefetch_b_nb: int | None = None,
    device: str | None = None,
):
    """
    Analyzes a GPU function operation and annotates it with layout information
    for attention, GEMM, reduction, or elementwise kernels.

    Args:
        gpu_func_op (ir.Operation): The GPU function operation to analyze and annotate.
        sg_tile (tuple[int, int] | None): Optional forced subgroup tile size.
        nb_prefetch (int | None): Optional number of prefetches.
        prefetch_tile (tuple[int, int] | None): Optional prefetch tile size.
        q_load_tile (tuple[int, int] | None): Optional Q load tile size for attention.
        v_load_tile (tuple[int, int] | None): Optional V load tile size for attention.
    """

    alt = lh_transform.alternatives(
        gpu_func_op, num_alternatives=5, result_types=[gpu_func_op.type]
    )
    with alt.region(0) as gpu_func:
        # Attention layer case; has both dpas and reduction ops
        dpas_ops = lh_transform.match_op(gpu_func, "xegpu.dpas")
        dpas_op = transform_ext.extract_handle(dpas_ops, 0, silenceable=True)
        anchor_op = lh_transform.match_op(gpu_func, "vector.multi_reduction")
        anchor_op = transform_ext.extract_handle(anchor_op, 0, silenceable=True)
        annotate_attention(
            gpu_func,
            dpas_op,
            force_sg_tile=sg_tile,
            force_nb_prefetch=nb_prefetch,
            force_prefetch_tile=prefetch_tile,
            force_q_load_tile=q_load_tile,
            force_v_load_tile=v_load_tile,
            device=device,
        )
        transform.yield_([gpu_func])
    with alt.region(1) as gpu_func:
        # GEMM case; assume there's only one DPAS operation in the gpu.func
        dpas_ops = lh_transform.match_op(gpu_func, "xegpu.dpas")
        dpas_op = transform_ext.extract_handle(dpas_ops, 0, silenceable=True)
        annotate_gemm(
            gpu_func,
            dpas_op,
            force_sg_tile=sg_tile,
            force_wg_tile=wg_tile,
            force_k_tile=k_tile,
            force_load_tile_a=load_tile_a,
            force_load_tile_b=load_tile_b,
            force_prefetch_tile_a=prefetch_tile_a,
            force_prefetch_tile_b=prefetch_tile_b,
            force_prefetch_a_nb=prefetch_a_nb,
            force_prefetch_b_nb=prefetch_b_nb,
            device=device,
        )
        transform.yield_([gpu_func])
    with alt.region(2) as gpu_func:
        # Reduction case; match vector.multi_reduction op
        anchor_op = lh_transform.match_op(gpu_func, "vector.multi_reduction")
        anchor_op = transform_ext.extract_handle(anchor_op, 0, silenceable=True)
        annotate_reduction(gpu_func, anchor_op, force_sg_tile=sg_tile)
        transform.yield_([gpu_func])
    with alt.region(3) as gpu_func:
        annotate_elementwise(gpu_func)
        transform.yield_([gpu_func])
    with alt.region(4) as gpu_func:
        # Exhausting all real alternatives is a hard error, not a recoverable
        # silenceable failure.
        transform_ext.emit_definite_failure(
            gpu_func,
            message="annotate_layouts: Could not apply any of the defined patterns.",
        )
        transform.yield_([gpu_func])


def annotate_layouts_schedule(
    sg_tile: tuple[int, int] | None = None,
    nb_prefetch: int | None = None,
    prefetch_tile: tuple[int, int] | None = None,
    q_load_tile: tuple[int, int] | None = None,
    v_load_tile: tuple[int, int] | None = None,
    wg_tile: tuple[int, int] | None = None,
    k_tile: int | None = None,
    load_tile_a: tuple[int, int] | None = None,
    load_tile_b: tuple[int, int] | None = None,
    prefetch_tile_a: tuple[int, int] | None = None,
    prefetch_tile_b: tuple[int, int] | None = None,
    prefetch_a_nb: int | None = None,
    prefetch_b_nb: int | None = None,
    device: str | None = None,
) -> ir.Module:
    """
    Adds xegpu layout annotations and prefetch ops to relevant ops.

    Args:
        sg_tile (tuple[int, int] | None): Optional forced subgroup tile size.
        nb_prefetch (int | None): Optional number of prefetches.
        prefetch_tile (tuple[int, int] | None): Optional prefetch tile size.
        q_load_tile (tuple[int, int] | None): Optional Q load tile size for attention.
        v_load_tile (tuple[int, int] | None): Optional V load tile size for attention.
    Returns:
        Schedule module.
    """

    with schedule_boilerplate() as (schedule, named_seq):
        gpu_func_ops = lh_transform.match_op(named_seq.bodyTarget, "gpu.func")
        with lh_transform.foreach(gpu_func_ops) as gpu_func_op:
            analyze_and_annotate_gpu_func(
                gpu_func_op,
                sg_tile=sg_tile,
                nb_prefetch=nb_prefetch,
                prefetch_tile=prefetch_tile,
                q_load_tile=q_load_tile,
                v_load_tile=v_load_tile,
                wg_tile=wg_tile,
                k_tile=k_tile,
                load_tile_a=load_tile_a,
                load_tile_b=load_tile_b,
                prefetch_tile_a=prefetch_tile_a,
                prefetch_tile_b=prefetch_tile_b,
                prefetch_a_nb=prefetch_a_nb,
                prefetch_b_nb=prefetch_b_nb,
                device=device,
            )
            transform.yield_()
        transform.yield_()

    return schedule
