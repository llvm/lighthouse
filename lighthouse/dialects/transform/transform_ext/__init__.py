from .dialect import register_and_load
from .dialect import TransformExtensionDialect

from .ops.wrap_in_benching_func import wrap_in_benching_func
from .ops.assign_tile_sizes import assign_tile_sizes
from .ops.annotate_epilogue_loads import annotate_epilogue_loads
from .ops.get_named_attribute import get_named_attribute
from .ops.get_param_dict_entry import get_param_dict_entry
from .ops.get_tile_sizes import get_tile_sizes
from .ops.param_cmp_eq import param_cmp_eq
from .ops.replace import replace
from .ops.convert_func_results_to_args import convert_func_results_to_args
from .ops.deduplicate_gpu_modules import deduplicate_gpu_modules
from .ops.narrow_vector_contract_operands import narrow_vector_contract_operands
from .ops.emit_definite_failure import emit_definite_failure
from .ops.expand_output_destination import expand_output_destination
from .ops.expand_bool_to_float import expand_bool_to_float
from .ops.match_subgraph import match_subgraph
from .ops.extract_handle import extract_handle
from .ops.get_tileable_consumers import get_tileable_consumers
from .ops.get_tiling_sizes import get_tiling_sizes
from .ops.infer_xegpu_gemm_params import infer_xegpu_gemm_params
from .ops.infer_xegpu_prefetch_tile import infer_xegpu_prefetch_tile
from .ops.infer_gemm_store_layout import infer_gemm_store_layout
from .ops.infer_xegpu_attention_params import infer_xegpu_attention_params
from .ops.infer_xegpu_elementwise_params import infer_xegpu_elementwise_params
from .ops.infer_xegpu_reduction_params import infer_xegpu_reduction_params
from .ops.trace_producers import trace_producers
from .ops.reverse_handles import reverse_handles
from .ops.update_address_space import update_address_space
from .ops.filter_num_loops import filter_num_loops
from .ops.filter_elementwise import filter_elementwise
from .ops.fuse_elementwise_op import fuse_elementwise_op, fuse_elementwise_region
from .ops.fuse_forall_epilogue import fuse_forall_epilogue
from .ops.fold_reshape_ops_by_expansion import fold_reshape_ops_by_expansion
from .ops.fold_scalar_or_splat_constant import fold_scalar_or_splat_constant
from .ops.fold_tensor_vector_transfers import fold_tensor_vector_transfers
from .ops.fold_unit_dims_through_concat import fold_unit_dims_through_concat
from .ops.filter_by_name import filter_by_name
from .ops.filter_reduction_ops import filter_reduction_ops
from .ops.fuse_dependent_reduction_ops import fuse_dependent_reduction_ops
from .ops.split_dependent_reductions import split_dependent_reductions
from .ops.hoist_split_forall import hoist_split_forall
from .ops.filter_non_contraction_reductions import filter_non_contraction_reductions
from .ops.rewrite_attention_row_mask import rewrite_attention_row_mask
from .ops.filter_contraction_ops import filter_contraction_ops
from .ops.get_leading_unit_tile_sizes import get_leading_unit_tile_sizes
from .ops.move_offsets_to_subview import move_offsets_to_subview
from .ops.clear_tile_and_fuse_annotations import clear_tile_and_fuse_annotations
from .ops.compute_num_threads import compute_num_threads
from .ops.compute_sg_layout import compute_sg_layout
from .ops.get_fusion_roots import get_fusion_roots
from .ops.propagate_tile_sizes import propagate_tile_sizes
from .ops.tag_subgraphs import tag_subgraphs
from .ops.prepare_subgraphs import prepare_subgraphs
from .ops.collapse_parallel import collapse_parallel
from .ops.get_subgraph_ops import get_subgraph_ops
from .ops.clear_subgraph_tags import clear_subgraph_tags
from .utils.dependent_reduction_legality import REDUCTION_LOOP_ATTR_NAME
from .ops.sfc_remap_forall import sfc_remap_forall
from .ops.remove_asserts import remove_asserts
from .ops.sink_extract_slice_into_loop import sink_extract_slice_into_loop
from .ops.split_concat_output import split_concat_output
from .ops.rewrite_checked_embedding import rewrite_checked_embedding
from .ops.sink_normalization_past_contraction import (
    sink_normalization_past_contraction,
)
from .ops.move_contraction_scale_to_lhs import move_contraction_scale_to_lhs
from .ops.attn_algebra import (
    exp_to_exp2,
    fold_transpose_into_matmul,
    move_scale_to_lhs,
    sink_normalization,
)

__all__ = [
    "REDUCTION_LOOP_ATTR_NAME",
    "TransformExtensionDialect",
    "annotate_epilogue_loads",
    "assign_tile_sizes",
    "clear_subgraph_tags",
    "clear_tile_and_fuse_annotations",
    "collapse_parallel",
    "compute_num_threads",
    "compute_sg_layout",
    "convert_func_results_to_args",
    "deduplicate_gpu_modules",
    "emit_definite_failure",
    "expand_bool_to_float",
    "expand_output_destination",
    "extract_handle",
    "filter_by_name",
    "filter_contraction_ops",
    "filter_elementwise",
    "filter_non_contraction_reductions",
    "filter_num_loops",
    "filter_reduction_ops",
    "fold_reshape_ops_by_expansion",
    "fold_scalar_or_splat_constant",
    "fold_tensor_vector_transfers",
    "fold_unit_dims_through_concat",
    "fuse_dependent_reduction_ops",
    "fuse_elementwise_op",
    "fuse_elementwise_region",
    "fuse_forall_epilogue",
    "get_fusion_roots",
    "get_leading_unit_tile_sizes",
    "get_named_attribute",
    "get_param_dict_entry",
    "get_subgraph_ops",
    "get_tile_sizes",
    "get_tileable_consumers",
    "get_tiling_sizes",
    "infer_gemm_store_layout",
    "infer_xegpu_attention_params",
    "infer_xegpu_elementwise_params",
    "infer_xegpu_gemm_params",
    "infer_xegpu_prefetch_tile",
    "infer_xegpu_reduction_params",
    "match_subgraph",
    "move_contraction_scale_to_lhs",
    "fold_transpose_into_matmul",
    "split_dependent_reductions",
    "hoist_split_forall",
    "exp_to_exp2",
    "move_scale_to_lhs",
    "sink_normalization",
    "move_offsets_to_subview",
    "narrow_vector_contract_operands",
    "param_cmp_eq",
    "prepare_subgraphs",
    "propagate_tile_sizes",
    "register_and_load",
    "remove_asserts",
    "replace",
    "reverse_handles",
    "rewrite_attention_row_mask",
    "rewrite_checked_embedding",
    "sfc_remap_forall",
    "sink_extract_slice_into_loop",
    "sink_normalization_past_contraction",
    "split_concat_output",
    "tag_subgraphs",
    "trace_producers",
    "update_address_space",
    "wrap_in_benching_func",
]
