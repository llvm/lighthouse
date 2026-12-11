"""
Utility to choose matmul tile size parameters for XeGPU targets.
"""

import copy
import json
from pathlib import Path
from .matmul_costmodel import generate_configs
from .xegpu_specs import XeGPUSpecs
from ..parameters import ScheduleParameters

DEFAULT_JSON_FILE = str(Path(__file__).parent / "matmul_params.json")


def load_param_database(json_file: str = DEFAULT_JSON_FILE) -> dict:
    """Key entries by shape and transpose flags; omitted flags default to False."""
    matmul_param_db = {}
    with open(json_file) as f:
        data = json.load(f)
        for entry in data:
            M = entry["m"]
            N = entry["n"]
            K = entry["k"]
            transpose_a = entry.setdefault("transpose_a", False)
            transpose_b = entry.setdefault("transpose_b", False)
            matmul_param_db[(M, N, K, transpose_a, transpose_b)] = entry
    return matmul_param_db


def get_heuristic_params(
    shape,
    transpose_a,
    transpose_b,
    gpu_specs,
    fixed_wg_tile,
    fixed_sg_tile,
    fixed_k_tile,
) -> dict:
    try:
        # Use cost model to generate tile sizes and take first config
        m, n, k = shape
        configs = generate_configs(
            m,
            n,
            k,
            gpu_specs,
            fixed_wg_tile=fixed_wg_tile,
            fixed_sg_tile=fixed_sg_tile,
            fixed_k_tile=fixed_k_tile,
            transpose_a=transpose_a,
            transpose_b=transpose_b,
            max_nb_configs=1,
            verbose=False,
        )
        if not configs:
            raise ValueError(
                f"Cost model did not return any valid configurations for matmul {shape}."
            )
        params = configs[0][1]
        return params
    except Exception as e:
        msg = f"Error generating parameters for shape {shape} using cost model: {e}"
        raise ValueError(msg) from e


def _as_key(tile):
    return tuple(tile) if tile is not None else None


class XeGPUParameterSelector:
    # Heuristic cost-model results shared by all selector instances.
    # The search is expensive and a model may contain many identical GEMMs.
    _heuristic_cache: dict[tuple, dict] = {}

    def __init__(self, device: str | None = None, json_file: str | None = None):
        if json_file is None:
            json_file = DEFAULT_JSON_FILE
        self.device = device if device is not None else "B70"
        self.gpu_specs = XeGPUSpecs.get(self.device)
        self.matmul_param_db = load_param_database(json_file)

    def get_parameters_dict(
        self,
        shape: tuple[int, int, int],
        transpose_a: bool = False,
        transpose_b: bool = False,
        **kwargs,
    ) -> dict:
        fixed_wg_tile = kwargs.get("wg_tile")
        fixed_sg_tile = kwargs.get("sg_tile")
        fixed_k_tile = kwargs.get("k_tile")

        def heuristic_params() -> dict:
            cache_key = (
                self.device,
                tuple(shape),
                transpose_a,
                transpose_b,
                _as_key(fixed_wg_tile),
                _as_key(fixed_sg_tile),
                fixed_k_tile,
            )
            cache = XeGPUParameterSelector._heuristic_cache
            if cache_key not in cache:
                cache[cache_key] = get_heuristic_params(
                    shape,
                    transpose_a,
                    transpose_b,
                    self.gpu_specs,
                    fixed_wg_tile,
                    fixed_sg_tile,
                    fixed_k_tile,
                )
            # Callers own the returned dict, so the cached entry is copied.
            return copy.deepcopy(cache[cache_key])

        key = (*shape, transpose_a, transpose_b)
        if key not in self.matmul_param_db:
            # not found in database, use heuristic
            return heuristic_params()
        params = self.matmul_param_db[key]
        wg_tile = (params["wg_m"], params["wg_n"])
        sg_tile = (params["sg_m"], params["sg_n"])
        if (
            (fixed_wg_tile is not None and wg_tile != tuple(fixed_wg_tile))
            or (fixed_sg_tile is not None and sg_tile != tuple(fixed_sg_tile))
            or (fixed_k_tile is not None and params["k_tile"] != fixed_k_tile)
        ):
            # database entry does not match fixed tile sizes, use heuristic
            return heuristic_params()
        return params

    def get_parameters(
        self,
        shape: tuple[int, int, int],
        transpose_a: bool = False,
        transpose_b: bool = False,
        **kwargs,
    ) -> ScheduleParameters:
        params_dict = self.get_parameters_dict(
            shape, transpose_a=transpose_a, transpose_b=transpose_b, **kwargs
        )
        return ScheduleParameters([params_dict])

    def get_parameters_for_layers(self, param_list: list[dict]) -> ScheduleParameters:
        return ScheduleParameters(
            [self.get_parameters_dict(**params) for params in param_list]
        )
