from __future__ import annotations
from dataclasses import dataclass, replace
import hashlib
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from similarity.configs import AlignmentConfig
from similarity.metric.sim3d import (
    grid_include_zero,
    make_sp3d_target_cache,
    prepare_sigma_axis_interpolation,
    sigma_profile_4d,
    sigma_profile_4d_on_grid_prebinned_active_arrays,
    sim3d_cached_active,
)
from similarity.metric.sms import SMS
from similarity.molecule import FrozenMolecule
from similarity.surface import SurfaceArrays, as_surface_arrays, center_surface_by_area, max_surface_radius

SurfaceLike = pd.DataFrame | FrozenMolecule | SurfaceArrays


@dataclass(frozen=True, slots=True)
class PreparedProbe:
    """Centered probe surface reused across many pose evaluations."""

    surface: SurfaceArrays
    center: np.ndarray
    radius: float
    sigma_left_idx: np.ndarray
    sigma_w_left: np.ndarray
    sigma_w_right: np.ndarray
    sigma_grid: np.ndarray


@dataclass(frozen=True, slots=True)
class PreparedTarget:
    """Prepared target data reused across many probe alignments."""

    surface: SurfaceArrays
    center: np.ndarray
    radius: float
    cube_half: float
    grid_step: float
    x_centers: np.ndarray
    y_centers: np.ndarray
    z_centers: np.ndarray
    sigma_grid: np.ndarray
    target_cache: object
    sms: SMS
    coarse_levels: tuple[PreparedTarget, ...] = ()


def _wrap_pi(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def get_rotation_matrix(angles: np.ndarray) -> np.ndarray:
    return Rotation.from_euler("XYZ", np.asarray(angles).reshape(3)).as_matrix()


def _require_sigma_range(
    surface: SurfaceArrays,
    sigma_range: tuple[float, float],
    *,
    name: str,
) -> None:
    low, high = sigma_range
    v_min = float(surface.sigma.min())
    v_max = float(surface.sigma.max())
    if v_min < low - 1e-12 or v_max > high + 1e-12:
        raise ValueError(
            f"{name} sigma range [{v_min:.4g}, {v_max:.4g}] lies outside "
            f"AlignmentConfig.sigma_range [{low:.4g}, {high:.4g}]."
        )


def _resolve_grid_schedule(cfg: AlignmentConfig) -> tuple[float, ...]:
    final_step = cfg.grid_step
    if cfg.grid_schedule is None:
        if final_step <= 0.5 + 1e-12:
            raw_steps = (2.0, 1.0, final_step)
        elif final_step <= 1.0 + 1e-12:
            raw_steps = (2.0, final_step)
        else:
            raw_steps = (final_step,)
    else:
        raw_steps = tuple(cfg.grid_schedule) or (final_step,)
        if abs(raw_steps[-1] - final_step) > 1e-12:
            raw_steps = raw_steps + (final_step,)

    steps: list[float] = []
    for step in raw_steps:
        if not any(abs(step - known) <= 1e-12 for known in steps):
            steps.append(step)
    return tuple(steps)


def _translation_bounds(probe_radius: float, cube_half: float) -> tuple[float, float]:
    bound = cube_half - probe_radius
    if bound < 0.0:
        raise ValueError("Probe does not fit into target cube, increase margin.")
    return -bound, bound


def _search_bounds(
    prepared_target: PreparedTarget,
    prepared_probe: PreparedProbe,
) -> list[tuple[float, float]]:
    low, high = _translation_bounds(prepared_probe.radius, prepared_target.cube_half)
    return [(low, high)] * 3 + [(-np.pi, np.pi)] * 3


def _transform_xyz(xyz: np.ndarray, params: np.ndarray) -> np.ndarray:
    params_arr = np.asarray(params)
    return xyz @ get_rotation_matrix(params_arr[3:6]).T + params_arr[:3]


def _clip_params_to_bounds(
    params: np.ndarray,
    bounds: list[tuple[float, float]],
) -> np.ndarray:
    clipped = np.array(params, copy=True)
    for idx, (low, high) in enumerate(bounds[:3]):
        clipped[idx] = min(max(clipped[idx], low), high)
    clipped[3:6] = _wrap_pi(clipped[3:6])
    return clipped


def _matrix_to_euler_xyz(matrix: np.ndarray) -> np.ndarray:
    return _wrap_pi(Rotation.from_matrix(matrix).as_euler("XYZ"))


def _prepare_target_from_centered_surface(
    centered_surface: SurfaceArrays,
    center: np.ndarray,
    cfg: AlignmentConfig,
) -> PreparedTarget:
    radius = max_surface_radius(centered_surface)
    levels: list[PreparedTarget] = []

    for step in _resolve_grid_schedule(cfg):
        cube_half = float(np.ceil((radius + cfg.margin) / step) * step)
        sp3d_target, (xg, yg, zg, sigma_grid) = sigma_profile_4d(
            centered_surface,
            grid_step=step,
            sigma_bin_width=cfg.sigma_bin_width,
            sigma_range=cfg.sigma_range,
            x_min=-cube_half,
            x_max=cube_half,
            y_min=-cube_half,
            y_max=cube_half,
            z_min=-cube_half,
            z_max=cube_half,
        )
        sms = SMS(sigma_grid)
        levels.append(
            PreparedTarget(
                surface=centered_surface,
                center=np.ascontiguousarray(center),
                radius=radius,
                cube_half=cube_half,
                grid_step=step,
                x_centers=np.ascontiguousarray(xg),
                y_centers=np.ascontiguousarray(yg),
                z_centers=np.ascontiguousarray(zg),
                sigma_grid=np.ascontiguousarray(sigma_grid),
                target_cache=make_sp3d_target_cache(
                    sp3d_target,
                    sms_obj=sms,
                    area_tol=cfg.area_tol,
                ),
                sms=sms,
            )
        )

    fine = levels[-1]
    return fine if len(levels) == 1 else replace(fine, coarse_levels=tuple(levels[:-1]))


def prepare_target(
    target_segments: SurfaceLike,
    cfg: AlignmentConfig = AlignmentConfig(),
) -> PreparedTarget:
    surface = as_surface_arrays(target_segments)
    centered_surface, center = center_surface_by_area(surface)
    _require_sigma_range(centered_surface, cfg.sigma_range, name="target")
    return _prepare_target_from_centered_surface(centered_surface, center, cfg)


def _prepare_probe_from_centered_surface(
    centered_surface: SurfaceArrays,
    center: np.ndarray,
    cfg: AlignmentConfig,
) -> PreparedProbe:
    _require_sigma_range(centered_surface, cfg.sigma_range, name="probe")
    sigma_grid = grid_include_zero(*cfg.sigma_range, cfg.sigma_bin_width)
    sigma_left_idx, sigma_w_left, sigma_w_right = prepare_sigma_axis_interpolation(
        centered_surface.sigma,
        sigma_grid,
    )
    return PreparedProbe(
        surface=centered_surface,
        center=np.ascontiguousarray(center),
        radius=max_surface_radius(centered_surface),
        sigma_left_idx=np.ascontiguousarray(sigma_left_idx, dtype=np.int64),
        sigma_w_left=np.ascontiguousarray(sigma_w_left),
        sigma_w_right=np.ascontiguousarray(sigma_w_right),
        sigma_grid=np.ascontiguousarray(sigma_grid),
    )


def prepare_probe(
    probe_segments: SurfaceLike,
    cfg: AlignmentConfig = AlignmentConfig(),
) -> PreparedProbe:
    """Center the probe in the original input frame."""
    surface = as_surface_arrays(probe_segments)
    centered_surface, center = center_surface_by_area(surface)
    return _prepare_probe_from_centered_surface(centered_surface, center, cfg)


def score_pose(
    prepared_target: PreparedTarget,
    prepared_probe: PreparedProbe,
    params: np.ndarray,
    *,
    area_tol: float = 1e-12,
) -> float:
    """Evaluate one rigid probe pose against a prepared target."""
    if not np.array_equal(prepared_probe.sigma_grid, prepared_target.sigma_grid):
        raise ValueError("Prepared probe sigma grid does not match the prepared target grid.")

    xyz = _transform_xyz(prepared_probe.surface.xyz, params)
    if np.any(np.abs(xyz) > prepared_target.cube_half + 1e-12):
        return 0.0

    spatial_idx_probe, sp3d_probe_active = sigma_profile_4d_on_grid_prebinned_active_arrays(
        xyz,
        prepared_probe.surface.area,
        prepared_probe.sigma_left_idx,
        prepared_probe.sigma_w_left,
        prepared_probe.sigma_w_right,
        x_centers=prepared_target.x_centers,
        y_centers=prepared_target.y_centers,
        z_centers=prepared_target.z_centers,
        sigma_bins=prepared_target.sigma_grid,
        area_tol=area_tol,
    )
    return sim3d_cached_active(
        prepared_target.target_cache,
        spatial_idx_probe,
        sp3d_probe_active,
        sms_obj=prepared_target.sms,
        area_tol=area_tol,
    )


def score_fixed_pose(
    target_segments: SurfaceLike,
    probe_segments: SurfaceLike,
    cfg: AlignmentConfig = AlignmentConfig(),
) -> float:
    prepared_target = prepare_target(target_segments, cfg)
    prepared_probe = prepare_probe(probe_segments, cfg)
    prepared_target = _prepare_pair_specific_target(prepared_target, prepared_probe, cfg)
    return score_pose(prepared_target, prepared_probe, np.zeros(6), area_tol=cfg.area_tol)


def _prepare_pair_specific_target(
    prepared_target: PreparedTarget,
    prepared_probe: PreparedProbe,
    cfg: AlignmentConfig,
) -> PreparedTarget:
    desired_half = (
        np.ceil((max(prepared_target.radius, prepared_probe.radius) + cfg.margin) / cfg.grid_step)
        * cfg.grid_step
    )
    if prepared_target.cube_half + 1e-12 >= desired_half:
        return prepared_target

    return _prepare_target_from_centered_surface(
        prepared_target.surface,
        prepared_target.center,
        replace(cfg, margin=cfg.margin + max(0.0, prepared_probe.radius - prepared_target.radius)),
    )


def _surface_canonical_key(surface: SurfaceArrays) -> tuple[float, float, float, int, str]:
    cached = surface.meta.get("_canonical_key")
    if isinstance(cached, tuple):
        return cached

    xyz = np.round(surface.xyz, decimals=8)
    area = np.round(surface.area, decimals=10)
    sigma = np.round(surface.sigma, decimals=10)

    digest = hashlib.blake2b(digest_size=16)
    digest.update(xyz.tobytes())
    digest.update(area.tobytes())
    digest.update(sigma.tobytes())

    key = (
        -round(max_surface_radius(surface), 8),
        -round(np.sum(surface.area), 8),
        -round(np.sum(np.abs(surface.sigma) * surface.area), 8),
        -surface.n_segments,
        digest.hexdigest(),
    )
    surface.meta["_canonical_key"] = key
    return key


def _invert_pose_params(params: np.ndarray) -> np.ndarray:
    params_arr = np.asarray(params).reshape(6)
    rotation = get_rotation_matrix(params_arr[3:6])
    inverse = np.zeros(6)
    inverse[:3] = -params_arr[:3] @ rotation
    inverse[3:6] = _matrix_to_euler_xyz(rotation.T)
    return inverse


def _run_single_path_stage(
    prepared_target: PreparedTarget,
    prepared_probe: PreparedProbe,
    cfg: AlignmentConfig,
    *,
    start_params: np.ndarray,
) -> dict[str, object]:
    bounds = _search_bounds(prepared_target, prepared_probe)
    eval_cache: dict[bytes, tuple[float, np.ndarray]] = {}
    local_calls = 0

    def evaluate(params: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal local_calls
        clipped = _clip_params_to_bounds(params, bounds)
        key = clipped.tobytes()
        cached = eval_cache.get(key)
        if cached is not None:
            return cached
        result = (
            score_pose(prepared_target, prepared_probe, clipped, area_tol=cfg.area_tol),
            clipped,
        )
        local_calls += 1
        eval_cache[key] = result
        return result

    current_sim, current = evaluate(np.asarray(start_params))
    best_sim = current_sim
    best_params = current.copy()
    translate_step = prepared_target.grid_step if cfg.search_translate_step is None else cfg.search_translate_step
    rotate_step = np.pi / 4
    translate_tol = 0.01
    rotate_tol = np.deg2rad(0.1)
    stop_reason = "maxiter_reached"

    for _ in range(max(1, cfg.maxiter)):
        next_sim = current_sim
        next_params = current.copy()

        for offset, step in ((0, translate_step), (3, rotate_step)):
            for axis in range(offset, offset + 3):
                for sign in (-1.0, 1.0):
                    delta = np.zeros(6)
                    delta[axis] = sign * step
                    candidate_sim, candidate_params = evaluate(current + delta)
                    if candidate_sim > next_sim + 1e-12:
                        next_sim = candidate_sim
                        next_params = candidate_params.copy()

        if next_sim > current_sim + 1e-12:
            current = next_params
            current_sim = next_sim
            if current_sim > best_sim + 1e-12:
                best_sim = current_sim
                best_params = current.copy()
            continue

        new_translate_step = max(translate_step * 0.5, translate_tol)
        new_rotate_step = max(rotate_step * 0.5, rotate_tol)
        if (
            abs(new_translate_step - translate_step) <= 1e-15
            and abs(new_rotate_step - rotate_step) <= 1e-15
        ):
            stop_reason = "converged"
            break
        translate_step = new_translate_step
        rotate_step = new_rotate_step

    return {
        "best_params": best_params.copy(),
        "final_similarity": best_sim,
        "nfev": local_calls,
        "stop_reason": stop_reason,
    }


def align_prepared(
    prepared_target: PreparedTarget,
    prepared_probe: PreparedProbe,
    cfg: AlignmentConfig = AlignmentConfig(),
) -> tuple[float, np.ndarray, dict[str, object]]:
    prepared_target = _prepare_pair_specific_target(prepared_target, prepared_probe, cfg)
    search_levels = tuple(prepared_target.coarse_levels) + (prepared_target,)

    total_nfev = 0
    best_sim = 0.0
    best_params = np.zeros(6)
    stop_reason = "maxiter_reached"
    stage_start_params = np.zeros(6)

    for stage_idx, level in enumerate(search_levels):
        is_final = stage_idx + 1 == len(search_levels)
        stage_cfg = cfg
        if not is_final:
            coarse_maxiter = cfg.coarse_maxiter
            if coarse_maxiter is None:
                coarse_maxiter = max(40, min(cfg.maxiter, max(60, cfg.maxiter // 4)))
            stage_cfg = replace(cfg, maxiter=coarse_maxiter)

        stage = _run_single_path_stage(level, prepared_probe, stage_cfg, start_params=stage_start_params)
        total_nfev += stage["nfev"]

        if not is_final:
            stage_start_params = _clip_params_to_bounds(
                stage["best_params"],
                _search_bounds(search_levels[stage_idx + 1], prepared_probe),
            )
            continue

        best_sim = stage["final_similarity"]
        best_params = stage["best_params"]
        stop_reason = stage["stop_reason"]

    return best_sim, best_params, {
        "target_center": prepared_target.center,
        "probe_center": prepared_probe.center,
        "final_similarity": best_sim,
        "best_params": best_params,
        "nfev": total_nfev,
        "grid_step": prepared_target.grid_step,
        "stop_reason": stop_reason,
    }


def align_prepared_canonical(
    prepared_target: PreparedTarget,
    prepared_probe: PreparedProbe,
    cfg: AlignmentConfig = AlignmentConfig(),
) -> tuple[float, np.ndarray, dict[str, object]]:
    swapped = _surface_canonical_key(prepared_probe.surface) < _surface_canonical_key(prepared_target.surface)
    if not swapped:
        sim, params, info = align_prepared(prepared_target, prepared_probe, cfg)
        return sim, params, {**info, "pair_mode": "canonical_order", "canonical_order_swapped": False}

    sim, params_canonical, info = align_prepared(
        _prepare_target_from_centered_surface(prepared_probe.surface, prepared_probe.center, cfg),
        _prepare_probe_from_centered_surface(prepared_target.surface, prepared_target.center, cfg),
        cfg,
    )
    params = _invert_pose_params(params_canonical)
    return sim, params, {
        **info,
        "target_center": prepared_target.center,
        "probe_center": prepared_probe.center,
        "best_params": params.copy(),
        "pair_mode": "canonical_order",
        "canonical_order_swapped": True,
    }


def align(
    target_segments: SurfaceLike,
    probe_segments: SurfaceLike,
    cfg: AlignmentConfig = AlignmentConfig(),
) -> tuple[float, np.ndarray, dict[str, object]]:
    """Align probe to target by maximizing local sigma-profile 3D similarity."""
    return align_prepared_canonical(
        prepare_target(target_segments, cfg),
        prepare_probe(probe_segments, cfg),
        cfg,
    )
