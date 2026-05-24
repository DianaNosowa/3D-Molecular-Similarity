"""Local sigma-profile 3D similarity."""

from __future__ import annotations
from dataclasses import dataclass
from itertools import product
import numpy as np
import pandas as pd

from similarity.metric.sms import SMS
from similarity.molecule import FrozenMolecule
from similarity.surface import SurfaceArrays, as_surface_arrays


def grid_include_zero(min_val: float, max_val: float, step: float) -> np.ndarray:
    low = np.floor(min(min_val, 0.0) / step) * step
    high = np.ceil(max(max_val, 0.0) / step) * step
    if high <= low:
        high = low + step
    return np.arange(low, high + step, step)


# Left/right neighbour combinations for 4D interpolation.
NEIGHBOURS = np.array(list(product((0, 1), repeat=4)), dtype=np.int8)
SPATIAL_NEIGHBOURS = np.array(list(product((0, 1), repeat=3)), dtype=np.int8)


@dataclass(frozen=True, slots=True)
class ActiveSp3DTargetCache:
    """Active voxels for repeated evaluations."""

    spatial_idx: np.ndarray  # shape (n_active,)
    sp_active: np.ndarray    # shape (n_active, nsigma)
    a1: np.ndarray           # shape (n_active,)
    self1: np.ndarray        # shape (n_active,)
    total_area: float        # total active target area


def prepare_sigma_axis_interpolation(
    sigma: np.ndarray,
    sigma_bins: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute sigma-bin left indices and linear interpolation weights."""

    grid, step = _grid_and_step(sigma_bins)
    return _prepare_axis_interpolation_uniform(
        sigma,
        origin=float(grid[0]),
        high=float(grid[-1]),
        step=step,
        size=int(grid.size),
        axis_name="sigma",
    )


def _grid_and_step(
    centers: np.ndarray,
) -> tuple[np.ndarray, float]:
    grid = np.asarray(centers).reshape(-1)
    step = float(grid[1] - grid[0])
    return grid, step


def _clip_axis_values_or_raise_uniform(
    values: np.ndarray,
    *,
    low: float,
    high: float,
    step: float,
    axis_name: str,
) -> np.ndarray:
    
    arr = np.asarray(values).reshape(-1)
    span = abs(float(high) - float(low))
    tol = 1e-12 * max(1.0, abs(float(low)), abs(float(high)), span, abs(float(step)))

    out_of_range = (arr < low - tol) | (arr > high + tol)
    if np.any(out_of_range):
        raise ValueError(f"{axis_name} values lie outside the declared grid range.")

    if np.any(arr < low) or np.any(arr > high):
        return np.clip(arr, low, high)
    return arr


def _prepare_axis_interpolation_uniform(
    values: np.ndarray,
    *,
    origin: float,
    high: float,
    step: float,
    size: int,
    axis_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    
    clipped = _clip_axis_values_or_raise_uniform(
        values,
        low=origin,
        high=high,
        step=step,
        axis_name=axis_name,
    )

    idx = np.floor((clipped - origin) / step).astype(np.int64)
    idx = np.clip(idx, 0, size - 2)
    frac = np.clip((clipped - (origin + idx * step)) / step, 0.0, 1.0)
    w_right = np.ascontiguousarray(frac)
    w_left = np.ascontiguousarray(1.0 - frac)
    return np.ascontiguousarray(idx, dtype=np.int64), w_left, w_right


def _sigma_profile_4d_prebinned_arrays(
    xyz: np.ndarray,
    area: np.ndarray,
    sigma_left_idx: np.ndarray,
    sigma_w_left: np.ndarray,
    sigma_w_right: np.ndarray,
    *,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    z_centers: np.ndarray,
    nsigma: int,
) -> np.ndarray:
    
    xg, x_step = _grid_and_step(x_centers)
    yg, y_step = _grid_and_step(y_centers)
    zg, z_step = _grid_and_step(z_centers)

    nx = int(xg.size)
    ny = int(yg.size)
    nz = int(zg.size)
    ns = int(nsigma)

    xyz_arr = np.ascontiguousarray(np.asarray(xyz))
    area_arr = np.ascontiguousarray(np.asarray(area).reshape(-1))
    s_idx = np.ascontiguousarray(np.asarray(sigma_left_idx, dtype=np.int64).reshape(-1))
    s_w0 = np.ascontiguousarray(np.asarray(sigma_w_left).reshape(-1))
    s_w1 = np.ascontiguousarray(np.asarray(sigma_w_right).reshape(-1))

    sp_hist = np.zeros((nx, ny, nz, ns), dtype=np.float64)

    x_idx, x_w0, x_w1 = _prepare_axis_interpolation_uniform(
        xyz_arr[:, 0],
        origin=float(xg[0]),
        high=float(xg[-1]),
        step=x_step,
        size=nx,
        axis_name="x",
    )
    y_idx, y_w0, y_w1 = _prepare_axis_interpolation_uniform(
        xyz_arr[:, 1],
        origin=float(yg[0]),
        high=float(yg[-1]),
        step=y_step,
        size=ny,
        axis_name="y",
    )
    z_idx, z_w0, z_w1 = _prepare_axis_interpolation_uniform(
        xyz_arr[:, 2],
        origin=float(zg[0]),
        high=float(zg[-1]),
        step=z_step,
        size=nz,
        axis_name="z",
    )

    wx = np.stack((x_w0, x_w1), axis=1)
    wy = np.stack((y_w0, y_w1), axis=1)
    wz = np.stack((z_w0, z_w1), axis=1)
    ws = np.stack((s_w0, s_w1), axis=1)

    nbrs = NEIGHBOURS
    ix = x_idx[:, None] + nbrs[None, :, 0]
    iy = y_idx[:, None] + nbrs[None, :, 1]
    iz = z_idx[:, None] + nbrs[None, :, 2]
    isg = s_idx[:, None] + nbrs[None, :, 3]

    w = (
        area_arr[:, None]
        * wx[:, nbrs[:, 0]]
        * wy[:, nbrs[:, 1]]
        * wz[:, nbrs[:, 2]]
        * ws[:, nbrs[:, 3]]
    )

    ix_f = ix.reshape(-1).astype(np.int64, copy=False)
    iy_f = iy.reshape(-1).astype(np.int64, copy=False)
    iz_f = iz.reshape(-1).astype(np.int64, copy=False)
    is_f = isg.reshape(-1).astype(np.int64, copy=False)
    w_f = w.reshape(-1)

    lin = (((ix_f * ny) + iy_f) * nz + iz_f) * ns + is_f
    np.add.at(sp_hist.ravel(), lin, w_f)
    return sp_hist


def _sigma_profile_4d_prebinned_active_arrays_uniform_grid(
    xyz: np.ndarray,
    area: np.ndarray,
    sigma_left_idx: np.ndarray,
    sigma_w_left: np.ndarray,
    sigma_w_right: np.ndarray,
    *,
    x_origin: float,
    y_origin: float,
    z_origin: float,
    x_step: float,
    y_step: float,
    z_step: float,
    nx: int,
    ny: int,
    nz: int,
    nsigma: int,
    area_tol: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    
    xyz_arr = np.ascontiguousarray(np.asarray(xyz))
    area_arr = np.ascontiguousarray(np.asarray(area).reshape(-1))
    s_idx = np.ascontiguousarray(np.asarray(sigma_left_idx, dtype=np.int64).reshape(-1))
    s_w0 = np.ascontiguousarray(np.asarray(sigma_w_left).reshape(-1))
    s_w1 = np.ascontiguousarray(np.asarray(sigma_w_right).reshape(-1))
    ns = int(nsigma)

    x_idx, x_w0, x_w1 = _prepare_axis_interpolation_uniform(
        xyz_arr[:, 0],
        origin=float(x_origin),
        high=float(x_origin + x_step * (int(nx) - 1)),
        step=float(x_step),
        size=int(nx),
        axis_name="x",
    )
    y_idx, y_w0, y_w1 = _prepare_axis_interpolation_uniform(
        xyz_arr[:, 1],
        origin=float(y_origin),
        high=float(y_origin + y_step * (int(ny) - 1)),
        step=float(y_step),
        size=int(ny),
        axis_name="y",
    )
    z_idx, z_w0, z_w1 = _prepare_axis_interpolation_uniform(
        xyz_arr[:, 2],
        origin=float(z_origin),
        high=float(z_origin + z_step * (int(nz) - 1)),
        step=float(z_step),
        size=int(nz),
        axis_name="z",
    )

    wx = np.stack((x_w0, x_w1), axis=1)
    wy = np.stack((y_w0, y_w1), axis=1)
    wz = np.stack((z_w0, z_w1), axis=1)

    nbrs = SPATIAL_NEIGHBOURS
    ix = x_idx[:, None] + nbrs[None, :, 0]
    iy = y_idx[:, None] + nbrs[None, :, 1]
    iz = z_idx[:, None] + nbrs[None, :, 2]

    w_xyz = (
        area_arr[:, None]
        * wx[:, nbrs[:, 0]]
        * wy[:, nbrs[:, 1]]
        * wz[:, nbrs[:, 2]]
    )
    lin_spatial = (((ix * int(ny)) + iy) * int(nz) + iz).reshape(-1).astype(
        np.int64,
        copy=False,
    )
    w_xyz_flat = w_xyz.reshape(-1)

    active_idx, inverse = np.unique(lin_spatial, return_inverse=True)
    sp_active = np.zeros((int(active_idx.size), ns), dtype=np.float64)

    repeats = int(nbrs.shape[0])
    left_rep = np.repeat(s_idx, repeats)
    w0_rep = np.repeat(s_w0, repeats)
    w1_rep = np.repeat(s_w1, repeats)

    np.add.at(sp_active, (inverse, left_rep), w_xyz_flat * w0_rep)
    np.add.at(sp_active, (inverse, left_rep + 1), w_xyz_flat * w1_rep)

    if float(area_tol) > 0.0 and active_idx.size > 0:
        areas = sp_active.sum(axis=1)
        keep = areas > float(area_tol)
        if not np.all(keep):
            active_idx = active_idx[keep]
            sp_active = sp_active[keep]

    return (
        np.ascontiguousarray(active_idx, dtype=np.int64),
        np.ascontiguousarray(sp_active),
    )


def sigma_profile_4d(
    segments: pd.DataFrame | FrozenMolecule | SurfaceArrays,
    *,
    grid_step: float = 1.0,
    sigma_bin_width: float = 0.001,
    sigma_range: tuple[float, float] | None = None,
    x_min: float | None = None,
    x_max: float | None = None,
    y_min: float | None = None,
    y_max: float | None = None,
    z_min: float | None = None,
    z_max: float | None = None,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    
    """Build a 4D σ-profile histogram H(x, y, z, σ) from surface segments."""

    surface = as_surface_arrays(segments)
    xyz, sigma, area = surface.xyz, surface.sigma, surface.area
    xyz_min = xyz.min(axis=0)
    xyz_max = xyz.max(axis=0)
    data_sigma_min = float(sigma.min())
    data_sigma_max = float(sigma.max())

    x_min = float(xyz_min[0]) if x_min is None else min(float(x_min), float(xyz_min[0]))
    x_max = float(xyz_max[0]) if x_max is None else max(float(x_max), float(xyz_max[0]))
    y_min = float(xyz_min[1]) if y_min is None else min(float(y_min), float(xyz_min[1]))
    y_max = float(xyz_max[1]) if y_max is None else max(float(y_max), float(xyz_max[1]))
    z_min = float(xyz_min[2]) if z_min is None else min(float(z_min), float(xyz_min[2]))
    z_max = float(xyz_max[2]) if z_max is None else max(float(z_max), float(xyz_max[2]))

    if sigma_range is None:
        sigma_min = data_sigma_min
        sigma_max = data_sigma_max
    else:
        sigma_min = min(float(sigma_range[0]), data_sigma_min)
        sigma_max = max(float(sigma_range[1]), data_sigma_max)

    x_centers = grid_include_zero(x_min, x_max, float(grid_step))
    y_centers = grid_include_zero(y_min, y_max, float(grid_step))
    z_centers = grid_include_zero(z_min, z_max, float(grid_step))
    sigma_bins = grid_include_zero(sigma_min, sigma_max, float(sigma_bin_width))

    sigma_left_idx, sigma_w_left, sigma_w_right = prepare_sigma_axis_interpolation(
        sigma,
        sigma_bins,
    )
    sp_hist = _sigma_profile_4d_prebinned_arrays(
        xyz,
        area,
        sigma_left_idx,
        sigma_w_left,
        sigma_w_right,
        x_centers=x_centers,
        y_centers=y_centers,
        z_centers=z_centers,
        nsigma=int(sigma_bins.size),
    )
    return sp_hist, (x_centers, y_centers, z_centers, sigma_bins)


def sigma_profile_4d_on_grid_prebinned_active_arrays(
    xyz: np.ndarray,
    area: np.ndarray,
    sigma_left_idx: np.ndarray,
    sigma_w_left: np.ndarray,
    sigma_w_right: np.ndarray,
    *,
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    z_centers: np.ndarray,
    sigma_bins: np.ndarray,
    area_tol: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a sparse active-spatial sigma profile on a fixed grid."""

    xg, x_step = _grid_and_step(x_centers)
    yg, y_step = _grid_and_step(y_centers)
    zg, z_step = _grid_and_step(z_centers)
    return _sigma_profile_4d_prebinned_active_arrays_uniform_grid(
        xyz,
        area,
        sigma_left_idx,
        sigma_w_left,
        sigma_w_right,
        x_origin=float(xg[0]),
        y_origin=float(yg[0]),
        z_origin=float(zg[0]),
        x_step=x_step,
        y_step=y_step,
        z_step=z_step,
        nx=int(xg.size),
        ny=int(yg.size),
        nz=int(zg.size),
        nsigma=len(sigma_bins),
        area_tol=float(area_tol),
    )


def make_sp3d_target_cache(
    sp3d_target: np.ndarray,
    *,
    sms_obj: SMS,
    area_tol: float = 1e-12,
) -> ActiveSp3DTargetCache:
    """Precompute target terms reused across many probe poses."""

    ns = int(sp3d_target.shape[-1])
    sp_flat = np.ascontiguousarray(sp3d_target.reshape(-1, ns))
    a1 = sp_flat.sum(axis=1)
    active_idx = np.flatnonzero(a1 > float(area_tol)).astype(np.int64, copy=False)
    sp_active = np.ascontiguousarray(sp_flat[active_idx])
    a1_active = np.ascontiguousarray(a1[active_idx])
    self1_active = np.ascontiguousarray(np.einsum("ij,j->i", sp_active, sms_obj.self_weights))
    return ActiveSp3DTargetCache(
        spatial_idx=np.ascontiguousarray(active_idx, dtype=np.int64),
        sp_active=sp_active,
        a1=a1_active,
        self1=self1_active,
        total_area=float(a1_active.sum()),
    )


def sim3d_cached(
    cache: ActiveSp3DTargetCache,
    sp3d_probe: np.ndarray,
    *,
    sms_obj: SMS,
    area_tol: float = 1e-12,
) -> float:
    """Evaluate a dense probe histogram against a cached sparse target."""
    flat = np.asarray(sp3d_probe).reshape(-1, sp3d_probe.shape[-1])
    active_idx = np.flatnonzero(flat.sum(axis=1) > float(area_tol)).astype(np.int64, copy=False)
    return sim3d_cached_active(
        cache,
        active_idx,
        flat[active_idx],
        sms_obj=sms_obj,
        area_tol=area_tol,
    )


def sim3d_cached_active(
    cache: ActiveSp3DTargetCache,
    spatial_idx_probe: np.ndarray,
    sp3d_probe_active: np.ndarray,
    *,
    sms_obj: SMS,
    area_tol: float = 1e-12,
) -> float:
    """Evaluate voxels on both sides."""

    probe_idx = np.ascontiguousarray(np.asarray(spatial_idx_probe, dtype=np.int64))
    sp2_active = np.ascontiguousarray(np.asarray(sp3d_probe_active))

    if probe_idx.size == 0 and cache.spatial_idx.size == 0:
        return 0.0

    a2 = sp2_active.sum(axis=1)
    self2 = sp2_active @ sms_obj.self_weights
    denominator = float(cache.total_area + float(a2.sum()))
    if denominator <= 0.0:
        return 0.0

    i = 0
    j = 0
    nt = int(cache.spatial_idx.size)
    np_active = int(probe_idx.size)
    numerator = 0.0

    while i < nt and j < np_active:
        t_idx = int(cache.spatial_idx[i])
        p_idx = int(probe_idx[j])

        if t_idx == p_idx:
            w = float(cache.a1[i] + a2[j])
            if w > float(area_tol):
                sms0 = sms_obj._raw_similarity_1d(
                    cache.sp_active[i],
                    sp2_active[j],
                )
                local = sms_obj._normalize_raw(
                    float(sms0),
                    float(cache.self1[i]),
                    float(self2[j]),
                )
                numerator += w * local
            i += 1
            j += 1
            continue

        if t_idx < p_idx:
            i += 1
            continue

        j += 1
    sim = float(numerator / denominator)
    if -1e-12 <= sim <= 0.0:
        return 0.0
    if 1.0 <= sim <= 1.0 + 1e-12:
        return 1.0
    return sim


def sim3d(
    sp3d1: np.ndarray,
    sp3d2: np.ndarray,
    *,
    sigma_grid: np.ndarray,
    sms_obj: SMS | None = None,
    area_tol: float = 1e-12,
) -> float:
    """Similarity of two 4D sigma profiles."""

    if sms_obj is None:
        sms_obj = SMS(np.asarray(sigma_grid).ravel())

    cache = make_sp3d_target_cache(sp3d1, sms_obj=sms_obj)
    return sim3d_cached(cache, sp3d2, sms_obj=sms_obj, area_tol=area_tol)
