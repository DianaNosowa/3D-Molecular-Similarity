from __future__ import annotations
from pathlib import Path
import numpy as np
import pytest

from similarity.alignment import align, prepare_probe, prepare_target, score_fixed_pose
from similarity.alignment.alignment import get_rotation_matrix
from similarity.configs import AlignmentConfig
from similarity.input import parse_xtb_segments
from similarity.metric import SMS, sim3d, sigma_profile_4d
from similarity.molecule import get_frozen_molecule
from similarity.surface import SurfaceArrays, as_surface_arrays, center_surface_by_area
from similarity.surface.core import surface_center_by_area


DATA = Path(__file__).resolve().parent.parent / "data"
ASPIRIN = DATA / "aspirin.cosmo"
PARACETAMOL = DATA / "paracetamol.cosmo"
SIGMA_RANGE = (-0.025, 0.025)
SIGMA_BIN_WIDTH = 0.001
GRID_STEP = 1.0
ROT_EULER = tuple(np.deg2rad([37.0, -21.0, 83.0]))
TRANSLATION = np.array([1.4, -2.3, 0.9], dtype=np.float64)


def _centered_surface(segments) -> SurfaceArrays:
    surface = SurfaceArrays.from_dataframe(segments)
    centered, _ = center_surface_by_area(surface)
    return centered


def _surface(filename: str) -> SurfaceArrays:
    return as_surface_arrays(get_frozen_molecule(DATA / filename))


def _single_path_cfg(*, maxiter: int = 40) -> AlignmentConfig:
    return AlignmentConfig(
        maxiter=maxiter,
        grid_schedule=(),
    )


def _sigma_axis_profile(surface: SurfaceArrays) -> tuple[np.ndarray, np.ndarray]:
    sp4d, (_xg, _yg, _zg, sigma_grid) = sigma_profile_4d(
        surface,
        grid_step=GRID_STEP,
        sigma_bin_width=SIGMA_BIN_WIDTH,
        sigma_range=SIGMA_RANGE,
    )
    return sp4d.sum(axis=(0, 1, 2)), sigma_grid


def _rigid_transform(
    surface: SurfaceArrays,
    *,
    angles: tuple[float, float, float] = (0.0, 0.0, 0.0),
    translation: np.ndarray | None = None,
) -> SurfaceArrays:
    
    center = surface_center_by_area(surface)
    rotation = get_rotation_matrix(np.array(angles, dtype=np.float64))
    shifted = surface.xyz - center[None, :]
    xyz = shifted @ rotation.T + center[None, :]
    if translation is not None:
        xyz = xyz + np.asarray(translation, dtype=np.float64).reshape(1, 3)
    return surface.with_xyz(xyz)


def _alignment_debug(
    *,
    case: str,
    target: SurfaceArrays,
    probe: SurfaceArrays,
    fixed: float,
    final: float,
    params: np.ndarray,
    info: dict[str, object],
) -> str:
    return (
        f"{case}: initial={fixed:.12f}, final={final:.12f}, "
        f"params={np.round(np.asarray(params, dtype=float), 6).tolist()}, "
        f"target_center={np.round(np.asarray(info['target_center'], dtype=float), 6).tolist()}, "
        f"probe_center={np.round(np.asarray(info['probe_center'], dtype=float), 6).tolist()}, "
        f"target_area={float(target.area.sum()):.12f}, "
        f"probe_area={float(probe.area.sum()):.12f}"
    )


def _aligned_xyz_rmsd(
    target: SurfaceArrays,
    probe: SurfaceArrays,
    params: np.ndarray,
    cfg: AlignmentConfig,
) -> tuple[float, float]:
    
    prepared_target = prepare_target(target, cfg)
    prepared_probe = prepare_probe(probe, cfg)
    rotation = get_rotation_matrix(np.asarray(params[3:6], dtype=np.float64))
    aligned_xyz = prepared_probe.surface.xyz @ rotation.T + np.asarray(
        params[:3],
        dtype=np.float64,
    )
    diff = aligned_xyz - prepared_target.surface.xyz
    rmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
    max_abs = float(np.max(np.abs(diff)))
    return rmsd, max_abs


def test_self_similarity_smoke() -> None:
    xyz = np.array(
        [[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, -0.5, 0.0]],
        dtype=float,
    )
    area = np.ones(4, dtype=float)
    sigma = np.array([-0.01, 0.01, -0.005, 0.005], dtype=float)

    surface = SurfaceArrays(
        xyz=xyz,
        area=area,
        sigma=sigma,
    )
    cfg = AlignmentConfig(maxiter=20, grid_schedule=(), margin=1.0)

    fixed = score_fixed_pose(surface, surface, cfg)
    aligned, _params, _info = align(surface, surface, cfg)

    assert fixed > 0.999999
    assert aligned > 0.999999


def test_sigma_axis_collapse_preserves_area_and_first_moment() -> None:
    segments = parse_xtb_segments(str(ASPIRIN))

    sp4d, (_xg, _yg, _zg, sigma_bins) = sigma_profile_4d(
        segments,
        grid_step=1.0,
        sigma_bin_width=0.001,
        sigma_range=(-0.025, 0.025),
    )
    hist = sp4d.sum(axis=(0, 1, 2))

    area_total = float(segments["area"].sum())
    first_moment = float(np.dot(hist, sigma_bins))
    ref_first_moment = float((segments["area"] * segments["sigma"]).sum())

    assert float(hist.sum()) == pytest.approx(area_total, rel=1e-12, abs=1e-12)
    assert first_moment == pytest.approx(ref_first_moment, rel=1e-10, abs=1e-12)


def _sp3d_on_target_grid(target_segments_centered, probe_segments_centered):
    target_xyz = target_segments_centered.xyz
    probe_xyz = probe_segments_centered.xyz

    x_min = min(
        float(target_xyz[:, 0].min()),
        float(probe_xyz[:, 0].min()),
    )
    x_max = max(
        float(target_xyz[:, 0].max()),
        float(probe_xyz[:, 0].max()),
    )
    y_min = min(
        float(target_xyz[:, 1].min()),
        float(probe_xyz[:, 1].min()),
    )
    y_max = max(
        float(target_xyz[:, 1].max()),
        float(probe_xyz[:, 1].max()),
    )
    z_min = min(
        float(target_xyz[:, 2].min()),
        float(probe_xyz[:, 2].min()),
    )
    z_max = max(
        float(target_xyz[:, 2].max()),
        float(probe_xyz[:, 2].max()),
    )

    sp_target, (_xg, _yg, _zg, sg) = sigma_profile_4d(
        target_segments_centered,
        grid_step=1.0,
        sigma_bin_width=0.001,
        sigma_range=(-0.025, 0.025),
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        z_min=z_min,
        z_max=z_max,
    )

    sp_probe, _ = sigma_profile_4d(
        probe_segments_centered,
        grid_step=1.0,
        sigma_bin_width=0.001,
        sigma_range=(-0.025, 0.025),
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        z_min=z_min,
        z_max=z_max,
    )

    return sp_target, sp_probe, sg


def test_cosmosim3d_self_is_one_and_symmetry_holds() -> None:
    asp = parse_xtb_segments(str(ASPIRIN))
    par = parse_xtb_segments(str(PARACETAMOL))

    asp_c = _centered_surface(asp)
    par_c = _centered_surface(par)

    sp_asp, sp_par, sg = _sp3d_on_target_grid(asp_c, par_c)
    sms = SMS(sg)

    sim_self = sim3d(sp_asp, sp_asp, sigma_grid=sg, sms_obj=sms)
    sim_ap = sim3d(sp_asp, sp_par, sigma_grid=sg, sms_obj=sms)
    sim_pa = sim3d(sp_par, sp_asp, sigma_grid=sg, sms_obj=sms)

    assert sim_self == pytest.approx(1.0, abs=1e-12)
    assert sim_ap == pytest.approx(sim_pa, abs=1e-12)
    assert np.isfinite(sim_ap)
    assert 0.0 <= sim_ap <= 1.0
    assert sim_self > sim_ap


def test_fixed_pose_self_similarity_and_area() -> None:
    surface = _surface("aspirin.cosmo")
    sp4d, (_xg, _yg, _zg, _sigma_grid) = sigma_profile_4d(
        surface,
        grid_step=GRID_STEP,
        sigma_bin_width=SIGMA_BIN_WIDTH,
        sigma_range=SIGMA_RANGE,
    )
    score = score_fixed_pose(surface, surface, _single_path_cfg(maxiter=1))

    assert np.isfinite(score)
    assert 0.0 <= score <= 1.0
    assert score == pytest.approx(1.0, abs=1e-12)
    assert float(sp4d.sum()) == pytest.approx(float(surface.area.sum()), abs=1e-10)
    assert np.count_nonzero(sp4d) > 0


def test_same_pose_self_alignment_returns_identical_pose() -> None:
    surface = _surface("aspirin.cosmo")
    cfg = _single_path_cfg(maxiter=1)

    sim, params, info = align(surface, surface, cfg)
    debug = _alignment_debug(
        case="same_pose",
        target=surface,
        probe=surface,
        fixed=1.0,
        final=float(sim),
        params=np.asarray(params, dtype=np.float64),
        info=info,
    )

    assert np.isfinite(sim), debug
    assert sim == pytest.approx(1.0, abs=1e-12), debug
    assert np.allclose(params, np.zeros(6), atol=1e-12), debug


def test_translation_only_self_invariance_is_removed_by_area_centering() -> None:
    surface = _surface("aspirin.cosmo")
    translated = _rigid_transform(surface, translation=np.array([3.2, -1.7, 2.5]))
    cfg = _single_path_cfg(maxiter=10)

    fixed = float(score_fixed_pose(surface, translated, cfg))
    sim, params, info = align(surface, translated, cfg)
    debug = _alignment_debug(
        case="translation_only",
        target=surface,
        probe=translated,
        fixed=fixed,
        final=float(sim),
        params=np.asarray(params, dtype=np.float64),
        info=info,
    )

    assert fixed == pytest.approx(1.0, abs=1e-12), debug
    assert sim == pytest.approx(1.0, abs=1e-12), debug
    assert sim + 1e-12 >= fixed, debug
    assert np.allclose(params, np.zeros(6), atol=1e-12), debug
    assert np.asarray(info["probe_center"], dtype=float) == pytest.approx(
        surface_center_by_area(surface) + np.array([3.2, -1.7, 2.5]),
        abs=1e-12,
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("case", "angles"),
    (
        ("rot_x90", (np.pi / 2.0, 0.0, 0.0)),
        ("rot_y90", (0.0, np.pi / 2.0, 0.0)),
        ("rot_z90", (0.0, 0.0, np.pi / 2.0)),
        ("rot_euler", ROT_EULER),
    ),
)
def test_rotation_self_alignment(
    case: str,
    angles: tuple[float, float, float],
) -> None:
    
    surface = _surface("aspirin.cosmo")
    rotated = _rigid_transform(surface, angles=angles)
    cfg = _single_path_cfg(maxiter=40)

    fixed = float(score_fixed_pose(surface, rotated, cfg))
    sim, params, info = align(surface, rotated, cfg)
    rmsd, max_abs = _aligned_xyz_rmsd(surface, rotated, params, cfg)
    debug = (
        _alignment_debug(
            case=case,
            target=surface,
            probe=rotated,
            fixed=fixed,
            final=float(sim),
            params=np.asarray(params, dtype=np.float64),
            info=info,
        )
        + f", rmsd={rmsd:.8f}, max_abs={max_abs:.8f}"
    )

    assert np.isfinite(fixed), debug
    assert np.isfinite(sim), debug
    assert 0.0 <= fixed <= 1.0, debug
    assert 0.0 <= sim <= 1.0, debug
    assert sim >= 0.995, debug
    assert sim + 1e-12 >= fixed, debug
    assert rmsd <= 5e-3, debug
    assert max_abs <= 5e-3, debug


@pytest.mark.slow
def test_rotation_translation_self_alignment_conserves_area_and_stays_in_bounds() -> None:
    surface = _surface("aspirin.cosmo")
    transformed = _rigid_transform(
        surface,
        angles=ROT_EULER,
        translation=TRANSLATION,
    )
    cfg = _single_path_cfg(maxiter=40)

    fixed = float(score_fixed_pose(surface, transformed, cfg))
    sim, params, info = align(surface, transformed, cfg)
    prepared_target = prepare_target(surface, cfg)
    prepared_probe = prepare_probe(transformed, cfg)
    rmsd, max_abs = _aligned_xyz_rmsd(surface, transformed, params, cfg)
    debug = (
        _alignment_debug(
            case="rotation_translation",
            target=surface,
            probe=transformed,
            fixed=fixed,
            final=float(sim),
            params=np.asarray(params, dtype=np.float64),
            info=info,
        )
        + f", rmsd={rmsd:.8f}, max_abs={max_abs:.8f}, "
        f"grid_half={prepared_target.cube_half:.6f}"
    )

    assert np.isfinite(sim), debug
    assert 0.0 <= sim <= 1.0, debug
    assert sim >= 0.995, debug
    assert sim > fixed + 1e-6, debug
    assert float(surface.area.sum()) == pytest.approx(
        float(transformed.area.sum()),
        abs=0.0,
    )
    assert np.max(np.abs(prepared_target.surface.xyz)) <= prepared_target.cube_half + 1e-12
    assert np.max(np.abs(prepared_probe.surface.xyz)) <= prepared_target.cube_half + 1e-12
    assert hasattr(prepared_target.target_cache, "spatial_idx")
    assert prepared_target.target_cache.spatial_idx.size > 0
    assert rmsd <= 5e-3, debug
    assert max_abs <= 5e-3, debug


def test_sigma_profile_1d_self_similarity_and_symmetry() -> None:
    surface = _surface("aspirin.cosmo")
    other = _surface("paracetamol.cosmo")

    profile_self, sigma_bins = _sigma_axis_profile(surface)
    profile_other, other_bins = _sigma_axis_profile(other)
    sms = SMS(sigma_bins)

    self_score = float(sms.similarity(profile_self, profile_self))
    cross_ab = float(sms.similarity(profile_self, profile_other))
    cross_ba = float(sms.similarity(profile_other, profile_self))

    assert other_bins == pytest.approx(sigma_bins)
    assert self_score == pytest.approx(1.0, abs=1e-12)
    assert np.isfinite(cross_ab)
    assert 0.0 <= cross_ab <= 1.0
    assert cross_ab == pytest.approx(cross_ba, abs=1e-12)
    assert self_score > cross_ab
