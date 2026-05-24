from __future__ import annotations
from pathlib import Path
import numpy as np
import pytest

from similarity.alignment.alignment import get_rotation_matrix
from similarity.alignment import align, prepare_target
from similarity.configs import AlignmentConfig
from similarity.molecule import FrozenMolecule, get_frozen_molecule
from similarity.surface import SurfaceArrays, as_surface_arrays
from similarity.surface.core import surface_center_by_area


TOL_SIM = 5e-3
GRID_STEPS = (0.5, 1.0, 2.0, 2.5)
TRANSLATION = np.array([1.4, -2.3, 0.9], dtype=np.float64)
DATA = Path(__file__).resolve().parent.parent / "data"


def _surface() -> SurfaceArrays:
    return as_surface_arrays(get_frozen_molecule(DATA / "aspirin.cosmo"))


def _mol(path: str, name: str) -> FrozenMolecule:
    return get_frozen_molecule(
        str(DATA / path),
        name=name,
    )


def _cfg(*, grid_step: float = 1.0, maxiter: int = 40) -> AlignmentConfig:
    return AlignmentConfig(
        margin=3.0,
        grid_step=float(grid_step),
        sigma_bin_width=0.001,
        sigma_range=(-0.025, 0.025),
        maxiter=int(maxiter),
        grid_schedule=(),
    )


def _transform(
    surface: SurfaceArrays,
    *,
    angles: tuple[float, float, float],
    translation: np.ndarray | None = None,
) -> SurfaceArrays:
    
    center = surface_center_by_area(surface)
    rotation = get_rotation_matrix(np.array(angles, dtype=np.float64))
    xyz = (surface.xyz - center[None, :]) @ rotation.T + center[None, :]
    if translation is not None:
        xyz = xyz + np.asarray(translation, dtype=np.float64).reshape(1, 3)
    return surface.with_xyz(xyz)


def test_alignment_canonical_input_order() -> None:
    target = _mol("aspirin.cosmo", "aspirin")
    probe = _mol("paracetamol.cosmo", "paracetamol")
    cfg = AlignmentConfig(
        maxiter=1,
        grid_schedule=(),
    )

    sim_ab, _params_ab, info_ab = align(target, probe, cfg)
    sim_ba, _params_ba, info_ba = align(probe, target, cfg)

    assert sim_ab == pytest.approx(sim_ba, abs=1e-12)
    assert info_ab["pair_mode"] == "canonical_order"
    assert info_ba["pair_mode"] == "canonical_order"


def test_prepare_target_reproducibility() -> None:
    target_default = get_frozen_molecule(str(DATA / "aspirin.cosmo"), name="aspirin_a")
    target_repeat = get_frozen_molecule(str(DATA / "aspirin.cosmo"), name="aspirin_b")
    cfg = AlignmentConfig(grid_schedule=())

    prepared_default = prepare_target(target_default, cfg)
    prepared_repeat = prepare_target(target_repeat, cfg)

    assert np.allclose(prepared_default.surface.sigma, prepared_repeat.surface.sigma)


@pytest.mark.slow
def test_grid_step_changes_do_not_affect_transformed_self_alignment() -> None:
    target = _surface()
    probe = _transform(
        target,
        angles=tuple(np.deg2rad([37.0, -21.0, 83.0])),
        translation=TRANSLATION,
    )

    sims_by_grid: dict[float, float] = {}
    for grid_step in GRID_STEPS:
        sim, _params, _info = align(
            target,
            probe,
            _cfg(grid_step=grid_step, maxiter=40),
        )
        sims_by_grid[float(grid_step)] = float(sim)

    sims = list(sims_by_grid.values())
    assert min(sims) >= 0.995
    assert max(sims) - min(sims) <= TOL_SIM
