from __future__ import annotations
from pathlib import Path
import threading
from types import SimpleNamespace
import numpy as np
import pytest
from rdkit import Chem

from similarity.alignment.alignment import get_rotation_matrix
from similarity.configs import XTBConfig
from similarity.input import ensure_3d_mol, load_input_mol, parse_xtb_segments, write_mol_file
from similarity.input import xtb
from similarity.surface import SurfaceArrays, center_surface_by_area
from similarity.surface.core import surface_center_by_area
import similarity.pipeline.pipeline as pipeline_mod


DATA = Path(__file__).resolve().parent.parent / "data"
ASPIRIN = DATA / "aspirin.cosmo"


def _make_mol_file(tmp_path: Path, smiles: str, name: str) -> Path:
    mol = load_input_mol(smiles, hydrogens="add")
    mol = ensure_3d_mol(mol, seed=7)
    return write_mol_file(mol, tmp_path / f"{name}.mol")


def _canonical_heavy_smiles(mol: Chem.Mol) -> str:
    return Chem.MolToSmiles(Chem.RemoveHs(Chem.Mol(mol)))


def _surface() -> SurfaceArrays:
    return SurfaceArrays.from_dataframe(xtb.parse_xtb_segments(str(ASPIRIN)))


def test_get_rotation_matrix_identity():
    R = get_rotation_matrix(np.array([0.0, 0.0, 0.0], dtype=float))
    assert np.allclose(R, np.eye(3), atol=1e-12, rtol=0.0)


def test_get_rotation_matrix_orthonormal():
    angles = np.array([0.1, -0.2, 0.3], dtype=float)
    R = get_rotation_matrix(angles)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12, rtol=0.0)


def test_surface_center_regression_aspirin():
    c = surface_center_by_area(_surface())

    assert c[0] == pytest.approx(-0.062149899658766196, rel=1e-6)
    assert c[1] == pytest.approx(-0.022422455151864345, rel=1e-6)
    assert c[2] == pytest.approx(0.040716645798310690, rel=1e-6)


def test_center_surface_by_area_moves_center_to_zero():
    centered, _center = center_surface_by_area(_surface())
    c2 = surface_center_by_area(centered)

    assert np.allclose(c2, np.zeros(3), atol=1e-10, rtol=0.0)


def test_segments_block() -> None:
    df = xtb.parse_xtb_segments(str(ASPIRIN))

    assert len(df) == 1124
    assert df.loc[0, "x"] == pytest.approx(5.259881148963784, rel=1e-9, abs=1e-12)
    assert df.loc[7, "area"] == pytest.approx(0.492286941, rel=1e-9, abs=1e-12)
    assert int(df.loc[1114, "atom"]) == 21


def test_parse_cosmo_matches_xtb_counts() -> None:
    segments_xtb = xtb.parse_xtb_segments(str(ASPIRIN))
    segments_default = parse_xtb_segments(str(ASPIRIN))

    assert len(segments_xtb) == len(segments_default) == 1124


def test_missing_segment_block(tmp_path: Path) -> None:
    broken = tmp_path / "missing_segments.cosmo"
    broken.write_text("!DATE\nC 0 0 0 0 0 0 0 0\nend\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Could not locate segment block"):
        xtb.parse_xtb_segments(str(broken))


def test_load_input_mol_normalizes_mol_path_and_smiles(tmp_path: Path) -> None:
    mol_path = _make_mol_file(tmp_path, "CCO", "ethanol")

    from_path = load_input_mol(mol_path, hydrogens="keep")
    from_smiles = load_input_mol("CCO", hydrogens="add")

    assert isinstance(from_path, Chem.Mol)
    assert isinstance(from_smiles, Chem.Mol)
    assert _canonical_heavy_smiles(from_path) == _canonical_heavy_smiles(from_smiles)


def test_run_xtb_batch_parallelizes_probe_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_mol = _make_mol_file(tmp_path, "CCN", "target")
    probe_a = _make_mol_file(tmp_path, "CCO", "probe_a")
    probe_b = _make_mol_file(tmp_path, "CCC", "probe_b")
    barrier = threading.Barrier(2)
    thread_ids: list[int] = []

    def fake_run_xtb(mol_path: Path, *, out_cosmo_path: Path, cfg: XTBConfig, **kwargs):
        del cfg, kwargs
        path = Path(mol_path).resolve()
        if path != target_mol.resolve():
            thread_ids.append(threading.get_ident())
            barrier.wait(timeout=1.0)
        return pipeline_mod.XTBResult(cosmo_path=Path(out_cosmo_path).resolve())

    monkeypatch.setattr(pipeline_mod, "run_xtb", fake_run_xtb)

    target_result, probe_candidates = pipeline_mod.run_xtb_batch(
        target_input=SimpleNamespace(
            mol_path=target_mol,
        ),
        probe_candidates=(
            pipeline_mod.ProbeCandidateSpec(name="p1", mol_path=probe_a),
            pipeline_mod.ProbeCandidateSpec(name="p2", mol_path=probe_b),
        ),
        outdir=tmp_path / "xtb_batch",
        xtb=XTBConfig(reuse=False),
        max_workers=2,
    )

    assert target_result.cosmo_path == (tmp_path / "xtb_batch" / "cosmo" / "target.cosmo").resolve()
    assert len(set(thread_ids)) == 2
    assert [candidate.name for candidate in probe_candidates] == ["p1", "p2"]
    assert [candidate.cosmo_path for candidate in probe_candidates] == [
        (tmp_path / "xtb_batch" / "cosmo" / "probe_p1.cosmo").resolve(),
        (tmp_path / "xtb_batch" / "cosmo" / "probe_p2.cosmo").resolve(),
    ]
