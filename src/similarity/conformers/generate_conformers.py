from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import rdMolAlign
from rdkit.ML.Cluster import Butina

from similarity.configs import ConformerConfig
from similarity.input import MolInput, load_input_mol, write_mol_file


@dataclass(frozen=True, slots=True)
class ConformerResult:
    selected_mol_files: tuple[Path, ...]
    source_conf_ids: tuple[int, ...]
    generated_count: int


class ConformerGenerator:
    """RDKit ETKDGv3 conformer generator."""

    def __init__(self, mol: Chem.Mol, cfg: ConformerConfig):
        self.cfg = cfg
        self.source_mol = Chem.Mol(mol)
        self.mol = Chem.Mol(self.source_mol)
        self.mol.RemoveAllConformers()

    def run(self, *, out_dir: Path) -> ConformerResult:
        generated_count = len(self._embed_conformers())
        energies = self._minimize_conformers()
        rdMolAlign.AlignMolConformers(self.mol)
        selected_ids = self._choose_cluster_representatives(energies, self._cluster_conformers())
        out_dir = out_dir / "selected"
        out_dir.mkdir(parents=True, exist_ok=True)
        selected_files: list[Path] = []
        for idx, conf_id in enumerate(selected_ids, start=1):
            selected_files.append(
                write_mol_file(
                    self.mol,
                    out_dir / f"conf{idx:02d}.mol",
                    conf_id=conf_id,
                )
            )
        return ConformerResult(
            selected_mol_files=tuple(selected_files),
            source_conf_ids=tuple(selected_ids),
            generated_count=generated_count,
        )

    def _embed_conformers(self) -> list[int]:
        requested_count = max(1, self.cfg.top_k, self.cfg.max_conformers)
        attempts = [True] if self.cfg.mode == "rand" else [False, True]

        for use_random_coords in attempts:
            params = AllChem.ETKDGv3()
            params.maxIterations = max(1, self.cfg.embed_max_attempts)
            params.pruneRmsThresh = self.cfg.embed_prune
            params.randomSeed = self.cfg.seed
            params.enableSequentialRandomSeeds = True
            params.useRandomCoords = use_random_coords
            params.numThreads = 0

            self.mol = Chem.Mol(self.source_mol)
            self.mol.RemoveAllConformers()
            conf_ids = list(
                AllChem.EmbedMultipleConfs(
                    self.mol,
                    numConfs=requested_count,
                    params=params,
                )
            )
            if conf_ids:
                return conf_ids

        raise RuntimeError("Could not generate any conformers for the molecule.")

    def _force_field(self, conf_id: int):
        mmff_props = AllChem.MMFFGetMoleculeProperties(
            self.mol,
            mmffVariant=self.cfg.mmff_variant,
        )
        if mmff_props is not None:
            force_field = AllChem.MMFFGetMoleculeForceField(
                self.mol,
                mmff_props,
                confId=conf_id,
            )
            if force_field is not None:
                return force_field
        return AllChem.UFFGetMoleculeForceField(self.mol, confId=conf_id)

    def _minimize_conformers(self) -> dict[int, float]:
        conf_count = self.mol.GetNumConformers()
        energies: dict[int, float] = {}
        for conf_id in range(conf_count):
            force_field = self._force_field(conf_id)
            if force_field is None:
                return {idx: 0.0 for idx in range(conf_count)}
            try:
                force_field.Minimize(maxIts=self.cfg.mmff_max_iters)
                energies[conf_id] = float(force_field.CalcEnergy())
            except RuntimeError:
                return {idx: 0.0 for idx in range(conf_count)}
        return energies

    def _cluster_conformers(self) -> list[tuple[int, ...]]:
        distance_matrix = AllChem.GetConformerRMSMatrix(self.mol, prealigned=False)
        return [
            tuple(cluster)
            for cluster in Butina.ClusterData(
                distance_matrix,
                self.mol.GetNumConformers(),
                self.cfg.cluster_cutoff,
                isDistData=True,
                reordering=True,
            )
        ]

    def _choose_cluster_representatives(
        self,
        energies: dict[int, float],
        clusters: list[tuple[int, ...]],
    ) -> list[int]:
        selected_ids = [min(cluster, key=energies.__getitem__) for cluster in clusters]
        selected_ids.sort(key=energies.__getitem__)
        return selected_ids[: self.cfg.top_k]


def run(
    *,
    probe_input: MolInput,
    out_dir: str | Path,
    cfg: ConformerConfig,
) -> ConformerResult:
    """Generate conformers from a .mol path, SMILES or Chem.Mol."""
    source_mol = load_input_mol(probe_input, hydrogens=cfg.hydrogens)
    resolved_out_dir = Path(out_dir).expanduser().resolve()
    resolved_out_dir.mkdir(parents=True, exist_ok=True)
    return ConformerGenerator(source_mol, cfg).run(out_dir=resolved_out_dir)


__all__ = ["ConformerGenerator", "ConformerResult", "run"]
