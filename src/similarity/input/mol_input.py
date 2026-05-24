from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem

MolInput = str | Path | Chem.Mol


@dataclass(frozen=True, slots=True)
class PreparedInputMol:
    """Molecule input prepared for xTB or conformer generation."""

    input_kind: str
    mol_path: Path
    source_mol: Chem.Mol | None = None
    include_as_candidate: bool = True


def _resolve_existing_mol_path(value: str | Path) -> Path | None:
    path = Path(value).expanduser()
    if path.exists():
        if path.suffix.lower() != ".mol":
            raise ValueError(f"Unsupported molecule file format: {path}")
        return path.resolve()
    if isinstance(value, Path) or str(value).strip().lower().endswith(".mol"):
        raise FileNotFoundError(path)
    return None


def classify_input_mol(value: MolInput) -> str:
    """Classify user's molecule input."""
    if isinstance(value, Chem.Mol):
        return "chem_mol"
    if isinstance(value, (str, Path)):
        return "mol_path" if _resolve_existing_mol_path(value) is not None else "smiles"
    raise TypeError(f"Unsupported molecule input type: {type(value)!r}")


def _apply_hydrogen_policy(mol: Chem.Mol, mode: str = "keep") -> Chem.Mol:
    if mode == "keep":
        return Chem.Mol(mol)
    if mode == "add":
        return Chem.AddHs(Chem.Mol(mol), addCoords=True)
    raise ValueError("hydrogens must be one of: keep, add")


def _parse_input_mol(
    value: MolInput,
    *,
    input_kind: str,
    sanitize: bool = True,
) -> Chem.Mol:
    if input_kind == "chem_mol":
        return Chem.Mol(value)
    if input_kind == "mol_path":
        path = _resolve_existing_mol_path(value)
        if path is None:
            raise ValueError(f"Expected a resolved .mol path, got: {value!r}")
        mol = Chem.MolFromMolFile(str(path), removeHs=False, sanitize=sanitize)
        if mol is None:
            raise ValueError(f"Failed to read mol file: {path}")
        return mol
    mol = Chem.MolFromSmiles(str(value), sanitize=sanitize)
    if mol is None:
        raise ValueError(f"Failed to handle SMILES input: {value!r}")
    return mol


def load_input_mol(
    value: MolInput,
    *,
    hydrogens: str = "keep",
    sanitize: bool = True,
) -> Chem.Mol:
    """Normalize .mol path or SMILES string into Chem.Mol."""
    input_kind = classify_input_mol(value)
    mol = _parse_input_mol(value, input_kind=input_kind, sanitize=sanitize)
    if input_kind == "smiles":
        return Chem.AddHs(mol, addCoords=True)
    return _apply_hydrogen_policy(mol, mode=hydrogens)


def ensure_3d_mol(
    mol: Chem.Mol,
    *,
    seed: int = 0,
    max_tries: int = 6,
    random_coords: bool = False,
) -> Chem.Mol:
    out = Chem.Mol(mol)
    if out.GetNumConformers() > 0 and out.GetConformer(0).Is3D():
        return out

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useRandomCoords = random_coords
    params.clearConfs = True
    params.pruneRmsThresh = -1.0
    params.maxIterations = max(1, max_tries) * 200
    params.numThreads = 0

    if AllChem.EmbedMolecule(out, params) != 0:
        raise RuntimeError("RDKit failed to generate a 3D conformer for the input.")
    return out


def write_mol_file(
    mol: Chem.Mol,
    path: str | Path,
    *,
    conf_id: int | None = None,
) -> Path:
    out_path = Path(path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Chem.MolToMolFile(mol, str(out_path), confId=-1 if conf_id is None else conf_id)
    return out_path


def prepare_input_mol(
    value: MolInput,
    *,
    out_path: str | Path,
    hydrogens: str = "keep",
    sanitize: bool = True,
    seed: int = 0,
    max_tries: int = 6,
    random_coords: bool = False,
) -> PreparedInputMol:
    """Return a .mol path ready for xTB."""
    input_kind = classify_input_mol(value)
    if input_kind == "mol_path" and hydrogens == "keep":
        path = _resolve_existing_mol_path(value)
        if path is None:
            raise ValueError(f"Expected a .mol path, got: {value!r}")
        return PreparedInputMol(input_kind=input_kind, mol_path=path)

    source_mol = load_input_mol(value, hydrogens=hydrogens, sanitize=sanitize)
    if input_kind == "mol_path":
        prepared_mol = source_mol
    elif source_mol.GetNumConformers() > 0 and source_mol.GetConformer(0).Is3D():
        prepared_mol = source_mol
    else:
        prepared_mol = ensure_3d_mol(
            source_mol,
            seed=seed,
            max_tries=max_tries,
            random_coords=random_coords,
        )

    return PreparedInputMol(
        input_kind=input_kind,
        mol_path=write_mol_file(prepared_mol, out_path),
        source_mol=source_mol,
    )


__all__ = [
    "MolInput",
    "PreparedInputMol",
    "classify_input_mol",
    "ensure_3d_mol",
    "load_input_mol",
    "prepare_input_mol",
    "write_mol_file",
]
