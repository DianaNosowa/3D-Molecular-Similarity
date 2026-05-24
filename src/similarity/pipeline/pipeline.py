from __future__ import annotations
import csv
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TypeVar

from similarity.alignment.alignment import PreparedTarget, align_prepared_canonical, prepare_probe, prepare_target
from similarity.configs import AlignmentConfig, ConformerConfig, XTBConfig
from similarity.conformers.generate_conformers import ConformerResult
from similarity.input import MolInput, PreparedInputMol, prepare_input_mol
from similarity.molecule import get_frozen_molecule
T = TypeVar("T")
R = TypeVar("R")


@dataclass(frozen=True, slots=True)
class XTBResult:
    cosmo_path: Path


@dataclass(frozen=True, slots=True)
class ProbeCandidateSpec:
    name: str
    mol_path: Path


@dataclass(frozen=True, slots=True)
class ProbeCandidate:
    name: str
    mol_path: Path
    cosmo_path: Path


@dataclass(frozen=True, slots=True)
class CandidateResult:
    name: str
    probe_mol_path: Path
    probe_cosmo_path: Path
    similarity: float


@dataclass(frozen=True, slots=True)
class CompareResult:
    target_input_kind: str
    probe_input_kind: str
    target_xtb_mol_path: Path
    probe_input_xtb_mol_path: Path
    target_cosmo_path: Path
    probe_candidates: tuple[ProbeCandidate, ...]
    rows: tuple[CandidateResult, ...]
    sim_input: float | None
    sim_max: float
    conformers_generated: int | None = None
    conformers_selected: int | None = None


@dataclass(frozen=True, slots=True)
class BatchProbeInput:
    name: str
    probe_mol: MolInput


@dataclass(frozen=True, slots=True)
class BatchCompareRow:
    probe_name: str
    sim_max: float | None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class BatchCompareResult:
    rows: tuple[BatchCompareRow, ...]
    summary_csv_path: Path


def normalize_inputs(
    *,
    target_mol: MolInput,
    probe_mol: MolInput,
    outdir: Path,
    conformers: ConformerConfig,
) -> tuple[PreparedInputMol, PreparedInputMol]:
    input_dir = outdir / "inputs"
    target_input = prepare_input_mol(
        target_mol,
        out_path=input_dir / "target.mol",
        hydrogens=conformers.hydrogens,
        seed=conformers.seed,
        max_tries=conformers.embed_max_attempts,
    )
    probe_input = _prepare_probe_input(
        probe_mol,
        out_path=input_dir / "probe_input.mol",
        conformers=conformers,
    )
    return target_input, probe_input


def _prepare_probe_input(
    probe_mol: MolInput,
    *,
    out_path: Path,
    conformers: ConformerConfig,
) -> PreparedInputMol:
    probe_input = prepare_input_mol(
        probe_mol,
        out_path=out_path,
        hydrogens=conformers.hydrogens,
        seed=conformers.seed,
        max_tries=conformers.embed_max_attempts,
    )
    if probe_input.input_kind == "smiles" and conformers.top_k > 0:
        probe_input = replace(probe_input, include_as_candidate=False)
    return probe_input


def build_probe_candidates(
    *,
    probe_input: PreparedInputMol,
    outdir: Path,
    conformers: ConformerConfig,
) -> tuple[tuple[ProbeCandidateSpec, ...], ConformerResult | None]:
    candidates: list[ProbeCandidateSpec] = []
    if probe_input.include_as_candidate:
        candidates.append(ProbeCandidateSpec(name="input", mol_path=probe_input.mol_path))

    if conformers.top_k <= 0:
        return tuple(candidates), None

    from similarity.conformers.generate_conformers import run as generate_conformers

    conformer_input = probe_input.mol_path if probe_input.source_mol is None else probe_input.source_mol
    conformer_result = generate_conformers(
        probe_input=conformer_input,
        out_dir=outdir / "conformers",
        cfg=conformers,
    )
    for idx, mol_path in enumerate(conformer_result.selected_mol_files, start=1):
        candidates.append(ProbeCandidateSpec(name=f"conf{idx:02d}", mol_path=mol_path))
    return tuple(candidates), conformer_result


def run_xtb(
    mol_path: Path,
    *,
    out_cosmo_path: Path,
    cfg: XTBConfig,
) -> XTBResult:
    """Run one xTB CPCM-X calculation and return the resulting .cosmo file."""
    mol_path = Path(mol_path).resolve()
    out_cosmo_path = Path(out_cosmo_path).resolve()
    out_cosmo_path.parent.mkdir(parents=True, exist_ok=True)

    if cfg.reuse and out_cosmo_path.exists():
        return XTBResult(cosmo_path=out_cosmo_path)

    log_out = out_cosmo_path.parent / f"{out_cosmo_path.stem}.xtb.out"
    command = [cfg.xtb_bin, str(mol_path), "--cpcmx", cfg.solvent]

    with tempfile.TemporaryDirectory(prefix="xtb_tmp_") as scratch_dir:
        scratch = Path(scratch_dir)
        process = subprocess.run(
            command,
            cwd=scratch,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=cfg.timeout_s,
            check=False,
        )
        if cfg.keep_logs or process.returncode != 0:
            log_out.write_text(process.stdout, encoding="utf-8")

        if process.returncode != 0:
            raise RuntimeError(
                f"xTB failed for {mol_path} (code={process.returncode}). "
                f"Command: {' '.join(command)}. Workdir: {scratch}"
            )

        cosmo_src = scratch / "xtb.cosmo"
        if not cosmo_src.exists():
            raise RuntimeError(f"xTB finished but xtb.cosmo was not produced for {mol_path}")

        shutil.copy2(cosmo_src, out_cosmo_path)
        return XTBResult(cosmo_path=out_cosmo_path)


def _map_candidates_ordered(
    items: Sequence[T],
    worker_fn: Callable[[T], R],
    *,
    max_workers: int,
) -> list[R]:
    item_list = list(items)
    workers = 1 if len(item_list) <= 1 else min(max(1, max_workers), len(item_list))
    if workers == 1:
        return [worker_fn(item) for item in item_list]
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="similarity-pipeline") as executor:
        return list(executor.map(worker_fn, item_list))


def run_xtb_batch(
    *,
    target_input: PreparedInputMol,
    probe_candidates: Sequence[ProbeCandidateSpec],
    outdir: Path,
    xtb: XTBConfig,
    max_workers: int = 1,
) -> tuple[XTBResult, tuple[ProbeCandidate, ...]]:
    cosmo_dir = outdir / "cosmo"
    cosmo_dir.mkdir(parents=True, exist_ok=True)

    target_result = run_xtb(
        target_input.mol_path,
        out_cosmo_path=cosmo_dir / "target.cosmo",
        cfg=xtb,
    )
    return target_result, run_probe_xtb_batch(
        probe_candidates=probe_candidates,
        outdir=outdir,
        xtb=xtb,
        max_workers=max_workers,
    )


def run_probe_xtb_batch(
    *,
    probe_candidates: Sequence[ProbeCandidateSpec],
    outdir: Path,
    xtb: XTBConfig,
    max_workers: int = 1,
) -> tuple[ProbeCandidate, ...]:
    cosmo_dir = outdir / "cosmo"
    cosmo_dir.mkdir(parents=True, exist_ok=True)

    def resolve_probe_candidate(candidate: ProbeCandidateSpec) -> ProbeCandidate:
        out_name = "probe_input" if candidate.name == "input" else f"probe_{candidate.name}"
        xtb_result = run_xtb(
            candidate.mol_path,
            out_cosmo_path=cosmo_dir / f"{out_name}.cosmo",
            cfg=xtb,
        )
        return ProbeCandidate(
            name=candidate.name,
            mol_path=candidate.mol_path.resolve(),
            cosmo_path=xtb_result.cosmo_path,
        )

    return tuple(
        _map_candidates_ordered(
            probe_candidates,
            resolve_probe_candidate,
            max_workers=max_workers,
        )
    )


def align_probe_candidates(
    *,
    prepared_target: PreparedTarget,
    probes: Sequence[ProbeCandidate],
    align_cfg: AlignmentConfig,
    max_workers: int = 1,
) -> tuple[list[CandidateResult], float | None, float]:
    def align_probe_candidate(probe_candidate: ProbeCandidate) -> CandidateResult:
        prepared_probe = prepare_probe(
            get_frozen_molecule(probe_candidate.cosmo_path, name=f"probe_{probe_candidate.name}"),
            align_cfg,
        )
        similarity, _params, _meta = align_prepared_canonical(
            prepared_target,
            prepared_probe,
            align_cfg,
        )
        return CandidateResult(
            name=probe_candidate.name,
            probe_mol_path=probe_candidate.mol_path,
            probe_cosmo_path=probe_candidate.cosmo_path,
            similarity=similarity,
        )

    rows = _map_candidates_ordered(probes, align_probe_candidate, max_workers=max_workers)
    input_row = next((row for row in rows if row.name == "input"), None)
    return rows, (None if input_row is None else input_row.similarity), (max(row.similarity for row in rows) if rows else 0.0)


def align_candidates(
    *,
    target_cosmo: Path,
    probes: Sequence[ProbeCandidate],
    align_cfg: AlignmentConfig,
    max_workers: int = 1,
) -> tuple[list[CandidateResult], float | None, float]:
    prepared_target = prepare_target(get_frozen_molecule(target_cosmo, name="target"), align_cfg)
    return align_probe_candidates(
        prepared_target=prepared_target,
        probes=probes,
        align_cfg=align_cfg,
        max_workers=max_workers,
    )


def summarize_results(
    *,
    target_input: PreparedInputMol,
    probe_input: PreparedInputMol,
    target_result: XTBResult,
    probe_candidates: tuple[ProbeCandidate, ...],
    rows: Sequence[CandidateResult],
    sim_input: float | None,
    sim_max: float,
    conformer_result: ConformerResult | None,
) -> CompareResult:
    probe_input_xtb_mol_path = probe_input.mol_path
    if not probe_input.include_as_candidate and probe_candidates:
        probe_input_xtb_mol_path = probe_candidates[0].mol_path

    return CompareResult(
        target_input_kind=target_input.input_kind,
        probe_input_kind=probe_input.input_kind,
        target_xtb_mol_path=target_input.mol_path,
        probe_input_xtb_mol_path=probe_input_xtb_mol_path,
        target_cosmo_path=target_result.cosmo_path,
        probe_candidates=probe_candidates,
        rows=tuple(rows),
        sim_input=sim_input,
        sim_max=sim_max,
        conformers_generated=None if conformer_result is None else conformer_result.generated_count,
        conformers_selected=None if conformer_result is None else len(conformer_result.source_conf_ids),
    )


def compare_summary(result: CompareResult) -> str:
    """Summary of one comparison run."""
    lines: list[str] = ["Conformers:"]
    if result.conformers_generated is None:
        lines.append("  generation=off")
    else:
        lines.append(
            f"  generated={result.conformers_generated} "
            f"selected={result.conformers_selected or 0}"
        )

    lines.extend(("", "Candidates:"))
    name_width = max((len(row.name) for row in result.rows), default=5)
    for row in result.rows:
        lines.append(f"  {row.name:<{name_width}}  sim={row.similarity:.6f}")

    lines.extend(("", "Best:"))
    best_candidate = max(result.rows, key=lambda row: row.similarity) if result.rows else None
    if best_candidate is None:
        lines.append("  n/a")
    else:
        lines.append(f"  {best_candidate.name:<{name_width}}  similarity={best_candidate.similarity:.6f}")
    return "\n".join(lines)


def _slugify_name(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return slug or "probe"


def _load_probe_set_csv(csv_path: Path) -> tuple[BatchProbeInput, ...]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as file_obj:
        rows = list(csv.reader(file_obj))

    if not rows:
        raise ValueError(f"Probe CSV is empty: {csv_path}")

    header = [cell.strip().lower() for cell in rows[0]]
    use_header = "smiles" in header or "name" in header or "id" in header or "probe" in header
    if use_header:
        if "smiles" not in header:
            raise ValueError(
                f"Probe CSV has a header row but no 'smiles' column: {csv_path}\n"
                f"Found columns: {header}"
            )
        smiles_idx = header.index("smiles")
        if "name" in header:
            name_idx = header.index("name")
        elif "id" in header:
            name_idx = header.index("id")
        elif "probe" in header:
            name_idx = header.index("probe")
        else:
            name_idx = None
        data_rows = rows[1:]
    else:
        smiles_idx = 0 if len(rows[0]) == 1 else 1
        name_idx = None if len(rows[0]) == 1 else 0
        data_rows = rows

    probes: list[BatchProbeInput] = []
    for idx, row in enumerate(data_rows, start=1):
        if smiles_idx >= len(row):
            continue
        smiles = row[smiles_idx].strip()
        if not smiles:
            continue
        if name_idx is not None and name_idx < len(row) and row[name_idx].strip():
            name = row[name_idx].strip()
        else:
            name = f"probe{idx:04d}"
        probes.append(BatchProbeInput(name=name, probe_mol=smiles))

    if not probes:
        raise ValueError(f"Probe CSV does not contain any SMILES entries: {csv_path}")
    return tuple(probes)


def _load_probe_set_dir(dir_path: Path) -> tuple[BatchProbeInput, ...]:
    mol_paths = sorted(path.resolve() for path in dir_path.iterdir() if path.is_file() and path.suffix.lower() == ".mol")
    if not mol_paths:
        raise ValueError(f"Probe directory does not contain any .mol files: {dir_path}")
    return tuple(BatchProbeInput(name=mol_path.stem, probe_mol=mol_path) for mol_path in mol_paths)


def load_probe_set(probe_source: str | Path) -> tuple[BatchProbeInput, ...]:
    path = Path(probe_source).expanduser().resolve()
    if path.is_dir():
        return _load_probe_set_dir(path)
    if path.suffix.lower() == ".csv":
        return _load_probe_set_csv(path)
    raise ValueError("Probe batch source must be a .csv file or a directory with .mol files.")


def write_batch_summary(rows: Sequence[BatchCompareRow], out_path: str | Path) -> Path:
    summary_path = Path(out_path).expanduser().resolve()
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(
            file_obj,
            fieldnames=["probe_name", "sim_max", "error"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "probe_name": row.probe_name,
                    "sim_max": "" if row.sim_max is None else f"{row.sim_max:.6f}",
                    "error": "" if row.error is None else row.error,
                }
            )
    return summary_path


def compare_probe_set_summary(result: BatchCompareResult) -> str:
    successful = [row for row in result.rows if row.error is None and row.sim_max is not None]
    lines = ["Batch:"]
    lines.append(f"  probes={len(result.rows)}")
    lines.append(f"  succeeded={len(successful)}")
    lines.append(f"  failed={len(result.rows) - len(successful)}")
    if successful:
        best_row = max(successful, key=lambda row: row.sim_max)
        lines.append(f"  best_probe={best_row.probe_name} sim_max={best_row.sim_max:.6f}")
    lines.append(f"  csv={result.summary_csv_path}")
    return "\n".join(lines)


def compare(
    *,
    target_mol: MolInput,
    probe_mol: MolInput,
    outdir: Path,
    conformers: ConformerConfig = ConformerConfig(),
    xtb: XTBConfig = XTBConfig(),
    align: AlignmentConfig = AlignmentConfig(),
    max_workers: int = 1,
) -> CompareResult:
    """Run the full pipeline."""
    outdir = Path(outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    target_input, probe_input = normalize_inputs(
        target_mol=target_mol,
        probe_mol=probe_mol,
        outdir=outdir,
        conformers=conformers,
    )
    probe_candidate_specs, conformer_result = build_probe_candidates(
        probe_input=probe_input,
        outdir=outdir,
        conformers=conformers,
    )
    target_result, probe_candidates = run_xtb_batch(
        target_input=target_input,
        probe_candidates=probe_candidate_specs,
        outdir=outdir,
        xtb=xtb,
        max_workers=max_workers,
    )
    rows, sim_input, sim_max = align_candidates(
        target_cosmo=target_result.cosmo_path,
        probes=probe_candidates,
        align_cfg=align,
        max_workers=max_workers,
    )
    return summarize_results(
        target_input=target_input,
        probe_input=probe_input,
        target_result=target_result,
        probe_candidates=probe_candidates,
        rows=rows,
        sim_input=sim_input,
        sim_max=sim_max,
        conformer_result=conformer_result,
    )


def compare_probe_set(
    *,
    target_mol: MolInput,
    probe_source: str | Path,
    outdir: Path,
    conformers: ConformerConfig = ConformerConfig(),
    xtb: XTBConfig = XTBConfig(),
    align: AlignmentConfig = AlignmentConfig(),
    max_workers: int = 1,
) -> BatchCompareResult:
    outdir = Path(outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    target_dir = outdir / "target"
    target_input = prepare_input_mol(
        target_mol,
        out_path=target_dir / "inputs" / "target.mol",
        hydrogens=conformers.hydrogens,
        seed=conformers.seed,
        max_tries=conformers.embed_max_attempts,
    )
    target_result = run_xtb(
        target_input.mol_path,
        out_cosmo_path=target_dir / "cosmo" / "target.cosmo",
        cfg=xtb,
    )
    prepared_target = prepare_target(get_frozen_molecule(target_result.cosmo_path, name="target"), align)
    probe_inputs = load_probe_set(probe_source)

    batch_rows: list[BatchCompareRow] = []
    probe_root = outdir / "probes"

    for idx, batch_probe in enumerate(probe_inputs, start=1):
        probe_dir = probe_root / f"{idx:04d}_{_slugify_name(batch_probe.name)}"
        try:
            probe_input = _prepare_probe_input(
                batch_probe.probe_mol,
                out_path=probe_dir / "inputs" / "probe_input.mol",
                conformers=conformers,
            )

            probe_candidate_specs, _conformer_result = build_probe_candidates(
                probe_input=probe_input,
                outdir=probe_dir,
                conformers=conformers,
            )
            probe_candidates = run_probe_xtb_batch(
                probe_candidates=probe_candidate_specs,
                outdir=probe_dir,
                xtb=xtb,
                max_workers=max_workers,
            )
            _rows, _sim_input, sim_max = align_probe_candidates(
                prepared_target=prepared_target,
                probes=probe_candidates,
                align_cfg=align,
                max_workers=max_workers,
            )
            batch_rows.append(
                BatchCompareRow(
                    probe_name=batch_probe.name,
                    sim_max=sim_max,
                )
            )
        except Exception as exc:
            batch_rows.append(
                BatchCompareRow(
                    probe_name=batch_probe.name,
                    sim_max=None,
                    error=str(exc),
                )
            )

    summary_csv_path = write_batch_summary(batch_rows, outdir / "batch_summary.csv")
    return BatchCompareResult(rows=tuple(batch_rows), summary_csv_path=summary_csv_path)


__all__ = [
    "BatchCompareResult",
    "BatchCompareRow",
    "BatchProbeInput",
    "CandidateResult",
    "CompareResult",
    "compare",
    "compare_probe_set",
    "compare_probe_set_summary",
    "compare_summary",
    "load_probe_set",
    "write_batch_summary",
]
