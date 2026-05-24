from __future__ import annotations
import argparse
from collections.abc import Sequence
from pathlib import Path

from similarity.configs import (
    AlignmentConfig,
    ConformerConfig,
    XTBConfig,
)
from similarity.pipeline import compare, compare_probe_set, compare_probe_set_summary, compare_summary


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Compare charge density surfaces of target and probe molecules.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    ap.add_argument("--target", required=True, help="Target molecule .mol file or SMILES.")
    ap.add_argument(
        "--probe",
        required=True,
        help="Probe molecule as .mol or SMILES, or a probe set as .csv / directory of .mol files.",
    )
    ap.add_argument("--outdir", type=Path, default=Path("runs") / "compare")
    ap.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Parallel xTB and alignment jobs.",
    )

    ap.add_argument("--mode", choices=["std", "rand"], default="std")

    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--cluster-cutoff", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--hydrogens",
        choices=["keep", "add"],
        default="keep",
    )

    ap.add_argument("--xtb", default="xtb")
    ap.add_argument("--solvent", default="water")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--keep-logs", action="store_true")
    ap.add_argument(
        "--reuse",
        action="store_true",
        help="Reuse existing .cosmo files when available.",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_argparser()
    args = parser.parse_args(argv)
    conformers = ConformerConfig(
        mode=args.mode,
        top_k=args.top_k,
        max_conformers=max(args.top_k, 100),
        cluster_cutoff=args.cluster_cutoff,
        seed=args.seed,
        hydrogens=args.hydrogens,
    )
    xtb = XTBConfig(
        xtb_bin=args.xtb,
        solvent=args.solvent,
        timeout_s=args.timeout,
        keep_logs=args.keep_logs,
        reuse=args.reuse,
    )
    target_path = Path(args.target).expanduser()
    if target_path.exists() and (target_path.is_dir() or target_path.suffix.lower() == ".csv"):
        parser.error("--target must be a single .mol file or one SMILES string.")

    probe_path = Path(args.probe).expanduser()
    if probe_path.exists() and (probe_path.is_dir() or probe_path.suffix.lower() == ".csv"):
        result = compare_probe_set(
            target_mol=args.target,
            probe_source=probe_path,
            outdir=args.outdir,
            conformers=conformers,
            xtb=xtb,
            align=AlignmentConfig(),
            max_workers=args.jobs,
        )
        print(compare_probe_set_summary(result))
        return 0

    result = compare(
        target_mol=args.target,
        probe_mol=args.probe,
        outdir=args.outdir,
        conformers=conformers,
        xtb=xtb,
        align=AlignmentConfig(),
        max_workers=args.jobs,
    )
    print(compare_summary(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
