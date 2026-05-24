from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AlignmentConfig:
    """Settings for local sigma-profile 3D alignment."""

    margin: float = 2.0
    grid_step: float = 1.0
    sigma_bin_width: float = 0.001
    sigma_range: tuple[float, float] = (-0.025, 0.025)
    area_tol: float = 1e-12
    maxiter: int = 1000

    search_translate_step: float | None = None
    grid_schedule: tuple[float, ...] | None = None
    coarse_maxiter: int | None = None


@dataclass(frozen=True, slots=True)
class ConformerConfig:
    """Settings for RDKit-based probe conformer generation."""

    mode: str = "std"  # std or rand
    top_k: int = 3
    max_conformers: int = 100
    cluster_cutoff: float = 0.3

    hydrogens: str = "keep"  # keep or add

    seed: int = 0
    embed_prune: float = 0.5
    embed_max_attempts: int = 6

    mmff_variant: str = "MMFF94s"
    mmff_max_iters: int = 500

    def __post_init__(self) -> None:
        for name, value, choices in (
            ("mode", self.mode, ("std", "rand")),
            ("hydrogens", self.hydrogens, ("keep", "add")),
        ):
            if value not in choices:
                raise ValueError(f"{name} must be one of: {', '.join(choices)}")


@dataclass(frozen=True, slots=True)
class XTBConfig:
    """Settings for running xTB to produce .cosmo files."""

    xtb_bin: str = "xtb"
    solvent: str = "water"
    timeout_s: int = 900
    keep_logs: bool = False
    reuse: bool = False
