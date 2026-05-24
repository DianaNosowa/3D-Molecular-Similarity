from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd

from similarity.input import parse_xtb_segments


@dataclass(frozen=True, slots=True)
class FrozenMolecule:
    """One parsed charge density surface."""

    segments: pd.DataFrame
    name: str = ""
    meta: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        segments = self.segments.copy()
        float_cols = [
            col
            for col in ("x", "y", "z", "sigma", "area", "charge", "potential")
            if col in segments.columns
        ]
        if float_cols:
            segments = segments.astype({col: np.float64 for col in float_cols})
        object.__setattr__(self, "segments", segments)
        object.__setattr__(self, "meta", dict(self.meta))

    @property
    def n_segments(self) -> int:
        return len(self.segments)


def get_frozen_molecule(
    path: str | Path,
    *,
    name: str = "",
) -> FrozenMolecule:
    """Parse one xTB .cosmo file."""
    path_obj = Path(path)
    return FrozenMolecule(
        segments=parse_xtb_segments(path_obj),
        name=name or path_obj.stem,
        meta={"path": str(path_obj)},
    )
