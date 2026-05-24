"""Charge density surface containers"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

if TYPE_CHECKING:
    from similarity.molecule import FrozenMolecule


@dataclass(frozen=True, slots=True)
class SurfaceArrays:
    """Representation of a charge density surface."""

    xyz: np.ndarray
    area: np.ndarray
    sigma: np.ndarray
    meta: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "xyz", np.ascontiguousarray(self.xyz, dtype=np.float64))
        object.__setattr__(self, "area", np.ascontiguousarray(self.area, dtype=np.float64).reshape(-1))
        object.__setattr__(self, "sigma", np.ascontiguousarray(self.sigma, dtype=np.float64).reshape(-1))
        object.__setattr__(self, "meta", dict(self.meta))

    @property
    def n_segments(self) -> int:
        return self.xyz.shape[0]

    def with_xyz(self, xyz: np.ndarray) -> SurfaceArrays:
        """Return a copy with updated coordinates."""
        return SurfaceArrays(
            xyz=xyz,
            area=self.area,
            sigma=self.sigma,
            meta=self.meta,
        )

    @classmethod
    def from_dataframe(
        cls,
        frame: pd.DataFrame,
    ) -> SurfaceArrays:
        """Build SurfaceArrays from a segment DataFrame."""
        return cls(
            xyz=frame[["x", "y", "z"]].to_numpy(dtype=np.float64, copy=True),
            area=frame["area"].to_numpy(dtype=np.float64, copy=True),
            sigma=frame["sigma"].to_numpy(dtype=np.float64, copy=True),
        )


def as_surface_arrays(
    surface: pd.DataFrame | SurfaceArrays | FrozenMolecule,
) -> SurfaceArrays:
    if isinstance(surface, SurfaceArrays):
        return surface

    return SurfaceArrays.from_dataframe(_surface_frame(surface))


def _surface_frame(
    surface: pd.DataFrame | FrozenMolecule,
) -> pd.DataFrame:
    from similarity.molecule import FrozenMolecule

    if isinstance(surface, FrozenMolecule):
        surface = surface.segments

    if isinstance(surface, pd.DataFrame):
        return surface

    raise TypeError(f"Unsupported surface type: {type(surface)!r}")


def smooth_sigma(
    surface: pd.DataFrame | FrozenMolecule,
    *,
    r_av: float = 0.5,
) -> np.ndarray:
    frame = _surface_frame(surface)
    xyz = frame[["x", "y", "z"]].to_numpy(dtype=np.float64, copy=True)
    area = frame["area"].to_numpy(dtype=np.float64, copy=True)
    raw_sigma = frame["charge"].to_numpy(dtype=np.float64, copy=True) / area
    return average_sigmas_arrays(xyz, area, raw_sigma, r_av=r_av)


def average_sigmas_arrays(
    xyz: np.ndarray,
    area: np.ndarray,
    sigma: np.ndarray,
    *,
    r_av: float = 0.5,
) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=np.float64)
    area = np.asarray(area, dtype=np.float64).reshape(-1)
    sigma = np.asarray(sigma, dtype=np.float64).reshape(-1)

    dist_sq = cdist(xyz, xyz, metric="sqeuclidean")
    r_av2 = r_av ** 2
    rn2 = area / np.pi
    denom = rn2[None, :] + r_av2
    weights = np.exp(-dist_sq / denom) * (rn2[None, :] * r_av2 / denom)

    weight_sum = weights.sum(axis=1)
    return (weights @ sigma) / weight_sum


def surface_center_by_area(surface: SurfaceArrays) -> np.ndarray:
    """Return the area-weighted surface center."""
    total_area = np.sum(surface.area)
    return np.sum(surface.area[:, None] * surface.xyz, axis=0) / total_area


def center_surface_by_area(surface: SurfaceArrays) -> tuple[SurfaceArrays, np.ndarray]:
    """Return a centered surface together with the removed center."""
    center = surface_center_by_area(surface)
    return surface.with_xyz(surface.xyz - center), center


def max_surface_radius(surface: SurfaceArrays) -> float:
    """Return the maximum distance of a surface segment from the origin."""
    return float(np.linalg.norm(surface.xyz, axis=1).max(initial=0.0))
