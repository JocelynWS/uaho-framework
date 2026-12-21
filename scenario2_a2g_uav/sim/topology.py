"""19-site x 3-sector hexagonal cellular layout with 6-copy wrap-around (Section 2)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class HexTopology:
    """19-site, 57-sector hexagonal deployment with exact torus wrap-around."""

    isd_m: float
    sector_azimuths_deg: Tuple[float, float, float]
    site_xy: np.ndarray  # (19, 2)
    wrap_shifts: np.ndarray  # (7, 2): index 0 is (0, 0), indices 1..6 are 6 copies
    all_images_xy: np.ndarray  # (133, 2)
    cell_site_idx: np.ndarray  # (57,) -> 0..18
    cell_azimuth_deg: np.ndarray  # (57,) -> sector boresight azimuth in degrees

    @property
    def n_sites(self) -> int:
        return 19

    @property
    def n_cells(self) -> int:
        return 57

    def wrap_positions(self, xy: np.ndarray) -> np.ndarray:
        """Wrap 2D coordinates (..., 2) into the fundamental 19-site domain."""
        pts = np.array(xy, dtype=np.float64, copy=True)
        orig_shape = pts.shape
        flat = pts.reshape(-1, 2)

        # Iteratively shift points closer to origin using the 7 cluster centers
        for _ in range(16):
            # dist^2 to each of the 7 cluster centers: (N, 7)
            diff = flat[:, None, :] - self.wrap_shifts[None, :, :]
            dist2 = np.sum(diff * diff, axis=-1)
            best = np.argmin(dist2, axis=-1)
            moved = best != 0
            if not np.any(moved):
                break
            flat[moved] -= self.wrap_shifts[best[moved]]

        return flat.reshape(orig_shape)

    def sample_ue_position(self, rng: np.random.Generator) -> np.ndarray:
        """Sample a UE uniformly inside the 19-site hexagonal cluster."""
        site_idx = int(rng.integers(0, self.n_sites))
        center = self.site_xy[site_idx]

        # Regular pointy-top hexagon with circumradius R = ISD / sqrt(3)
        r_hex = self.isd_m / math.sqrt(3.0)
        tri_idx = int(rng.integers(0, 6))
        ang1 = math.radians(30.0 + 60.0 * tri_idx)
        ang2 = math.radians(30.0 + 60.0 * (tri_idx + 1))
        v1 = np.array([r_hex * math.cos(ang1), r_hex * math.sin(ang1)])
        v2 = np.array([r_hex * math.cos(ang2), r_hex * math.sin(ang2)])

        u = rng.random()
        v = rng.random()
        if u + v > 1.0:
            u = 1.0 - u
            v = 1.0 - v
        return center + u * v1 + v * v2

    def nearest_site_vectors(self, ue_xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute displacement (dx, dy) from each site's nearest wrap-around image to UE.

        Args:
            ue_xy: Array of shape (T, 2) or (2,).

        Returns:
            dx, dy: Arrays of shape (T, 19) (or (19,) if input was (2,)),
                    defined as (ue_x - site_image_x, ue_y - site_image_y).
        """
        single = ue_xy.ndim == 1
        pts = np.atleast_2d(ue_xy)  # (T, 2)

        # Shifted site coordinates: (19, 7, 2)
        images = self.site_xy[:, None, :] + self.wrap_shifts[None, :, :]
        # Vector from image to UE: (T, 19, 7, 2)
        diff = pts[:, None, None, :] - images[None, :, :, :]
        dist2 = diff[..., 0] ** 2 + diff[..., 1] ** 2  # (T, 19, 7)
        best_img = np.argmin(dist2, axis=-1)  # (T, 19)

        t_idx = np.arange(pts.shape[0])[:, None]
        s_idx = np.arange(self.n_sites)[None, :]
        best_diff = diff[t_idx, s_idx, best_img]  # (T, 19, 2)

        dx = best_diff[..., 0]
        dy = best_diff[..., 1]
        if single:
            return dx[0], dy[0]
        return dx, dy


def build_hex_topology(
    isd_m: float,
    sector_azimuths_deg: Tuple[float, float, float] = (30.0, 150.0, 270.0),
) -> HexTopology:
    """Build 19-site hex grid and 6 wrap-around copies: ISD * R(k*60°) * (4, sqrt(3))."""
    e1 = np.array([1.0, 0.0], dtype=np.float64)
    e2 = np.array([0.5, math.sqrt(3.0) / 2.0], dtype=np.float64)

    sites = []
    # Center site first, then tiers 1 and 2
    for radius in (0, 1, 2):
        for a in range(-radius, radius + 1):
            for b in range(-radius, radius + 1):
                if max(abs(a), abs(b), abs(a + b)) == radius:
                    sites.append(isd_m * (a * e1 + b * e2))
    site_xy = np.asarray(sites, dtype=np.float64)
    assert site_xy.shape == (19, 2)

    # 6 wrap-around shift vectors: ISD * R(k*60°) * (4, sqrt(3))
    base_shift = np.array([4.0, math.sqrt(3.0)], dtype=np.float64) * isd_m
    shifts = [np.array([0.0, 0.0], dtype=np.float64)]
    for k in range(6):
        theta = math.radians(60.0 * k)
        c, s = math.cos(theta), math.sin(theta)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        shifts.append(rot @ base_shift)
    wrap_shifts = np.asarray(shifts, dtype=np.float64)

    all_images = (site_xy[None, :, :] + wrap_shifts[:, None, :]).reshape(-1, 2)

    cell_site_idx = np.repeat(np.arange(19, dtype=np.int32), 3)
    cell_azimuth_deg = np.tile(np.asarray(sector_azimuths_deg, dtype=np.float64), 19)

    return HexTopology(
        isd_m=isd_m,
        sector_azimuths_deg=sector_azimuths_deg,
        site_xy=site_xy,
        wrap_shifts=wrap_shifts,
        all_images_xy=all_images,
        cell_site_idx=cell_site_idx,
        cell_azimuth_deg=cell_azimuth_deg,
    )
