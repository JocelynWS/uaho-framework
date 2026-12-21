"""Unit tests for 19-site hexagonal topology and 6-copy wrap-around (Section 2 & 12.4)."""

import math
import numpy as np
import pytest

from sim.topology import build_hex_topology


@pytest.mark.parametrize("isd_m,expected_max_d2d", [(500.0, 1255.0), (1732.0, 4347.0)])
def test_wrap_around_133_unique_points_and_min_distance(isd_m: float, expected_max_d2d: float) -> None:
    topo = build_hex_topology(isd_m)
    assert topo.site_xy.shape == (19, 2)
    assert topo.all_images_xy.shape == (133, 2)

    # Check pairwise distances among all 133 points
    diff = topo.all_images_xy[:, None, :] - topo.all_images_xy[None, :, :]
    dist = np.hypot(diff[..., 0], diff[..., 1])
    np.fill_diagonal(dist, np.inf)
    min_dist = float(np.min(dist))
    assert math.isclose(min_dist, isd_m, rel_tol=1e-6), f"Expected min dist {isd_m}, got {min_dist}"

    # Check shift vector length is sqrt(19) * ISD
    for k in range(1, 7):
        shift_len = float(np.hypot(topo.wrap_shifts[k, 0], topo.wrap_shifts[k, 1]))
        assert math.isclose(shift_len, math.sqrt(19.0) * isd_m, rel_tol=1e-6)

    # Sample UEs inside the cluster and verify max 2D distance to nearest site image
    rng = np.random.default_rng(42)
    ue_pts = np.array([topo.sample_ue_position(rng) for _ in range(500)])
    dx, dy = topo.nearest_site_vectors(ue_pts)
    d2d = np.hypot(dx, dy)
    max_d2d = float(np.max(d2d))
    # Should stay below/around the theoretical max (~1255 m UMa, ~4347 m RMa)
    assert max_d2d <= expected_max_d2d + 50.0


def test_wrap_positions_returns_to_fundamental_domain() -> None:
    topo = build_hex_topology(500.0)
    pts = np.array([[5000.0, 3000.0], [-4000.0, 2500.0], [0.0, 0.0]])
    wrapped = topo.wrap_positions(pts)
    # Every wrapped point must be at least as close to (0, 0) as to any of the 6 cluster copies
    for p in wrapped:
        d0 = float(np.hypot(p[0], p[1]))
        for k in range(1, 7):
            dk = float(np.hypot(p[0] - topo.wrap_shifts[k, 0], p[1] - topo.wrap_shifts[k, 1]))
            assert d0 <= dk + 1e-6
