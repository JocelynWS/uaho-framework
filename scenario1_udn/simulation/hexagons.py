import math
import numpy as np
from dataclasses import dataclass


@dataclass
class Hex:
    q: int
    r: int
    s: int
    def __post_init__(self):
        assert self.q + self.r + self.s == 0


def axial_to_pixel(q: int, r: int, size: float = 500.0) -> tuple[float, float]:
    x = size * (3 / 2 * q)
    y = size * (math.sqrt(3) * r + (math.sqrt(3) / 2) * q)
    return x, y


def build_hex_cover(
    sim_scale_factor: float,
    sim_width: float,
    sim_height: float,
    sim_center: float,
    sim_rect_xmin: float,
    sim_rect_xmax: float,
    sim_rect_ymin: float,
    sim_rect_ymax: float,
) -> list[Hex]:
    """Builds a hexagonal grid cover for the macro BS layer."""
    size = sim_scale_factor
    w, h = sim_width, sim_height
    q_range = range(int(-w / (1.5 * size)) - 1, int(w / (1.5 * size)) + 2)
    r_range = range(int(-h / (size * math.sqrt(3))) - 1, int(h / (size * math.sqrt(3))) + 2)
    hexes = []
    for q in q_range:
        for r in r_range:
            s = -q - r
            cx, cy = axial_to_pixel(q, r, size)
            cx += sim_center
            cy += sim_center
            buffer = size * math.sqrt(3) / 2
            if (sim_rect_xmin - buffer <= cx <= sim_rect_xmax + buffer and
                    sim_rect_ymin - buffer <= cy <= sim_rect_ymax + buffer):
                hexes.append(Hex(q, r, s))
    return hexes


def build_small_cell_ppp(
    n_target: int,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    r_cell: float,
    delta: float = 0.5,
    max_attempts: int = 20000,
    rng: np.random.Generator | None = None,
) -> list[tuple[float, float]]:
    """
    Distribute small cell BS with CONTINUOUS COVERAGE + UNEVEN DENSITY.

    Method (Superposition PPP):
      1. Base layer: Jittered Hex Grid for full coverage.
      2. Hotspot layer: Gaussian clusters for uneven density.

    Args:
        n_target : Total desired BS.
        r_cell   : Small cell radius (m)
        delta    : Unused (API compat)
    """
    if rng is None:
        rng = np.random.default_rng()

    # Base layer: Jittered Hex Grid
    col_sp = math.sqrt(3) * r_cell
    row_sp = 1.5 * r_cell

    base_pts: list[tuple[float, float]] = []
    row_idx = 0
    y = ymin
    while y <= ymax + r_cell * 0.5:
        x_off = (col_sp / 2.0) if (row_idx % 2 == 1) else 0.0
        x = xmin + x_off
        while x <= xmax + r_cell * 0.5:
            if (xmin - r_cell * 0.5 <= x <= xmax + r_cell * 0.5 and
                    ymin - r_cell * 0.5 <= y <= ymax + r_cell * 0.5):
                # Jitter ±r/6
                jx = float(np.clip(x + rng.uniform(-r_cell / 6.0, r_cell / 6.0),
                                   xmin, xmax))
                jy = float(np.clip(y + rng.uniform(-r_cell / 6.0, r_cell / 6.0),
                                   ymin, ymax))
                base_pts.append((jx, jy))
            x += col_sp
        y += row_sp
        row_idx += 1

    n_base = len(base_pts)

    # Subsample if n_target < n_base
    if 0 < n_target < n_base:
        rng.shuffle(base_pts)
        base_pts = base_pts[:n_target]
        n_base = n_target

    if n_target <= 0 or n_target <= n_base:
        n_extra = 0
        all_pts = base_pts[:]
    else:
        n_extra = n_target - n_base
        all_pts = base_pts[:]

    # Hotspot layer: Gaussian clusters
    if n_extra > 0:
        width  = xmax - xmin
        height = ymax - ymin

        n_clusters = max(3, int(round(width * height / (600.0 ** 2))))

        # Tâm cụm ngẫu nhiên (tránh rìa 15%)
        cluster_centers = [
            (float(rng.uniform(xmin + 0.15 * width,  xmax - 0.15 * width)),
             float(rng.uniform(ymin + 0.15 * height, ymax - 0.15 * height)))
            for _ in range(n_clusters)
        ]

        min_sep  = r_cell * 0.4
        spread   = r_cell * 1.5
        per_cl   = max(1, n_extra // n_clusters)
        attempts = 0
        added    = 0

        for cx, cy in cluster_centers:
            cl_added = 0
            for _ in range(per_cl * 30):
                if cl_added >= per_cl or added >= n_extra or attempts >= max_attempts:
                    break
                x = float(np.clip(cx + rng.normal(0, spread), xmin, xmax))
                y = float(np.clip(cy + rng.normal(0, spread), ymin, ymax))
                ok = all(math.hypot(x - px, y - py) >= min_sep for px, py in all_pts)
                if ok:
                    all_pts.append((x, y))
                    cl_added += 1
                    added += 1
                attempts += 1

    # Stats
    area_km2 = (xmax - xmin) * (ymax - ymin) / 1e6
    density  = len(all_pts) / max(area_km2, 1e-9)
    print(f'[UDN] {len(all_pts)} small cells'
          f' (base={n_base}, hotspot_extra={n_extra},'
          f' density={density:.1f} BS/km²)')
    return all_pts


def build_macro_gateways(
    macro_center_x: float,
    macro_center_y: float,
    macro_radius: float,
    n_gateways: int = 3,
) -> list[tuple[float, float]]:
    """
    Place gateways at Macro hex vertices (symmetric).
    """
    step  = 360.0 / n_gateways
    start = 90.0
    gateways = []
    for i in range(n_gateways):
        angle = math.radians(start + i * step)
        gx = macro_center_x + macro_radius * math.cos(angle)
        gy = macro_center_y + macro_radius * math.sin(angle)
        gateways.append((gx, gy))
    return gateways


def build_7macro_positions(
    center_x: float,
    center_y: float,
    isd_m: float = 1500.0,
) -> list[tuple[float, float]]:
    """
    Place exactly 7 Macro BS in a standard hex cluster:
      1 centre cell + 6 first-tier neighbours.

    Args:
        center_x, center_y : geographic centre of the cluster (m)
        isd_m              : inter-site distance (m). Default 1500 m gives
                             a cluster footprint of ~3.9 km across.
    Returns:
        List of 7 (x, y) tuples, centre first.
    """
    R = isd_m  # distance from centre to each neighbour
    positions = [(center_x, center_y)]  # centre
    for k in range(6):
        angle = math.radians(30 + 60 * k)   # flat-top hex orientation
        x = center_x + R * math.cos(angle)
        y = center_y + R * math.sin(angle)
        positions.append((x, y))
    return positions


def build_hotspot_sc(
    hotspot_centers: list[tuple[float, float]],
    hotspot_radius_m: float,
    n_sc_per_hotspot: int,
    r_cell: float = 100.0,
    xmin: float = 0.0,
    xmax: float = 10000.0,
    ymin: float = 0.0,
    ymax: float = 10000.0,
    rng: np.random.Generator | None = None,
) -> list[tuple[float, float]]:
    """
    Place Small Cells **only inside** defined hotspot zones.

    Each hotspot is a disk of radius `hotspot_radius_m`. Inside each disk,
    `n_sc_per_hotspot` SCs are placed with a minimum separation of r_cell/2.

    Args:
        hotspot_centers  : list of (x, y) disk centres
        hotspot_radius_m : radius of each hotspot disk (m)
        n_sc_per_hotspot : target SC count per hotspot
        r_cell           : small-cell radius used for min separation
        xmin/xmax/ymin/ymax: simulation boundaries (for clipping)
        rng              : numpy random generator
    Returns:
        List of (x, y) SC positions.
    """
    if rng is None:
        rng = np.random.default_rng()

    all_pts: list[tuple[float, float]] = []
    min_sep = r_cell * 0.5

    for cx, cy in hotspot_centers:
        added = 0
        attempts = 0
        max_attempts = n_sc_per_hotspot * 200
        while added < n_sc_per_hotspot and attempts < max_attempts:
            # Uniform random point inside disk
            r = hotspot_radius_m * math.sqrt(float(rng.uniform()))
            theta = float(rng.uniform(0, 2 * math.pi))
            px = float(np.clip(cx + r * math.cos(theta), xmin, xmax))
            py = float(np.clip(cy + r * math.sin(theta), ymin, ymax))
            # Minimum separation check
            ok = all(math.hypot(px - qx, py - qy) >= min_sep for qx, qy in all_pts)
            if ok:
                all_pts.append((px, py))
                added += 1
            attempts += 1

    print(f'[Hotspot SC] Placed {len(all_pts)} small cells'
          f' across {len(hotspot_centers)} hotspot(s)')
    return all_pts
