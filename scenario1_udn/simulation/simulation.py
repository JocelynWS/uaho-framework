import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button

from .hexagons import (
    axial_to_pixel, build_hex_cover, build_small_cell_ppp,
    build_macro_gateways, build_7macro_positions, build_hotspot_sc,
)
import config

from .mobility import GridMobility
from .radio_models import RadioModel
from .logger import SimulationLogger


class CellularNetworkReceivedPower:
    def __init__(
        self,
        num_ues: int = 5,
        rect_len_m: float = 4000.0,
        rect_wid_m: float = 3000.0,
        grid_spacing_m: float = 200.0,
        # UAV layer
        add_uav_cover: bool = False,
        uav_radius_m: float = 750.0,
        uav_altitude_m: float = 100.0,
        uav_ptx_dbm: float = 40.0,
        # Small Cell / UDN layer
        add_small_cell: bool = False,
        sc_n_target: int = 40,
        sc_radius_m: float = 100.0,
        sc_ptx_dbm: float = 23.0,
        sc_delta: float = 0.5,
        # Scenario
        scenario: str = 'standard',   # 'standard' | 'expanded'
        # Display
        fast_mode: bool = True,
        show_link_lines: bool = True,
        headless: bool = False,        # True = no GUI, use Agg backend
        seed: int | None = None,
        handover_algo_class=None,
    ):
        if headless:
            import matplotlib
            matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        from matplotlib.widgets import Button
        self._plt = plt
        self._Rectangle = Rectangle
        self._Button = Button

        if seed is not None:
            np.random.seed(int(seed))
        self.seed = seed
        self.topology_rng = np.random.default_rng(seed)
        self.headless = bool(headless)
        self.scenario  = scenario

        self.total_size = 10000.0
        self.center = self.total_size / 2.0

        self.width, self.height = float(rect_len_m), float(rect_wid_m)
        self.rect_xmin = self.center - self.width / 2.0
        self.rect_xmax = self.center + self.width / 2.0
        self.rect_ymin = self.center - self.height / 2.0
        self.rect_ymax = self.center + self.height / 2.0

        self.mobility     = GridMobility(self)
        self.radio_model  = RadioModel(self)
        self.logger       = SimulationLogger(self)

        self.grid_spacing_m = float(max(10.0, grid_spacing_m))
        self.x_lines = GridMobility._make_lines(self.rect_xmin, self.rect_xmax, self.grid_spacing_m)
        self.y_lines = GridMobility._make_lines(self.rect_ymin, self.rect_ymax, self.grid_spacing_m)

        self.add_uav_cover = bool(add_uav_cover)
        self.uav_radius_m = float(uav_radius_m)
        self.uav_altitude_m = float(uav_altitude_m)
        self.uav_ptx_dbm = float(uav_ptx_dbm)

        self.add_small_cell = bool(add_small_cell)
        self.sc_n_target = int(sc_n_target)
        self.sc_radius_m = float(sc_radius_m)
        self.sc_ptx_dbm = float(sc_ptx_dbm)
        self.sc_delta = float(sc_delta)

        # Expanded-scenario parameters
        # 7 macro positions (set in setup_plot for expanded scenario)
        self._macro7_isd_m   = 1500.0   # inter-site distance for 7-cell cluster
        self._hotspot_radius = 600.0    # radius of each hotspot disk
        self._n_sc_per_hs    = 15       # small cells per hotspot
        # Highway corridors: y-bands (north/south) and x-bands (east/west)
        self._highway_y_bands: list[tuple[float, float]] = []  # (y_center, half_width)
        self._highway_x_bands: list[tuple[float, float]] = []

        self.ptx, self.gtx, self.grx = config.PTX, config.GTX, config.GRX
        self.sensitivity = config.SENSITIVITY
        self.hom = config.HOM
        self.handover_algo_class = handover_algo_class

        self.max_bs_range     = config.MAX_BS_RANGE
        self.max_candidate_bs = config.MAX_CANDIDATE_BS

        self.h_bs, self.h_ut = config.H_BS, config.H_UT

        # Path-loss exponents
        self.ple_uav_los  = config.PLE_UAV_LOS

        # Shadow fading
        self.sf_sigma         = config.SF_SIGMA
        self.sf_sigma_uav     = config.SF_SIGMA_UAV
        self.sf_decorr        = 20.0   # Increased: more stable channel for 80-BS scenario
        self.sf_turn_penalty_m= 5.0
        self.sf_cache         = {}
        self.path_los_cache   = {}

    # UE
        self.num_ues   = int(num_ues)
        self.ue_colors = ['green', 'purple', 'orange', 'cyan', 'magenta',
                          'yellow', 'black', 'lime', 'pink', 'teal']

        self.ue_speeds = np.zeros(self.num_ues)
        for i in range(self.num_ues):
            r = np.random.rand()
            if r < 0.3:
                self.ue_speeds[i] = np.random.uniform(3.0, 10.0)
            elif r < 0.8:
                self.ue_speeds[i] = np.random.uniform(30.0, 60.0)
            else:
                self.ue_speeds[i] = np.random.uniform(60.0, 90.0)
                
        self.ue_speeds_ms = self.ue_speeds * (1000.0 / 3600.0)

        self.steps         = config.MAX_STEPS
        self.time_per_step = 0.2
        self.pause_s       = 0.03 if fast_mode else 0.08
        self.show_link_lines = bool(show_link_lines)

        self.scale_factor = 500.0
        self.hexes = build_hex_cover(
            self.scale_factor, self.width, self.height, self.center,
            self.rect_xmin, self.rect_xmax, self.rect_ymin, self.rect_ymax
        )
        self.bs_positions: list[tuple[float, float]] = []
        self.bs_heights:   list[float] = []
        self.bs_ptx:       list[float] = []
        self.bs_is_uav:    list[bool]  = []
        self.bs_is_small_cell: list[bool] = []

    # UE state
        self.ue_positions   = []
        self.ue_dir         = []   # 0:E, 1:N, 2:W, 3:S
        self.ue_serving_bs  = [None] * self.num_ues   
        self.previous_serving_bs = [None] * self.num_ues
        
        # TTT state
        self.ue_ttt_target      = [None] * self.num_ues
        self.ue_ttt_counter     = [0] * self.num_ues
        self.ue_handover_algos = (
            [handover_algo_class() for _ in range(self.num_ues)]
            if handover_algo_class is not None else [None] * self.num_ues
        )
        self.ua_ho_metrics = {}
        self.ue_ho_count = [0] * self.num_ues
        self.ue_pp_count = [0] * self.num_ues
        self.ue_last_handover_source = [None] * self.num_ues
        self.ue_time_of_stay = [0] * self.num_ues

        self.ue_state = ['connected'] * self.num_ues

        # RLF
        self.ue_rlf_counter     = [0] * self.num_ues
        self.ue_reest_remaining = [0] * self.num_ues
        self.ue_rlf_count_total = [0] * self.num_ues

        # Metrics
        self.ue_throughput    = [0.0] * self.num_ues
        self.ue_outage_steps  = [0]   * self.num_ues

        # Stop-and-go
        self.turns_before_stop   = config.TURNS_BEFORE_STOP
        self.stop_duration_steps = config.STOP_DURATION_STEPS
        self.ramp_duration_steps = config.RAMP_DURATION_STEPS

        self.ue_turn_count    = [0] * self.num_ues
        self.ue_pause_remaining = [0] * self.num_ues
        self.ue_turns_in_step   = [0] * self.num_ues
        self.ue_ramp_step       = [-1] * self.num_ues
        self.ue_speed_factor    = np.ones(self.num_ues, dtype=float)

    # UI
        if not self.headless:
            self._plt.ion()
        self.fig = self._plt.figure(figsize=(11, 10))
        self.ax  = self.fig.add_axes([0.08, 0.10, 0.84, 0.82])

        if not self.headless:
            self.toggle_ax  = self.fig.add_axes([0.08, 0.02, 0.12, 0.05])
            self.restart_ax = self.fig.add_axes([0.22, 0.02, 0.14, 0.05])
            self.toggle_button  = self._Button(self.toggle_ax,  'Stop',    color='lightcoral')
            self.restart_button = self._Button(self.restart_ax, 'Restart', color='lightgreen')
            self.toggle_button.on_clicked(self.toggle_animation)
            self.restart_button.on_clicked(self.restart_animation)
        self.animation_running = True

    # Logger & plot
        self.logger.setup_log()
        self.setup_plot()
        self.setup_ues()

    # SETUP

    def setup_plot(self):
        plt = self._plt
        Rectangle = self._Rectangle

        # Roads
        for x in self.x_lines:
            self.ax.plot([x, x], [self.rect_ymin, self.rect_ymax],
                         'gray', linestyle='-', alpha=0.35, linewidth=1.0, zorder=1)
        for y in self.y_lines:
            self.ax.plot([self.rect_xmin, self.rect_xmax], [y, y],
                         'gray', linestyle='-', alpha=0.35, linewidth=1.0, zorder=1)

        # HCN boundary
        self.ax.add_patch(Rectangle(
            (self.rect_xmin, self.rect_ymin), self.width, self.height,
            linewidth=2, edgecolor='red', facecolor='none', linestyle='--', zorder=5
        ))

        if self.scenario == 'expanded':
            self._setup_expanded_macro()
        else:
            self._setup_standard_macro()

        # Small Cell layer
        if self.scenario == 'expanded':
            self._setup_hotspot_small_cells()
        elif self.add_small_cell:
            self._setup_ppp_small_cells()

        if self.add_uav_cover:
            self._setup_uav_layer()

        # Animation setup
        self.ue_points, self.ue_lines = [], []
        for i in range(self.num_ues):
            color = self.ue_colors[i % len(self.ue_colors)]
            p, = self.ax.plot([], [], 'o', color=color, markersize=5, zorder=9)
            self.ue_points.append(p)
            l, = self.ax.plot([], [], '-', color=color, linewidth=0.8,
                              alpha=(0.55 if self.show_link_lines else 0.0), zorder=8)
            self.ue_lines.append(l)

        self.time_text = self.ax.text(
            self.rect_xmin + 20, self.rect_ymax + 20, '', fontsize=9, zorder=10)

        self.ax.set_xlim(self.rect_xmin - 200, self.rect_xmax + 200)
        self.ax.set_ylim(self.rect_ymin - 200, self.rect_ymax + 200)
        self.ax.set_xlabel('Distance X (m)')
        self.ax.set_ylabel('Distance Y (m)')
        mode_str = ('Expanded-HetNet' if self.scenario == 'expanded' else
                    'UDN+Small Cell' if self.add_small_cell else
                    ('UAV' if self.add_uav_cover else 'Macro only'))
        self.ax.set_title(
            f'5G UDN — C/U Plane Split | {int(self.width)}x{int(self.height)} m '
            f'| {mode_str} | grid={int(self.grid_spacing_m)} m'
        )
        handles, labels = self.ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        if by_label:
            self.ax.legend(by_label.values(), by_label.keys(),
                           loc='lower right', fontsize=7, framealpha=0.7)
        plt.draw()

    # ---- Macro setup helpers ------------------------------------------------

    def _setup_standard_macro(self):
        """Original hex-grid auto-generated macro BS."""
        bs_colors = ['red', 'green', 'blue', 'cyan', 'magenta',
                     'yellow', 'black', 'orange', 'purple', 'brown']
        for idx, hex_obj in enumerate(self.hexes):
            x, y = axial_to_pixel(hex_obj.q, hex_obj.r, self.scale_factor)
            cx, cy = x + self.center, y + self.center
            self.bs_positions.append((cx, cy))
            self.bs_heights.append(self.h_bs)
            self.bs_ptx.append(self.ptx)
            self.bs_is_uav.append(False)
            self.bs_is_small_cell.append(False)
            self.ax.plot(cx, cy, marker='^',
                         color=bs_colors[idx % len(bs_colors)],
                         markersize=6, zorder=6, label='Macro BS' if idx == 0 else '')
            size = self.scale_factor
            angles = [60 * i for i in range(7)]
            xs = [cx + size * math.cos(math.radians(a)) for a in angles]
            ys = [cy + size * math.sin(math.radians(a)) for a in angles]
            self.ax.plot(xs, ys, color='black', linestyle='--',
                         linewidth=1.0, alpha=0.5, zorder=2)

    def _setup_expanded_macro(self):
        """
        Exactly 7 Macro BS in a hex cluster (1 centre + 6 neighbours).
        ISD = self._macro7_isd_m (default 1500 m).
        """
        macro7 = build_7macro_positions(
            center_x=self.center,
            center_y=self.center,
            isd_m=self._macro7_isd_m,
        )
        bs_colors = ['red', 'blue', 'green', 'darkorange',
                     'purple', 'teal', 'brown']
        R = self._macro7_isd_m
        for idx, (cx, cy) in enumerate(macro7):
            self.bs_positions.append((cx, cy))
            self.bs_heights.append(self.h_bs)
            self.bs_ptx.append(self.ptx)
            self.bs_is_uav.append(False)
            self.bs_is_small_cell.append(False)
            self.ax.plot(cx, cy, marker='^',
                         color=bs_colors[idx % len(bs_colors)],
                         markersize=9, zorder=6,
                         label='Macro BS' if idx == 0 else '')
            # Draw hex cell boundary
            angles = [60 * i + 30 for i in range(7)]
            xs = [cx + R / math.sqrt(3) * math.cos(math.radians(a)) for a in angles]
            ys = [cy + R / math.sqrt(3) * math.sin(math.radians(a)) for a in angles]
            self.ax.plot(xs, ys, color='navy', linestyle='--',
                         linewidth=1.2, alpha=0.55, zorder=2)

        # Store hotspot centres (at 3 of the 6 outer macro positions)
        self._hotspot_macro_indices = [1, 3, 5]  # alternating outer cells
        self._hotspot_centers = [macro7[i] for i in self._hotspot_macro_indices]

        # Draw highway corridors (2 horizontal bands across the full sim area)
        hw_half = 200.0  # half-width of highway band (m)
        hw_ys = [
            self.center - self._macro7_isd_m * 0.5,
            self.center + self._macro7_isd_m * 0.5,
        ]
        self._highway_y_bands = [(hy, hw_half) for hy in hw_ys]
        for hy, hw in self._highway_y_bands:
            self.ax.add_patch(self._Rectangle(
                (self.rect_xmin, hy - hw), self.width, 2 * hw,
                linewidth=0, facecolor='lightyellow', alpha=0.35, zorder=0
            ))
            self.ax.plot([self.rect_xmin, self.rect_xmax], [hy, hy],
                         color='goldenrod', linestyle='-', linewidth=1.5,
                         alpha=0.6, zorder=1, label='Highway' if hy == hw_ys[0] else '')

    # ---- Small-cell setup helpers -------------------------------------------

    def _setup_hotspot_small_cells(self):
        """Place SCs only in hotspot disks (expanded scenario)."""
        sc_positions = build_hotspot_sc(
            hotspot_centers=self._hotspot_centers,
            hotspot_radius_m=self._hotspot_radius,
            n_sc_per_hotspot=self._n_sc_per_hs,
            r_cell=self.sc_radius_m,
            xmin=self.rect_xmin,
            xmax=self.rect_xmax,
            ymin=self.rect_ymin,
            ymax=self.rect_ymax,
            rng=self.topology_rng,
        )
        for i_sc, (scx, scy) in enumerate(sc_positions):
            self.bs_positions.append((scx, scy))
            self.bs_heights.append(config.SMALL_CELL_H_BS)
            self.bs_ptx.append(self.sc_ptx_dbm)
            self.bs_is_uav.append(False)
            self.bs_is_small_cell.append(True)
            self.ax.plot(scx, scy, marker='s', color='limegreen',
                         markersize=4, zorder=6,
                         label='Small Cell' if i_sc == 0 else '')
            theta = np.linspace(0, 2 * math.pi, 40)
            self.ax.plot(scx + self.sc_radius_m * np.cos(theta),
                         scy + self.sc_radius_m * np.sin(theta),
                         color='limegreen', linestyle='-', linewidth=0.5,
                         alpha=0.35, zorder=2)
        # Draw hotspot boundary circles
        for hcx, hcy in self._hotspot_centers:
            theta = np.linspace(0, 2 * math.pi, 80)
            self.ax.plot(hcx + self._hotspot_radius * np.cos(theta),
                         hcy + self._hotspot_radius * np.sin(theta),
                         color='coral', linestyle=':', linewidth=1.5,
                         alpha=0.6, zorder=3, label='Hotspot zone')

    def _setup_ppp_small_cells(self):
        """Original PPP-based small cell layer (standard scenario)."""
        sc_positions = build_small_cell_ppp(
            n_target  = self.sc_n_target,
            xmin      = self.rect_xmin,
            xmax      = self.rect_xmax,
            ymin      = self.rect_ymin,
            ymax      = self.rect_ymax,
            r_cell    = self.sc_radius_m,
            delta     = self.sc_delta,
            rng       = self.topology_rng,
        )
        for i_sc, (scx, scy) in enumerate(sc_positions):
            self.bs_positions.append((scx, scy))
            self.bs_heights.append(config.SMALL_CELL_H_BS)
            self.bs_ptx.append(self.sc_ptx_dbm)
            self.bs_is_uav.append(False)
            self.bs_is_small_cell.append(True)
            self.ax.plot(scx, scy, marker='s', color='limegreen',
                         markersize=4, zorder=6,
                         label='Small Cell' if i_sc == 0 else '')
            theta = np.linspace(0, 2 * math.pi, 60)
            self.ax.plot(scx + self.sc_radius_m * np.cos(theta),
                         scy + self.sc_radius_m * np.sin(theta),
                         color='limegreen', linestyle='-', linewidth=0.6,
                         alpha=0.4, zorder=2)
        print(f'[UDN] Small Cells placed: {len(sc_positions)}'
              f' (target={self.sc_n_target}, r={self.sc_radius_m}m)')
        macro_r = max(self.width, self.height) / 2.0
        gateways = build_macro_gateways(self.center, self.center, macro_r,
                                        n_gateways=config.SC_N_GATEWAYS)
        for gx, gy in gateways:
            self.ax.plot(gx, gy, marker='D', color='gold',
                         markersize=8, zorder=8, markeredgecolor='black',
                         label='Gateway')

    def _setup_uav_layer(self):
        """UAV BS layer (unchanged)."""
        R = float(self.uav_radius_m)
        dx = math.sqrt(3.0) * R
        dy = 1.5 * R
        y = self.rect_ymin + R
        row = 0
        uav_plotted = False
        while y <= self.rect_ymax - R:
            x = self.rect_xmin + R + (dx / 2.0 if (row % 2 == 1) else 0.0)
            while x <= self.rect_xmax - R:
                self.bs_positions.append((x, y))
                self.bs_heights.append(float(self.uav_altitude_m))
                self.bs_ptx.append(float(self.uav_ptx_dbm))
                self.bs_is_uav.append(True)
                self.bs_is_small_cell.append(False)
                self.ax.plot(x, y, marker='v', color='tab:red',
                             markersize=6, zorder=7,
                             label='UAV BS' if not uav_plotted else '')
                uav_plotted = True
                size = self.scale_factor
                angles = [60 * i for i in range(7)]
                xs = [x + size * math.cos(math.radians(a)) for a in angles]
                ys = [y + size * math.sin(math.radians(a)) for a in angles]
                self.ax.plot(xs, ys, color='skyblue', linestyle='-',
                             linewidth=1.2, alpha=0.9, zorder=2)
                x += dx
            y += dy
            row += 1

    def setup_ues(self):
        self.ue_positions.clear()
        self.ue_dir.clear()
        xs, ys = self.x_lines, self.y_lines
        for _ in range(self.num_ues):
            x = float(np.random.choice(xs))
            y = float(np.random.choice(ys))
            self.ue_positions.append([x, y])
            allowed = self.mobility.allowed_dirs_at_intersection(x, y)
            self.ue_dir.append(
                int(np.random.choice(allowed)) if allowed else int(np.random.randint(0, 4))
            )

    # UI CALLBACKS

    def toggle_animation(self, event):
        self.animation_running = not getattr(self, 'animation_running', False)
        if self.animation_running:
            self.toggle_button.label.set_text('Stop')
            self.run_animation()
        else:
            self.toggle_button.label.set_text('Continue')
        self.toggle_button.ax.figure.canvas.draw()

    def restart_animation(self, event):
        self.animation_running = True
        self.current_frame     = 0

        # Reset serving BS state
        self.ue_serving_bs       = [None] * self.num_ues
        self.previous_serving_bs = [None] * self.num_ues
        self.ue_state            = ['connected'] * self.num_ues
        self.ue_rlf_counter      = [0] * self.num_ues
        self.ue_reest_remaining  = [0] * self.num_ues
        self.ue_rlf_count_total  = [0] * self.num_ues
        self.ue_throughput       = [0.0] * self.num_ues
        self.ue_outage_steps     = [0] * self.num_ues
        self.ue_ttt_target       = [None] * self.num_ues
        self.ue_ttt_counter      = [0] * self.num_ues
        self.ue_handover_algos = (
            [self.handover_algo_class() for _ in range(self.num_ues)]
            if self.handover_algo_class is not None else [None] * self.num_ues
        )
        self.ua_ho_metrics = {}
        self.ue_ho_count = [0] * self.num_ues
        self.ue_pp_count = [0] * self.num_ues
        self.ue_last_handover_source = [None] * self.num_ues
        self.ue_time_of_stay = [0] * self.num_ues

        self.ue_turn_count       = [0] * self.num_ues
        self.ue_pause_remaining  = [0] * self.num_ues
        self.ue_ramp_step        = [-1] * self.num_ues
        self.ue_speed_factor     = np.ones(self.num_ues, dtype=float)
        self.sf_cache            = {}
        self.path_los_cache      = {}

        self.logger.setup_log()
        self.setup_ues()
        self.toggle_button.label.set_text('Stop')
        self.toggle_button.ax.figure.canvas.draw()
        self.run_animation()

    # UPDATE — one simulation step

    def update(self, frame: int):
        if not getattr(self, 'animation_running', True):
            return

        self.current_frame = frame
        self.current_step = frame
        self.logger.log_step(frame)

        for ue_idx in range(self.num_ues):
            self.ue_turns_in_step[ue_idx] = 0
            color = self.ue_colors[ue_idx % len(self.ue_colors)]

    # Mobility
            base_d = float(self.ue_speeds_ms[ue_idx] * self.time_per_step)

            if self.ue_pause_remaining[ue_idx] > 0:
                self.ue_pause_remaining[ue_idx] -= 1
                self.ue_speed_factor[ue_idx] = 0.0
                d = 0.0
                if self.ue_pause_remaining[ue_idx] == 0:
                    self.ue_ramp_step[ue_idx] = 0
            elif self.ue_ramp_step[ue_idx] >= 0:
                step_k = self.ue_ramp_step[ue_idx] + 1
                factor = min(1.0, float(step_k) / float(self.ramp_duration_steps))
                self.ue_speed_factor[ue_idx] = factor
                d = base_d * factor
                self.ue_ramp_step[ue_idx] += 1
                if self.ue_ramp_step[ue_idx] >= self.ramp_duration_steps:
                    self.ue_ramp_step[ue_idx]  = -1
                    self.ue_speed_factor[ue_idx] = 1.0
            else:
                self.ue_speed_factor[ue_idx] = 1.0
                d = base_d

            self.mobility.step_manhattan_on_grid(ue_idx, d)
            x, y = self.ue_positions[ue_idx]
            self.ue_points[ue_idx].set_data([x], [y])

    # Radio — C/U Plane Split or Legacy
            rlf_fired  = 0
            prx_inst   = None
            sinr_val   = None
            throughput = 0.0
            doppler_hz = 0.0

    # Unified 1-Tier Mode
            
            # Tái thiết lập sau RLF
            if self.ue_reest_remaining[ue_idx] > 0:
                self.ue_reest_remaining[ue_idx] -= 1
                state = 'rlf'
                data_bs_idx  = None
                ctrl_bs_idx  = None
            else:
                ctrl_bs_idx = None
                # Lấy serving BS (Event A3 + TTT)
                bs, prx_avg, dist = self.radio_model.get_serving_bs(x, y, ue_idx)
                data_bs_idx = bs

                if bs is not None:
                    pl_base, los_f = self.radio_model.calculate_path_loss_idx(x, y, bs)
                    sf_db    = self.radio_model.shadow_fading(ue_idx, bs, los_f, (x, y))
                    prx_inst = self.radio_model.calculate_received_power_idx(bs, pl_base + sf_db)
                    sinr_val = self.radio_model.calculate_sinr(ue_idx, bs, prx_inst)
                    
                    # RLF check on serving BS
                    if sinr_val < config.RLF_THRESHOLD:
                        self.ue_rlf_counter[ue_idx] += 1
                        if self.ue_rlf_counter[ue_idx] >= config.RLF_TIMER:
                            self.ue_rlf_count_total[ue_idx] += 1
                            self.ue_reest_remaining[ue_idx] = config.REEST_TIMER
                            self.ue_rlf_counter[ue_idx] = 0
                            self.ue_serving_bs[ue_idx] = None
                            self.ue_ttt_target[ue_idx] = None
                            self.ue_ttt_counter[ue_idx] = 0
                            rlf_fired = 1
                            state = 'rlf'
                            data_bs_idx = None
                        else:
                            state = 'connected'
                    else:
                        self.ue_rlf_counter[ue_idx] = 0
                        state = 'connected'

                    if state == 'connected':
                        bw = config.BW_SC_MHZ if self.bs_is_small_cell[bs] else config.BW_MACRO_MHZ
                        throughput = self.radio_model.calculate_throughput(sinr_val, bw)
                        doppler_hz = self.radio_model.calculate_doppler(ue_idx, bs)
                else:
                    state = 'data_outage'

            if state in ('data_outage', 'rlf'):
                self.ue_outage_steps[ue_idx] += 1

    # Link line
            display_bs = data_bs_idx if data_bs_idx is not None else (
                ctrl_bs_idx if ctrl_bs_idx is not None else None)
            if display_bs is not None and self.show_link_lines:
                self.ue_lines[ue_idx].set_data(
                    [x, self.bs_positions[display_bs][0]],
                    [y, self.bs_positions[display_bs][1]]
                )
            else:
                self.ue_lines[ue_idx].set_data([], [])

    # UE marker colour by state
            state_color = {'connected': color, 'data_outage': 'yellow', 'rlf': 'red'}
            self.ue_points[ue_idx].set_markerfacecolor(state_color.get(state, color))
            self.ue_state[ue_idx] = state
            self.ue_throughput[ue_idx] = throughput

    # Handover detection
            prev_data = self.previous_serving_bs[ue_idx]
            handover_flag = 1 if (prev_data is not None and
                                  data_bs_idx is not None and
                                  data_bs_idx != prev_data) else 0
            self.previous_serving_bs[ue_idx] = data_bs_idx
            if handover_flag:
                self.ue_ho_count[ue_idx] += 1
                if (data_bs_idx == self.ue_last_handover_source[ue_idx]
                        and self.ue_time_of_stay[ue_idx] <= 5):
                    self.ue_pp_count[ue_idx] += 1
                self.ue_last_handover_source[ue_idx] = prev_data
                self.ue_time_of_stay[ue_idx] = 0
            else:
                self.ue_time_of_stay[ue_idx] += 1

    # Log
            self.logger.log_ue_data(
                ue_idx     = ue_idx,
                x          = x,
                y          = y,
                bs         = data_bs_idx,
                prx_inst   = prx_inst,
                sinr       = sinr_val,
                handover_flag = handover_flag,
                throughput = throughput,
                doppler_hz = doppler_hz,
                state      = state,
                ctrl_bs    = ctrl_bs_idx,
                rlf_fired  = rlf_fired,
            )

    # Stats display
        self.time_text.set_text(f'Step: {frame}')
        self._update_stats_display()

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    # HELPERS

    def _update_stats_display(self):
        """Realtime stats: throughput, outage %, total handover, RLF count."""
        avg_tput = float(np.mean(self.ue_throughput)) if self.ue_throughput else 0.0
        n_outage = sum(1 for s in self.ue_state if s in ('data_outage', 'rlf'))
        total_ho  = sum(
            sum(1 for v in self.data_log.get(f'ue{i}_handover', []) if v == 1)
            for i in range(self.num_ues)
        )
        total_rlf = sum(self.ue_rlf_count_total)
        pct_out   = 100.0 * n_outage / max(1, self.num_ues)


    def run_animation(self, save_data: bool = True):
        self.animation_running = True
        for frame in range(0, self.steps + 1):
            if not self.animation_running:
                break
            self.update(frame)
            if plt.get_backend().lower() != 'agg':
                plt.pause(self.pause_s)
        if save_data:
            try:
                self.logger.save_data_to_csv()
            except Exception as e:
                print('CSV save failed:', e)
