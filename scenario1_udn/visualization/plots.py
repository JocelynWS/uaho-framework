import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import os

def plot_comparison(baseline, ua):
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))

    labels = ['Baseline', 'UA-HO']
    colors = ['#d62728', '#2ca02c']

    def draw_bar(ax, vals, title, ylabel, is_int=False, is_pct=False):
        bars = ax.bar(labels, vals, color=colors, width=0.5)
        for b, v in zip(bars, vals):
            if is_int:
                text = f'{int(v):,}'
            elif is_pct:
                text = f'{v:.2f}%'
            else:
                text = f'{v:.3f}'
            ax.text(b.get_x() + b.get_width()/2, v + (max(vals)*0.02 if max(vals)>0 else 0.1), text, ha='center', fontsize=12, fontweight='bold')
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=12)
        ax.set_ylim(0, max(vals)*1.15 if max(vals) > 0 else 1.0)

    # -- ROW 0: Handover Metrics --
    # 1. Total Handovers
    draw_bar(axes[0, 0], [baseline['HO'], ua['HO']], '(a) Total Handovers', 'Count', is_int=True)
    # 2. Handover Rate (1/min)
    draw_bar(axes[0, 1], [baseline['ho_rate_1min'], ua['ho_rate_1min']], '(b) HO Rate (1/min)', 'Rate (1/min)')
    # 3. % UEs experiencing RLF (Keep this here to fill the grid, or leave empty. Let's keep it)
    draw_bar(axes[0, 2], [baseline['pct_ue_rlf'], ua['pct_ue_rlf']], '(c) % UEs with \u22651 RLF', 'Percentage (%)', is_pct=True)

    # -- ROW 1: Ping-Pong Metrics --
    # 4. Total Ping-Pongs
    draw_bar(axes[1, 0], [baseline['PP'], ua['PP']], '(d) Total Ping-Pongs', 'Count', is_int=True)
    # 5. Ping-pong Rate (%)
    draw_bar(axes[1, 1], [baseline['pp_rate'], ua['pp_rate']], '(e) Ping-pong Rate (PP/HO)', 'Rate (%)', is_pct=True)
    # 6. Ping-pong Rate (1/min)
    draw_bar(axes[1, 2], [baseline['pp_rate_1min'], ua['pp_rate_1min']], '(f) Ping-pong Rate (1/min)', 'Rate (1/min)')
    
    # -- ROW 2: RLF Metrics --
    # 7. Total RLFs
    draw_bar(axes[2, 0], [baseline['RLF'], ua['RLF']], '(g) Total RLFs', 'Count', is_int=True)
    # 8. RLF Rate (%)
    draw_bar(axes[2, 1], [baseline['rlf_rate'], ua['rlf_rate']], '(h) RLF Rate (RLF / (HO+RLF))', 'Rate (%)', is_pct=True)
    # 9. RLF Rate (1/min)
    draw_bar(axes[2, 2], [baseline['rlf_rate_1min'], ua['rlf_rate_1min']], '(i) RLF Rate (1/min)', 'Rate (1/min)')

    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/results_comparison.png', dpi=150)
    print('Saved results/results_comparison.png')


def plot_cdf(sinr_base, sinr_ua):
    sinr_base = np.array(sinr_base)
    sinr_ua = np.array(sinr_ua)
    
    sinr_base = sinr_base[np.isfinite(sinr_base)]
    sinr_ua = sinr_ua[np.isfinite(sinr_ua)]

    fig, ax = plt.subplots(figsize=(8, 6))

    # Baseline (Blue solid)
    xs_b = np.sort(sinr_base)
    ys_b = np.arange(1, len(xs_b) + 1) / len(xs_b)
    ax.plot(xs_b, ys_b, label='Baseline', color='blue', linestyle='-')

    # UA-HO (Red dashed)
    xs_u = np.sort(sinr_ua)
    ys_u = np.arange(1, len(xs_u) + 1) / len(xs_u)
    ax.plot(xs_u, ys_u, label='UA-HO', color='red', linestyle='--')

    # RLF Threshold
    ax.axvline(-8.0, color='black', linestyle=':', label='RLF Threshold (-8 dB)')

    ax.set_xlabel('Serving Cell SINR (dB)')
    ax.set_ylabel('Cumulative Distribution Function (CDF)')
    ax.set_title('CDF of Serving Cell SINR')
    ax.set_xlim([-15, 30])
    ax.set_ylim([0, 1.0])
    ax.legend(loc='lower right')
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/results_cdf_sinr.png', dpi=150)
    print('Saved results/results_cdf_sinr.png')

def plot_dynamic_adaptation(ue_state):
    times = np.array(ue_state.history_time) * 0.2
    
    if len(times) == 0 or len(ue_state.history_U_den) == 0:
        print(f"No dynamic data to plot for UE {ue_state.ue_id}")
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    # Top subplot: Experts
    ax1.plot(times, ue_state.history_U_den, label='Density ($U_{den}$)', color='blue', linewidth=1.5)
    ax1.plot(times, ue_state.history_U_kin, label='Kinematic ($U_{kin}$)', color='orange', linewidth=1.5)
    ax1.plot(times, ue_state.history_U_his, label='History ($U_{his}$)', color='green', linewidth=1.5)
    ax1.plot(times, ue_state.history_U_sig, label='Signal Quality ($U_{sig}$)', color='red', linewidth=1.5)
    
    ax1.set_ylabel('Expert Confidence (0-1)')
    ax1.set_title(f'Dynamic Adaptation of HOM Experts over time (UE {ue_state.ue_id})', fontsize=13, fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.set_ylim(-0.05, 1.05)
    
    # Bottom subplot: HOM and SINR
    ax2.plot(times, ue_state.history_HOM, label='Adaptive HOM ($HOM_t$)', color='purple', linewidth=2)
    ax2.set_ylabel('HOM Margin (dB)', color='purple', fontweight='bold')
    ax2.set_xlabel('Simulation Time (seconds)', fontsize=11)
    ax2.tick_params(axis='y', labelcolor='purple')
    ax2.grid(True, linestyle='--', alpha=0.6)
    
    # Secondary Y axis for SINR
    ax2_sinr = ax2.twinx()
    ax2_sinr.plot(times, ue_state.history_sinr, label='Serving SINR', color='gray', linestyle=':', alpha=0.8)
    ax2_sinr.axhline(-8.0, color='black', linestyle='--', label='RLF Threshold', alpha=0.5)
    ax2_sinr.set_ylabel('SINR (dB)', color='gray', fontweight='bold')
    ax2_sinr.tick_params(axis='y', labelcolor='gray')
    ax2_sinr.set_ylim(-15, 30)
    
    # Combine legends for bottom plot
    lines_1, labels_1 = ax2.get_legend_handles_labels()
    lines_2, labels_2 = ax2_sinr.get_legend_handles_labels()
    ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper right')
    
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    filename = f'results/results_dynamic_adaptation_ue{ue_state.ue_id}.png'
    plt.savefig(filename, dpi=150)
    print(f'Saved {filename}')
