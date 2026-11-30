"""Generate publication-grade vector PDF figures for the Project 2 ICML report."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = ROOT / "evaluation/project2/baseline_metrics.json"
AGENT_PATH = ROOT / "evaluation/project2/agent_metrics.json"
OUT_DIR = ROOT / "report/figures"


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10.0,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


def load_data():
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    agents = json.loads(AGENT_PATH.read_text(encoding="utf-8"))
    return baseline, agents


def make_performance_figure(baseline, agents, out_path):
    methods = [
        ("Last DX", baseline["last_diagnosis"]["agent_subset"], False),
        ("Trans.\n(4-Mod)", baseline["transformer_multimodal"]["agent_subset"], True),
        ("Trans.\n(Clin)", baseline["transformer_clinical"]["agent_subset"], True),
        ("Single-Agent\n(Qwen3-8B)", agents["variants"]["single_agent_qwen3_8b"]["metrics"], True),
        ("Multi-Agent\n(Gemma3-12B)", agents["variants"]["multi_agent_gemma3_12b"]["metrics"], True),
        ("Multi-Agent\n(Qwen3-8B)", agents["variants"]["multi_agent_qwen3_8b"]["metrics"], True),
        ("Clin-Only\n(Qwen3-8B)", agents["variants"]["clinical_only_qwen3_8b"]["metrics"], True),
    ]

    labels = [
        "Last\nDX",
        "Trans.\n(4-Mod)",
        "Trans.\n(Clin)",
        "Single\nAgent\n(Qwen3)",
        "Multi\nAgent\n(Gemma3)",
        "Multi\nAgent\n(Qwen3)",
        "Clin.\nOnly\n(Qwen3)",
    ]
    acc = [m[1]["accuracy"] for m in methods]
    bal = [m[1]["balanced_accuracy"] for m in methods]
    f1 = [m[1]["macro_f1"] for m in methods]
    prog = [m[1]["progression"]["recall"] for m in methods]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(12.2, 3.35), gridspec_kw={"width_ratios": [1.55, 0.85, 0.85]}
    )

    x = np.arange(len(labels))
    w = 0.19
    palette = ["#1b4965", "#2a9d8f", "#5fa8d3", "#e76f51"]
    series = [
        ("Accuracy", acc, palette[0]),
        ("Balanced Acc.", bal, palette[1]),
        ("Macro F1", f1, palette[2]),
        ("Prog. Recall", prog, palette[3]),
    ]

    for idx, (name, vals, color) in enumerate(series):
        offset = (idx - 1.5) * w
        ax1.bar(x + offset, vals, width=w, label=name, color=color, edgecolor="white", linewidth=0.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0, 1.06)
    ax1.set_ylabel("Score (higher is better)")
    ax1.set_title("(a) Classification & Prog. Recall (n=33)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, ncol=2, loc="upper right", fontsize=8.8)

    # Panels B & C: mAUC (higher is better) and Log Loss (lower is better)
    prob_methods = [m for m in methods if m[2]]
    p_labels = [m[0].replace("\n", " ") for m in prob_methods]
    maucs = [m[1]["mauc"] for m in prob_methods]
    log_losses = [m[1]["log_loss"] for m in prob_methods]

    y = np.arange(len(p_labels))
    h = 0.56

    b_mauc = ax2.barh(y, maucs, height=h, color="#2a9d8f", edgecolor="white")
    for bar in b_mauc:
        val = bar.get_width()
        ax2.text(
            val + 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.3f}",
            va="center",
            ha="left",
            fontsize=8.6,
            color="#222222",
        )
    ax2.set_yticks(y)
    ax2.set_yticklabels(p_labels, fontsize=9.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0.50, 1.04)
    ax2.set_xlabel("mAUC (higher is better)")
    ax2.set_title("(b) Multi-Class ROC-AUC")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.set_axisbelow(True)

    b_ll = ax3.barh(y, log_losses, height=h, color="#264653", edgecolor="white")
    for bar in b_ll:
        val = bar.get_width()
        ax3.text(
            val + 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.3f}",
            va="center",
            ha="left",
            fontsize=8.6,
            color="#222222",
        )
    ax3.set_yticks(y)
    ax3.set_yticklabels([])
    ax3.tick_params(axis="y", left=False)
    ax3.invert_yaxis()
    ax3.set_xlim(0, 1.15)
    ax3.set_xlabel("Log Loss (lower is better)")
    ax3.set_title("(c) Multi-Class Log Loss")
    ax3.grid(axis="x", linestyle="--", alpha=0.35)
    ax3.set_axisbelow(True)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_confusion_matrices_figure(baseline, agents, out_path):
    items = [
        ("Transformer (4-Mod)", np.array(baseline["transformer_multimodal"]["agent_subset"]["confusion_matrix"])),
        ("Single-Agent (Qwen3-8B)", np.array(agents["variants"]["single_agent_qwen3_8b"]["metrics"]["confusion_matrix"])),
        ("Multi-Agent (Qwen3-8B)", np.array(agents["variants"]["multi_agent_qwen3_8b"]["metrics"]["confusion_matrix"])),
        ("Multi-Agent (Gemma3-12B)", np.array(agents["variants"]["multi_agent_gemma3_12b"]["metrics"]["confusion_matrix"])),
    ]
    classes = ["CN", "MCI", "AD"]
    cmap = LinearSegmentedColormap.from_list("teal_map", ["#f4f8fb", "#7bb4c9", "#1b4965"])

    fig, axes = plt.subplots(1, 4, figsize=(11.6, 2.58), sharey=True)
    for idx, (ax, (title, cm)) in enumerate(zip(axes, items)):
        row_sums = cm.sum(axis=1, keepdims=True)
        norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
        ax.imshow(norm, cmap=cmap, vmin=0.0, vmax=1.0, aspect="equal")
        ax.set_title(title, fontsize=9.5, pad=6)
        ax.set_xticks(range(3))
        ax.set_xticklabels(classes)
        ax.set_xlabel("Predicted")
        if idx == 0:
            ax.set_yticks(range(3))
            ax.set_yticklabels(classes)
            ax.set_ylabel("True Diagnosis")
        else:
            ax.tick_params(axis="y", left=False)

        for r in range(3):
            for c in range(3):
                val = cm[r, c]
                pct = norm[r, c] * 100.0
                txt_color = "white" if norm[r, c] > 0.55 else "#1a1a1a"
                ax.text(
                    c, r, f"{val}\n({pct:.0f}%)",
                    ha="center", va="center", fontsize=8.0,
                    fontweight="bold" if r == c else "normal",
                    color=txt_color,
                )
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#cccccc")
            spine.set_linewidth(0.7)

    fig.tight_layout(w_pad=1.0)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_efficiency_and_subjects_figure(baseline, agents, out_path):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 3.35), gridspec_kw={"width_ratios": [1.0, 1.38]}
    )

    # Panel A: Agentic Balanced Accuracy vs Summed Per-Subject Replay Runtime (bubble ~ total tokens)
    agent_points = [
        ("Single-Agent\n(Qwen3-8B)", agents["variants"]["single_agent_qwen3_8b"]["workflow"]["elapsed_seconds"],
         agents["variants"]["single_agent_qwen3_8b"]["metrics"]["balanced_accuracy"],
         agents["variants"]["single_agent_qwen3_8b"]["workflow"]["input_tokens"] +
          agents["variants"]["single_agent_qwen3_8b"]["workflow"]["output_tokens"], "#5fa8d3", (-16, 6)),
        ("Clin-Only\n(Qwen3-8B)", agents["variants"]["clinical_only_qwen3_8b"]["workflow"]["elapsed_seconds"],
         agents["variants"]["clinical_only_qwen3_8b"]["metrics"]["balanced_accuracy"],
         agents["variants"]["clinical_only_qwen3_8b"]["workflow"]["input_tokens"] +
         agents["variants"]["clinical_only_qwen3_8b"]["workflow"]["output_tokens"], "#2a9d8f", (-112, -10)),
        ("Multi-Agent\n(Qwen3-8B)", agents["variants"]["multi_agent_qwen3_8b"]["workflow"]["elapsed_seconds"],
         agents["variants"]["multi_agent_qwen3_8b"]["metrics"]["balanced_accuracy"],
         agents["variants"]["multi_agent_qwen3_8b"]["workflow"]["input_tokens"] +
         agents["variants"]["multi_agent_qwen3_8b"]["workflow"]["output_tokens"], "#1b4965", (-90, 14)),
        ("Multi-Agent\n(Gemma3-12B)", agents["variants"]["multi_agent_gemma3_12b"]["workflow"]["elapsed_seconds"],
         agents["variants"]["multi_agent_gemma3_12b"]["metrics"]["balanced_accuracy"],
         agents["variants"]["multi_agent_gemma3_12b"]["workflow"]["input_tokens"] +
         agents["variants"]["multi_agent_gemma3_12b"]["workflow"]["output_tokens"], "#e76f51", (-125, -4)),
    ]

    for label, t_sec, bal_acc, tokens, color, offset in agent_points:
        size = max(70.0, (tokens / 1e6) * 210.0)
        ax1.scatter(t_sec, bal_acc, s=size, color=color, alpha=0.88, edgecolors="#111111", linewidths=0.8, zorder=4)
        ax1.annotate(
            f"{label}\n({tokens/1e6:.2f}M tok)",
            xy=(t_sec, bal_acc),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.6,
            color="#1a1a1a",
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.7},
        )

    t_clin_bal = baseline["transformer_clinical"]["agent_subset"]["balanced_accuracy"]
    t_4mod_bal = baseline["transformer_multimodal"]["agent_subset"]["balanced_accuracy"]
    ax1.axhline(t_clin_bal, linestyle="--", color="#34495e", linewidth=1.1, zorder=2)
    ax1.axhline(t_4mod_bal, linestyle=":", color="#7f8c8d", linewidth=1.2, zorder=2)
    ax1.text(7200, t_clin_bal + 0.005, f"Trans. (Clin) ref = {t_clin_bal:.3f}", fontsize=8.4, color="#34495e", ha="right")
    ax1.text(7200, t_4mod_bal + 0.005, f"Trans. (4-Mod) ref = {t_4mod_bal:.3f}", fontsize=8.4, color="#555555", ha="right")

    ax1.set_xscale("log")
    ax1.set_xticks([500, 1000, 2000, 4000, 6000])
    ax1.set_xticklabels(["500", "1,000", "2,000", "4,000", "6,000"])
    ax1.minorticks_off()
    ax1.set_xlim(420, 7600)
    ax1.set_ylim(0.55, 0.845)
    ax1.set_xlabel("Summed Agent Replay Time (s, log scale)")
    ax1.set_ylabel("Balanced Accuracy (10-Subject Set)")
    ax1.set_title("(a) Replay Time–Accuracy Trade-Off (Bubble ~ Tokens)")
    ax1.grid(True, which="major", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)

    # Panel B: Per-subject episode accuracy heatmap across the 4 agent variants
    v_order = [
        ("Multi-Agent\nQwen3-8B", "multi_agent_qwen3_8b"),
        ("Clin-Only\nQwen3-8B", "clinical_only_qwen3_8b"),
        ("Single-Agent\nQwen3-8B", "single_agent_qwen3_8b"),
        ("Multi-Agent\nGemma3-12B", "multi_agent_gemma3_12b"),
    ]
    subj_rows = agents["variants"]["multi_agent_qwen3_8b"]["subjects"]
    subjects = [r["patient"] for r in subj_rows]
    prog_flags = {
        r["patient"]: any(
            ("CN", "MCI", "AD").index(ep["truth"]) > ("CN", "MCI", "AD").index(ep["prior"])
            for ep in r["episodes"]
        )
        for r in subj_rows
    }
    ep_counts = {r["patient"]: len(r["episodes"]) for r in subj_rows}

    mat = np.zeros((len(v_order), len(subjects)))
    ann = [["" for _ in subjects] for _ in v_order]
    for r_i, (_, vkey) in enumerate(v_order):
        by_p = {s["patient"]: s for s in agents["variants"][vkey]["subjects"]}
        for c_i, pid in enumerate(subjects):
            eps = by_p[pid]["episodes"]
            hits = sum(ep["truth"] == ep["predicted"] for ep in eps)
            mat[r_i, c_i] = hits / len(eps)
            ann[r_i][c_i] = f"{hits}/{len(eps)}"

    cmap_heat = LinearSegmentedColormap.from_list("acc_map", ["#d95f52", "#f6d58e", "#2a9d8f"])
    ax2.imshow(mat, cmap=cmap_heat, vmin=0.0, vmax=1.0, aspect="auto")
    ax2.set_xticks(range(len(subjects)))
    ax2.set_xticklabels(
        [f"{p.replace('subject_', 'S')}{'*' if prog_flags[p] else ''}\n({ep_counts[p]})" for p in subjects],
        fontsize=8.6,
    )
    ax2.set_yticks(range(len(v_order)))
    ax2.set_yticklabels([v[0] for v in v_order], fontsize=9.0)
    ax2.set_title("(b) Per-Subject Correctness (* = Progressor Subject)")

    for r_i in range(len(v_order)):
        for c_i in range(len(subjects)):
            val = mat[r_i, c_i]
            txt_color = "white" if val < 0.25 or val > 0.85 else "#1a1a1a"
            ax2.text(c_i, r_i, ann[r_i][c_i], ha="center", va="center", fontsize=9.0, fontweight="bold", color=txt_color)

    for spine in ax2.spines.values():
        spine.set_visible(True)
        spine.set_color("#cccccc")
        spine.set_linewidth(0.7)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_longitudinal_protocol_figure(out_path):
    """Show the ordering of measurements, forecasts, and scored diagnosis visits."""
    fig = plt.figure(figsize=(6.8, 1.93))
    ax = fig.add_axes([0.015, 0.025, 0.97, 0.95], xlim=(-2.62, 11.38), ylim=(-0.48, 6.18))
    ax.set_axis_off()

    evidence = "#1b4965"
    forecast = "#176c60"
    target = "#982d36"
    memory = "#8c5310"
    axis = "#465465"

    visit_1, first_dti, visit_2, cut_1, visit_3, scans, cut_2, visit_4 = (
        0.45, 1.68, 3.05, 4.57, 6.03, 7.35, 8.72, 10.15
    )
    timeline_y = 1.53
    tracks = [
        ("Clinical", 4.78, [cut_2]),
        ("Structural MRI", 3.88, [visit_1, cut_1]),
        ("Diffusion MRI", 2.98, [first_dti, scans]),
        ("Resting-state fMRI", 2.08, [visit_2, scans]),
    ]

    for index, (cutoff, visit) in enumerate(((cut_1, visit_3), (cut_2, visit_4)), 1):
        ax.fill_betweenx([1.76, 5.19], visit - 0.31, visit + 0.31, color="#f9e9ea", lw=0)
        ax.vlines(cutoff, timeline_y, 5.19, color=forecast, linestyles="--", lw=0.9, zorder=2)
        ax.text(cutoff, 5.50, f"Forecast {index}", ha="center", color=forecast, fontweight="bold")
        ax.text(visit, 5.50, f"Score {index}", ha="center", color=target, fontweight="bold")
        ax.text(cutoff, 1.26, rf"$t_{{\mathrm{{cut}},{index}}}$", ha="center", va="top", color=forecast)

    for label, y, dates in tracks:
        ax.hlines(y, 0, 10.70, color="#c3cdd6", lw=0.8)
        ax.text(-0.18, y, label, ha="right", va="center", fontsize=8.8, color=evidence)
        ax.scatter(dates, [y] * len(dates), s=21, color=evidence, edgecolors="white", linewidths=0.5, zorder=3)

    diagnosis_y = tracks[0][1]
    ax.scatter([visit_1, visit_2], [diagnosis_y] * 2, marker="D", s=27,
               color=evidence, edgecolors="white", linewidths=0.5, zorder=3)
    ax.scatter([visit_3, visit_4], [diagnosis_y] * 2, marker="D", s=27,
               facecolors="white", edgecolors=target, linewidths=1, zorder=3)

    time_arrow = {"arrowstyle": "-|>", "color": axis, "lw": 0.85, "shrinkA": 0, "shrinkB": 0}
    ax.annotate("", xy=(10.82, timeline_y), xytext=(0, timeline_y), arrowprops=time_arrow)
    ax.text(10.96, timeline_y, "Date", va="center", fontsize=8.1, color=axis)
    ax.vlines([visit_1, first_dti, visit_2, cut_1, visit_3, scans, cut_2, visit_4],
              timeline_y - 0.12, timeline_y + 0.12, color=axis, lw=0.85)
    for date, label in ((visit_1, "Visit 1"), (visit_2, "Visit 2\nIneligible"),
                        (visit_3, "Visit 3"), (visit_4, "Visit 4")):
        ax.text(date, 1.26, label, ha="center", va="top", fontsize=8.5, color=axis)

    memory_y = 0.37
    ax.vlines([visit_3, cut_2], memory_y, 0.79, color=memory, lw=0.9)
    ax.annotate("", xy=(cut_2, memory_y), xytext=(visit_3, memory_y),
                arrowprops={**time_arrow, "color": memory})
    ax.text((visit_3 + cut_2) / 2, 0.18, "Participant memory", ha="center", va="top",
            fontsize=8.5, color=memory)

    fig.savefig(out_path)
    plt.close(fig)


def main():
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    baseline, agents = load_data()
    make_performance_figure(baseline, agents, OUT_DIR / "fig_performance_comparison.pdf")
    make_confusion_matrices_figure(baseline, agents, OUT_DIR / "fig_confusion_matrices.pdf")
    make_efficiency_and_subjects_figure(baseline, agents, OUT_DIR / "fig_efficiency_and_subjects.pdf")
    make_longitudinal_protocol_figure(OUT_DIR / "fig_longitudinal_protocol.pdf")
    print("Generated figures in", OUT_DIR)


if __name__ == "__main__":
    main()
