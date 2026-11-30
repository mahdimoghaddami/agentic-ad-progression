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
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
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

    labels = [m[0] for m in methods]
    acc = [m[1]["accuracy"] for m in methods]
    bal = [m[1]["balanced_accuracy"] for m in methods]
    f1 = [m[1]["macro_f1"] for m in methods]
    prog = [m[1]["progression"]["recall"] for m in methods]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 3.8), gridspec_kw={"width_ratios": [1.45, 1.0]}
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
        bars = ax1.bar(x + offset, vals, width=w, label=name, color=color, edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.015,
                f"{v:.2f}".lstrip("0") if v < 1 else "1.0",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=90,
                color="#222222",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 1.04)
    ax1.set_ylabel("Score (higher is better)")
    ax1.set_title("(a) Classification & Progression Metrics (10-Subject Set, n=33)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.01))

    # Panel B: Probabilistic calibration (Log Loss & Brier Score)
    prob_methods = [m for m in methods if m[2]]
    p_labels = [m[0].replace("\n", " ") for m in prob_methods]
    log_losses = [m[1]["log_loss"] for m in prob_methods]
    briers = [m[1]["brier"] for m in prob_methods]

    y = np.arange(len(p_labels))
    h = 0.34
    b1 = ax2.barh(y - h / 2, log_losses, height=h, label="Log Loss", color="#264653", edgecolor="white")
    b2 = ax2.barh(y + h / 2, briers, height=h, label="Brier Score", color="#e9c46a", edgecolor="white")

    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_width()
            ax2.text(
                val + 0.015,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:.3f}",
                va="center",
                ha="left",
                fontsize=7.8,
                color="#222222",
            )

    ax2.set_yticks(y)
    ax2.set_yticklabels(p_labels)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.15)
    ax2.set_xlabel("Error (lower is better)")
    ax2.set_title("(b) Probabilistic Calibration Error (10-Subject Set)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False, loc="lower right")

    fig.tight_layout(w_pad=2.2)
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

    fig, axes = plt.subplots(1, 4, figsize=(11.6, 2.95), sharey=True)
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
        1, 2, figsize=(11.5, 3.8), gridspec_kw={"width_ratios": [1.05, 1.35]}
    )

    # Panel A: Pareto Balanced Accuracy vs Elapsed Time (log-x), bubble size ~ total tokens
    points = [
        ("Trans. (4-Mod)", baseline["transformer_multimodal"]["elapsed_seconds"],
         baseline["transformer_multimodal"]["agent_subset"]["balanced_accuracy"], 50000, "#7f8c8d", (8, -10)),
        ("Trans. (Clin)", baseline["transformer_clinical"]["elapsed_seconds"],
         baseline["transformer_clinical"]["agent_subset"]["balanced_accuracy"], 50000, "#34495e", (8, 4)),
        ("Single-Agent\n(Qwen3-8B)", agents["variants"]["single_agent_qwen3_8b"]["workflow"]["elapsed_seconds"],
         agents["variants"]["single_agent_qwen3_8b"]["metrics"]["balanced_accuracy"],
         agents["variants"]["single_agent_qwen3_8b"]["workflow"]["input_tokens"] +
         agents["variants"]["single_agent_qwen3_8b"]["workflow"]["output_tokens"], "#5fa8d3", (-55, 22)),
        ("Clin-Only\n(Qwen3-8B)", agents["variants"]["clinical_only_qwen3_8b"]["workflow"]["elapsed_seconds"],
         agents["variants"]["clinical_only_qwen3_8b"]["metrics"]["balanced_accuracy"],
         agents["variants"]["clinical_only_qwen3_8b"]["workflow"]["input_tokens"] +
         agents["variants"]["clinical_only_qwen3_8b"]["workflow"]["output_tokens"], "#2a9d8f", (-92, 12)),
        ("Multi-Agent\n(Qwen3-8B)", agents["variants"]["multi_agent_qwen3_8b"]["workflow"]["elapsed_seconds"],
         agents["variants"]["multi_agent_qwen3_8b"]["metrics"]["balanced_accuracy"],
         agents["variants"]["multi_agent_qwen3_8b"]["workflow"]["input_tokens"] +
         agents["variants"]["multi_agent_qwen3_8b"]["workflow"]["output_tokens"], "#1b4965", (-78, -36)),
        ("Multi-Agent\n(Gemma3-12B)", agents["variants"]["multi_agent_gemma3_12b"]["workflow"]["elapsed_seconds"],
         agents["variants"]["multi_agent_gemma3_12b"]["metrics"]["balanced_accuracy"],
         agents["variants"]["multi_agent_gemma3_12b"]["workflow"]["input_tokens"] +
         agents["variants"]["multi_agent_gemma3_12b"]["workflow"]["output_tokens"], "#e76f51", (-112, -4)),
    ]

    for label, t_sec, bal_acc, tokens, color, offset in points:
        size = max(55.0, (tokens / 1e6) * 180.0)
        ax1.scatter(t_sec, bal_acc, s=size, color=color, alpha=0.88, edgecolors="#111111", linewidths=0.8, zorder=3)
        ax1.annotate(
            label,
            xy=(t_sec, bal_acc),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.8,
            color="#1a1a1a",
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6} if abs(offset[0]) > 20 else None,
        )

    ax1.set_xscale("log")
    ax1.set_xlim(10, 9500)
    ax1.set_ylim(0.53, 0.84)
    ax1.set_xlabel("Wall-Clock Runtime (seconds, log scale)")
    ax1.set_ylabel("Balanced Accuracy (10-Subject Set)")
    ax1.set_title("(a) Accuracy–Compute Trade-Off (Bubble ~ Tokens)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.3)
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
        [f"{p.replace('subject_', 'S')}{'*' if prog_flags[p] else ''}\n({ep_counts[p]}ep)" for p in subjects],
        fontsize=7.5,
    )
    ax2.set_yticks(range(len(v_order)))
    ax2.set_yticklabels([v[0] for v in v_order], fontsize=8.0)
    ax2.set_title("(b) Per-Subject Correctness (* = Progressor Subject)")

    for r_i in range(len(v_order)):
        for c_i in range(len(subjects)):
            val = mat[r_i, c_i]
            txt_color = "white" if val < 0.25 or val > 0.85 else "#1a1a1a"
            ax2.text(c_i, r_i, ann[r_i][c_i], ha="center", va="center", fontsize=8.0, fontweight="bold", color=txt_color)

    for spine in ax2.spines.values():
        spine.set_visible(True)
        spine.set_color("#cccccc")
        spine.set_linewidth(0.7)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    baseline, agents = load_data()
    make_performance_figure(baseline, agents, OUT_DIR / "fig_performance_comparison.pdf")
    make_confusion_matrices_figure(baseline, agents, OUT_DIR / "fig_confusion_matrices.pdf")
    make_efficiency_and_subjects_figure(baseline, agents, OUT_DIR / "fig_efficiency_and_subjects.pdf")
    print("Generated figures in", OUT_DIR)


if __name__ == "__main__":
    main()
