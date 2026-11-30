"""Generate publication-grade vector PDF figures for the Project 2 ICML report."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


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
    """Illustrate asynchronous ADNI arrival dates, 4-modality eligibility, same-day withholding, and memory carry-over."""
    fig, ax = plt.subplots(figsize=(12.6, 4.75))
    ax.set_xlim(-1.6, 11.7)
    ax.set_ylim(-2.95, 4.45)
    ax.axis("off")

    navy = "#1b4965"
    teal = "#2a9d8f"
    sky = "#5fa8d3"
    amber = "#d97706"
    crimson = "#b4323c"
    slate = "#4a5568"
    light_teal = "#eaf6f4"
    light_crimson = "#fdf0f1"
    light_amber = "#fef7ea"
    soft_bg = "#f5f7fa"

    tracks = [
        ("Clinical & DX", 3.30, navy),
        ("Structural MRI", 2.75, sky),
        ("Diffusion (DTI)", 2.20, "#3d7a9e"),
        ("rs-fMRI (FC)", 1.65, teal),
    ]
    x_start, x_end = 0.0, 11.15

    x_t1, x_t2, x_t3, x_c1, x_dx1, x_mid, x_c2, x_dx2 = 0.50, 1.55, 2.65, 3.80, 5.15, 6.90, 8.35, 10.10

    # Light background shading for Episode 1 and Episode 2 cumulative history windows
    ax.add_patch(FancyBboxPatch((0.22, 1.38), x_c1 - 0.16, 2.24, boxstyle="round,pad=0.05,rounding_size=0.10",
                                facecolor="#edf7f6", edgecolor="none", zorder=0))
    ax.text((0.22 + x_c1) / 2.0, 3.74, r"Episode 1 History ($\leq t_{\mathrm{cut},1}$)", ha="center", va="bottom",
            fontsize=9.2, fontweight="bold", color=teal)

    ax.add_patch(FancyBboxPatch((0.14, 1.28), x_c2 - 0.08, 2.40, boxstyle="round,pad=0.05,rounding_size=0.10",
                                facecolor="none", edgecolor="#9ecfc9", linestyle="--", linewidth=1.0, zorder=1))
    ax.text(7.25, 3.76, r"Episode 2 Cumulative History ($\leq t_{\mathrm{cut},2}$)", ha="center", va="bottom",
            fontsize=9.2, fontweight="bold", color=navy)

    # Highlight withheld target days
    for x_dx, dx_lbl in [(x_dx1, r"$t_{\mathrm{dx},1}\,(v_3)$"), (x_dx2, r"$t_{\mathrm{dx},2}\,(v_4)$")]:
        ax.add_patch(FancyBboxPatch((x_dx - 0.42, 1.36), 0.84, 2.26, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=light_crimson, edgecolor=crimson, linewidth=1.1, zorder=1))
        ax.text(x_dx, 3.92, f"{dx_lbl}\nWithheld Day", ha="center", va="bottom",
                fontsize=8.6, fontweight="bold", color=crimson)

    # Horizontal timeline tracks
    for name, y, _ in tracks:
        ax.plot([x_start, x_end], [y, y], color="#cbd5e0", linewidth=1.3, zorder=1)
        ax.text(-0.15, y, name, ha="right", va="center", fontsize=9.2, fontweight="bold", color="#222222")

    # Calendar x-axis spine
    ax.annotate("", xy=(11.25, 1.15), xytext=(0.10, 1.15),
                arrowprops={"arrowstyle": "-|>", "color": slate, "lw": 1.4})
    ax.text(11.33, 1.15, "Date", ha="left", va="center", fontsize=9.0, fontweight="bold", color=slate)

    dates = [
        (x_t1, r"$t_1\,(v_1)$"),
        (x_t2, r"$t_2$"),
        (x_t3, r"$t_3\,(v_2)$"),
        (x_c1, r"$t_{\mathrm{cut},1}$"),
        (x_dx1, r"$t_{\mathrm{dx},1}\,(v_3)$"),
        (x_mid, r"$t_{\mathrm{mid}}$"),
        (x_c2, r"$t_{\mathrm{cut},2}$"),
        (x_dx2, r"$t_{\mathrm{dx},2}\,(v_4)$"),
    ]
    for xd, lbl in dates:
        ax.plot([xd, xd], [1.08, 1.22], color=slate, linewidth=1.1, zorder=2)
        col = crimson if "dx" in lbl else (teal if "cut" in lbl else "#222222")
        ax.text(xd, 1.00, lbl, ha="center", va="top", fontsize=8.8,
                fontweight="bold" if ("cut" in lbl or "dx" in lbl) else "normal", color=col)

    # Cut-off vertical dashed markers
    for xcut in (x_c1, x_c2):
        ax.plot([xcut, xcut], [1.15, 3.68], color=teal, linestyle="--", linewidth=1.5, zorder=2)

    # Plot modality acquisition nodes
    def add_node(x, y, text, color, filled=True, text_dx=0.0, text_dy=0.14):
        if filled:
            ax.scatter([x], [y], s=75, color=color, edgecolors="white", linewidths=1.1, zorder=5)
        else:
            ax.scatter([x], [y], s=85, facecolor="white", edgecolor=color, linewidths=1.8, zorder=5)
        ax.text(x + text_dx, y + text_dy, text, ha="center", va="bottom",
                fontsize=7.9, color=color, fontweight="bold", zorder=6)

    add_node(x_t1, 3.30, r"Clin + $DX_1$", navy)
    add_node(x_t1, 2.75, "sMRI", sky)
    add_node(x_t2, 2.20, "DTI", "#3d7a9e")
    add_node(x_t3, 3.30, r"Clin + $DX_2$", navy)
    add_node(x_t3, 1.65, "rs-fMRI", teal)
    add_node(x_c1, 2.75, "sMRI", sky, text_dx=-0.22)
    add_node(x_dx1, 3.30, r"Clin + $DX_3$", crimson, filled=False)
    add_node(x_mid, 2.20, "DTI", "#3d7a9e")
    add_node(x_mid, 1.65, "rs-fMRI", teal)
    add_node(x_c2, 3.30, "Clin", navy, text_dx=-0.20)
    add_node(x_dx2, 3.30, r"Clin + $DX_4$", crimson, filled=False)

    # Callout boxes cleanly positioned BELOW date tick text (top of boxes <= 0.56, arrows start at y=0.72)
    # Eligibility callout under t1..t3
    ax.add_patch(FancyBboxPatch((0.20, -0.02), 2.75, 0.54, boxstyle="round,pad=0.04,rounding_size=0.08",
                                facecolor=soft_bg, edgecolor="#a0aec0", linewidth=0.9, zorder=2))
    ax.text(1.575, 0.25, "2/4 then 3/4 modalities:\nno eligible episode until all 4 arrive",
            ha="center", va="center", fontsize=8.0, color=slate)

    # Forecast 1 box under t_cut,1
    ax.add_patch(FancyBboxPatch((x_c1 - 0.62, -0.06), 1.24, 0.58, boxstyle="round,pad=0.04,rounding_size=0.08",
                                facecolor=light_teal, edgecolor=teal, linewidth=1.3, zorder=3))
    ax.text(x_c1, 0.23, "Forecast 1\n" + r"$(\hat{y}_1,\,\mathbf{p}_1)$", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color=navy)
    ax.annotate("", xy=(x_c1, 0.57), xytext=(x_c1, 0.75),
                arrowprops={"arrowstyle": "-|>", "color": teal, "lw": 1.2})

    # Score -> Reveal -> Reflect box under t_dx,1
    ax.add_patch(FancyBboxPatch((x_dx1 - 0.78, -0.34), 1.56, 0.86, boxstyle="round,pad=0.04,rounding_size=0.08",
                                facecolor=light_crimson, edgecolor=crimson, linewidth=1.3, zorder=3))
    ax.text(x_dx1, 0.09, "1. Score Forecast 1 vs. $DX_3$\n2. Reveal $v_3$ into history\n3. Scorecard $\\rightarrow$ Memory",
            ha="center", va="center", fontsize=7.8, color="#7b1e26", fontweight="bold")
    ax.annotate("", xy=(x_dx1, 0.57), xytext=(x_dx1, 0.75),
                arrowprops={"arrowstyle": "-|>", "color": crimson, "lw": 1.2})

    # Intermediate date callout under t_mid
    ax.add_patch(FancyBboxPatch((x_mid - 0.64, -0.02), 1.28, 0.52, boxstyle="round,pad=0.04,rounding_size=0.08",
                                facecolor=soft_bg, edgecolor="#a0aec0", linewidth=0.9, zorder=2))
    ax.text(x_mid, 0.24, "Audited only;\nwaits for $t_{\\mathrm{cut},2}$",
            ha="center", va="center", fontsize=7.8, color=slate)

    # Forecast 2 box under t_cut,2
    ax.add_patch(FancyBboxPatch((x_c2 - 0.62, -0.06), 1.24, 0.58, boxstyle="round,pad=0.04,rounding_size=0.08",
                                facecolor=light_teal, edgecolor=teal, linewidth=1.3, zorder=3))
    ax.text(x_c2, 0.23, "Forecast 2\n" + r"$(\hat{y}_2,\,\mathbf{p}_2)$", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color=navy)
    ax.annotate("", xy=(x_c2, 0.57), xytext=(x_c2, 0.75),
                arrowprops={"arrowstyle": "-|>", "color": teal, "lw": 1.2})

    # Score -> Reveal -> Reflect box under t_dx,2
    ax.add_patch(FancyBboxPatch((x_dx2 - 0.80, -0.34), 1.60, 0.86, boxstyle="round,pad=0.04,rounding_size=0.08",
                                facecolor=light_crimson, edgecolor=crimson, linewidth=1.3, zorder=3))
    ax.text(x_dx2, 0.09, "1. Score Forecast 2 vs. $DX_4$\n2. Reveal $v_4$ into history\n3. Scorecard $\\rightarrow$ Memory",
            ha="center", va="center", fontsize=7.8, color="#7b1e26", fontweight="bold")
    ax.annotate("", xy=(x_dx2, 0.57), xytext=(x_dx2, 0.75),
                arrowprops={"arrowstyle": "-|>", "color": crimson, "lw": 1.2})

    # Cross-visit participant-local memory arrow from v3 reflection into Forecast 2
    mem_arrow = FancyArrowPatch((x_dx1 + 0.12, -0.40), (x_c2 - 0.06, -0.10),
                                connectionstyle="arc3,rad=0.22",
                                arrowstyle="-|>,head_length=5.5,head_width=3.2",
                                color=amber, linewidth=2.0, zorder=5)
    ax.add_patch(mem_arrow)
    ax.add_patch(FancyBboxPatch((4.35, -1.36), 4.95, 0.62, boxstyle="round,pad=0.04,rounding_size=0.08",
                                facecolor=light_amber, edgecolor=amber, linewidth=1.1, zorder=4))
    ax.text(6.825, -1.05,
            "Participant-local memory carry-over: last 4 reports & reflections/role + Lead last plan\n"
            "(peer chat stays within the same forecast date; no cross-patient leakage or weight updates)",
            ha="center", va="center", fontsize=8.0, color="#7c3e04", fontweight="bold", zorder=5)

    # Bottom contrast bar comparing Agent Workflow vs Longitudinal Transformer
    ax.add_patch(FancyBboxPatch((-1.42, -2.78), 12.82, 1.12, boxstyle="round,pad=0.05,rounding_size=0.10",
                                facecolor=soft_bg, edgecolor=navy, linewidth=1.1, zorder=2))
    ax.text(-1.22, -1.92,
            "What each system sees at cutoff $t_{\\mathrm{cut},k}$:",
            ha="left", va="center", fontsize=8.8, fontweight="bold", color=navy, zorder=3)
    ax.text(-1.22, -2.24,
            "Multi-Agent Panel: All revealed clinical + imaging records through cutoff  +  "
            "participant-local prior reports and post-outcome reflections from earlier episodes.",
            ha="left", va="center", fontsize=8.4, color="#1a202c", zorder=3)
    ax.text(-1.22, -2.56,
            "Longitudinal Transformer: Strictly causal numerical feature sequence through cutoff (up to 24 dated steps on enabled modalities)  —  "
            "no prior predictions or reflections carried over.",
            ha="left", va="center", fontsize=8.4, color="#1a202c", zorder=3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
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
