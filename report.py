# -*- coding: utf-8 -*-
"""Draw the final combined ScienceQA figure directly from source data.

This script intentionally does not compose existing PNG/PDF files.  It redraws
all axes from CSV data so the exported PDF keeps vector text, axes, and curves.
"""

import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


COLORS = {
    "acc": "#1f4e79",
    "pre": "#b23a48",
    "post": "#2f7f4f",
    "default": "#6b6b6b",
    "grid": "#d9d9d9",
}

SCIENCEQA_VDE_N = 100


BOX_KW = dict(
    boxstyle="round,pad=0.32",
    facecolor="#F7FAFF",
    edgecolor="#5B6F8C",
    alpha=0.96,
    linewidth=1.0,
)


def r2_linear(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2:
        return np.nan
    coef = np.polyfit(x, y, deg=1)
    pred = np.polyval(coef, x)
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan


def corr_row(model, group, metric, x, acc):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(acc, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    pr = pearsonr(x, y)
    sr = spearmanr(x, y)
    return {
        "model": model,
        "group": group,
        "metric": metric,
        "n_layers": int(len(x)),
        "pearson_r": float(pr.statistic),
        "pearson_p": float(pr.pvalue),
        "spearman_rho": float(sr.statistic),
        "spearman_p": float(sr.pvalue),
        "r_squared": float(r2_linear(x, y)),
    }


def compute_metrics(llava, videollava):
    rows = [
        corr_row(
            "LLaVA-Video + ScienceQA",
            "VDE",
            "VDE-pre",
            llava["vde_pre_mean"],
            llava["accuracy"],
        ),
        corr_row(
            "LLaVA-Video + ScienceQA",
            "VDE",
            "VDE-post",
            llava["vde_linear2_mean"],
            llava["accuracy"],
        ),
        corr_row(
            "LLaVA-Video + ScienceQA",
            "GW",
            "GW(Z_pre)",
            llava["gw_pre"],
            llava["accuracy"],
        ),
        corr_row(
            "LLaVA-Video + ScienceQA",
            "GW",
            "GW(Z_post)",
            llava["gw_post"],
            llava["accuracy"],
        ),
        corr_row(
            "Video-LLaVA + ScienceQA",
            "VDE",
            "VDE-pre",
            videollava["vde_pre"],
            videollava["accuracy"],
        ),
        corr_row(
            "Video-LLaVA + ScienceQA",
            "VDE",
            "VDE-post",
            videollava["vde_post"],
            videollava["accuracy"],
        ),
        corr_row(
            "Video-LLaVA + ScienceQA",
            "GW",
            "GW(Z_pre)",
            videollava["gw_pre"],
            videollava["accuracy"],
        ),
        corr_row(
            "Video-LLaVA + ScienceQA",
            "GW",
            "GW(Z_post)",
            videollava["gw_post"],
            videollava["accuracy"],
        ),
    ]
    return pd.DataFrame(rows)


def metric_text(metrics, model, group):
    sub = metrics[(metrics["model"] == model) & (metrics["group"] == group)]
    lines = ["VDE correlation" if group == "VDE" else "GW correlation"]
    for _, row in sub.iterrows():
        lines.append(
            f"{row['metric']}: r={row['pearson_r']:.2f}, "
            f"ρ={row['spearman_rho']:.2f}, R²={row['r_squared']:.2f}"
        )
    return "\n".join(lines)


def plot_with_optional_band(ax, x, y, color, marker, label, ystd=None):
    ax.plot(
        x,
        y,
        color=color,
        marker=marker,
        linewidth=2.0,
        markersize=4.5,
        label=label,
    )
    if ystd is not None:
        y = np.asarray(y, dtype=np.float64)
        ystd = np.nan_to_num(np.asarray(ystd, dtype=np.float64), nan=0.0)
        ax.fill_between(
            np.asarray(x, dtype=np.float64),
            y - ystd,
            y + ystd,
            color=color,
            alpha=0.18,
            linewidth=0,
        )


def normalize_vde(df, pre_col, post_col, pre_std_col=None, post_std_col=None):
    denom = np.log(float(SCIENCEQA_VDE_N))
    out = df.copy()
    for col in [pre_col, post_col, pre_std_col, post_std_col]:
        if col and col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce") / denom
    return out


def normalize_gw(df, pre_col="gw_pre", post_col="gw_post", pre_std_col="gw_pre_std", post_std_col="gw_post_std"):
    out = df.copy()
    vals = pd.concat(
        [
            pd.to_numeric(out[pre_col], errors="coerce"),
            pd.to_numeric(out[post_col], errors="coerce"),
        ],
        ignore_index=True,
    )
    denom = float(vals.max())
    if not np.isfinite(denom) or denom <= 0:
        return out
    for col in [pre_col, post_col, pre_std_col, post_std_col]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce") / denom
    return out


def save_pdf_with_fallback(fig, path):
    try:
        fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
        return path
    except PermissionError:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fallback = path.with_name(f"{path.stem}_{stamp}{path.suffix}")
        fig.savefig(fallback, bbox_inches="tight", pad_inches=0.02)
        return fallback


def draw_panel(
    ax_top,
    ax_bottom,
    data,
    model_label,
    xlabel,
    default_layer,
    max_layer,
    vde_pre_col,
    vde_post_col,
    pre_std_col=None,
    post_std_col=None,
    gw_pre_std_col=None,
    gw_post_std_col=None,
):
    ax_vde = ax_top.twinx()

    ax_top.plot(
        data["true_layer"],
        data["accuracy"] * 100.0,
        color=COLORS["acc"],
        marker="o",
        linewidth=2.15,
        markersize=4.8,
        label="Full-set accuracy",
        zorder=5,
    )

    plot_with_optional_band(
        ax_vde,
        data["true_layer"],
        data[vde_pre_col],
        COLORS["pre"],
        "s",
        "5-seed VDE-pre",
        data[pre_std_col] if pre_std_col in data.columns else None,
    )
    plot_with_optional_band(
        ax_vde,
        data["true_layer"],
        data[vde_post_col],
        COLORS["post"],
        "^",
        "5-seed VDE-post",
        data[post_std_col] if post_std_col in data.columns else None,
    )

    for ax in (ax_top, ax_vde, ax_bottom):
        ax.axvline(
            default_layer,
            color=COLORS["default"],
            linestyle="--",
            linewidth=1.25,
            alpha=0.85,
        )

    ax_top.set_title(model_label, fontsize=11.5, pad=5)
    ax_top.set_ylabel("Accuracy (%)")
    ax_top.yaxis.label.set_color(COLORS["acc"])
    ax_top.tick_params(axis="y", colors=COLORS["acc"])
    ax_vde.set_ylabel("VDE (normalized)")
    ax_top.grid(axis="y", color=COLORS["grid"], linewidth=0.8, alpha=0.78)

    default_handle = plt.Line2D(
        [0],
        [0],
        color=COLORS["default"],
        linestyle="--",
        linewidth=1.8,
        label=f"Paper default ({default_layer})",
    )
    acc_handle = ax_top.get_legend_handles_labels()[0][0]
    vde_handles = ax_vde.get_legend_handles_labels()[0]
    ax_top.legend(
        [acc_handle, default_handle, vde_handles[0], vde_handles[1]],
        [
            "Full-set accuracy",
            f"Paper default ({default_layer})",
            "5-seed VDE-pre",
            "5-seed VDE-post",
        ],
        frameon=False,
        loc="upper left",
        ncol=2,
        fontsize=9.0,
    )

    plot_with_optional_band(
        ax_bottom,
        data["true_layer"],
        data["gw_pre"],
        COLORS["pre"],
        "s",
        r"GW($Z_{\mathrm{pre}}$, LLM hidden -2 last)",
        data[gw_pre_std_col] if gw_pre_std_col in data.columns else None,
    )
    plot_with_optional_band(
        ax_bottom,
        data["true_layer"],
        data["gw_post"],
        COLORS["post"],
        "^",
        r"GW($Z_{\mathrm{post}}$, LLM hidden -2 last)",
        data[gw_post_std_col] if gw_post_std_col in data.columns else None,
    )

    ax_bottom.set_xlabel(xlabel)
    ax_bottom.set_ylabel("GW distance (normalized)")
    ax_bottom.grid(axis="y", color=COLORS["grid"], linewidth=0.8, alpha=0.78)
    ax_bottom.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.08),
        fontsize=8.6,
    )
    ax_bottom.set_xlim(0.5, max_layer + 0.5)
    ax_bottom.set_xticks(np.arange(1, max_layer + 1, 2))

    for ax in (ax_top, ax_vde, ax_bottom):
        ax.spines["top"].set_visible(False)


def aggregate(root, model, evaluation=None):
    folder = root / model
    profile = pd.read_csv(folder / "profiles.csv")
    acc = pd.read_csv((evaluation or root) / model / "accuracy.csv").set_index("layer")
    depth = 27 if model == "siglip" else 24
    cols = ["raw_pre", "raw_post", "gw_pre", "gw_post"]
    labels = set(range(1, depth + 1))
    if (profile.duplicated(["layer", "seed"]).any() or len(profile) != depth * 5
            or set(profile.layer) != labels or set(profile.seed) != set(range(2026, 2031))
            or not profile.n.eq(100).all() or not profile.model.eq(model).all()
            or not np.isfinite(profile[cols]).all().all()):
        raise ValueError(f"Expected five complete profiles with GW for {model}")
    if (not acc.index.is_unique or set(acc.index) != labels or not acc.total.eq(2004).all()
            or not acc.model.eq(model).all() or not acc.correct.between(0, 2004).all()):
        raise ValueError(f"Expected a full accuracy scan for {model}")
    group = profile.groupby("layer")[cols]
    means = group.mean()
    df = means.join(group.std().add_suffix("_std"))
    df["accuracy"] = acc.correct / acc.total
    best = df.index[df.accuracy.eq(df.accuracy.max())].tolist()
    ranks = []
    for stage in ["pre", "post"]:
        top = means["raw_" + stage].nlargest(3).index.tolist()
        ranks.append(dict(model=model, stage=stage, top3=top, best_labels=best,
                          hit=bool(set(best).intersection(top)), selected_acc=df.accuracy[top[0]],
                          best_acc=df.accuracy.max(), paper_default_acc=df.accuracy[depth-1]))
    names = (["vde_pre_mean", "vde_linear2_mean", "vde_pre_std", "vde_linear2_std"]
             if model == "siglip" else ["vde_pre", "vde_post", "vde_pre_std", "vde_post_std"])
    df = df.rename(columns=dict(zip(["raw_pre", "raw_post", "raw_pre_std", "raw_post_std"], names)))
    return df.rename_axis("true_layer").reset_index(), ranks


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("reference"))
    p.add_argument("--evaluation", type=Path)
    p.add_argument("--out", type=Path, default=Path("outputs/figure2"))
    args = p.parse_args()
    OUT_DIR = args.out
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    llava, left = aggregate(args.source, "siglip", args.evaluation)
    videollava, right = aggregate(args.source, "clip", args.evaluation)
    pd.DataFrame(left + right).to_csv(OUT_DIR / "retrieval.csv", index=False)
    llava = normalize_vde(
        llava,
        "vde_pre_mean",
        "vde_linear2_mean",
        "vde_pre_std",
        "vde_linear2_std",
    )
    videollava = normalize_vde(
        videollava,
        "vde_pre",
        "vde_post",
        "vde_pre_std",
        "vde_post_std",
    )
    llava = normalize_gw(llava)
    videollava = normalize_gw(videollava)
    metrics = compute_metrics(llava, videollava)

    fig = plt.figure(figsize=(17.6, 6.45))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.28, 1.0],
        hspace=0.08,
        wspace=0.26,
    )
    ax_lt = fig.add_subplot(gs[0, 0])
    ax_lb = fig.add_subplot(gs[1, 0], sharex=ax_lt)
    ax_rt = fig.add_subplot(gs[0, 1])
    ax_rb = fig.add_subplot(gs[1, 1], sharex=ax_rt)

    draw_panel(
        ax_lt,
        ax_lb,
        llava,
        "LLaVA-Video + ScienceQA",
        "SigLIP Vision layer (LLaVA-Video)",
        default_layer=26,
        max_layer=27,
        vde_pre_col="vde_pre_mean",
        vde_post_col="vde_linear2_mean",
        pre_std_col="vde_pre_std",
        post_std_col="vde_linear2_std",
        gw_pre_std_col="gw_pre_std",
        gw_post_std_col="gw_post_std",
    )
    draw_panel(
        ax_rt,
        ax_rb,
        videollava,
        "Video-LLaVA + ScienceQA",
        "CLIP Vision layer (Video-LLaVA)",
        default_layer=23,
        max_layer=24,
        vde_pre_col="vde_pre",
        vde_post_col="vde_post",
        pre_std_col="vde_pre_std",
        post_std_col="vde_post_std",
        gw_pre_std_col="gw_pre_std",
        gw_post_std_col="gw_post_std",
    )

    # Keep the same relative box placement as the manually adjusted raster draft.
    ax_lt.text(
        0.015,
        0.78,
        metric_text(metrics, "LLaVA-Video + ScienceQA", "VDE"),
        transform=ax_lt.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
        linespacing=1.30,
        family="DejaVu Sans Mono",
        bbox=BOX_KW,
    )
    ax_lb.text(
        0.435,
        1.0,
        metric_text(metrics, "LLaVA-Video + ScienceQA", "GW"),
        transform=ax_lb.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
        linespacing=1.30,
        family="DejaVu Sans Mono",
        bbox=BOX_KW,
    )
    ax_rt.text(
        0.435,
        0.08,
        metric_text(metrics, "Video-LLaVA + ScienceQA", "VDE"),
        transform=ax_rt.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.0,
        linespacing=1.30,
        family="DejaVu Sans Mono",
        bbox=BOX_KW,
    )
    ax_rb.text(
        0.435,
        1.0,
        metric_text(metrics, "Video-LLaVA + ScienceQA", "GW"),
        transform=ax_rb.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
        linespacing=1.30,
        family="DejaVu Sans Mono",
        bbox=BOX_KW,
    )

    plt.setp(ax_lt.get_xticklabels(), visible=False)
    plt.setp(ax_rt.get_xticklabels(), visible=False)
    fig.align_ylabels([ax_lt, ax_lb, ax_rt, ax_rb])

    png = OUT_DIR / "combined_scienceqa_vector_with_positioned_correlation_boxes.png"
    pdf = OUT_DIR / "combined_scienceqa_vector_with_positioned_correlation_boxes.pdf"
    metrics_csv = OUT_DIR / "combined_scienceqa_vector_correlation_metrics.csv"
    metrics_json = OUT_DIR / "combined_scienceqa_vector_correlation_metrics.json"

    fig.savefig(png, dpi=600, bbox_inches="tight", pad_inches=0.02)
    saved_pdf = save_pdf_with_fallback(fig, pdf)
    plt.close(fig)

    metrics.to_csv(metrics_csv, index=False, encoding="utf-8-sig")
    with open(metrics_json, "w", encoding="utf-8") as f:
        json.dump(metrics.to_dict(orient="records"), f, indent=2, ensure_ascii=False)

    print("[SAVE]", png)
    print("[SAVE]", saved_pdf)
    print("[SAVE]", metrics_csv)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
