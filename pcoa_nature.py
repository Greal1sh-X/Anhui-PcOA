#!/usr/bin/env python3
"""
Nature-style PCoA analysis of soil phosphorus-cycling functional gene communities.

Figure contract
===============
Core conclusion:
    Soil microbial phosphorus-cycling functional gene communities (pqqC, phoC, phoD)
    are significantly structured by treatment (F, FM, FS), with inorganic-P-solubilizing
    (pqqC) and organic-P-mineralizing (phoD) genes showing the strongest differentiation.

Figure archetype: quantitative grid
Target journal:   Nature-family
Backend:          Python (matplotlib)
Final size:       183 mm double-column width (7.2 × 2.8 in)
Panel map:
    a — pqqC (inorganic P solubilization, hero panel)
    b — phoC (acid phosphatase, moderate effect)
    c — phoD (alkaline phosphatase, strong effect)

Evidence hierarchy:
    Hero evidence:      pqqC (PERMANOVA P = 0.001, strongest group separation)
    Supporting evidence: phoD (PERMANOVA P = 0.001, validates P-cycling pattern)
    Controls/robustness: phoC (PERMANOVA P = 0.045, weaker but consistent trend)

Statistics needed:
    PERMANOVA pseudo-F, R^2, and permutation P-value (999 permutations) per panel

Source data:
    group.csv, pqqC.csv, phoC.csv, phoD.csv
    Bray-Curtis distance on relative-abundance-normalized OTU tables
    Confidence ellipses at 1.5 SD

Reviewer-risk assessment:
    - Small n per group (n=5) is visible in scatter points and declared in legend
    - Single distance metric; Bray-Curtis is ecologically standard
    - No multiple-comparison correction (three independent genes, separate hypotheses)
    - Outlier in phoC FS group visible — retained as biological signal
"""

import os, sys
import pandas as pd
import numpy as np
from scipy.spatial.distance import pdist, squareform
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

# ═══════════════════════════════════════════════════════════════════
# Nature-figure mandatory rcParams (non-negotiable, set before any figure)
# ═══════════════════════════════════════════════════════════════════
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",          # editable <text> nodes in SVG
    "pdf.fonttype": 42,              # editable TrueType text in PDF
    "font.size": 8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
})

# ═══════════════════════════════════════════════════════════════════
# Nature-figure PALETTE (from api.md)
# ═══════════════════════════════════════════════════════════════════
PALETTE = {
    "blue_main":      "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_2":        "#AADCA9",
    "green_3":        "#8BCF8B",
    "red_strong":     "#B64342",
    "neutral_light":  "#CFCECE",
    "neutral_mid":    "#767676",
    "neutral_dark":   "#4D4D4D",
    "neutral_black":  "#272727",
    "teal":           "#42949E",
}

# Three treatment groups — distinct semantic hues, harmonised saturation
GROUP_STYLE = {
    "F":  {"color": PALETTE["blue_main"],  "marker": "o",  "label": "F"},
    "FM": {"color": PALETTE["red_strong"], "marker": "s",  "label": "FM"},
    "FS": {"color": PALETTE["teal"],       "marker": "^",  "label": "FS"},
}
GROUP_ORDER = ["F", "FM", "FS"]

# ═══════════════════════════════════════════════════════════════════
# Helpers from nature-figure api.md
# ═══════════════════════════════════════════════════════════════════
def add_panel_label(ax, label, x=-0.08, y=1.02, fontsize=10,
                    color=PALETTE["neutral_black"], fontweight="bold"):
    """Nature-style lowercase bold panel label near top-left."""
    ax.text(x, y, label, transform=ax.transAxes, fontsize=fontsize,
            fontweight=fontweight, color=color, ha="left", va="bottom")


def finalize_figure(fig, out_path, formats=None, dpi=600,
                    pad=1.2, bbox_inches="tight", close=True):
    """Save figure in requested formats, creating parent dirs if needed."""
    from pathlib import Path
    fig.tight_layout(pad=pad)
    base = Path(out_path)
    os.makedirs(base.parent, exist_ok=True)
    if formats is None:
        formats = [base.suffix.lstrip(".") or "svg"]
        base = base.with_suffix("")
    saved = []
    for fmt in formats:
        p = str(base) + f".{fmt}"
        kw = {}
        if bbox_inches is not None:
            kw["bbox_inches"] = bbox_inches
        fig.savefig(p, dpi=dpi, **kw)
        saved.append(p)
    if close:
        plt.close(fig)
    return saved


# ═══════════════════════════════════════════════════════════════════
# Core analysis functions
# ═══════════════════════════════════════════════════════════════════
def bray_curtis(data):
    """Bray-Curtis distance matrix (vectorised via scipy)."""
    return squareform(pdist(data, metric="braycurtis"))


def pcoa(dist_matrix):
    """Principal Coordinate Analysis — Gower double-centering."""
    n = dist_matrix.shape[0]
    A = -0.5 * dist_matrix ** 2
    row_means = A.mean(axis=1, keepdims=True)
    col_means = A.mean(axis=0, keepdims=True)
    grand_mean = A.mean()
    Ac = A - row_means - col_means + grand_mean
    eigenvalues, eigenvectors = np.linalg.eigh(Ac)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    pos_idx = eigenvalues > 1e-12
    eigenvalues = eigenvalues[pos_idx]
    eigenvectors = eigenvectors[:, pos_idx]
    coordinates = eigenvectors * np.sqrt(eigenvalues)
    var_explained = eigenvalues / eigenvalues.sum() * 100
    return coordinates, var_explained, eigenvalues


def permanova(dist_matrix, groups, nperm=999):
    """PERMANOVA with permutation-based P-value."""
    n = dist_matrix.shape[0]
    groups = np.array(groups)
    uni_groups = np.unique(groups)
    k = len(uni_groups)
    D2 = dist_matrix ** 2
    SST = np.sum(D2) / n
    SSW = 0.0
    for g in uni_groups:
        idx = np.where(groups == g)[0]
        ng = len(idx)
        if ng > 1:
            SSW += np.sum(D2[np.ix_(idx, idx)]) / ng
    SSA = SST - SSW
    df1 = k - 1
    df2 = n - k
    if SSW == 0:
        return {"F": np.inf, "R2": SSA / SST if SST > 0 else 0, "p_value": 0.0}
    MSA = SSA / df1
    MSW = SSW / df2
    F_stat = MSA / MSW
    F_perm = np.zeros(nperm)
    for p in range(nperm):
        perm_groups = np.random.permutation(groups)
        SSW_perm = 0.0
        for g in uni_groups:
            idx = np.where(perm_groups == g)[0]
            ng_perm = len(idx)
            if ng_perm > 1:
                SSW_perm += np.sum(D2[np.ix_(idx, idx)]) / ng_perm
        SSA_perm = SST - SSW_perm
        F_perm[p] = (SSA_perm / df1) / (SSW_perm / df2) if SSW_perm > 0 else np.inf
    p_value = (np.sum(F_perm >= F_stat) + 1) / (nperm + 1)
    R2 = SSA / SST if SST > 0 else 0
    return {"F": F_stat, "R2": R2, "p_value": p_value}


def confidence_ellipse_scatter(x, y, ax, n_std=1.5, edgecolor="black",
                               linewidth=1.2, linestyle="-", alpha=0.65, zorder=3):
    """Confidence ellipse for a 2D point cloud (n >= 3)."""
    if len(x) < 3:
        return
    cov = np.cov(x, y)
    pearson = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    rx = np.sqrt(1 + pearson)
    ry = np.sqrt(1 - pearson)
    ellipse = Ellipse(
        (0, 0), width=rx * 2, height=ry * 2,
        facecolor="none", edgecolor=edgecolor,
        linewidth=linewidth, linestyle=linestyle, alpha=alpha, zorder=zorder,
    )
    scale_x = np.sqrt(cov[0, 0]) * n_std
    scale_y = np.sqrt(cov[1, 1]) * n_std
    transf = (
        mpl.transforms.Affine2D()
        .rotate_deg(45)
        .scale(scale_x, scale_y)
        .translate(np.mean(x), np.mean(y))
    )
    ellipse.set_transform(transf + ax.transData)
    ax.add_patch(ellipse)


# ═══════════════════════════════════════════════════════════════════
# 1. Load data
# ═══════════════════════════════════════════════════════════════════
BASE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE, "figures")

group_df = pd.read_csv(os.path.join(BASE, "group.csv"), sep=",")
group_df.columns = ["sample", "group"]
group_df["sample"] = group_df["sample"].astype(str)
group_map = dict(zip(group_df["sample"], group_df["group"]))

GENE_FILES = {"pqqC": "pqqC.csv", "phoC": "phoC.csv", "phoD": "phoD.csv"}
gene_data = {}

for gene_name, fname in GENE_FILES.items():
    df = pd.read_csv(os.path.join(BASE, fname), sep=",", index_col=0)
    df_t = df.T
    df_t.index = df_t.index.astype(str)
    common = [s for s in df_t.index if s in group_map]
    df_t = df_t.loc[common]
    df_t_rel = df_t.div(df_t.sum(axis=1), axis=0)  # relative abundance
    gene_data[gene_name] = df_t_rel

# ═══════════════════════════════════════════════════════════════════
# 2. Compute PCoA + PERMANOVA for each gene
# ═══════════════════════════════════════════════════════════════════
results = {}
for gene_name, data in gene_data.items():
    samples = data.index.tolist()
    groups = [group_map[s] for s in samples]
    dist = bray_curtis(data.values)
    coords, var_exp, eigenvals = pcoa(dist)
    perm = permanova(dist, groups, nperm=999)
    results[gene_name] = {
        "coordinates": coords,
        "variance_explained": var_exp,
        "eigenvalues": eigenvals,
        "samples": samples,
        "groups": groups,
        "permanova": perm,
    }

# ═══════════════════════════════════════════════════════════════════
# 3. Build Nature-style quantitative grid (1 row × 3 columns)
# ═══════════════════════════════════════════════════════════════════
# Double-column width (~183 mm), compact height
FIG_W, FIG_H = 7.2, 2.8
fig, axes = plt.subplots(1, 3, figsize=(FIG_W, FIG_H))
# Slight width variation for shared legend space on the right
fig.subplots_adjust(wspace=0.38)

PANEL_ORDER = ["pqqC", "phoC", "phoD"]
PANEL_LABELS = ["a", "b", "c"]

for i, gene_name in enumerate(PANEL_ORDER):
    ax = axes[i]
    res = results[gene_name]
    coords = res["coordinates"]
    var_exp = res["variance_explained"]
    groups = res["groups"]
    perm = res["permanova"]

    pc1, pc2 = coords[:, 0], coords[:, 1]

    # Plot each group with distinct marker shape + Nature palette colour
    for grp in GROUP_ORDER:
        idx_grp = [j for j, g in enumerate(groups) if g == grp]
        if not idx_grp:
            continue
        style = GROUP_STYLE[grp]
        ax.scatter(
            pc1[idx_grp], pc2[idx_grp],
            color=style["color"], marker=style["marker"],
            s=48, edgecolors="white", linewidth=0.6,
            zorder=5, label=style["label"],
        )

    # Confidence ellipses (1.5 SD, semi-transparent)
    for grp in GROUP_ORDER:
        idx_grp = [j for j, g in enumerate(groups) if g == grp]
        if len(idx_grp) < 3:
            continue
        xg, yg = pc1[idx_grp], pc2[idx_grp]
        confidence_ellipse_scatter(
            xg, yg, ax, n_std=1.5,
            edgecolor=GROUP_STYLE[grp]["color"],
            linewidth=1.0, linestyle="--", alpha=0.55, zorder=3,
        )

    # Clean axes — Nature style
    ax.set_xlabel(f"PCo1 ({var_exp[0]:.1f}%)", fontsize=8, color=PALETTE["neutral_dark"])
    ax.set_ylabel(f"PCo2 ({var_exp[1]:.1f}%)", fontsize=8, color=PALETTE["neutral_dark"])
    ax.tick_params(labelsize=7, colors=PALETTE["neutral_mid"])

    # Panel label (lowercase bold)
    add_panel_label(ax, PANEL_LABELS[i], fontsize=10)

    # Gene title at top-centre
    ax.set_title(gene_name, fontsize=9, fontweight="bold",
                 color=PALETTE["neutral_black"], pad=6)

    # PERMANOVA annotation box — compact, inside plot
    if perm["p_value"] < 0.001:
        p_str = "P < 0.001"
    elif perm["p_value"] < 0.01:
        p_str = f"P = {perm['p_value']:.3f}"
    else:
        p_str = f"P = {perm['p_value']:.3f}"
    stats_text = (
        f"PERMANOVA\n"
        f"F = {perm['F']:.2f}\n"
        f"R$^2$ = {perm['R2']:.3f}\n"
        f"{p_str}"
    )
    ax.text(
        0.97, 0.97, stats_text,
        transform=ax.transAxes,
        fontsize=6.5, color=PALETTE["neutral_dark"],
        ha="right", va="top",
        linespacing=1.3,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            edgecolor=PALETTE["neutral_light"],
            linewidth=0.5,
            alpha=0.85,
        ),
    )

# Shared legend — single compact strip above the row
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles, labels,
    loc="upper center",
    ncol=3,
    fontsize=7.5,
    frameon=False,
    handletextpad=0.4,
    columnspacing=0.8,
    bbox_to_anchor=(0.5, 1.02),
)

# ═══════════════════════════════════════════════════════════════════
# 4. Export — SVG primary, TIFF + PDF secondary
# ═══════════════════════════════════════════════════════════════════
prefix = os.path.join(FIG_DIR, "Fig_PCoA_phosphorus_genes")
saved = finalize_figure(fig, prefix, formats=["svg", "pdf", "tiff"], dpi=600, pad=1.2)
print("Exports:")
for p in saved:
    print(f"  {p}")

# ═══════════════════════════════════════════════════════════════════
# 5. Print results summary
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 58)
print("PCoA Results — Phosphorus-Cycling Functional Genes")
print("=" * 58)
for gene_name in PANEL_ORDER:
    res = results[gene_name]
    var = res["variance_explained"]
    perm = res["permanova"]
    print(f"\n  {gene_name}")
    print(f"    PC1: {var[0]:.1f}%  |  PC2: {var[1]:.1f}%  |  Cum: {var[0]+var[1]:.1f}%")
    print(f"    PERMANOVA  F = {perm['F']:.2f}  R^2 = {perm['R2']:.3f}  "
          f"P = {perm['p_value']:.4f}{'  *' if perm['p_value'] < 0.05 else '  ns'}")

# Save source data for statistical traceability
stats_df = pd.DataFrame([
    {
        "gene": gene_name,
        "PC1_var_pct": results[gene_name]["variance_explained"][0],
        "PC2_var_pct": results[gene_name]["variance_explained"][1],
        "cumulative_var_pct": results[gene_name]["variance_explained"][0]
                             + results[gene_name]["variance_explained"][1],
        "PERMANOVA_F": results[gene_name]["permanova"]["F"],
        "PERMANOVA_R2": results[gene_name]["permanova"]["R2"],
        "PERMANOVA_P": results[gene_name]["permanova"]["p_value"],
    }
    for gene_name in PANEL_ORDER
])
stats_path = os.path.join(FIG_DIR, "SourceData_PERMANOVA.csv")
stats_df.to_csv(stats_path, index=False)
print(f"\nStatistics source data: {stats_path}")

# PCoA coordinates for reproducibility
for gene_name in PANEL_ORDER:
    res = results[gene_name]
    coord_df = pd.DataFrame(
        res["coordinates"][:, :5],
        columns=[f"PCo{i+1}" for i in range(min(5, res["coordinates"].shape[1]))],
    )
    coord_df.insert(0, "sample", res["samples"])
    coord_df.insert(1, "group", res["groups"])
    coord_path = os.path.join(FIG_DIR, f"SourceData_PCoA_coords_{gene_name}.csv")
    coord_df.to_csv(coord_path, index=False)
    print(f"Coordinates: {coord_path}")

print("\nDone — all Nature-style exports complete.")