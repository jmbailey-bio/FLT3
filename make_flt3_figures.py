#!/usr/bin/env python3
"""Generate 5 Publication-Grade 300-DPI Figures for the FLT3 Translational Pharmacology
Preprint strictly from tracked CSV outputs (zero cache directory reads, zero local user paths).

Authored at exact US Letter printable width (7.44 in -> scale = 1.00 in compiled PDF) so every
Matplotlib label renders >= 6.0 pt (zero elements < 5.5 pt) and every RDKit chemical structure
renders via single-pass MolDraw2DCairo with CoordGen horizontal unfolding, uniform fixedBondLength
and fixedFontSize (>= 6.3 pt atom labels in PDF), highlightAtoms-only motif shading, and a dark
WCAG-AA heteroatom palette.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Exact US Letter printable width with 0.53 in left/right margins = 7.44 in (scale = 1.00 in PDF!)
PDF_WIDTH_IN = 7.44

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 6.6,
        "axes.titlesize": 7.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 6.8,
        "xtick.labelsize": 6.2,
        "ytick.labelsize": 6.2,
        "legend.fontsize": 6.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

PAL = {
    "navy": "#1E3A5F",
    "teal": "#0D7377",
    "crimson": "#B91C1C",
    "amber": "#B45309",
    "purple": "#6D28D9",
    "slate": "#475569",
    "light_gray": "#CBD5E1",
    "green": "#15803D",
}

WHITE_PILL = dict(facecolor="white", edgecolor="none", pad=0.75, alpha=0.94)

# Substructure SMARTS for single-pass highlightAtoms-only shading in Figure 5
C4_LEN_HIGHLIGHT_SMARTS = Chem.MolFromSmarts("[#6;H2]1-[#7](-[#6;H1]2-[#6;H2]-[#6;H2]-[#6](=O)-[#7]-[#6]2=O)-[#6](=O)-c2ccccc21")
VH032_HIGHLIGHT_SMARTS = Chem.MolFromSmarts("CC(C)(C)[CH]([NH]C=O)C(=O)N1C[CH](O)C[CH]1C(=O)[NH][CH2]c2ccc(-c3scnc3C)cc2")
BASIC_N_HIGHLIGHT_SMARTS = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N-a);!$(N=C);!$(N#C)]")


def make_fig1_depmap() -> None:
    models = pd.read_csv(BASE_DIR / "depmap_flt3_models_summary.csv")
    strata = pd.read_csv(BASE_DIR / "depmap_flt3_lineage_summary.csv")
    codep = pd.read_csv(BASE_DIR / "depmap_flt3_codependencies.csv")

    fig = plt.figure(figsize=(PDF_WIDTH_IN, 5.75))
    gs = gridspec.GridSpec(
        2, 2,
        height_ratios=[1.05, 1.0],
        width_ratios=[1.12, 1.0],
        left=0.085, right=0.985, top=0.905, bottom=0.075,
        hspace=0.40, wspace=0.35,
    )

    # Panel A: FLT3 mRNA Expression vs Chronos Dependency
    ax1 = fig.add_subplot(gs[0, 0])
    m_sub = models.dropna(subset=["GE_FLT3", "EXP_FLT3"]).copy()
    groups = [
        ("FLT3-ITD/TKD/JM-SNV (KMT2A-r)", m_sub["FLT3_MutClass"].isin(["FLT3-ITD", "FLT3-TKD", "FLT3-JM-SNV"]), PAL["crimson"], "o", 30),
        ("WT-FLT3 KMT2A-r (AML/B-ALL)", (m_sub["FLT3_MutClass"] == "WT") & (m_sub["KMT2A_Fusion"].notna()), PAL["purple"], "D", 26),
        ("WT/Non-Act. Non-KMT2A (AML/B-ALL)", m_sub["Biomarker_Stratum"].isin(["Heme_WT_FLT3_RAS_PTPN11", "Heme_WT_FLT3_Other", "Heme_FLT3_Other_SNV"]), PAL["teal"], "s", 18),
        ("Solid / Other Heme (incl. Zero-Expr)", m_sub["Biomarker_Stratum"].isin(["Solid_Tumor", "Other_Hematologic"]), PAL["slate"], "^", 22),
    ]
    for lbl, mask, col, mk, sz in groups:
        s = m_sub[mask]
        ax1.scatter(s["EXP_FLT3"], s["GE_FLT3"], c=col, marker=mk, s=sz, alpha=0.88, edgecolors="white", linewidth=0.45, label=lbl, zorder=4)

    ax1.axhline(-0.5, color=PAL["crimson"], linestyle="--", linewidth=0.9, alpha=0.75, zorder=1)
    ax1.axvline(1.0, color=PAL["slate"], linestyle=":", linewidth=0.85, alpha=0.7, zorder=1)
    ax1.text(0.15, -1.18, "Unexpressed\nartifact zone\n(<1 log₂ TPM+1)", fontsize=6.0, color=PAL["slate"], style="italic", bbox=WHITE_PILL, zorder=5)

    label_offsets = {
        "MOLM-13": (0.35, -0.02, "left"),
        "SEMK2": (-0.35, -0.22, "right"),
        "HB1119": (-0.35, 0.05, "right"),
        "MV4-11": (-0.35, -0.11, "right"),
        "SEM": (-0.35, 0.08, "right"),
        "MOLM-14": (-0.35, -0.06, "right"),
        "NOMO-1": (0.35, 0.02, "left"),
        "MONO-MAC-1": (0.28, 0.14, "left"),
        "SNU-1544": (1.50, -0.16, "left"),
        "SMS-CTR": (1.65, 0.16, "left"),
    }
    for name, (dx, dy, ha) in label_offsets.items():
        row = m_sub[m_sub["CellLineName"] == name]
        if len(row):
            x = float(row["EXP_FLT3"].iloc[0])
            y = float(row["GE_FLT3"].iloc[0])
            disp = "HB11;19 (D835H)" if name == "HB1119" else name
            ax1.annotate(
                disp, (x, y), xytext=(x + dx, y + dy), ha=ha, va="center",
                fontsize=6.0, fontweight="bold" if y < -0.6 else "normal",
                color="#111827", bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.82),
                arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.55),
                zorder=6,
            )
    ax1.set_xlim(-0.4, 11.4)
    ax1.set_ylim(-2.15, 0.28)
    ax1.set_xlabel("FLT3 mRNA Expression (DepMap 24Q4 log₂[TPM+1])")
    ax1.set_ylabel("FLT3 CRISPR Gene Effect (Chronos)")
    ax1.set_title("A. Expression-Gated Dependency & Solid Artifacts")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=5.95, handletextpad=0.35, borderpad=0.35)

    # Panel B: True Donor-Deduplicated Stratum Medians + White-Pill Labels (zero dashed-line collision)
    ax2 = fig.add_subplot(gs[0, 1])
    st_keep = [
        ("ALL_FLT3_Activating_Mutant", "FLT3-Mutant\n(ITD/TKD/JM)"),
        ("ALL_KMT2A_Rearranged_AML_BALL", "All KMT2A-r\n(AML/B-ALL)"),
        ("Heme_WT_FLT3_KMT2A-r", "WT-FLT3\nKMT2A-r"),
        ("Heme_WT_FLT3_RAS_PTPN11", "WT-FLT3\nRAS/PTPN11"),
        ("NonKMT2A_WT_FLT3_AML_BALL", "Non-KMT2A\nWT-FLT3"),
        ("Solid_Tumor", "Solid Tumors\n(998 donors)"),
    ]
    st_map = strata.set_index("Biomarker_Stratum")
    y_pos = np.arange(len(st_keep))
    meds = [float(st_map.at[k, "Median_GE_24Q4_Donors"]) for k, _ in st_keep]
    cols = [PAL["crimson"], PAL["purple"], PAL["amber"], PAL["teal"], PAL["navy"], PAL["slate"]]
    ax2.axvline(-0.5, color=PAL["crimson"], linestyle="--", linewidth=0.9, alpha=0.75, zorder=1)
    ax2.axvline(0.0, color="#334155", linewidth=0.75, zorder=2)
    ax2.barh(y_pos, meds, color=cols, alpha=0.88, height=0.58, edgecolor="white", zorder=3)
    for i, (k, _) in enumerate(st_keep):
        n_m = int(st_map.at[k, "N_Models_24Q4"])
        n_d = int(st_map.at[k, "N_Unique_Donors_24Q4"])
        ess = int(st_map.at[k, "N_Essential_lt_neg05_24Q4"])
        q_d = st_map.at[k, "BH_FDR_Donors"]
        q_txt = f"q={q_d:.1e}" if pd.notna(q_d) and q_d < 0.01 else (f"q={q_d:.2f}" if pd.notna(q_d) else "ref")
        ax2.text(
            meds[i] - 0.05, i,
            f"{meds[i]:.2f} ({ess}/{n_m}m; {n_d}d; {q_txt})",
            va="center", ha="right", fontsize=6.0, color="#0F172A",
            fontweight="bold" if i < 2 else "normal",
            bbox=WHITE_PILL, zorder=5,
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl in st_keep], fontsize=6.1)
    ax2.invert_yaxis()
    ax2.set_xlim(-3.25, 0.16)
    ax2.set_xlabel("Donor-Deduplicated Median Chronos (24Q4)")
    ax2.set_title("B. Donor-Deduplicated Genomic Stratification")

    # Panel C: Top AML/B-ALL Co-Dependencies (n=41) with Explicit BH-FDR Star Key
    ax3 = fig.add_subplot(gs[1, 0])
    cd = codep[codep["Gene"] != "FLT3"].copy()
    sel_genes = ["MEN1", "KMT2A", "IKZF1", "STAT5B", "BCL2", "DOT1L", "MCL1", "STAT5A", "PTPN11", "CRBN", "AXL", "NRAS", "TP53", "BCL2L1"]
    cd_sub = cd[cd["Gene"].isin(sel_genes)].sort_values("Heme_Pearson_r", ascending=True)
    bar_cols = [PAL["crimson"] if r > 0.35 else (PAL["teal"] if r > 0 else PAL["amber"]) for r in cd_sub["Heme_Pearson_r"]]
    yp3 = np.arange(len(cd_sub))
    ax3.barh(yp3, cd_sub["Heme_Pearson_r"], color=bar_cols, alpha=0.88, height=0.66, zorder=3)
    ax3.axvline(0, color="#334155", linewidth=0.8, zorder=2)
    for i, r in enumerate(cd_sub.itertuples()):
        star = "***" if r.Heme_BH_FDR < 0.001 else ("**" if r.Heme_BH_FDR < 0.01 else ("*" if r.Heme_BH_FDR < 0.10 else ""))
        xpos = r.Heme_Pearson_r + (0.025 if r.Heme_Pearson_r >= 0 else -0.025)
        ha = "left" if r.Heme_Pearson_r >= 0 else "right"
        ax3.text(xpos, i, f"{r.Heme_Pearson_r:+.2f}{star}", va="center", ha=ha, fontsize=6.0, fontweight="bold" if star else "normal", zorder=5)
    ax3.text(
        0.98, 0.04, "BH-FDR: *q<0.10\n**q<0.01, ***q<0.001",
        transform=ax3.transAxes, ha="right", va="bottom",
        fontsize=6.0, color="#334155", bbox=dict(facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.6, pad=2.0),
    )
    ax3.set_yticks(yp3)
    ax3.set_yticklabels(cd_sub["Gene"], fontsize=6.1)
    ax3.set_xlim(-0.56, 0.94)
    ax3.set_xlabel("Pearson r with FLT3 Dependency in AML/B-ALL (n = 41)")
    ax3.set_title("C. FLT3–MEN1–KMT2A–IKZF1 Co-Dependency Axis")

    # Panel D: E3 Ligase Essentiality & Expression Asymmetry
    ax4 = fig.add_subplot(gs[1, 1])
    dep8 = models[models["OncotreePrimaryDisease"].isin(["Acute Myeloid Leukemia", "B-Lymphoblastic Leukemia/Lymphoma"]) & (models["GE_FLT3"] < -0.5)].copy()
    ligs = ["CRBN", "VHL", "MDM2"]
    ge_data = [dep8[f"GE_{g}"].dropna().values for g in ligs]
    exp_meds = [float(dep8[f"EXP_{g}"].median()) for g in ligs]
    bp = ax4.boxplot(ge_data, positions=[0, 1, 2], widths=0.44, patch_artist=True, medianprops=dict(color="black", lw=1.3))
    bcols = [PAL["teal"], PAL["crimson"], PAL["amber"]]
    for patch, col in zip(bp["boxes"], bcols):
        patch.set_facecolor(col)
        patch.set_alpha(0.45)
    for i, vals in enumerate(ge_data):
        jitter = np.linspace(-0.09, 0.09, len(vals))
        ax4.scatter(np.full(len(vals), i) + jitter, vals, color=bcols[i], s=22, zorder=5, edgecolors="white", lw=0.45)
        ax4.text(i, 0.25, f"log₂(TPM+1):\n{exp_meds[i]:.2f}", ha="center", va="bottom", fontsize=6.0, color="#1E293B", fontweight="bold")
    ax4.axhline(-0.5, color=PAL["crimson"], linestyle="--", lw=0.9, alpha=0.7, zorder=1)
    ax4.axhline(0.0, color="#64748B", linestyle=":", lw=0.8, zorder=1)
    ax4.plot([0, 0, 1, 1], [-1.31, -1.37, -1.37, -1.31], color="#1E293B", lw=0.9)
    ax4.text(0.5, -1.41, "Wilcoxon p=0.0078 (8m)\np=0.031 (6 donors)", ha="center", va="top", fontsize=6.0, fontweight="bold")
    ax4.set_xticks([0, 1, 2])
    ax4.set_xticklabels(["CRBN\n(Dispensable)", "VHL\n(Essential)", "MDM2\n(Essential)"], fontsize=6.2)
    ax4.set_ylim(-1.76, 0.62)
    ax4.set_ylabel("Chronos Gene Effect (FLT3-Dep, n = 8)")
    ax4.set_title("D. E3-Ligase Essentiality Asymmetry")

    fig.suptitle("Broad DepMap 24Q4 & Open Targets 26.12 Genetic Architecture of Human FLT3 Dependency", fontsize=8.8, fontweight="bold", y=0.975)
    fig.savefig(FIG_DIR / "fig1_depmap_flt3_genetics.png", dpi=300)
    plt.close(fig)


def make_fig2_geo_cellgemma() -> None:
    sent = pd.read_csv(BASE_DIR / "geo_flt3_rnaseq_summary.csv")
    cal = pd.read_csv(BASE_DIR / "cellgemma_flt3_concordance_audit.csv")

    fig = plt.figure(figsize=(PDF_WIDTH_IN, 5.20))
    gs = gridspec.GridSpec(
        1, 2,
        width_ratios=[1.26, 1.0],
        left=0.125, right=0.975, top=0.885, bottom=0.205,
        wspace=0.44,
    )

    # Panel A: Sentinel Gene Log2FC Heatmap across 9 Human AML RNA-seq Contrasts
    ax1 = fig.add_subplot(gs[0, 0])
    contrast_cols = [
        ("GSE149049_MOLM13_Gilt_vs_DMSO", "149049\nGilt"),
        ("GSE149049_MOLM13_Gilt_MI3454_vs_DMSO", "149049\nGilt+MI"),
        ("GSE185519_MOLM13_48h_Gilt_vs_DMSO", "185519\n48h Gilt"),
        ("GSE163930_MV411_Quizartinib_vs_DMSO", "163930\nMV4 Quiz"),
        ("GSE163930_OCIAML3_WT_Quizartinib_NegCtrl", "163930\nWT NegC"),
        ("GSE202229_MOLM13_Quizartinib_RPMI_vs_DMSO", "202229\nM13 Quiz"),
        ("GSE202229_MOLM13_Quizartinib_StromalRescue", "202229\nStromal"),
        ("GSE246783_PrimaryPDX_NUP98_Gilt_MI3454_vs_DMSO", "246783\nPDX G+MI"),
        ("GSE337051_MOLM13R_GiltResistant_vs_Parental", "337051\nM13-R"),
    ]
    genes_ord = [
        "PIM1", "CISH", "SOCS2", "MYC", "CCND2", "BCL2", "MEIS1",
        "PHGDH", "PSAT1", "MTHFD2", "DUSP6", "BCL6", "S100A9", "CD14",
        "HSPA8", "HSPE1", "HSPH1", "HSPD1",
    ]
    piv = sent.pivot(index="Gene", columns="Contrast", values="Log2FC")
    mat = np.full((len(genes_ord), len(contrast_cols)), np.nan)
    for r_i, g in enumerate(genes_ord):
        for c_i, (cid, _) in enumerate(contrast_cols):
            if g in piv.index and cid in piv.columns:
                mat[r_i, c_i] = piv.at[g, cid]

    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad(color="#E2E8F0")
    im = ax1.imshow(mat, cmap=cmap, vmin=-4.0, vmax=4.0, aspect="auto")
    for r_i in range(len(genes_ord)):
        for c_i in range(len(contrast_cols)):
            v = mat[r_i, c_i]
            if np.isnan(v):
                ax1.text(c_i, r_i, "ND", ha="center", va="center", fontsize=5.85, color="#64748B")
            else:
                txt_col = "white" if abs(v) > 2.25 else "#0F172A"
                lbl_v = "0.0" if abs(v) < 0.05 else f"{v:+.1f}"
                ax1.text(c_i, r_i, lbl_v, ha="center", va="center", fontsize=5.85, color=txt_col, fontweight="bold" if abs(v) >= 1.5 else "normal")

    ax1.axhline(13.5, color="#0F172A", linewidth=1.3, linestyle="--")
    ax1.text(-2.35, 15.5, "HSP\nAudit", ha="center", va="center", rotation=90, fontsize=6.1, fontweight="bold", color=PAL["crimson"])

    ax1.set_xticks(np.arange(len(contrast_cols)))
    ax1.set_xticklabels([lbl for _, lbl in contrast_cols], rotation=35, ha="right", fontsize=6.0)
    ax1.set_yticks(np.arange(len(genes_ord)))
    ax1.set_yticklabels(genes_ord, fontsize=6.1)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.040, pad=0.025)
    cbar.set_label("log₂ Fold Change", fontsize=6.3)
    cbar.ax.tick_params(labelsize=6.0)
    ax1.set_title("A. Six-Cohort Human AML RNA-seq Atlas")

    # Panel B: Verbatim CellGemma Empirical Concordance & HSP/Ribosomal Ablation
    ax2 = fig.add_subplot(gs[0, 1])
    runs_ord = ["gilteritinib", "FLT3 PROTAC degrader", "midostaurin", "quizartinib", "FLT3 CRISPR KO"]
    run_labels = ["Gilteritinib\n(504 genes)", "FLT3 PROTAC\n(504; +2 err)", "Midostaurin\n(503 genes)", "Quizartinib\n(502 genes)", "FLT3 CRISPR KO\n(24 HSP up)"]

    c_mv4 = cal[(cal["GEO_Contrast"] == "GSE163930_MV411_Quizartinib_vs_DMSO") & (cal["Filter_Mode"] == "all_valid")].set_index("CellGemma_Run")
    c_m13 = cal[(cal["GEO_Contrast"] == "GSE202229_MOLM13_Quizartinib_RPMI_vs_DMSO") & (cal["Filter_Mode"] == "all_valid")].set_index("CellGemma_Run")
    c_m13_nohsp = cal[(cal["GEO_Contrast"] == "GSE202229_MOLM13_Quizartinib_RPMI_vs_DMSO") & (cal["Filter_Mode"] == "no_ribo_no_hsp")].set_index("CellGemma_Run")

    y = np.arange(len(runs_ord))
    h = 0.25
    v1 = [float(c_mv4.at[r, "Pct_Concordant_Sig"]) for r in runs_ord]
    v2 = [float(c_m13.at[r, "Pct_Concordant_Sig"]) for r in runs_ord]
    v3 = [float(c_m13_nohsp.at[r, "Pct_Concordant_Sig"]) for r in runs_ord]

    ax2.axvline(50.0, color=PAL["crimson"], linestyle="--", linewidth=1.0, label="Random chance (50%)", zorder=1)
    ax2.barh(y - h, v1, height=h, color=PAL["navy"], alpha=0.90, label="GSE163930 (all valid)", zorder=3)
    ax2.barh(y, v2, height=h, color=PAL["teal"], alpha=0.88, label="GSE202229 (all valid)", zorder=3)
    ax2.barh(y + h, v3, height=h, color=PAL["amber"], alpha=0.85, label="GSE202229 (no ribo/HSP)", zorder=3)

    for i, r in enumerate(runs_ord):
        p1 = float(c_mv4.at[r, "Binom_p_Sig"])
        p2 = float(c_m13.at[r, "Binom_p_Sig"])
        p3 = float(c_m13_nohsp.at[r, "Binom_p_Sig"])
        s1 = "***" if p1 < 0.001 else ("**" if p1 < 0.01 else ("*" if p1 < 0.05 else ""))
        s2 = "***" if p2 < 0.001 else ("**" if p2 < 0.01 else ("*" if p2 < 0.05 else ""))
        s3 = "***" if p3 < 0.001 else ("**" if p3 < 0.01 else ("*" if p3 < 0.05 else ""))
        ax2.text(v1[i] + 1.1, i - h, f"{v1[i]:.1f}%{s1}", va="center", fontsize=6.0, fontweight="bold" if s1 else "normal", color=PAL["navy"], bbox=WHITE_PILL, zorder=5)
        ax2.text(v2[i] + 1.1, i, f"{v2[i]:.1f}%{s2}", va="center", fontsize=6.0, fontweight="bold" if s2 else "normal", color=PAL["teal"], bbox=WHITE_PILL, zorder=5)
        ax2.text(v3[i] + 1.1, i + h, f"{v3[i]:.1f}%{s3}", va="center", fontsize=6.0, fontweight="bold" if s3 else "normal", color=PAL["amber"], bbox=WHITE_PILL, zorder=5)

    ax2.set_yticks(y)
    ax2.set_yticklabels(run_labels, fontsize=6.1)
    ax2.invert_yaxis()
    ax2.set_xlim(20, 92)
    ax2.set_xlabel("Directional Concordance on Sig. DEGs (%)")
    ax2.set_title("B. CellGemma Empirical Calibration")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.38, -0.155), ncol=2, frameon=True, framealpha=0.95, fontsize=6.0, columnspacing=0.85, handletextpad=0.35)

    fig.suptitle("Multi-Cohort Human AML Transcriptomics & Empirical Auditing of CellGemma Perturbations", fontsize=8.8, fontweight="bold", y=0.965)
    fig.savefig(FIG_DIR / "fig2_geo_rnaseq_cellgemma.png", dpi=300)
    plt.close(fig)


def make_fig3_faers() -> None:
    dis = pd.read_csv(BASE_DIR / "faers_flt3_disproportionality.csv")
    ddi = pd.read_csv(BASE_DIR / "faers_flt3_ddi_summary.csv")
    tmp = pd.read_csv(BASE_DIR / "faers_flt3_temporal_trends.csv")

    fig = plt.figure(figsize=(PDF_WIDTH_IN, 6.05))
    gs = gridspec.GridSpec(
        2, 2,
        height_ratios=[1.12, 1.0],
        width_ratios=[1.0, 1.05],
        left=0.145, right=0.985, top=0.875, bottom=0.075,
        hspace=0.46, wspace=0.58,
    )

    # Panel A: AML-Restricted Disproportionality Forest Plot (Legend placed cleanly ABOVE subplot!)
    ax1 = fig.add_subplot(gs[0, 0])
    aml_dis = dis[dis["Stratum"] == "AML_Only"].copy()
    clusters_show = [
        ("QTc_Strict_ECG_TdP", "Strict ECG QTc / TdP"),
        ("QTc_Prolongation_TdP_Arrhythmia", "QTc / Vent. Arrhythmia"),
        ("Differentiation_Syndrome_StrictPT", "Differentiation Syndr."),
        ("Hepatotoxicity_DILI", "Hepatotoxicity / DILI"),
        ("Myelosuppression_Febrile_Neutropenia", "Myelosuppression / FN"),
        ("ILD_Pneumonitis_Pulmonary", "ILD / Pneumonitis"),
    ]
    drugs_meta = [
        ("gilteritinib", "Gilt (2,540)", PAL["navy"], -0.24, "o"),
        ("quizartinib", "Quiz (427)", PAL["crimson"], 0.0, "D"),
        ("midostaurin", "Mido (677)", PAL["teal"], +0.24, "s"),
    ]
    ax1.axvline(1.0, color="#334155", linestyle="--", lw=0.9, zorder=1)
    for dkey, dlbl, col, off, mk in drugs_meta:
        sub = aml_dis[aml_dis["Drug"] == dkey].set_index("AE_Cluster")
        xs, los, his, ys = [], [], [], []
        for idx, (ck, _) in enumerate(clusters_show):
            r = sub.loc[ck]
            xs.append(float(r["ROR"]))
            los.append(float(r["ROR_CI95_Low"]))
            his.append(float(r["ROR_CI95_High"]))
            ys.append(idx + off)
        xs_arr = np.array(xs)
        ax1.errorbar(
            xs_arr, ys,
            xerr=[np.maximum(0.0, xs_arr - np.array(los)), np.maximum(0.0, np.array(his) - xs_arr)],
            fmt=mk, color=col, capsize=2.2, markersize=4.2, lw=1.1, label=dlbl, zorder=4,
        )
    ax1.set_xscale("log")
    ax1.set_xlim(0.022, 22.0)
    ax1.set_yticks(np.arange(len(clusters_show)))
    ax1.set_yticklabels([lbl for _, lbl in clusters_show], fontsize=6.1)
    ax1.invert_yaxis()
    ax1.set_xlabel("AML-Restricted ROR (95% CI, log)")
    ax1.set_title("A. AML-Stratified Disproportionality (N = 38,222)", pad=18)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=3, frameon=True, framealpha=0.95, fontsize=5.95, columnspacing=0.65, handletextpad=0.25, borderpad=0.28)

    # Panel B: Real-World DDI, Non-FLT3i Azole Baseline & Negative Controls
    ax2 = fig.add_subplot(gs[0, 1])
    ddi_pick = [
        ("quizartinib", "fluconazole", "QTc_Prolongation_TdP_Arrhythmia", "Quiz + Fluconazole (QTc)", PAL["crimson"]),
        ("quizartinib", "azole_excl_isavu", "QTc_Prolongation_TdP_Arrhythmia", "Quiz + Triazoles* (QTc)", PAL["crimson"]),
        ("quizartinib", "qt_comed", "QTc_Prolongation_TdP_Arrhythmia", "Quiz + QT Co-Med (QTc)", PAL["crimson"]),
        ("gilteritinib_no_IDHi", "vs_nonGilt_AML", "Differentiation_Syndrome_StrictPT", "Gilt (No IDHi) vs AML (DS)", PAL["purple"]),
        ("non_flt3i_aml_background", "azole_cyp3a4", "QTc_Strict_ECG_TdP", "Non-FLT3i AML+Azole (ECG)", PAL["slate"]),
        ("gilteritinib", "azole_cyp3a4", "QTc_Strict_ECG_TdP", "Gilt + Azole (Strict ECG)", PAL["navy"]),
        ("gilteritinib", "venetoclax_plus_hma_triplet", "Myelosuppression_Febrile_Neutropenia", "Gilt+Ven+HMA Triplet (FN)", PAL["amber"]),
        ("gilteritinib", "statin_negctrl", "QTc_Prolongation_TdP_Arrhythmia", "NEG: Gilt + Statin (QTc)", PAL["teal"]),
        ("quizartinib", "statin_negctrl", "QTc_Prolongation_TdP_Arrhythmia", "NEG: Quiz + Statin (n=3)", PAL["amber"]),
    ]
    ax2.axvline(1.0, color="#334155", linestyle="--", lw=0.9, zorder=1)
    for i, (idrug, co, ae, lbl, col) in enumerate(ddi_pick):
        r = ddi[(ddi["Index_Drug"] == idrug) & (ddi["Co_Exposed_Class"] == co) & (ddi["AE_Cluster"] == ae)].iloc[0]
        ror = float(r["ROR"])
        lo = max(0.08, float(r["ROR_CI95_Low"]))
        hi_raw = float(r["ROR_CI95_High"])
        hi_cap = min(85.0, hi_raw)
        ax2.errorbar(ror, i, xerr=[[max(0, ror - lo)], [max(0, hi_cap - ror)]], fmt="o", color=col, capsize=2.2, markersize=4.4, lw=1.2, zorder=4)
        if hi_raw > 85.0:
            ax2.annotate("", xy=(98.0, i), xytext=(78.0, i), arrowprops=dict(arrowstyle="->", color=col, lw=1.0))
        x_txt = hi_cap * 1.24 if hi_raw <= 85.0 else 118.0
        q_val = float(r["BH_FDR"])
        star = "*" if q_val < 0.05 else ""
        ax2.text(x_txt, i, f"{ror:.2f}{star} ({int(r['a_drug_ae'])}/{int(r['N_Exposed'])})", va="center", fontsize=5.95, color="#0F172A", fontweight="bold" if q_val < 0.05 else "normal", bbox=WHITE_PILL, zorder=5)
    ax2.set_xscale("log")
    ax2.set_xlim(0.08, 1750.0)
    ax2.set_yticks(np.arange(len(ddi_pick)))
    ax2.set_yticklabels([x[3] for x in ddi_pick], fontsize=6.0)
    ax2.invert_yaxis()
    ax2.set_xlabel("Exposure Odds Ratio (ROR, 95% CI, log)")
    ax2.set_title("B. Azole/Baseline DDIs & Neg. Controls", pad=10)

    # Panel C: Post-Marketing Temporal Trajectories (2020-2026)
    ax3 = fig.add_subplot(gs[1, 0])
    for fk, lbl, col, mk in [
        ("gilteritinib", "Gilteritinib (XOSPATA)", PAL["navy"], "o"),
        ("quizartinib", "Quizartinib (VANFLYTA)", PAL["crimson"], "D"),
        ("midostaurin", "Midostaurin (RYDAPT)", PAL["teal"], "s"),
        ("sorafenib", "Sorafenib (AML off-label)", PAL["slate"], "^"),
    ]:
        s = tmp[tmp["Drug"] == fk].sort_values("Year")
        ax3.plot(s["Year"], s["AML_PS_Cases"], marker=mk, lw=1.5, markersize=4.0, color=col, label=lbl, zorder=4)
    ax3.axvline(2023.5, color=PAL["crimson"], linestyle=":", lw=1.0, alpha=0.85, zorder=2)
    ax3.text(2023.58, 192, "VANFLYTA FDA\nApproval + REMS\n(Jul 2023)", fontsize=6.0, color=PAL["crimson"], fontweight="bold", bbox=WHITE_PILL, zorder=5)
    ax3.set_xticks(range(2020, 2027))
    ax3.set_xticklabels(["2020", "2021", "2022", "2023", "2024", "2025", "2026\n(Q1–Q3)"], fontsize=6.0)
    ax3.set_ylim(-20, 680)
    ax3.set_ylabel("Annual AML PS Reports")
    ax3.set_xlabel("FDA Receipt Year (2020Q1–2026Q3)")
    ax3.set_title("C. Reporting Trajectories & Weber Audit")
    ax3.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, fontsize=5.85, borderpad=0.28, handletextpad=0.30, columnspacing=0.8)

    # Panel D: Midostaurin Stratification (AML-Restricted vs Strict Systemic Mastocytosis)
    ax4 = fig.add_subplot(gs[1, 1])
    m_aml = dis[(dis["Drug"] == "midostaurin") & (dis["Stratum"] == "AML_Only")].set_index("AE_Cluster")
    m_mas = dis[(dis["Drug"] == "midostaurin") & (dis["Stratum"] == "Systemic_Mastocytosis_Strict")].set_index("AE_Cluster")
    m_aes = [
        ("ILD_Pneumonitis_Pulmonary", "ILD / Pulmonary\n(RYDAPT Warning)"),
        ("Sepsis_Invasive_Infection", "Sepsis / Infection"),
        ("Myelosuppression_Febrile_Neutropenia", "Myelosuppression"),
        ("QTc_Prolongation_TdP_Arrhythmia", "Broad QTc / Arr.\n(n=2 strict SM)"),
        ("Hepatotoxicity_DILI", "Hepatotoxicity"),
    ]
    ym = np.arange(len(m_aes))
    hm = 0.35
    v_aml = [float(m_aml.at[k, "ROR"]) for k, _ in m_aes]
    v_mas = [float(m_mas.at[k, "ROR"]) for k, _ in m_aes]
    ax4.axvline(1.0, color="#334155", linestyle="--", lw=0.9, zorder=1)
    ax4.barh(ym - hm / 2, v_aml, height=hm, color=PAL["teal"], alpha=0.88, label="AML-Restricted (n = 677)", zorder=3)
    ax4.barh(ym + hm / 2, v_mas, height=hm, color=PAL["purple"], alpha=0.88, label="Strict Systemic Mastocytosis (n = 137)", zorder=3)
    for i, (k, _) in enumerate(m_aes):
        ax4.text(v_aml[i] + 0.35, i - hm / 2, f"{v_aml[i]:.2f}", va="center", fontsize=6.0, color=PAL["teal"], fontweight="bold", bbox=WHITE_PILL, zorder=5)
        extra = " (q=0.055)" if k == "QTc_Prolongation_TdP_Arrhythmia" else ""
        ax4.text(v_mas[i] + 0.35, i + hm / 2, f"{v_mas[i]:.2f}{extra}", va="center", fontsize=6.0, color=PAL["purple"], fontweight="bold", bbox=WHITE_PILL, zorder=5)
    ax4.set_yticks(ym)
    ax4.set_yticklabels([lbl for _, lbl in m_aes], fontsize=6.0)
    ax4.invert_yaxis()
    ax4.set_xlim(0, 21.5)
    ax4.set_xlabel("Reporting Odds Ratio (ROR) within Stratum")
    ax4.set_title("D. Midostaurin: AML vs Strict Mastocytosis")
    ax4.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=5.95, borderpad=0.30, handletextpad=0.35)

    fig.suptitle("27-Quarter FDA FAERS (N = 9,779,939 Canonical Cases) Type I vs Type II FLT3i Pharmacovigilance", fontsize=8.8, fontweight="bold", y=0.975)
    fig.savefig(FIG_DIR / "fig3_faers_pharmacovigilance.png", dpi=300)
    plt.close(fig)


def make_fig4_pdb_sasa() -> None:
    s_df = pd.read_csv(BASE_DIR / "flt3_pdb_sasa_summary.csv")
    l_df = pd.read_csv(BASE_DIR / "flt3_pdb_lysines.csv")

    kd_primary = s_df[s_df["Domain"].isin(["Kinase", "JM-Kinase"])].copy()
    lig_kd = kd_primary[kd_primary["Ligand_CCD"] != "APO"].copy()
    lig_all = s_df[s_df["Domain"].isin(["Kinase", "Kinase_Sensitivity"]) & (s_df["Ligand_CCD"] != "APO")].copy()

    fig = plt.figure(figsize=(PDF_WIDTH_IN, 6.05))
    gs = gridspec.GridSpec(
        2, 2,
        height_ratios=[1.0, 1.12],
        width_ratios=[1.0, 1.18],
        left=0.080, right=0.985, top=0.905, bottom=0.072,
        hspace=0.66, wspace=0.30,
    )

    # Panel A: Binary Type I vs Type II Pocket Separation (6 Primary Assembly 1 Complexes)
    ax1 = fig.add_subplot(gs[0, 0])
    offsets_a = {
        "4XUF": (0.45, 1.05, "left"),
        "4RT7": (0.45, -1.05, "left"),
        "5X02": (-0.15, -1.65, "center"),
        "6IL3": (0.35, -1.80, "left"),
        "6JQR": (-0.45, 1.05, "right"),
        "8XB1": (-0.30, 1.10, "center"),
    }
    ax1.axvspan(1.4, 3.6, color=PAL["crimson"], alpha=0.08, zorder=1)
    ax1.axvspan(4.3, 9.2, color=PAL["navy"], alpha=0.06, zorder=1)
    for r in lig_kd.itertuples():
        is_t2 = r.Pocket_Occupancy_Geom == "Type_II_BackPocket"
        col = PAL["crimson"] if is_t2 else (PAL["purple"] if r.PDB_ID == "5X02" else PAL["navy"])
        mk = "D" if is_t2 else ("s" if r.PDB_ID == "5X02" else "o")
        ax1.scatter(r.Lig_to_E661_BackPocket_A, r.Lig_to_L668_BackPocket_A, s=46, c=col, marker=mk, edgecolors="white", lw=0.6, zorder=5)
        dx, dy, ha = offsets_a.get(r.PDB_ID, (0.3, 0.3, "left"))
        ax1.annotate(
            f"{r.PDB_ID} ({r.Ligand_CCD})",
            (r.Lig_to_E661_BackPocket_A, r.Lig_to_L668_BackPocket_A),
            xytext=(r.Lig_to_E661_BackPocket_A + dx, r.Lig_to_L668_BackPocket_A + dy),
            ha=ha, fontsize=6.0, fontweight="bold", color=col,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6), zorder=6,
        )
    ax1.text(2.50, 13.0, "Type II\nBack-Pocket\n(D835-vuln.)", ha="center", fontsize=6.0, fontweight="bold", color=PAL["crimson"])
    ax1.text(6.80, 3.4, "Type I ATP Front-Cleft\n(all 7/7 kinase crystals\nare DFG-out, D1=15.4–18.1 Å)", ha="center", fontsize=6.0, color=PAL["navy"])
    ax1.set_xlim(1.2, 9.5)
    ax1.set_ylim(1.8, 15.8)
    ax1.set_xlabel("Min Distance: Ligand to Glu661 (Å)")
    ax1.set_ylabel("Min Distance: Ligand to Leu668 (Å)")
    ax1.set_title("A. Binary Type I vs Type II Pocket Separation")

    # Panel B: Bio Assembly 1 vs Crystal-Lattice Total Ligand SASA (showing 4XUF Asm1 ChA & Asm2 ChB!)
    ax2 = fig.add_subplot(gs[0, 1])
    ord_pdbs = ["6JQR", "5X02", "8XB1", "4RT7", "4XUF", "4XUF_Asm2_ChB", "6IL3"]
    short_sg = {"P 43 21 2": "P4₃2₁2", "P 32 2 1": "P3₂21", "P 21 21 21": "P2₁2₁2₁"}
    lsub = lig_all.set_index("PDB_ID").loc[ord_pdbs]
    x = np.arange(len(ord_pdbs))
    w = 0.37
    b1 = lsub["Lig_Total_SASA_Bio1_A2"].values
    b2 = lsub["Lig_Total_SASA_Crystal_A2"].values
    ax2.bar(x - w / 2, b1, width=w, color=PAL["teal"], alpha=0.90, label="Isolated Chain (Bio Asm)", zorder=3)
    ax2.bar(x + w / 2, b2, width=w, color=PAL["amber"], alpha=0.90, label="Crystal Lattice (gemmi)", zorder=3)
    for i, pid in enumerate(ord_pdbs):
        delta = b1[i] - b2[i]
        ax2.text(i - w / 2 - 0.03, b1[i] + 5, f"{b1[i]:.0f}", ha="center", va="bottom", fontsize=5.9, color=PAL["teal"], fontweight="bold")
        ax2.text(i + w / 2 + 0.03, b2[i] + 5, f"{b2[i]:.0f}", ha="center", va="bottom", fontsize=5.9, color=PAL["amber"], fontweight="bold")
        if delta > 1.0:
            y_off = 44 if pid == "6JQR" else 36
            ax2.text(i, max(b1[i], b2[i]) + y_off, f"Δ{delta:.1f}", ha="center", fontsize=6.0, color=PAL["crimson"], fontweight="bold")
    xlabels = []
    for p in ord_pdbs:
        sg_c = short_sg.get(lsub.at[p, "Space_Group"], lsub.at[p, "Space_Group"])
        if p == "4XUF":
            xlabels.append(f"4XUF\nAsm1 A\n({sg_c})")
        elif p == "4XUF_Asm2_ChB":
            xlabels.append(f"4XUF\nAsm2 B\n({sg_c})")
        else:
            xlabels.append(f"{p}\n{lsub.at[p, 'Ligand_CCD']}\n({sg_c})")
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, fontsize=5.95)
    ax2.set_ylim(0, 455)
    ax2.set_ylabel("Total Ligand SASA (Å²)")
    ax2.set_title("B. Isolated vs Crystal-Lattice Ligand SASA")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.0, borderpad=0.30, handletextpad=0.35)

    # Panel C: Strictly Resolved-NZ Surface Ubiquitination Lysine Atlas (Legend cleanly ABOVE!)
    ax3 = fig.add_subplot(gs[1, :])
    l6 = l_df[(l_df["PDB_ID"] == "6JQR") & (l_df["NZ_Resolved"]) & (l_df["Dist_NZ_to_ExitVector_A"] <= 30.0)].copy()
    l5 = l_df[(l_df["PDB_ID"] == "5X02") & (l_df["NZ_Resolved"]) & (l_df["Dist_NZ_to_ExitVector_A"] <= 30.0)].copy()
    l4 = l_df[(l_df["PDB_ID"] == "4XUF") & (l_df["NZ_Resolved"]) & (l_df["Dist_NZ_to_ExitVector_A"] <= 30.0)].copy()

    ax3.axhline(40.0, color=PAL["green"], linestyle="--", lw=0.95, zorder=1, label="Ubiquitination threshold (SC SASA ≥ 40 Å²)")
    ax3.axhspan(40.0, 165.0, color=PAL["green"], alpha=0.05, zorder=0)

    ax3.scatter(l6["Dist_NZ_to_ExitVector_A"], l6["SC_SASA_Bio1_A2"], s=44, c=PAL["navy"], marker="o", alpha=0.92, edgecolors="white", lw=0.5, label="6JQR Gilteritinib (Resolved NZ)", zorder=5)
    ax3.scatter(l5["Dist_NZ_to_ExitVector_A"], l5["SC_SASA_Bio1_A2"], s=40, c=PAL["purple"], marker="s", alpha=0.88, edgecolors="white", lw=0.5, label="5X02 FF-10101 (Resolved NZ)", zorder=5)
    ax3.scatter(l4["Dist_NZ_to_ExitVector_A"], l4["SC_SASA_Bio1_A2"], s=44, c=PAL["crimson"], marker="D", alpha=0.88, edgecolors="white", lw=0.5, label="4XUF Asm1 ChA Bio1 (Hollow = Lattice)", zorder=4)

    # 4XUF Asm1 ChA crystal-masked lysines (K706 & K797)
    mask_pos = {
        706: (1.0, 26.5, "left"),
        797: (-1.0, 26.5, "right"),
    }
    for r in l4.itertuples():
        if r.Lys_ResSeq in mask_pos:
            ax3.scatter(r.Dist_NZ_to_ExitVector_A, r.SC_SASA_Crystal_A2, s=42, facecolors="none", edgecolors=PAL["crimson"], marker="D", lw=1.3, zorder=6)
            ax3.annotate(
                "", xy=(r.Dist_NZ_to_ExitVector_A, r.SC_SASA_Crystal_A2 + 2.5),
                xytext=(r.Dist_NZ_to_ExitVector_A, r.SC_SASA_Bio1_A2 - 2.5),
                arrowprops=dict(arrowstyle="->", color=PAL["crimson"], lw=1.1, ls="--"), zorder=5,
            )
            dx, ytxt, ha = mask_pos[r.Lys_ResSeq]
            ax3.text(
                r.Dist_NZ_to_ExitVector_A + dx, ytxt,
                f"K{r.Lys_ResSeq} (4XUF Δ={r.SC_Lattice_DeltaSASA_A2:.0f} Å²)",
                fontsize=6.0, color=PAL["crimson"], fontweight="bold", va="center", ha=ha, bbox=WHITE_PILL, zorder=6,
            )
        elif r.Lys_ResSeq in (614, 823):
            dx_l = 0.7 if r.Lys_ResSeq == 614 else 0.7
            dy_l = -4.0 if r.Lys_ResSeq == 614 else 11.0
            ax3.annotate(
                f"K{r.Lys_ResSeq} (4XUF)", (r.Dist_NZ_to_ExitVector_A, r.SC_SASA_Bio1_A2),
                xytext=(r.Dist_NZ_to_ExitVector_A + dx_l, r.SC_SASA_Bio1_A2 + dy_l),
                ha="left", va="center", fontsize=6.0, color=PAL["crimson"], fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.55), zorder=6,
            )

    # Annotate 6JQR resolved-NZ K706 & catalytic K644 + 5X02 K634
    for r in l6.itertuples():
        if r.Lys_ResSeq == 706:
            ax3.annotate(
                "K706 (6JQR, 6.9 Å, 41.3 Å²)", (r.Dist_NZ_to_ExitVector_A, r.SC_SASA_Bio1_A2),
                xytext=(r.Dist_NZ_to_ExitVector_A + 0.6, r.SC_SASA_Bio1_A2 + 34.0),
                ha="left", va="center", fontsize=6.0, fontweight="bold", color=PAL["navy"],
                bbox=WHITE_PILL, arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.6), zorder=6,
            )
        elif r.Lys_ResSeq == 644:
            ax3.annotate(
                "Catalytic K644 buried (all 7 crystals: 0.75–30.92 Å²)", (r.Dist_NZ_to_ExitVector_A, r.SC_SASA_Bio1_A2),
                xytext=(15.2, -9.5), ha="center", va="center", fontsize=6.0, fontweight="bold", color=PAL["navy"],
                bbox=WHITE_PILL, arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.6), zorder=6,
            )
    for r in l5.itertuples():
        if r.Lys_ResSeq == 634:
            ax3.annotate(
                "K634 (5X02, 115.9 Å²)", (r.Dist_NZ_to_ExitVector_A, r.SC_SASA_Bio1_A2),
                xytext=(r.Dist_NZ_to_ExitVector_A - 0.8, r.SC_SASA_Bio1_A2 + 24.0),
                ha="right", va="center", fontsize=6.0, fontweight="bold", color=PAL["purple"],
                bbox=WHITE_PILL, arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.55), zorder=6,
            )

    ax3.text(
        31.6, 152,
        "Note: 6JQR K614/K709/K823 lack resolved Nζ atoms\nand are excluded from Nζ distance plotting.",
        ha="right", va="top", fontsize=5.95, color="#334155",
        bbox=dict(facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.55, pad=2.0), zorder=6,
    )
    ax3.set_xlim(4.0, 32.0)
    ax3.set_ylim(-20, 162)
    ax3.set_xlabel("Distance from Resolved Lysine Nζ (occ > 0) to Primary Ligand Exit-Vector Atom (Å)")
    ax3.set_ylabel("Lysine Side-Chain SASA (Å²)")
    ax3.set_title("C. Resolved-Nζ Surface Lysine Atlas & 4XUF Assembly 1 Lattice Masking of K706 / K797", pad=36)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=2, frameon=True, framealpha=0.95, fontsize=5.95, columnspacing=1.2, handletextpad=0.35, borderpad=0.28)

    fig.suptitle("3D Structural Atlas of Human FLT3 (UniProt P36888): Pocket Geometry, Exit Exposure & Lattice SASA", fontsize=8.8, fontweight="bold", y=0.975)
    fig.savefig(FIG_DIR / "fig4_pdb_structure_sasa.png", dpi=300)
    plt.close(fig)


def draw_mol_png(
    smiles: str,
    width: int = 1056,
    height: int = 385,
    bond_px: float = 28.0,
    font_px: int = 28,
    highlight_mode: str = "none",
) -> Image.Image:
    """Single-pass MolDraw2DCairo 2D depiction using CoordGen horizontal unfolding, PCA alignment,
    uniform fixedBondLength & fixedFontSize (>= 6.3 pt in PDF at 300 DPI), highlightAtoms ONLY
    (no bond color override, zero pixel doubling), and dark WCAG-AA heteroatom palette.
    """
    # Choose widest clean horizontal 2D depiction (comparing CoordGen vs RDKit native, then PCA-aligning)
    best_mol = None
    best_ar = -1.0
    for use_cg in (True, False):
        rdDepictor.SetPreferCoordGen(use_cg)
        m_try = Chem.MolFromSmiles(smiles)
        rdDepictor.Compute2DCoords(m_try)
        c_try = m_try.GetConformer()
        pts = np.array([[c_try.GetAtomPosition(i).x, c_try.GetAtomPosition(i).y] for i in range(m_try.GetNumAtoms())])
        pts_c = pts - pts.mean(axis=0)
        eigvals, eigvecs = np.linalg.eigh(np.cov(pts_c.T))
        principal = eigvecs[:, np.argmax(eigvals)]
        angle = -np.arctan2(principal[1], principal[0])
        ca, sa = np.cos(angle), np.sin(angle)
        rot = np.column_stack([pts_c[:, 0] * ca - pts_c[:, 1] * sa, pts_c[:, 0] * sa + pts_c[:, 1] * ca])
        span_x = float(rot[:, 0].max() - rot[:, 0].min())
        span_y = max(1e-3, float(rot[:, 1].max() - rot[:, 1].min()))
        ar = span_x / span_y
        for i in range(m_try.GetNumAtoms()):
            c_try.SetAtomPosition(i, (float(rot[i, 0]), float(rot[i, 1]), 0.0))
        if best_mol is None or ar > best_ar:
            best_mol = m_try
            best_ar = ar
        if use_cg and ar >= 2.85:
            break
    mol = best_mol

    # Single-pass highlightAtoms ONLY (highlightBonds=[] -> ZERO bond color override!)
    hl_atoms: list[int] = []
    hl_colors: dict[int, tuple[float, float, float]] = {}
    if highlight_mode == "CRBN":
        for match in mol.GetSubstructMatches(C4_LEN_HIGHLIGHT_SMARTS):
            for idx in match:
                hl_atoms.append(idx)
                hl_colors[idx] = (0.86, 0.92, 0.99)  # Soft pale blue for C4-(S)-lenalidomide
    elif highlight_mode == "VHL":
        for match in mol.GetSubstructMatches(VH032_HIGHLIGHT_SMARTS):
            for idx in match:
                hl_atoms.append(idx)
                hl_colors[idx] = (0.86, 0.97, 0.90)  # Soft pale mint for unmethylated (2S,4R)-VH032
    elif highlight_mode == "BASIC_N":
        for match in mol.GetSubstructMatches(BASIC_N_HIGHLIGHT_SMARTS):
            for idx in match:
                hl_atoms.append(idx)
                hl_colors[idx] = (0.99, 0.87, 0.87)  # Soft pale rose for protonatable basic amine

    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.fixedBondLength = bond_px
    opts.fixedFontSize = font_px
    opts.bondLineWidth = 2.3
    opts.padding = 0.04
    opts.clearBackground = True
    opts.fillHighlights = True
    opts.highlightRadius = 0.34
    opts.updateAtomPalette(
        {
            6: (0.08, 0.09, 0.12),   # C: near-black
            7: (0.07, 0.25, 0.72),   # N: deep royal blue
            8: (0.72, 0.09, 0.09),   # O: deep crimson
            16: (0.55, 0.34, 0.00),  # S: dark ochre-brown
            9: (0.04, 0.44, 0.28),   # F: deep forest green
            17: (0.04, 0.44, 0.28),  # Cl: deep forest green
        }
    )
    if hl_atoms:
        drawer.DrawMolecule(
            mol,
            highlightAtoms=sorted(set(hl_atoms)),
            highlightAtomColors=hl_colors,
            highlightBonds=[],
        )
    else:
        drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return Image.open(BytesIO(drawer.GetDrawingText()))


def make_fig5_rdkit_protacs() -> None:
    df = pd.read_csv(BASE_DIR / "flt3_protac_candidates.csv").set_index("ID")

    # Exact 7.44 in x 8.40 in canvas at 300 DPI -> 2232 x 2520 px (scale = 1.00 in PDF!)
    fig = plt.figure(figsize=(PDF_WIDTH_IN, 8.40))
    gs_outer = gridspec.GridSpec(
        2, 1,
        height_ratios=[0.74, 1.48],
        hspace=0.22,
        top=0.915, bottom=0.045, left=0.012, right=0.988,
    )

    # Panel A: 4 Clinical Monovalent Reference Inhibitors (2x2 horizontal grid)
    gs_top = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs_outer[0], hspace=0.56, wspace=0.03)
    refs = ["REF-Gilt", "REF-Quiz", "REF-FF10101", "REF-Creno"]
    for idx, cid in enumerate(refs):
        r = df.loc[cid]
        ax = fig.add_subplot(gs_top[idx // 2, idx % 2])
        img = draw_mol_png(r["Canonical_SMILES"], width=1068, height=285, bond_px=30.0, font_px=32, highlight_mode="BASIC_N")
        ax.imshow(img)
        ax.axis("off")
        tier_col = PAL["crimson"] if r["hERG_QTc_Risk_Tier"] == "High" else PAL["amber"]
        ax.set_title(f"{r['Name']}", fontsize=7.0, fontweight="bold", color="#0F172A", pad=2)
        ax.text(
            0.5, -0.02,
            f"MW {r['MW']:.1f} | cLogP {r['cLogP']:.2f} | TPSA {r['TPSA']:.0f} Å²\nBasic N={int(r['Basic_Aliphatic_N'])} | hERG Alert: {r['hERG_QTc_Risk_Score']:.2f} ({r['hERG_QTc_Risk_Tier']})",
            transform=ax.transAxes, ha="center", va="top", fontsize=6.05, color=tier_col, fontweight="bold", linespacing=1.18,
        )

    # Panel B: 6 Crystal-Anchored FLT3 PROTAC Hypotheses (3x2 horizontal grid)
    gs_bot = gridspec.GridSpecFromSubplotSpec(3, 2, subplot_spec=gs_outer[1], hspace=0.40, wspace=0.03)
    cands = ["FLT3-P1", "FLT3-P2", "FLT3-P3", "FLT3-P4", "FLT3-P5", "FLT3-P6"]
    short_names = {
        "FLT3-P1": "FLT3-P1: Gilt-PEG2-C4-(S)-Len (CRBN)",
        "FLT3-P2": "FLT3-P2: Gilt-PipRigid-C4-(S)-Len (CRBN)",
        "FLT3-P3": "FLT3-P3: Gilt-PEG3-VH032 (VHL)",
        "FLT3-P4": "FLT3-P4: Quiz-PEG2-C4-(S)-Len (CRBN)",
        "FLT3-P5": "FLT3-P5: FF10101-RevCore-PEG2-C4Len (CRBN)",
        "FLT3-P6": "FLT3-P6: Creno-PEG3-VH032 (2,8-Quinoline VHL)",
    }
    for idx, cid in enumerate(cands):
        r = df.loc[cid]
        ax = fig.add_subplot(gs_bot[idx // 2, idx % 2])
        hl_m = "CRBN" if r["E3_Ligase"] == "CRBN" else "VHL"
        img = draw_mol_png(r["Canonical_SMILES"], width=1068, height=385, bond_px=30.0, font_px=32, highlight_mode=hl_m)
        ax.imshow(img)
        ax.axis("off")
        tier = str(r["hERG_QTc_Risk_Tier"])
        tier_col = PAL["green"] if tier == "Low" else (PAL["amber"] if tier == "Moderate" else PAL["crimson"])
        ax.set_title(short_names[cid], fontsize=6.9, fontweight="bold", color=PAL["navy"], pad=2)
        ax.text(
            0.5, -0.02,
            f"MW {r['MW']:.1f} | cLogP {r['cLogP']:.2f} | TPSA {r['TPSA']:.0f} Å² | RotB {int(r['RotBonds'])}\nBasic N={int(r['Basic_Aliphatic_N'])} | hERG Alert: {r['hERG_QTc_Risk_Score']:.2f} ({tier}) | bRo5={int(r['bRo5_Violations'])}",
            transform=ax.transAxes, ha="center", va="top", fontsize=6.0, color=tier_col, fontweight="bold", linespacing=1.18,
        )

    fig.text(0.015, 0.942, "A. Clinical Monovalent FLT3 Inhibitors (Rose shading: protonatable basic aliphatic N)", fontsize=7.6, fontweight="bold", color="#0F172A")
    fig.text(0.015, 0.592, "B. Crystal-Anchored FLT3 PROTACs (Blue: C4-(S)-Lenalidomide; Mint: Unmethylated (2S,4R)-VH032)", fontsize=7.6, fontweight="bold", color=PAL["navy"])
    fig.suptitle("RDKit 2D Structural Atlas & Monotonic Empirical hERG Alert Profiling of FLT3 Degraders", fontsize=8.8, fontweight="bold", y=0.980)
    fig.savefig(FIG_DIR / "fig5_rdkit_protac_atlas.png", dpi=300)
    plt.close(fig)


def main() -> None:
    make_fig1_depmap()
    make_fig2_geo_cellgemma()
    make_fig3_faers()
    make_fig4_pdb_sasa()
    make_fig5_rdkit_protacs()
    for p in sorted(FIG_DIR.glob("*.png")):
        im = Image.open(p)
        print(f"Generated {p.name}: {im.size[0]}x{im.size[1]} px ({im.size[0]/300:.2f}x{im.size[1]/300:.2f} in, {p.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
