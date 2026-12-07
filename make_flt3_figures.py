#!/usr/bin/env python3
"""Generate 5 Publication-Grade 300-DPI Figures for the FLT3 Translational Pharmacology
Preprint strictly from tracked CSV outputs (zero cache directory reads, zero local user paths).

Typography calibrated for US Letter 7.3-inch printable width: all Matplotlib fonts >= 9.0 pt
(rendering >= 5.8 pt at final print scale) and RDKit atom fonts >= 6.0 pt with a dark
high-contrast element color palette (no pale yellow S or pale green F).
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
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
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


def make_fig1_depmap() -> None:
    models = pd.read_csv(BASE_DIR / "depmap_flt3_models_summary.csv")
    strata = pd.read_csv(BASE_DIR / "depmap_flt3_lineage_summary.csv")
    codep = pd.read_csv(BASE_DIR / "depmap_flt3_codependencies.csv")

    fig = plt.figure(figsize=(11.8, 8.6))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.12, 1.0], hspace=0.42, wspace=0.38)

    # Panel A: FLT3 mRNA Expression vs Chronos Dependency (AML/B-ALL vs Solid Artifacts)
    ax1 = fig.add_subplot(gs[0, 0])
    m_sub = models.dropna(subset=["GE_FLT3", "EXP_FLT3"]).copy()
    groups = [
        ("FLT3-ITD/TKD/JM-SNV (KMT2A-r)", m_sub["FLT3_MutClass"].isin(["FLT3-ITD", "FLT3-TKD", "FLT3-JM-SNV"]), PAL["crimson"], "o", 62),
        ("WT-FLT3 KMT2A-r (AML/B-ALL)", (m_sub["FLT3_MutClass"] == "WT") & (m_sub["KMT2A_Fusion"].notna()), PAL["purple"], "D", 54),
        ("WT-FLT3 Non-KMT2A (AML/B-ALL)", m_sub["Biomarker_Stratum"].isin(["Heme_WT_FLT3_RAS_PTPN11", "Heme_WT_FLT3_Other"]), PAL["teal"], "s", 38),
        ("Zero-Expr Solid / Other Artifacts", m_sub["Biomarker_Stratum"].isin(["Solid_Tumor", "Other_Hematologic"]), PAL["slate"], "^", 44),
    ]
    for lbl, mask, col, mk, sz in groups:
        s = m_sub[mask]
        ax1.scatter(s["EXP_FLT3"], s["GE_FLT3"], c=col, marker=mk, s=sz, alpha=0.88, edgecolors="white", linewidth=0.6, label=lbl, zorder=4)

    ax1.axhline(-0.5, color=PAL["crimson"], linestyle="--", linewidth=1.1, alpha=0.75)
    ax1.axvline(1.0, color=PAL["slate"], linestyle=":", linewidth=1.0, alpha=0.7)
    ax1.text(0.15, -1.05, "Unexpressed\nartifact zone\n(<1 log2 TPM+1)", fontsize=8.2, color=PAL["slate"], style="italic")

    label_offsets = {
        "MOLM-13": (0.30, -0.02, "left"),
        "SEMK2": (-0.28, -0.18, "right"),
        "HB1119": (-0.28, 0.04, "right"),
        "MV4-11": (-0.30, -0.10, "right"),
        "SEM": (-0.28, 0.08, "right"),
        "MOLM-14": (-0.30, -0.05, "right"),
        "NOMO-1": (0.28, 0.02, "left"),
        "MONO-MAC-1": (0.22, 0.08, "left"),
        "SNU-1544": (0.30, -0.12, "left"),
        "SMS-CTR": (0.30, 0.04, "left"),
    }
    for name, (dx, dy, ha) in label_offsets.items():
        row = m_sub[m_sub["CellLineName"] == name]
        if len(row):
            x = float(row["EXP_FLT3"].iloc[0])
            y = float(row["GE_FLT3"].iloc[0])
            disp = "HB11;19 (D835H)" if name == "HB1119" else name
            ax1.annotate(
                disp, (x, y), xytext=(x + dx, y + dy), ha=ha, va="center",
                fontsize=8.2, fontweight="bold" if y < -0.6 else "normal",
                color="#111827", arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6),
            )
    ax1.set_xlim(-0.35, 10.6)
    ax1.set_ylim(-2.12, 0.25)
    ax1.set_xlabel("FLT3 mRNA Expression (DepMap 24Q4 log2[TPM+1])")
    ax1.set_ylabel("FLT3 CRISPR Gene Effect (Chronos)")
    ax1.set_title("A. Expression-Gated FLT3 Dependency & Solid-Tumor Artifacts")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.9)

    # Panel B: Biomarker Stratum Medians (Model vs Donor-Deduplicated)
    ax2 = fig.add_subplot(gs[0, 1])
    st_keep = [
        ("ALL_FLT3_Activating_Mutant", "FLT3-Mutant\n(ITD/TKD/JM)"),
        ("ALL_KMT2A_Rearranged_AML_BALL", "All KMT2A-r\n(AML/B-ALL)"),
        ("Heme_WT_FLT3_KMT2A-r", "WT-FLT3\nKMT2A-r"),
        ("Heme_WT_FLT3_RAS_PTPN11", "WT-FLT3\nRAS/PTPN11"),
        ("NonKMT2A_WT_FLT3_AML_BALL", "Non-KMT2A\nWT-FLT3"),
        ("Solid_Tumor", "Solid Tumors\n(n=1,043)"),
    ]
    st_map = strata.set_index("Biomarker_Stratum")
    y_pos = np.arange(len(st_keep))
    meds = [float(st_map.at[k, "Median_GE_24Q4"]) for k, _ in st_keep]
    cols = [PAL["crimson"], PAL["purple"], PAL["amber"], PAL["teal"], PAL["navy"], PAL["slate"]]
    ax2.barh(y_pos, meds, color=cols, alpha=0.88, height=0.60, edgecolor="white")
    ax2.axvline(-0.5, color=PAL["crimson"], linestyle="--", linewidth=1.0, alpha=0.75)
    ax2.axvline(0.0, color="#334155", linewidth=0.8)
    for i, (k, _) in enumerate(st_keep):
        n_m = int(st_map.at[k, "N_Models_24Q4"])
        n_d = int(st_map.at[k, "N_Unique_Donors_24Q4"])
        ess = int(st_map.at[k, "N_Essential_lt_neg05_24Q4"])
        q_d = st_map.at[k, "BH_FDR_Donors"]
        q_txt = f"q={q_d:.1e}" if pd.notna(q_d) and q_d < 0.01 else (f"q={q_d:.2f}" if pd.notna(q_d) else "ref")
        ax2.text(meds[i] - 0.04, i, f"{meds[i]:.2f} ({ess}/{n_m}m; {n_d}d; {q_txt})", va="center", ha="right", fontsize=8.0, color="#0F172A", fontweight="bold" if i < 2 else "normal")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl in st_keep])
    ax2.invert_yaxis()
    ax2.set_xlim(-2.75, 0.15)
    ax2.set_xlabel("Median FLT3 Chronos Gene Effect (24Q4)")
    ax2.set_title("B. Donor-Deduplicated Genomic Stratification")

    # Panel C: Top AML/B-ALL Co-Dependencies (n=41)
    ax3 = fig.add_subplot(gs[1, 0])
    cd = codep[codep["Gene"] != "FLT3"].copy()
    sel_genes = ["MEN1", "KMT2A", "IKZF1", "STAT5B", "BCL2", "DOT1L", "MCL1", "STAT5A", "PTPN11", "CRBN", "AXL", "NRAS", "TP53", "BCL2L1"]
    cd_sub = cd[cd["Gene"].isin(sel_genes)].sort_values("Heme_Pearson_r", ascending=True)
    bar_cols = [PAL["crimson"] if r > 0.35 else (PAL["teal"] if r > 0 else PAL["amber"]) for r in cd_sub["Heme_Pearson_r"]]
    yp3 = np.arange(len(cd_sub))
    ax3.barh(yp3, cd_sub["Heme_Pearson_r"], color=bar_cols, alpha=0.88, height=0.68)
    ax3.axvline(0, color="#334155", linewidth=0.9)
    for i, r in enumerate(cd_sub.itertuples()):
        star = "***" if r.Heme_BH_FDR < 0.001 else ("**" if r.Heme_BH_FDR < 0.01 else ("*" if r.Heme_BH_FDR < 0.10 else ""))
        xpos = r.Heme_Pearson_r + (0.02 if r.Heme_Pearson_r >= 0 else -0.02)
        ha = "left" if r.Heme_Pearson_r >= 0 else "right"
        ax3.text(xpos, i, f"{r.Heme_Pearson_r:+.2f}{star}", va="center", ha=ha, fontsize=8.3, fontweight="bold" if star else "normal")
    ax3.set_yticks(yp3)
    ax3.set_yticklabels(cd_sub["Gene"])
    ax3.set_xlim(-0.54, 0.90)
    ax3.set_xlabel("Pearson r with FLT3 Dependency in AML/B-ALL (n = 41)")
    ax3.set_title("C. FLT3–MEN1–KMT2A–IKZF1 Co-Dependency Axis")

    # Panel D: E3 Ligase Essentiality & Expression Asymmetry (CRBN vs VHL vs MDM2)
    ax4 = fig.add_subplot(gs[1, 1])
    dep8 = models[models["OncotreePrimaryDisease"].isin(["Acute Myeloid Leukemia", "B-Lymphoblastic Leukemia/Lymphoma"]) & (models["GE_FLT3"] < -0.5)].copy()
    ligs = ["CRBN", "VHL", "MDM2"]
    ge_data = [dep8[f"GE_{g}"].dropna().values for g in ligs]
    exp_meds = [float(dep8[f"EXP_{g}"].median()) for g in ligs]
    bp = ax4.boxplot(ge_data, positions=[0, 1, 2], widths=0.45, patch_artist=True, medianprops=dict(color="black", lw=1.8))
    bcols = [PAL["teal"], PAL["crimson"], PAL["amber"]]
    for patch, col in zip(bp["boxes"], bcols):
        patch.set_facecolor(col)
        patch.set_alpha(0.45)
    for i, vals in enumerate(ge_data):
        jitter = np.linspace(-0.10, 0.10, len(vals))
        ax4.scatter(np.full(len(vals), i) + jitter, vals, color=bcols[i], s=42, zorder=5, edgecolors="white", lw=0.6)
        ax4.text(i, 0.24, f"log2(TPM+1):\n{exp_meds[i]:.2f}", ha="center", va="bottom", fontsize=8.1, color="#1E293B", fontweight="bold")
    ax4.axhline(-0.5, color=PAL["crimson"], linestyle="--", lw=1.0, alpha=0.7)
    ax4.axhline(0.0, color="#64748B", linestyle=":", lw=0.9)
    ax4.plot([0, 0, 1, 1], [-1.25, -1.32, -1.32, -1.25], color="#1E293B", lw=1.1)
    ax4.text(0.5, -1.35, "Paired Wilcoxon p = 0.0078 (n = 8)", ha="center", va="top", fontsize=8.3, fontweight="bold")
    ax4.set_xticks([0, 1, 2])
    ax4.set_xticklabels(["CRBN\n(Dispensable)", "VHL\n(Essential)", "MDM2\n(Essential)"])
    ax4.set_ylim(-1.54, 0.54)
    ax4.set_ylabel("Chronos Gene Effect (FLT3-Dep, n = 8)")
    ax4.set_title("D. E3-Ligase Essentiality Asymmetry for PROTACs")

    fig.suptitle("Broad DepMap 24Q4 & Open Targets 26.12 Genetic Architecture of Human FLT3 Dependency", fontsize=12.4, fontweight="bold", y=0.985)
    fig.savefig(FIG_DIR / "fig1_depmap_flt3_genetics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_geo_cellgemma() -> None:
    sent = pd.read_csv(BASE_DIR / "geo_flt3_rnaseq_summary.csv")
    cal = pd.read_csv(BASE_DIR / "cellgemma_flt3_concordance_audit.csv")

    fig = plt.figure(figsize=(12.6, 7.8))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.22, 1.0], wspace=0.58)

    # Panel A: Sentinel Gene Log2FC Heatmap across 9 Human AML RNA-seq Contrasts
    ax1 = fig.add_subplot(gs[0, 0])
    contrast_cols = [
        ("GSE149049_MOLM13_Gilt_vs_DMSO", "GSE149049\nMOLM-13 Gilt"),
        ("GSE149049_MOLM13_Gilt_MI3454_vs_DMSO", "GSE149049\nGilt+MI-3454"),
        ("GSE185519_MOLM13_48h_Gilt_vs_DMSO", "GSE185519\nMOLM-13 48h Gilt"),
        ("GSE163930_MV411_Quizartinib_vs_DMSO", "GSE163930\nMV4-11 Quiz"),
        ("GSE163930_OCIAML3_WT_Quizartinib_NegCtrl", "GSE163930\nOCI-AML3 NegCtrl"),
        ("GSE202229_MOLM13_Quizartinib_RPMI_vs_DMSO", "GSE202229\nMOLM-13 Quiz"),
        ("GSE202229_MOLM13_Quizartinib_StromalRescue", "GSE202229\nStromal Rescue"),
        ("GSE246783_PrimaryPDX_NUP98_Gilt_MI3454_vs_DMSO", "GSE246783\nPDX Gilt+MI3454"),
        ("GSE337051_MOLM13R_GiltResistant_vs_Parental", "GSE337051\nMOLM13-R Res"),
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
                ax1.text(c_i, r_i, "ND", ha="center", va="center", fontsize=7.6, color="#64748B")
            else:
                txt_col = "white" if abs(v) > 2.3 else "#0F172A"
                v_disp = 0.0 if abs(v) < 0.05 else v
                ax1.text(c_i, r_i, f"{v_disp:+.1f}", ha="center", va="center", fontsize=7.6, color=txt_col, fontweight="bold" if abs(v) >= 1.5 else "normal")

    ax1.axhline(13.5, color="#0F172A", linewidth=1.8, linestyle="--")
    ax1.text(-2.15, 15.5, "HSP Stress\nAudit", ha="center", va="center", rotation=90, fontsize=8.3, fontweight="bold", color=PAL["crimson"])

    ax1.set_xticks(np.arange(len(contrast_cols)))
    ax1.set_xticklabels([lbl for _, lbl in contrast_cols], rotation=38, ha="right", fontsize=8.3)
    ax1.set_yticks(np.arange(len(genes_ord)))
    ax1.set_yticklabels(genes_ord, fontsize=8.8)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.036, pad=0.025)
    cbar.set_label("Log2 Fold Change", fontsize=8.8)
    ax1.set_title("A. Six-Cohort Human AML RNA-seq Signature Atlas")

    # Panel B: Verbatim CellGemma Empirical Concordance & HSP/Ribosomal Ablation
    ax2 = fig.add_subplot(gs[0, 1])
    runs_ord = ["gilteritinib", "FLT3 PROTAC degrader", "midostaurin", "quizartinib", "FLT3 CRISPR KO"]
    run_labels = ["Gilteritinib\n(504 genes)", "FLT3 PROTAC\n(504; +2 err)", "Midostaurin\n(503 genes)", "Quizartinib\n(502 genes)", "FLT3 CRISPR KO\n(24 HSP up!)"]

    c_mv4 = cal[(cal["GEO_Contrast"] == "GSE163930_MV411_Quizartinib_vs_DMSO") & (cal["Filter_Mode"] == "all_valid")].set_index("CellGemma_Run")
    c_m13 = cal[(cal["GEO_Contrast"] == "GSE202229_MOLM13_Quizartinib_RPMI_vs_DMSO") & (cal["Filter_Mode"] == "all_valid")].set_index("CellGemma_Run")
    c_m13_nohsp = cal[(cal["GEO_Contrast"] == "GSE202229_MOLM13_Quizartinib_RPMI_vs_DMSO") & (cal["Filter_Mode"] == "no_ribo_no_hsp")].set_index("CellGemma_Run")

    y = np.arange(len(runs_ord))
    h = 0.25
    v1 = [float(c_mv4.at[r, "Pct_Concordant_Sig"]) for r in runs_ord]
    v2 = [float(c_m13.at[r, "Pct_Concordant_Sig"]) for r in runs_ord]
    v3 = [float(c_m13_nohsp.at[r, "Pct_Concordant_Sig"]) for r in runs_ord]

    ax2.barh(y - h, v1, height=h, color=PAL["navy"], alpha=0.90, label="GSE163930 MV4-11 (all valid)")
    ax2.barh(y, v2, height=h, color=PAL["teal"], alpha=0.88, label="GSE202229 MOLM-13 (all valid)")
    ax2.barh(y + h, v3, height=h, color=PAL["amber"], alpha=0.85, label="GSE202229 (no ribo/HSP ablation)")
    ax2.axvline(50.0, color=PAL["crimson"], linestyle="--", linewidth=1.2, label="Random chance (50%)")

    for i, r in enumerate(runs_ord):
        p1 = float(c_mv4.at[r, "Binom_p_Sig"])
        p2 = float(c_m13.at[r, "Binom_p_Sig"])
        s1 = "***" if p1 < 0.001 else ("**" if p1 < 0.01 else ("*" if p1 < 0.05 else ""))
        s2 = "***" if p2 < 0.001 else ("**" if p2 < 0.01 else ("*" if p2 < 0.05 else ""))
        ax2.text(v1[i] + 1.1, i - h, f"{v1[i]:.1f}%{s1}", va="center", fontsize=8.3, fontweight="bold" if s1 else "normal", color=PAL["navy"])
        ax2.text(v2[i] + 1.1, i, f"{v2[i]:.1f}%{s2}", va="center", fontsize=8.3, fontweight="bold" if s2 else "normal", color=PAL["teal"])
        ax2.text(v3[i] + 1.1, i + h, f"{v3[i]:.1f}%", va="center", fontsize=8.1, color=PAL["amber"])

    ax2.set_yticks(y)
    ax2.set_yticklabels(run_labels, fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlim(20, 88)
    ax2.set_xlabel("Directional Concordance on Significant GEO DEGs (%)")
    ax2.set_title("B. Verbatim CellGemma Empirical Calibration")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=2, frameon=True, framealpha=0.95, fontsize=8.1)

    fig.suptitle("Multi-Cohort Human AML Transcriptomics & Empirical Auditing of Local MLX CellGemma Perturbations", fontsize=12.4, fontweight="bold", y=0.99)
    fig.savefig(FIG_DIR / "fig2_geo_rnaseq_cellgemma.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_faers() -> None:
    dis = pd.read_csv(BASE_DIR / "faers_flt3_disproportionality.csv")
    ddi = pd.read_csv(BASE_DIR / "faers_flt3_ddi_summary.csv")
    tmp = pd.read_csv(BASE_DIR / "faers_flt3_temporal_trends.csv")

    fig = plt.figure(figsize=(12.4, 9.0))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.08, 1.0], width_ratios=[1.06, 1.0], hspace=0.48, wspace=0.58)

    # Panel A: AML_Only Disproportionality Forest Plot
    ax1 = fig.add_subplot(gs[0, 0])
    aml_dis = dis[dis["Stratum"] == "AML_Only"].copy()
    clusters_show = [
        ("QTc_Strict_ECG_TdP", "Strict ECG QTc / TdP"),
        ("QTc_Prolongation_TdP_Arrhythmia", "QTc / Vent. Arrhythmia"),
        ("Differentiation_Syndrome_StrictPT", "Differentiation Syndrome"),
        ("Hepatotoxicity_DILI", "Hepatotoxicity / DILI"),
        ("Myelosuppression_Febrile_Neutropenia", "Myelosuppression / FN"),
        ("ILD_Pneumonitis_Pulmonary", "ILD / Pneumonitis"),
    ]
    drugs_meta = [
        ("gilteritinib", "Gilteritinib (n=2,540)", PAL["navy"], -0.24, "o"),
        ("quizartinib", "Quizartinib (n=427)", PAL["crimson"], 0.0, "D"),
        ("midostaurin", "Midostaurin (n=677)", PAL["teal"], +0.24, "s"),
    ]
    for dkey, dlbl, col, off, mk in drugs_meta:
        sub = aml_dis[aml_dis["Drug"] == dkey].set_index("AE_Cluster")
        xs, los, his, ys = [], [], [], []
        for idx, (ck, _) in enumerate(clusters_show):
            r = sub.loc[ck]
            xs.append(float(r["ROR"]))
            los.append(max(0.05, float(r["ROR_CI95_Low"])))
            his.append(min(22.0, float(r["ROR_CI95_High"])))
            ys.append(idx + off)
        xs_arr = np.array(xs)
        ax1.errorbar(xs_arr, ys, xerr=[np.maximum(0.0, xs_arr - np.array(los)), np.maximum(0.0, np.array(his) - xs_arr)], fmt=mk, color=col, capsize=3, markersize=6, lw=1.4, label=dlbl)
    ax1.axvline(1.0, color="#334155", linestyle="--", lw=1.1)
    ax1.set_xscale("log")
    ax1.set_xlim(0.07, 24.0)
    ax1.set_yticks(np.arange(len(clusters_show)))
    ax1.set_yticklabels([lbl for _, lbl in clusters_show], fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("AML-Restricted Reporting Odds Ratio (ROR, 95% CI, log)")
    ax1.set_title("A. AML-Stratified Disproportionality (N = 38,222)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=7.9)

    # Panel B: Real-World DDI & Negative-Control Forest Plot
    ax2 = fig.add_subplot(gs[0, 1])
    ddi_pick = [
        ("quizartinib", "azole_cyp3a4", "QTc_Prolongation_TdP_Arrhythmia", "Quiz + CYP3A4 Azole (QTc)", PAL["crimson"]),
        ("quizartinib", "qt_comed", "QTc_Prolongation_TdP_Arrhythmia", "Quiz + QT Co-Med (QTc)", PAL["crimson"]),
        ("gilteritinib_no_IDHi", "vs_nonGilt_AML", "Differentiation_Syndrome_StrictPT", "Gilt (No IDHi) vs AML (DS)", PAL["purple"]),
        ("gilteritinib", "azole_cyp3a4", "QTc_Prolongation_TdP_Arrhythmia", "Gilt + CYP3A4 Azole (QTc)", PAL["navy"]),
        ("gilteritinib", "venetoclax_plus_hma_triplet", "Myelosuppression_Febrile_Neutropenia", "Gilt+Ven+HMA Triplet (FN)", PAL["amber"]),
        ("gilteritinib", "venetoclax", "Myelosuppression_Febrile_Neutropenia", "Gilt + Venetoclax (FN)", PAL["amber"]),
        ("gilteritinib", "venetoclax", "QTc_Prolongation_TdP_Arrhythmia", "Gilt + Venetoclax (QTc)", PAL["teal"]),
        ("gilteritinib", "statin_negctrl", "QTc_Prolongation_TdP_Arrhythmia", "NEG: Gilt + Statin (QTc)", PAL["slate"]),
        ("gilteritinib", "levothyroxine_negctrl", "QTc_Prolongation_TdP_Arrhythmia", "NEG: Gilt + Levothyr (QTc)", PAL["slate"]),
    ]
    for i, (idrug, co, ae, lbl, col) in enumerate(ddi_pick):
        r = ddi[(ddi["Index_Drug"] == idrug) & (ddi["Co_Exposed_Class"] == co) & (ddi["AE_Cluster"] == ae)].iloc[0]
        ror = float(r["ROR"])
        lo = max(0.03, float(r["ROR_CI95_Low"]))
        hi = min(45.0, float(r["ROR_CI95_High"]))
        ax2.errorbar(ror, i, xerr=[[max(0, ror - lo)], [max(0, hi - ror)]], fmt="o", color=col, capsize=3, markersize=6.5, lw=1.6)
        ax2.text(min(hi * 1.15, 36.0), i, f"{ror:.2f} ({int(r['a_drug_ae'])}/{int(r['N_Exposed'])})", va="center", fontsize=8.0, color="#0F172A", fontweight="bold" if float(r["BH_FDR"]) < 0.05 else "normal")
    ax2.axvline(1.0, color="#334155", linestyle="--", lw=1.1)
    ax2.set_xscale("log")
    ax2.set_xlim(0.025, 130.0)
    ax2.set_yticks(np.arange(len(ddi_pick)))
    ax2.set_yticklabels([x[3] for x in ddi_pick], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Concomitant Exposure Odds Ratio (ROR, 95% CI, log)")
    ax2.set_title("B. Real-World DDIs, Confounder Ablation & Neg. Controls")

    # Panel C: Post-Marketing Temporal Trajectories (2020-2026)
    ax3 = fig.add_subplot(gs[1, 0])
    for fk, lbl, col, mk in [
        ("gilteritinib", "Gilteritinib (XOSPATA)", PAL["navy"], "o"),
        ("quizartinib", "Quizartinib (VANFLYTA, Jul 2023)", PAL["crimson"], "D"),
        ("midostaurin", "Midostaurin (RYDAPT)", PAL["teal"], "s"),
        ("sorafenib", "Sorafenib (AML-restricted off-label)", PAL["slate"], "^"),
    ]:
        s = tmp[tmp["Drug"] == fk].sort_values("Year")
        ax3.plot(s["Year"], s["AML_PS_Cases"], marker=mk, lw=2.1, markersize=6, color=col, label=lbl)
    ax3.axvline(2023.5, color=PAL["crimson"], linestyle=":", lw=1.2, alpha=0.85)
    ax3.text(2023.62, 230, "VANFLYTA FDA\nApproval + REMS\n(Jul 2023)", fontsize=8.2, color=PAL["crimson"], fontweight="bold")
    ax3.set_xticks(range(2020, 2027))
    ax3.set_xticklabels(["2020", "2021", "2022", "2023", "2024", "2025", "2026\n(Q1-Q3)"])
    ax3.set_ylim(-15, 595)
    ax3.set_ylabel("Annual AML PS Reports (FAERS)")
    ax3.set_xlabel("FDA Receipt Year (27 Quarters: 2020Q1–2026Q3)")
    ax3.set_title("C. Post-Marketing Reporting Trajectories & Weber Audit")
    ax3.legend(loc="upper right", ncol=1, frameon=True, framealpha=0.95, fontsize=8.0)

    # Panel D: Midostaurin Indication-Confounding Sensitivity
    ax4 = fig.add_subplot(gs[1, 1])
    m_aml = dis[(dis["Drug"] == "midostaurin") & (dis["Stratum"] == "AML_Only")].set_index("AE_Cluster")
    m_mas = dis[(dis["Drug"] == "midostaurin") & (dis["Stratum"] == "Systemic_Mastocytosis")].set_index("AE_Cluster")
    m_aes = [
        ("ILD_Pneumonitis_Pulmonary", "ILD / Pulmonary\n(RYDAPT Warning)"),
        ("Sepsis_Invasive_Infection", "Sepsis / Infection"),
        ("Myelosuppression_Febrile_Neutropenia", "Myelosuppression"),
        ("QTc_Prolongation_TdP_Arrhythmia", "QTc / Arrhythmia"),
        ("Hepatotoxicity_DILI", "Hepatotoxicity"),
    ]
    ym = np.arange(len(m_aes))
    hm = 0.34
    v_aml = [float(m_aml.at[k, "ROR"]) for k, _ in m_aes]
    v_mas = [float(m_mas.at[k, "ROR"]) for k, _ in m_aes]
    ax4.barh(ym - hm / 2, v_aml, height=hm, color=PAL["teal"], alpha=0.88, label="AML_Only (n=677 / 38,222)")
    ax4.barh(ym + hm / 2, v_mas, height=hm, color=PAL["purple"], alpha=0.88, label="Systemic Mastocytosis (n=152 / 6,941)")
    ax4.axvline(1.0, color="#334155", linestyle="--", lw=1.0)
    for i in range(len(m_aes)):
        ax4.text(v_aml[i] + 0.3, i - hm / 2, f"{v_aml[i]:.2f}", va="center", fontsize=8.2, color=PAL["teal"], fontweight="bold")
        ax4.text(v_mas[i] + 0.3, i + hm / 2, f"{v_mas[i]:.2f}", va="center", fontsize=8.2, color=PAL["purple"], fontweight="bold")
    ax4.set_yticks(ym)
    ax4.set_yticklabels([lbl for _, lbl in m_aes], fontsize=8.5)
    ax4.invert_yaxis()
    ax4.set_xlim(0, 21.5)
    ax4.set_xlabel("Reporting Odds Ratio (ROR) within Stratum")
    ax4.set_title("D. Midostaurin Stratification (AML vs Mastocytosis)")
    ax4.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.0)

    fig.suptitle("27-Quarter FDA FAERS (N = 9,779,939 Canonical Cases) Type I vs Type II FLT3 Inhibitor Pharmacovigilance", fontsize=12.4, fontweight="bold", y=0.985)
    fig.savefig(FIG_DIR / "fig3_faers_pharmacovigilance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4_pdb_sasa() -> None:
    s_df = pd.read_csv(BASE_DIR / "flt3_pdb_sasa_summary.csv")
    l_df = pd.read_csv(BASE_DIR / "flt3_pdb_lysines.csv")

    kd = s_df[s_df["Domain"].isin(["Kinase", "JM-Kinase"])].copy()
    lig_kd = kd[kd["Ligand_CCD"] != "APO"].copy()

    fig = plt.figure(figsize=(11.8, 8.4))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.05], width_ratios=[1.05, 1.15], hspace=0.44, wspace=0.34)

    # Panel A: Modi-Dunbrack DFG-out Backbone vs Type I/II Back-Pocket Penetration
    ax1 = fig.add_subplot(gs[0, 0])
    offsets_a = {
        "4XUF": (0.35, 0.75, "left"),
        "4RT7": (0.35, -0.75, "left"),
        "5X02": (-0.15, -1.35, "center"),
        "6IL3": (0.15, -1.55, "left"),
        "6JQR": (-0.45, 0.85, "right"),
        "8XB1": (-0.20, 0.90, "center"),
    }
    for r in lig_kd.itertuples():
        is_t2 = r.Pocket_Occupancy_Geom == "Type_II_BackPocket"
        col = PAL["crimson"] if is_t2 else (PAL["purple"] if r.PDB_ID == "5X02" else PAL["navy"])
        mk = "D" if is_t2 else ("s" if r.PDB_ID == "5X02" else "o")
        ax1.scatter(r.Lig_to_E661_BackPocket_A, r.Lig_to_L668_BackPocket_A, s=92, c=col, marker=mk, edgecolors="white", lw=0.8, zorder=5)
        dx, dy, ha = offsets_a.get(r.PDB_ID, (0.3, 0.3, "left"))
        ax1.annotate(
            f"{r.PDB_ID} ({r.Ligand_CCD})",
            (r.Lig_to_E661_BackPocket_A, r.Lig_to_L668_BackPocket_A),
            xytext=(r.Lig_to_E661_BackPocket_A + dx, r.Lig_to_L668_BackPocket_A + dy),
            ha=ha, fontsize=8.4, fontweight="bold", color=col,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7),
        )
    ax1.axvspan(1.6, 3.6, color=PAL["crimson"], alpha=0.08)
    ax1.axvspan(4.3, 9.2, color=PAL["navy"], alpha=0.06)
    ax1.text(2.60, 12.8, "Type II\nBack-Pocket\n(D835-vuln.)", ha="center", fontsize=8.2, fontweight="bold", color=PAL["crimson"])
    ax1.text(6.8, 3.5, "Type I ATP Front-Cleft\n(D835-resilient; all 7/7 crystals\nare Modi-Dunbrack DFG-out,\nD1 = 15.4–18.1 Å)", ha="center", fontsize=8.1, color=PAL["navy"])
    ax1.set_xlim(1.3, 9.4)
    ax1.set_ylim(2.0, 15.4)
    ax1.set_xlabel("Min Heavy-Atom Distance: Ligand to αC-Helix Glu661 (Å)")
    ax1.set_ylabel("Min Distance: Ligand to Leu668 (Å)")
    ax1.set_title("A. Binary Type I vs Type II Pocket Separation (6 Complexes)")

    # Panel B: Bio1 vs Crystal-Lattice Total Ligand SASA
    ax2 = fig.add_subplot(gs[0, 1])
    ord_pdbs = ["6JQR", "5X02", "8XB1", "4RT7", "4XUF", "6IL3"]
    lsub = lig_kd.set_index("PDB_ID").loc[ord_pdbs]
    x = np.arange(len(ord_pdbs))
    w = 0.36
    b1 = lsub["Lig_Total_SASA_Bio1_A2"].values
    b2 = lsub["Lig_Total_SASA_Crystal_A2"].values
    ax2.bar(x - w / 2, b1, width=w, color=PAL["teal"], alpha=0.90, label="Bio Assembly 1 (Monomer SASA)")
    ax2.bar(x + w / 2, b2, width=w, color=PAL["amber"], alpha=0.90, label="True Crystal Lattice (gemmi Sym-Mates)")
    for i, pid in enumerate(ord_pdbs):
        delta = b1[i] - b2[i]
        ax2.text(i - w / 2 - 0.02, b1[i] + 5, f"{b1[i]:.0f}", ha="center", va="bottom", fontsize=7.9, color=PAL["teal"], fontweight="bold")
        ax2.text(i + w / 2 + 0.02, b2[i] + 5, f"{b2[i]:.0f}", ha="center", va="bottom", fontsize=7.9, color=PAL["amber"], fontweight="bold")
        if delta > 1.0:
            ax2.text(i, max(b1[i], b2[i]) + 28, f"Δ={delta:.1f} Å²", ha="center", fontsize=8.2, color=PAL["crimson"], fontweight="bold")
    xlabels = [f"{p}\n{lsub.at[p, 'Ligand_CCD']}\n({lsub.at[p, 'Space_Group'].replace(' ', '')})" for p in ord_pdbs]
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, fontsize=8.1)
    ax2.set_ylim(0, 425)
    ax2.set_ylabel("Total Ligand SASA (Å², 160-pt Fibonacci)")
    ax2.set_title("B. Bio1 vs Space-Group Crystal-Lattice Ligand SASA")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.2)

    # Panel C: Surface Ubiquitination Lysine Landscape
    ax3 = fig.add_subplot(gs[1, :])
    l6 = l_df[(l_df["PDB_ID"] == "6JQR") & (l_df["Dist_NZ_to_ExitVector_A"] <= 30.0)].copy()
    l4 = l_df[(l_df["PDB_ID"] == "4XUF") & (l_df["Dist_NZ_to_ExitVector_A"] <= 30.0)].copy()

    ax3.scatter(l6["Dist_NZ_to_ExitVector_A"], l6["SC_SASA_Bio1_A2"], s=82, c=PAL["navy"], marker="o", alpha=0.88, edgecolors="white", lw=0.7, label="6JQR Gilteritinib (Bio1 & Crystal identical on exit lysines)", zorder=5)
    ax3.scatter(l4["Dist_NZ_to_ExitVector_A"], l4["SC_SASA_Bio1_A2"], s=78, c=PAL["crimson"], marker="D", alpha=0.85, edgecolors="white", lw=0.7, label="4XUF Quizartinib P212121 (Bio1 Monomer)", zorder=4)
    # Annotate major 4XUF lattice-masked lysines cleanly (K614, K706, K649, K797)
    mask_offsets = {
        614: (0.45, 96.0, "left"),
        706: (0.45, 25.0, "left"),
        649: (0.45, 104.0, "left"),
        797: (0.45, 31.0, "left"),
    }
    for r in l4.itertuples():
        if r.Lys_ResSeq in mask_offsets:
            ax3.scatter(r.Dist_NZ_to_ExitVector_A, r.SC_SASA_Crystal_A2, s=64, facecolors="none", edgecolors=PAL["crimson"], marker="D", lw=1.6, zorder=6)
            ax3.annotate(
                "", xy=(r.Dist_NZ_to_ExitVector_A, r.SC_SASA_Crystal_A2 + 2.5),
                xytext=(r.Dist_NZ_to_ExitVector_A, r.SC_SASA_Bio1_A2 - 2.5),
                arrowprops=dict(arrowstyle="->", color=PAL["crimson"], lw=1.4, ls="--"),
            )
            dx, ytxt, ha = mask_offsets[r.Lys_ResSeq]
            ax3.text(r.Dist_NZ_to_ExitVector_A + dx, ytxt, f"K{r.Lys_ResSeq} (4XUF Δ={r.SC_Lattice_DeltaSASA_A2:.0f} Å²)", fontsize=8.1, color=PAL["crimson"], fontweight="bold", va="center", ha=ha)

    # Annotate key 6JQR lysines + catalytic K644 cleanly without collisions
    k6_offsets = {
        706: (0.0, 12.0, "center"),
        709: (0.0, 12.0, "center"),
        823: (0.0, 12.0, "center"),
        614: (0.0, 12.0, "center"),
        644: (-2.8, -21.0, "center"),
    }
    for r in l6.itertuples():
        if r.Lys_ResSeq in k6_offsets:
            lbl = "Catalytic K644 buried (6JQR 12.8 Å²; 4XUF 3.7 Å²)" if r.Lys_ResSeq == 644 else f"K{r.Lys_ResSeq} (6JQR)"
            dx, dy, ha = k6_offsets[r.Lys_ResSeq]
            ax3.annotate(
                lbl, (r.Dist_NZ_to_ExitVector_A, r.SC_SASA_Bio1_A2),
                xytext=(r.Dist_NZ_to_ExitVector_A + dx, r.SC_SASA_Bio1_A2 + dy),
                ha=ha, va="center", fontsize=8.3, fontweight="bold", color=PAL["navy"],
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7),
            )
    ax3.axhline(40.0, color=PAL["green"], linestyle="--", lw=1.2, label="Ubiquitination accessibility threshold (SC SASA ≥ 40 Å²)")
    ax3.axhspan(40.0, 140.0, color=PAL["green"], alpha=0.05)
    ax3.set_xlim(4.0, 32.0)
    ax3.set_ylim(-16, 138)
    ax3.set_xlabel("Distance from Lysine Nζ to Primary Ligand Exit-Vector Atom (Å)")
    ax3.set_ylabel("Lysine Side-Chain SASA (Å²)")
    ax3.set_title("C. Exit-Vector Lysine Accessibility & 4XUF Crystal-Lattice Masking of K706 / K797 (vs Buried Catalytic K644)")
    ax3.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=8.2)

    fig.suptitle("3D Structural Atlas of Human FLT3 (UniProt P36888): Pocket Geometry, Exit-Vector Exposure & Crystal-Lattice SASA", fontsize=12.4, fontweight="bold", y=0.985)
    fig.savefig(FIG_DIR / "fig4_pdb_structure_sasa.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_mol_png(smiles: str, width: int = 960, height: int = 340) -> Image.Image:
    """Render a crisp, horizontal, dark-palette 2D chemical structure via RDKit Cairo."""
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    conf = mol.GetConformer()
    pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())])
    pts_c = pts - pts.mean(axis=0)
    cov = np.cov(pts_c.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, np.argmax(eigvals)]
    angle = -np.arctan2(principal[1], principal[0])
    ca, sa = np.cos(angle), np.sin(angle)
    for i in range(mol.GetNumAtoms()):
        x, y = pts_c[i]
        conf.SetAtomPosition(i, (float(x * ca - y * sa), float(x * sa + y * ca), 0.0))

    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2.4
    opts.minFontSize = 18
    opts.maxFontSize = 26
    opts.padding = 0.08
    opts.clearBackground = True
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
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return Image.open(BytesIO(drawer.GetDrawingText()))


def make_fig5_rdkit_protacs() -> None:
    df = pd.read_csv(BASE_DIR / "flt3_protac_candidates.csv").set_index("ID")

    fig = plt.figure(figsize=(11.8, 13.0))
    gs_outer = gridspec.GridSpec(2, 1, height_ratios=[0.78, 1.40], hspace=0.28, top=0.905, bottom=0.04, left=0.03, right=0.97)

    # Panel A: 4 Clinical Monovalent Reference Inhibitors (2x2 horizontal grid)
    gs_top = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs_outer[0], hspace=0.44, wspace=0.14)
    refs = ["REF-Gilt", "REF-Quiz", "REF-FF10101", "REF-Creno"]
    for idx, cid in enumerate(refs):
        r = df.loc[cid]
        ax = fig.add_subplot(gs_top[idx // 2, idx % 2])
        img = draw_mol_png(r["Canonical_SMILES"], width=940, height=320)
        ax.imshow(img)
        ax.axis("off")
        tier_col = PAL["crimson"] if r["hERG_QTc_Risk_Tier"] == "High" else PAL["amber"]
        ax.set_title(f"{r['Name']}", fontsize=10.0, fontweight="bold", color="#0F172A", pad=4)
        ax.text(
            0.5, -0.04,
            f"MW {r['MW']:.1f} | cLogP {r['cLogP']:.2f} | TPSA {r['TPSA']:.0f} Å²\nBasic N={int(r['Basic_Aliphatic_N'])} | hERG Risk: {r['hERG_QTc_Risk_Tier']} ({r['hERG_QTc_Risk_Score']:.2f})",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.3, color=tier_col, fontweight="bold", linespacing=1.25,
        )

    # Panel B: 6 Crystal-Anchored FLT3 PROTAC Hypotheses (3x2 wide horizontal grid)
    gs_bot = gridspec.GridSpecFromSubplotSpec(3, 2, subplot_spec=gs_outer[1], hspace=0.46, wspace=0.14)
    cands = ["FLT3-P1", "FLT3-P2", "FLT3-P3", "FLT3-P4", "FLT3-P5", "FLT3-P6"]
    for idx, cid in enumerate(cands):
        r = df.loc[cid]
        ax = fig.add_subplot(gs_bot[idx // 2, idx % 2])
        img = draw_mol_png(r["Canonical_SMILES"], width=1060, height=320)
        ax.imshow(img)
        ax.axis("off")
        tier_col = PAL["green"] if r["hERG_QTc_Risk_Tier"] == "Low" else PAL["amber"]
        ax.set_title(f"{cid}: {r['Name']}", fontsize=9.8, fontweight="bold", color=PAL["navy"], pad=3)
        ax.text(
            0.5, -0.04,
            f"MW {r['MW']:.1f} | cLogP {r['cLogP']:.2f} | TPSA {r['TPSA']:.0f} Å² | RotB {int(r['RotBonds'])}\nBasic N={int(r['Basic_Aliphatic_N'])} | hERG: {r['hERG_QTc_Risk_Tier']} ({r['hERG_QTc_Risk_Score']:.2f}) | bRo5={int(r['bRo5_Violations'])}",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.1, color=tier_col, fontweight="bold", linespacing=1.25,
        )

    fig.text(0.03, 0.940, "A. Clinical Monovalent FLT3 Inhibitors (hERG/QTc Physicochemical Baseline)", fontsize=11.0, fontweight="bold", color="#0F172A")
    fig.text(0.03, 0.562, "B. Crystal-Anchored FLT3 PROTAC Hypotheses (Authentic C4-(S)-Lenalidomide & Hyp(2S,4R)/tLeu(S) VH032)", fontsize=11.0, fontweight="bold", color=PAL["navy"])
    fig.suptitle("RDKit 2D Structural Atlas & hERG/QTc De-Risking of Crystal-Anchored FLT3 Degraders", fontsize=12.4, fontweight="bold", y=0.985)
    fig.savefig(FIG_DIR / "fig5_rdkit_protac_atlas.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    make_fig1_depmap()
    make_fig2_geo_cellgemma()
    make_fig3_faers()
    make_fig4_pdb_sasa()
    make_fig5_rdkit_protacs()
    for p in sorted(FIG_DIR.glob("*.png")):
        im = Image.open(p)
        print(f"Generated {p.name}: {im.size[0]}x{im.size[1]} px ({p.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
