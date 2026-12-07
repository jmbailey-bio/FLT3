#!/usr/bin/env python3
"""Multi-Cohort Human NCBI GEO Bulk RNA-seq & Verbatim CellGemma Empirical
Calibration Audit for FLT3 (ENSG00000122025).

Six independent human AML RNA-seq cohorts (all normalized on full transcriptome
CPM -> log2(CPM+1) BEFORE gene filtering; Welch's t-test + BH-FDR):
  1. GSE149049 (PMID: 33331926): MOLM-13 acute gilteritinib & gilteritinib+MI-3454 (Menin-MLL1i)
  2. GSE163930 (PMID: 33436370): MV4-11 acute Type II quizartinib (AC220) + OCI-AML3 WT-FLT3 negative control
  3. GSE202229 (PMID: 36259537): MOLM-13 acute quizartinib & bone-marrow stromal (hBMSC-CM) rescue
  4. GSE185519 (PMID: 36112677): MOLM-13 independent 48h acute gilteritinib replication
  5. GSE246783 (PMID: 38890447): Primary human adult NUP98-HOXA9 AML PDX gilteritinib & +MI-3454
  6. GSE337051 (Oct 2026):       MOLM-13-R acquired gilteritinib-resistant vs parental MOLM-13

Calibrates all 5 verbatim local MLX CellGemma perturbation runs
(cellgemma_flt3_predictions.json), including malformed token audit (+2),
ribosomal-excluded & chaperone/HSP-excluded sensitivity audits, and exact
two-sided binomial directional concordance + hypergeometric overlap tests.
"""

from __future__ import annotations

import gzip
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, hypergeom, ttest_ind
from statsmodels.stats.multitest import multipletests

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache" / "geo"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CG_JSON = BASE_DIR / "cellgemma_flt3_predictions.json"

NCBI_GENE_INFO_URL = "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz"

GEO_FILES: dict[str, str] = {
    "Homo_sapiens.gene_info.gz": NCBI_GENE_INFO_URL,
    "GSE149049_raw_counts_GRCh38.p13_NCBI.tsv.gz": "https://www.ncbi.nlm.nih.gov/geo/download/?type=rnaseq_counts&acc=GSE149049&format=file&file=GSE149049_raw_counts_GRCh38.p13_NCBI.tsv.gz",
    "GSE163930_raw_counts_GRCh38.p13_NCBI.tsv.gz": "https://www.ncbi.nlm.nih.gov/geo/download/?type=rnaseq_counts&acc=GSE163930&format=file&file=GSE163930_raw_counts_GRCh38.p13_NCBI.tsv.gz",
    "GSE202229_raw_counts_GRCh38.p13_NCBI.tsv.gz": "https://www.ncbi.nlm.nih.gov/geo/download/?type=rnaseq_counts&acc=GSE202229&format=file&file=GSE202229_raw_counts_GRCh38.p13_NCBI.tsv.gz",
    "GSE185519_raw_counts_GRCh38.p13_NCBI.tsv.gz": "https://www.ncbi.nlm.nih.gov/geo/download/?type=rnaseq_counts&acc=GSE185519&format=file&file=GSE185519_raw_counts_GRCh38.p13_NCBI.tsv.gz",
    "GSE246783_count_matrix_adult.csv.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE246nnn/GSE246783/suppl/GSE246783_count_matrix_adult.csv.gz",
    "GSE337051_Raw_counts_All.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE337nnn/GSE337051/suppl/GSE337051_Raw_counts_All.txt.gz",
}

SENTINEL_GENES = [
    "FLT3", "STAT5A", "STAT5B", "CISH", "SOCS2", "PIM1", "PIM2", "MYC", "CCND2",
    "MCL1", "BCL2", "BCL2L1", "BCL6", "MYB", "MEIS1", "HOXA9", "PBX3", "MEN1",
    "CDKN1A", "CDKN1B", "ITGAM", "CD14", "S100A9", "S100A8", "LYZ", "AXL",
    "NRAS", "KRAS", "PTPN11", "MAP2K1", "DUSP6", "SPRY2", "ETV4", "ETV5",
    "PHGDH", "PSAT1", "PSPH", "MTHFD2", "ASNS", "ATF4", "DDIT3",
    "HSPA8", "HSPE1", "HSPH1", "HSPD1", "HSPA1A", "HSP90AA1", "BAG3",
    "CRBN", "VHL", "MDM2", "IKZF1", "GSPT1", "CEBPA", "SPI1", "RUNX1",
]

RIBO_RE = re.compile(r"^(RPL|RPS|MRPL|MRPS|FAU|UBA52)")
HSP_RE = re.compile(r"^(HSP|DNAJ|BAG3|STIP1|CHORDC1|AHSA1|SERPINH1)")
VALID_GENE_RE = re.compile(r"^[A-Z][A-Z0-9\-\.]{1,20}$")


def download_if_missing(fname: str, url: str) -> Path:
    p = CACHE_DIR / fname
    if p.exists() and p.stat().st_size > 500:
        return p
    req = urllib.request.Request(url, headers={"User-Agent": "FLT3-Translational-Study/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(p, "wb") as out:
        out.write(resp.read())
    return p


def clean_zero(v: float, ndigits: int = 4) -> float:
    if pd.isna(v):
        return np.nan
    r = round(float(v), ndigits)
    return 0.0 if r == 0.0 else r


def load_gene_annotations() -> tuple[dict[int, str], dict[str, str]]:
    annot = pd.read_csv(
        CACHE_DIR / "Homo_sapiens.gene_info.gz",
        sep="\t",
        usecols=["GeneID", "Symbol", "dbXrefs"],
        low_memory=False,
    )
    entrez_to_sym: dict[int, str] = {}
    ensg_to_sym: dict[str, str] = {}
    for r in annot.itertuples():
        sym = str(r.Symbol).strip() if pd.notna(r.Symbol) else ""
        if not sym or sym == "-" or sym == "nan":
            continue
        if pd.notna(r.GeneID):
            entrez_to_sym[int(r.GeneID)] = sym
        xrefs = str(r.dbXrefs) if pd.notna(r.dbXrefs) else ""
        for token in xrefs.split("|"):
            if token.startswith("Ensembl:ENSG"):
                ensg_to_sym[token.split(":", 1)[1].split(".")[0]] = sym
    return entrez_to_sym, ensg_to_sym


def load_ncbi_counts(fname: str, entrez_to_sym: dict[int, str]) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(CACHE_DIR / fname, sep="\t")
    sample_cols = [c for c in df.columns if c != "GeneID"]
    for c in sample_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    # Full raw library sizes across ALL matrix rows PRIOR to symbol mapping or gene filtering
    raw_lib_sizes = df[sample_cols].sum(axis=0).astype(float)
    df["Symbol"] = df["GeneID"].map(entrez_to_sym)
    df = df.dropna(subset=["Symbol"])
    # Sum counts if duplicate GeneIDs map to same symbol
    mat = df.groupby("Symbol", as_index=True)[sample_cols].sum()
    return mat, raw_lib_sizes


def load_ensg_counts(fname: str, ensg_to_sym: dict[str, str], sep: str = ",", utf16: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    p = CACHE_DIR / fname
    if utf16:
        raw = gzip.decompress(p.read_bytes()).decode("utf-16", errors="replace")
        from io import StringIO
        df = pd.read_csv(StringIO(raw), sep=sep)
    else:
        df = pd.read_csv(p, sep=sep)
    id_col = df.columns[0]
    sample_cols = [c for c in df.columns if c != id_col]
    for c in sample_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    # Full raw library sizes across ALL matrix rows (including unmapped/non-coding IDs) PRIOR to mapping
    raw_lib_sizes = df[sample_cols].sum(axis=0).astype(float)
    df["ENSG"] = df[id_col].astype(str).str.strip().str.split(".").str[0]
    df["Symbol"] = df["ENSG"].map(ensg_to_sym)
    df = df.dropna(subset=["Symbol"])
    mat = df.groupby("Symbol", as_index=True)[sample_cols].sum()
    return mat, raw_lib_sizes


def run_de(
    counts: pd.DataFrame,
    raw_lib_sizes: pd.Series,
    case_cols: list[str],
    ctrl_cols: list[str],
    contrast_id: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Full-library CPM (using ALL raw reads before annotation/mapping) -> log2(CPM+1);
    Welch's t-test + BH-FDR with unrounded float thresholding."""
    use_cols = ctrl_cols + case_cols
    sub = counts[use_cols].copy().astype(float)
    # Full-library size across ALL raw matrix rows prior to mapping or filtering
    lib_sizes = raw_lib_sizes.loc[use_cols].replace(0, np.nan)
    cpm = sub.div(lib_sizes, axis=1) * 1e6
    log2cpm = np.log2(cpm + 1.0)

    # Expressing filter AFTER full-library normalization: mean CPM >= 1.0 in either group
    mean_cpm_ctrl = cpm[ctrl_cols].mean(axis=1)
    mean_cpm_case = cpm[case_cols].mean(axis=1)
    keep = (mean_cpm_ctrl >= 1.0) | (mean_cpm_case >= 1.0)
    expr_genes = log2cpm.index[keep]

    x_case = log2cpm.loc[expr_genes, case_cols].values
    x_ctrl = log2cpm.loc[expr_genes, ctrl_cols].values
    mean_case = x_case.mean(axis=1)
    mean_ctrl = x_ctrl.mean(axis=1)
    log2fc = mean_case - mean_ctrl

    tstat, pval = ttest_ind(x_case, x_ctrl, axis=1, equal_var=False)
    pval = np.where(np.isnan(pval), 1.0, pval)
    _, qval, _, _ = multipletests(pval, method="fdr_bh")

    # Strict DEG counts computed strictly on unrounded floats
    abs_fc = np.abs(log2fc)
    n_sig_05 = int(((qval < 0.05) & (abs_fc >= 1.0)).sum())
    n_sig_up = int(((qval < 0.05) & (log2fc >= 1.0)).sum())
    n_sig_dn = int(((qval < 0.05) & (log2fc <= -1.0)).sum())
    n_nom_1 = int(((pval < 0.05) & (abs_fc >= 1.0)).sum())

    de = pd.DataFrame(
        {
            "Contrast": contrast_id,
            "Gene": expr_genes,
            "Mean_Log2CPM_Ctrl": [clean_zero(v) for v in mean_ctrl],
            "Mean_Log2CPM_Case": [clean_zero(v) for v in mean_case],
            "Log2FC": [clean_zero(v) for v in log2fc],
            "Log2FC_Raw": log2fc,
            "Welch_t": [clean_zero(v) for v in np.where(np.isnan(tstat), 0.0, tstat)],
            "P_Value": pval,
            "BH_FDR": qval,
        }
    )
    meta = {
        "Contrast": contrast_id,
        "N_Total_Genes_Mapped": int(len(counts)),
        "N_Expressed_Tested": int(len(expr_genes)),
        "N_Case": len(case_cols),
        "N_Ctrl": len(ctrl_cols),
        "Median_LibSize_M": round(float(lib_sizes.median() / 1e6), 2),
        "DEGs_FDR05_absFC1": n_sig_05,
        "DEGs_FDR05_Up": n_sig_up,
        "DEGs_FDR05_Down": n_sig_dn,
        "DEGs_NominalP05_absFC1": n_nom_1,
    }
    return de, meta


def parse_cellgemma() -> dict[str, dict[str, Any]]:
    raw = json.loads(CG_JSON.read_text(encoding="utf-8"))
    runs = raw["runs"]
    parsed: dict[str, dict[str, Any]] = {}
    for name, obj in runs.items():
        raw_text = str(obj.get("raw_output", ""))
        if "===" in raw_text:
            # Strip diagnostic header banner lines above the token stream
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
            body_lines = [
                ln for ln in lines
                if not ln.startswith("Duration:") and not ln.startswith("===")
            ]
            token_stream = " ".join(body_lines)
        else:
            token_stream = raw_text
        tokens = [t.strip() for t in re.split(r"[\s,]+", token_stream.strip()) if t.strip()]

        up_genes: list[str] = []
        dn_genes: list[str] = []
        seen_genes: dict[str, int] = {}
        malformed: list[str] = []
        duplicates: int = 0
        conflicts: int = 0
        for tok in tokens:
            if len(tok) < 2 or tok[0] not in "+-":
                malformed.append(tok)
                continue
            sign = 1 if tok[0] == "+" else -1
            gene = tok[1:].strip()
            if not VALID_GENE_RE.match(gene):
                malformed.append(tok)
                continue
            if gene in seen_genes:
                duplicates += 1
                if seen_genes[gene] != sign:
                    conflicts += 1
                continue
            seen_genes[gene] = sign
            if sign == 1:
                up_genes.append(gene)
            else:
                dn_genes.append(gene)

        ribo_n = sum(1 for g in seen_genes if RIBO_RE.match(g))
        hsp_n = sum(1 for g in seen_genes if HSP_RE.match(g))
        hsp_up = [g for g in up_genes if HSP_RE.match(g)]
        parsed[name] = {
            "raw_tokens": len(tokens),
            "unique_valid": len(seen_genes),
            "up_count": len(up_genes),
            "down_count": len(dn_genes),
            "duplicates": duplicates,
            "sign_conflicts": conflicts,
            "malformed": malformed,
            "ribo_count": ribo_n,
            "ribo_pct": round(100.0 * ribo_n / max(1, len(seen_genes)), 2),
            "hsp_count": hsp_n,
            "hsp_up_count": len(hsp_up),
            "hsp_up_genes": ";".join(hsp_up),
            "gene_signs": seen_genes,
        }
    return parsed


def calibrate_run(
    run_name: str,
    cg_info: dict[str, Any],
    de_df: pd.DataFrame,
    contrast_id: str,
    subset_mode: str = "all_valid",
) -> dict[str, Any]:
    de_map = de_df.set_index("Gene")
    gene_signs = cg_info["gene_signs"]
    if subset_mode == "no_ribo":
        gene_signs = {g: s for g, s in gene_signs.items() if not RIBO_RE.match(g)}
    elif subset_mode == "no_ribo_no_hsp":
        gene_signs = {g: s for g, s in gene_signs.items() if not RIBO_RE.match(g) and not HSP_RE.match(g)}

    # Overlap with expressed genes
    expr_set = set(de_map.index)
    overlap = [g for g in gene_signs if g in expr_set]
    fc_col = "Log2FC_Raw" if "Log2FC_Raw" in de_map.columns else "Log2FC"
    # Significant DEGs (BH_FDR < 0.05 & unrounded |Log2FC| >= 0.5)
    sig_mask = (de_map["BH_FDR"] < 0.05) & (de_map[fc_col].abs() >= 0.5)
    sig_genes = set(de_map.index[sig_mask])
    sig_overlap = [g for g in overlap if g in sig_genes]

    # Directional concordance on ALL expressed overlapping genes
    conc_all = sum(
        1 for g in overlap if (gene_signs[g] > 0 and de_map.at[g, fc_col] > 0) or (gene_signs[g] < 0 and de_map.at[g, fc_col] < 0)
    )
    pct_all = 100.0 * conc_all / len(overlap) if overlap else np.nan
    p_binom_all = float(binomtest(conc_all, len(overlap), 0.5).pvalue) if overlap else np.nan

    # Directional concordance on SIGNIFICANT DEGs (FDR < 0.05, |Log2FC| >= 0.5)
    conc_sig = sum(
        1 for g in sig_overlap if (gene_signs[g] > 0 and de_map.at[g, fc_col] > 0) or (gene_signs[g] < 0 and de_map.at[g, fc_col] < 0)
    )
    pct_sig = 100.0 * conc_sig / len(sig_overlap) if sig_overlap else np.nan
    p_binom_sig = float(binomtest(conc_sig, len(sig_overlap), 0.5).pvalue) if sig_overlap else np.nan

    # Hypergeometric enrichment of predicted genes inside significant DEGs
    M = len(expr_set)
    n_sig_tot = len(sig_genes)
    N_pred = len(overlap)
    k_hit = len(sig_overlap)
    p_hyper = float(hypergeom.sf(k_hit - 1, M, n_sig_tot, N_pred)) if (M > 0 and N_pred > 0 and n_sig_tot > 0) else np.nan

    # Same-sign down concordance specifically (key for FLT3i suppression of STAT5/MYC/MCL1/CCND2)
    dn_sig_ov = [g for g in sig_overlap if gene_signs[g] < 0]
    dn_sig_conc = sum(1 for g in dn_sig_ov if de_map.at[g, fc_col] < 0)
    up_sig_ov = [g for g in sig_overlap if gene_signs[g] > 0]
    up_sig_conc = sum(1 for g in up_sig_ov if de_map.at[g, fc_col] > 0)

    return {
        "CellGemma_Run": run_name,
        "GEO_Contrast": contrast_id,
        "Filter_Mode": subset_mode,
        "N_Pred_Expressed": len(overlap),
        "Concordant_All_Expressed": conc_all,
        "Pct_Concordant_All": round(pct_all, 2) if pd.notna(pct_all) else np.nan,
        "Binom_p_All": p_binom_all,
        "N_GEO_Sig_DEGs_FDR05_FC05": n_sig_tot,
        "N_Overlap_Sig_DEGs": k_hit,
        "Hypergeom_p_Overlap": p_hyper,
        "Concordant_Sig_DEGs": conc_sig,
        "Pct_Concordant_Sig": round(pct_sig, 2) if pd.notna(pct_sig) else np.nan,
        "Binom_p_Sig": p_binom_sig,
        "Down_Pred_Sig_Concordant": f"{dn_sig_conc}/{len(dn_sig_ov)}",
        "Up_Pred_Sig_Concordant": f"{up_sig_conc}/{len(up_sig_ov)}",
    }


def main() -> None:
    for fname, url in GEO_FILES.items():
        download_if_missing(fname, url)

    entrez_to_sym, ensg_to_sym = load_gene_annotations()

    m149049, lib149049 = load_ncbi_counts("GSE149049_raw_counts_GRCh38.p13_NCBI.tsv.gz", entrez_to_sym)
    m163930, lib163930 = load_ncbi_counts("GSE163930_raw_counts_GRCh38.p13_NCBI.tsv.gz", entrez_to_sym)
    m202229, lib202229 = load_ncbi_counts("GSE202229_raw_counts_GRCh38.p13_NCBI.tsv.gz", entrez_to_sym)
    m185519, lib185519 = load_ncbi_counts("GSE185519_raw_counts_GRCh38.p13_NCBI.tsv.gz", entrez_to_sym)
    m246783, lib246783 = load_ensg_counts("GSE246783_count_matrix_adult.csv.gz", ensg_to_sym, sep=",", utf16=False)
    m337051, lib337051 = load_ensg_counts("GSE337051_Raw_counts_All.txt.gz", ensg_to_sym, sep="\t", utf16=True)

    contrasts_spec = [
        (
            "GSE149049_MOLM13_Gilt_vs_DMSO",
            "GSE149049",
            "33331926",
            "MOLM-13 (FLT3-ITD, KMT2A::MLLT3)",
            "Acute Type I gilteritinib vs DMSO",
            m149049, lib149049,
            ["GSM4489136", "GSM4489137", "GSM4489138"],
            ["GSM4489133", "GSM4489134", "GSM4489135"],
        ),
        (
            "GSE149049_MOLM13_Gilt_MI3454_vs_DMSO",
            "GSE149049",
            "33331926",
            "MOLM-13 (FLT3-ITD, KMT2A::MLLT3)",
            "Gilteritinib + Menin-MLL1i (MI-3454) vs DMSO",
            m149049, lib149049,
            ["GSM4489142", "GSM4489143", "GSM4489144"],
            ["GSM4489133", "GSM4489134", "GSM4489135"],
        ),
        (
            "GSE185519_MOLM13_48h_Gilt_vs_DMSO",
            "GSE185519",
            "36112677",
            "MOLM-13 (FLT3-ITD, KMT2A::MLLT3)",
            "Independent 48h acute gilteritinib (shScr) vs DMSO",
            m185519, lib185519,
            ["GSM5617458", "GSM5617459", "GSM5617460"],
            ["GSM5617455", "GSM5617456", "GSM5617457"],
        ),
        (
            "GSE163930_MV411_Quizartinib_vs_DMSO",
            "GSE163930",
            "33436370",
            "MV4-11 (FLT3-ITD, KMT2A::AFF1)",
            "Acute Type II quizartinib (AC220 5 nM, 24h) vs DMSO",
            m163930, lib163930,
            ["GSM4990809", "GSM4990810", "GSM4990811"],
            ["GSM4990806", "GSM4990807", "GSM4990808"],
        ),
        (
            "GSE163930_OCIAML3_WT_Quizartinib_NegCtrl",
            "GSE163930",
            "33436370",
            "OCI-AML3 (WT-FLT3, NRAS Q61L neg control)",
            "Negative control: AC220 5 nM (24h) in WT-FLT3 AML",
            m163930, lib163930,
            ["GSM4990815", "GSM4990816", "GSM4990817"],
            ["GSM4990812", "GSM4990813", "GSM4990814"],
        ),
        (
            "GSE202229_MOLM13_Quizartinib_RPMI_vs_DMSO",
            "GSE202229",
            "36259537",
            "MOLM-13 (FLT3-ITD, KMT2A::MLLT3)",
            "Acute Type II quizartinib (AC220 3 nM, RPMI) vs DMSO",
            m202229, lib202229,
            ["GSM6106739", "GSM6106740", "GSM6106741"],
            ["GSM6106742", "GSM6106743", "GSM6106744"],
        ),
        (
            "GSE202229_MOLM13_Quizartinib_StromalRescue",
            "GSE202229",
            "36259537",
            "MOLM-13 (FLT3-ITD, bone-marrow stromal CM)",
            "Microenvironmental rescue: AC220 + hBMSC-CM vs AC220 + RPMI",
            m202229, lib202229,
            ["GSM6106733", "GSM6106734", "GSM6106735"],
            ["GSM6106739", "GSM6106740", "GSM6106741"],
        ),
        (
            "GSE246783_PrimaryPDX_NUP98_Gilt_vs_DMSO",
            "GSE246783",
            "38890447",
            "Primary human adult NUP98-HOXA9 AML PDX",
            "Primary AML PDX gilteritinib vs DMSO",
            m246783, lib246783,
            ["Gilt_1", "Gilt_2", "Gilt_3"],
            ["DMSO_1", "DMSO_2", "DMSO_3"],
        ),
        (
            "GSE246783_PrimaryPDX_NUP98_Gilt_MI3454_vs_DMSO",
            "GSE246783",
            "38890447",
            "Primary human adult NUP98-HOXA9 AML PDX",
            "Primary AML PDX gilteritinib + MI-3454 vs DMSO",
            m246783, lib246783,
            ["MI3454_Gilt_1", "MI3454_Gilt_2", "MI3454_Gilt_3"],
            ["DMSO_1", "DMSO_2", "DMSO_3"],
        ),
        (
            "GSE337051_MOLM13R_GiltResistant_vs_Parental",
            "GSE337051",
            "Preprint/GEO-2026",
            "MOLM-13-R vs MOLM-13 Parental (FLT3-ITD)",
            "Acquired gilteritinib resistance vs parental",
            m337051, lib337051,
            ["Molm13-R-1", "Molm13-R-2", "Molm13-R-3"],
            ["Molm13-1", "Molm13-2", "Molm13-3"],
        ),
    ]

    meta_rows = []
    sentinel_rows = []
    de_tables: dict[str, pd.DataFrame] = {}

    for cid, gse, pmid, model_desc, comp_desc, mat, lib_s, ccols, rcols in contrasts_spec:
        de_df, meta = run_de(mat, lib_s, ccols, rcols, cid)
        meta["GSE"] = gse
        meta["PMID"] = pmid
        meta["Model"] = model_desc
        meta["Comparison"] = comp_desc
        meta_rows.append(meta)
        de_tables[cid] = de_df
        sub_sent = de_df[de_df["Gene"].isin(SENTINEL_GENES)].drop(columns=["Log2FC_Raw"]).copy()
        sub_sent["GSE"] = gse
        sentinel_rows.append(sub_sent)

    meta_df = pd.DataFrame(meta_rows)
    meta_df.to_csv(BASE_DIR / "geo_flt3_cohort_metadata.csv", index=False)

    sent_df = pd.concat(sentinel_rows, ignore_index=True)
    sent_df.to_csv(BASE_DIR / "geo_flt3_rnaseq_summary.csv", index=False)

    # Parse and audit all 5 verbatim CellGemma runs
    cg_parsed = parse_cellgemma()
    cg_qc_rows = []
    for rname, info in cg_parsed.items():
        cg_qc_rows.append(
            {
                "CellGemma_Run": rname,
                "Raw_Tokens": info["raw_tokens"],
                "Unique_Valid_Genes": info["unique_valid"],
                "Up_Genes": info["up_count"],
                "Down_Genes": info["down_count"],
                "Duplicate_Tokens": info["duplicates"],
                "Sign_Conflicts": info["sign_conflicts"],
                "Malformed_Tokens": ";".join(info["malformed"]),
                "Ribosomal_Gene_Count": info["ribo_count"],
                "Ribosomal_Pct": info["ribo_pct"],
                "HSP_Chaperone_Count": info["hsp_count"],
                "HSP_Up_Count": info["hsp_up_count"],
                "HSP_Up_Genes": info["hsp_up_genes"],
            }
        )
    cg_qc_df = pd.DataFrame(cg_qc_rows)
    cg_qc_df.to_csv(BASE_DIR / "cellgemma_flt3_token_qc.csv", index=False)

    # Empirical calibration matrix: all 5 CellGemma runs vs primary acute FLT3i contrasts + negative control + resistance
    cal_contrasts = [
        "GSE149049_MOLM13_Gilt_vs_DMSO",
        "GSE185519_MOLM13_48h_Gilt_vs_DMSO",
        "GSE163930_MV411_Quizartinib_vs_DMSO",
        "GSE202229_MOLM13_Quizartinib_RPMI_vs_DMSO",
        "GSE246783_PrimaryPDX_NUP98_Gilt_vs_DMSO",
        "GSE163930_OCIAML3_WT_Quizartinib_NegCtrl",
        "GSE337051_MOLM13R_GiltResistant_vs_Parental",
    ]
    cal_rows = []
    for rname, info in cg_parsed.items():
        for cid in cal_contrasts:
            for mode in ["all_valid", "no_ribo", "no_ribo_no_hsp"]:
                cal_rows.append(calibrate_run(rname, info, de_tables[cid], cid, subset_mode=mode))
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(BASE_DIR / "cellgemma_flt3_concordance_audit.csv", index=False)

    print("=== PILLAR 2: 6-COHORT GEO RNA-SEQ & CELLGEMMA CALIBRATION COMPLETE ===")
    print("\n--- Cohort Metadata ---")
    print(meta_df[["Contrast", "GSE", "N_Expressed_Tested", "Median_LibSize_M", "DEGs_FDR05_absFC1", "DEGs_FDR05_Up", "DEGs_FDR05_Down"]].to_string(index=False))
    print("\n--- Key Sentinel Genes (Log2FC) across Main Contrasts ---")
    piv = sent_df.pivot(index="Gene", columns="Contrast", values="Log2FC")
    key_show = ["FLT3", "MYC", "CCND2", "PIM1", "CISH", "SOCS2", "MCL1", "BCL2", "BCL6", "S100A9", "CD14", "ITGAM", "PHGDH", "PSAT1", "MTHFD2", "DUSP6", "MEIS1", "HOXA9", "HSPA8", "HSPD1", "HSPE1", "HSPH1", "BAG3"]
    key_show = [g for g in key_show if g in piv.index]
    short_cols = {
        "GSE149049_MOLM13_Gilt_vs_DMSO": "149049_Gilt",
        "GSE149049_MOLM13_Gilt_MI3454_vs_DMSO": "149049_G+MI",
        "GSE185519_MOLM13_48h_Gilt_vs_DMSO": "185519_Gilt",
        "GSE163930_MV411_Quizartinib_vs_DMSO": "163930_Quiz",
        "GSE163930_OCIAML3_WT_Quizartinib_NegCtrl": "163930_NegC",
        "GSE202229_MOLM13_Quizartinib_RPMI_vs_DMSO": "202229_Quiz",
        "GSE202229_MOLM13_Quizartinib_StromalRescue": "202229_Strm",
        "GSE246783_PrimaryPDX_NUP98_Gilt_vs_DMSO": "246783_PDXG",
        "GSE337051_MOLM13R_GiltResistant_vs_Parental": "337051_Res",
    }
    print(piv.loc[key_show, list(short_cols.keys())].rename(columns=short_cols).to_string())
    print("\n--- CellGemma Token QC ---")
    print(cg_qc_df.to_string(index=False))
    print("\n--- CellGemma Concordance vs Acute FLT3i Contrasts (all_valid) ---")
    sub_cal = cal_df[(cal_df["Filter_Mode"] == "all_valid") & (cal_df["GEO_Contrast"].isin([
        "GSE149049_MOLM13_Gilt_vs_DMSO",
        "GSE185519_MOLM13_48h_Gilt_vs_DMSO",
        "GSE163930_MV411_Quizartinib_vs_DMSO",
        "GSE202229_MOLM13_Quizartinib_RPMI_vs_DMSO",
    ]))]
    print(sub_cal[["CellGemma_Run", "GEO_Contrast", "N_Pred_Expressed", "Pct_Concordant_All", "N_Overlap_Sig_DEGs", "Pct_Concordant_Sig", "Binom_p_Sig", "Down_Pred_Sig_Concordant", "Up_Pred_Sig_Concordant"]].to_string(index=False))


if __name__ == "__main__":
    main()
