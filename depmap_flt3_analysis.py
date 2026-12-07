#!/usr/bin/env python3
"""Broad DepMap 24Q4 & Open Targets Platform 26.12 Genetic Dependency,
KMT2A-Rearranged WT-FLT3 Expression, Donor Deduplication, Guide-Level sgRNA,
and E3-Ligase Asymmetry Audit for FLT3 (ENSG00000122025, UniProt P36888).

Fully portable & 100% offline-reproducible once .cache/depmap/ is populated.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache" / "depmap"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OT_JSON = BASE_DIR / ".cache" / "opentargets_flt3_full.json"

ENSEMBL_FLT3_URL = "https://rest.ensembl.org/lookup/id/ENSG00000122025?expand=1;content-type=application/json"

# Official Broad DepMap 24Q4 Figshare release (article 27993248)
DEPMAP_24Q4_FILES: dict[str, str] = {
    "Model.csv": "https://ndownloader.figshare.com/files/51065297",
    "CRISPRGeneEffect.csv": "https://ndownloader.figshare.com/files/51064667",
    "OmicsExpressionProteinCodingGenesTPMLogp1.csv": "https://ndownloader.figshare.com/files/51065489",
    "OmicsFusionFiltered.csv": "https://ndownloader.figshare.com/files/51065693",
    "OmicsSomaticMutations.csv": "https://ndownloader.figshare.com/files/51065732",
    "OmicsAbsoluteCNGene.csv": "https://ndownloader.figshare.com/files/51065336",
    "AvanaGuideMap.csv": "https://ndownloader.figshare.com/files/51063575",
    "KYGuideMap.csv": "https://ndownloader.figshare.com/files/51065258",
    "HumagneGuideMap.csv": "https://ndownloader.figshare.com/files/51065234",
    "CRISPRInferredCommonEssentials.csv": "https://ndownloader.figshare.com/files/51064916",
    "CRISPRScreenMap.csv": "https://ndownloader.figshare.com/files/51065159",
}

PANEL_GENES: list[tuple[str, str]] = [
    ("FLT3", "Primary RTK target"),
    ("STAT5A", "Canonical FLT3-ITD effector"),
    ("STAT5B", "Canonical FLT3-ITD effector"),
    ("MCL1", "Anti-apoptotic FLT3/STAT5 target"),
    ("BCL2", "Anti-apoptotic venetoclax target"),
    ("BCL2L1", "Anti-apoptotic BCL-XL escape"),
    ("PIM1", "FLT3-ITD/STAT5 survival kinase"),
    ("MYC", "Downstream transcriptional driver"),
    ("PTPN11", "SHP2 RTK/RAS escape phosphatase"),
    ("NRAS", "Primary clinical FLT3i resistance driver"),
    ("KRAS", "Primary clinical FLT3i resistance driver"),
    ("MAP2K1", "MEK1 MAPK pathway node"),
    ("MAPK1", "ERK2 MAPK effector"),
    ("AXL", "Gilteritinib dual-RTK co-target"),
    ("KMT2A", "Chromatin fusion partner (MLL1)"),
    ("MEN1", "Menin-KMT2A chromatin complex"),
    ("DOT1L", "H3K79 methyltransferase (KMT2A-r)"),
    ("SPI1", "Myeloid pioneer TF (PU.1)"),
    ("CEBPA", "Myeloid differentiation TF"),
    ("RUNX1", "Hematopoietic core TF"),
    ("MYB", "Leukemic stemness TF"),
    ("GSPT1", "CRBN neosubstrate (translation termination)"),
    ("IKZF1", "CRBN neosubstrate (Ikaros)"),
    ("IKZF3", "CRBN neosubstrate (Aiolos)"),
    ("CRBN", "E3 ligase substrate receptor (CRL4-CRBN)"),
    ("VHL", "E3 ligase substrate receptor (CRL2-VHL)"),
    ("MDM2", "E3 ligase / p53 regulator"),
    ("TP53", "Tumor suppressor (resistance modulator)"),
]

MUT_AUDIT_GENES = {
    "FLT3", "NRAS", "KRAS", "PTPN11", "NPM1", "DNMT3A",
    "IDH1", "IDH2", "TP53", "WT1", "KIT", "CEBPA", "RUNX1",
}


def download_if_missing(filename: str, url: str) -> Path:
    dest = CACHE_DIR / filename
    if dest.exists() and dest.stat().st_size > 100:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "FLT3-Translational-Study/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    return dest


def load_ensembl_flt3() -> dict[str, Any]:
    cache_path = CACHE_DIR / "ensembl_flt3.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    req = urllib.request.Request(ENSEMBL_FLT3_URL, headers={"User-Agent": "FLT3-Translational-Study/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def load_opentargets_flt3() -> pd.DataFrame:
    if not OT_JSON.exists() or OT_JSON.stat().st_size < 100:
        query = {
            "query": """
            query Flt3DepMap($id: String!) {
              target(ensemblId: $id) {
                id
                approvedSymbol
                depMapEssentiality {
                  tissueName
                  screens {
                    depmapId
                    cellLineName
                    diseaseFromSource
                    geneEffect
                    expression
                  }
                }
              }
            }
            """,
            "variables": {"id": "ENSG00000122025"},
        }
        req = urllib.request.Request(
            "https://api.platform.opentargets.org/api/v4/graphql",
            data=json.dumps(query).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "FLT3-Translational-Study/1.0"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            OT_JSON.write_bytes(resp.read())
    raw = json.loads(OT_JSON.read_text(encoding="utf-8"))
    dep_obj = raw.get("data", {}).get("target", {}).get("depMapEssentiality", {})
    dep_entries = dep_obj.get("rows", []) if isinstance(dep_obj, dict) else dep_obj

    seen: dict[str, dict[str, Any]] = {}
    for tissue_block in dep_entries:
        tname = tissue_block.get("tissueName", "")
        for s in tissue_block.get("screens", []):
            mid = s.get("depmapId")
            if not mid:
                continue
            ge = s.get("geneEffect")
            if mid not in seen:
                seen[mid] = {
                    "ModelID": mid,
                    "OT_CellLineName": s.get("cellLineName", ""),
                    "OT_Disease": s.get("diseaseFromSource", ""),
                    "OT_Tissue": tname,
                    "FLT3_OT_26_12": float(ge) if ge is not None else np.nan,
                    "FLT3_OT_Expr": float(s["expression"]) if s.get("expression") is not None else np.nan,
                }
    return pd.DataFrame(list(seen.values()))


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) == 0 or len(y) == 0:
        return np.nan
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))


def find_col(columns: list[str], symbol: str) -> str | None:
    prefix = f"{symbol} ("
    for c in columns:
        if c.startswith(prefix):
            return c
    return None


def main() -> None:
    for fname, url in DEPMAP_24Q4_FILES.items():
        download_if_missing(fname, url)

    model_df = pd.read_csv(CACHE_DIR / "Model.csv", low_memory=False)
    ot_df = load_opentargets_flt3()
    common_ess = set(
        pd.read_csv(CACHE_DIR / "CRISPRInferredCommonEssentials.csv")["Essentials"]
        .dropna()
        .map(lambda s: str(s).split(" ")[0])
    )

    # Load CRISPRGeneEffect panel columns (DepMap 24Q4)
    ge_hdr = pd.read_csv(CACHE_DIR / "CRISPRGeneEffect.csv", nrows=0).columns.tolist()
    id_col_ge = ge_hdr[0]
    panel_ge_cols = {}
    for g, _ in PANEL_GENES:
        col = find_col(ge_hdr, g)
        if col:
            panel_ge_cols[g] = col
    ge_raw = pd.read_csv(
        CACHE_DIR / "CRISPRGeneEffect.csv",
        usecols=[id_col_ge] + list(panel_ge_cols.values()),
    ).rename(columns={id_col_ge: "ModelID", **{v: f"GE_{k}" for k, v in panel_ge_cols.items()}})

    # Load Expression TPM log2(TPM+1) panel columns
    exp_hdr = pd.read_csv(CACHE_DIR / "OmicsExpressionProteinCodingGenesTPMLogp1.csv", nrows=0).columns.tolist()
    id_col_exp = exp_hdr[0]
    panel_exp_cols = {}
    for g, _ in PANEL_GENES:
        col = find_col(exp_hdr, g)
        if col:
            panel_exp_cols[g] = col
    exp_raw = pd.read_csv(
        CACHE_DIR / "OmicsExpressionProteinCodingGenesTPMLogp1.csv",
        usecols=[id_col_exp] + list(panel_exp_cols.values()),
    ).rename(columns={id_col_exp: "ModelID", **{v: f"EXP_{k}" for k, v in panel_exp_cols.items()}})

    # Load FLT3 Absolute Copy Number
    cn_hdr = pd.read_csv(CACHE_DIR / "OmicsAbsoluteCNGene.csv", nrows=0).columns.tolist()
    flt3_cn_col = find_col(cn_hdr, "FLT3")
    cn_raw = pd.read_csv(
        CACHE_DIR / "OmicsAbsoluteCNGene.csv",
        usecols=[cn_hdr[0], flt3_cn_col],
    ).rename(columns={cn_hdr[0]: "ModelID", flt3_cn_col: "FLT3_AbsCN"})

    # Extract somatic mutations for FLT3 & AML co-mutation genes (cached compact parquet/csv for fast offline re-runs)
    mut_cache = CACHE_DIR / "flt3_panel_somatic_mutations.csv"
    if mut_cache.exists():
        muts = pd.read_csv(mut_cache, low_memory=False)
    else:
        chunks = []
        for ch in pd.read_csv(CACHE_DIR / "OmicsSomaticMutations.csv", chunksize=150000, low_memory=False):
            sub = ch[ch["HugoSymbol"].isin(MUT_AUDIT_GENES)]
            if len(sub):
                chunks.append(
                    sub[
                        [
                            "ModelID",
                            "HugoSymbol",
                            "VariantType",
                            "VariantInfo",
                            "ProteinChange",
                            "DNAChange",
                            "VepImpact",
                            "Hotspot",
                            "LikelyLoF",
                            "AF",
                        ]
                    ]
                )
        muts = pd.concat(chunks, ignore_index=True)
        muts.to_csv(mut_cache, index=False)

    # Extract KMT2A and FLT3 fusions
    fus = pd.read_csv(CACHE_DIR / "OmicsFusionFiltered.csv", low_memory=False)
    kmt2a_fus = fus[fus["FusionName"].fillna("").str.contains(r"\bKMT2A\b", regex=True)]
    kmt2a_by_model = (
        kmt2a_fus.groupby("ModelID")["FusionName"]
        .apply(lambda s: ";".join(sorted(set(s))))
        .to_dict()
    )
    flt3_fus = fus[fus["FusionName"].fillna("").str.contains(r"\bFLT3\b", regex=True)]
    flt3_fus_by_model = (
        flt3_fus.groupby("ModelID")["FusionName"]
        .apply(lambda s: ";".join(sorted(set(s))))
        .to_dict()
    )

    # Summarize FLT3 mutations per model
    flt3_muts = muts[muts["HugoSymbol"] == "FLT3"].copy()
    flt3_mut_by_model: dict[str, str] = {}
    flt3_class_by_model: dict[str, str] = {}
    for mid, grp in flt3_muts.groupby("ModelID"):
        pcs = [str(x) for x in grp["ProteinChange"].dropna().tolist() if str(x) != "nan"]
        vinfos = [str(x) for x in grp["VariantInfo"].dropna().tolist()]
        flt3_mut_by_model[mid] = ";".join(sorted(set(pcs))) if pcs else ";".join(sorted(set(vinfos)))
        joined = " ".join(pcs + vinfos)
        if any(k in joined for k in ["ins", "dup", "inframe_insertion"]) and any(
            str(pos) in joined for pos in range(580, 616)
        ):
            flt3_class_by_model[mid] = "FLT3-ITD"
        elif any(k in joined for k in ["D835", "I836", "Y842"]):
            flt3_class_by_model[mid] = "FLT3-TKD"
        elif any(k in joined for k in ["V592", "Y591", "F594", "D586"]):
            flt3_class_by_model[mid] = "FLT3-JM-SNV"
        else:
            flt3_class_by_model[mid] = "FLT3-Other-SNV"

    # Co-mutations in RAS/PTPN11/NPM1/TP53/DNMT3A/IDH1/IDH2
    def comut_str(gene_set: set[str]) -> dict[str, str]:
        sub = muts[
            muts["HugoSymbol"].isin(gene_set)
            & muts["VepImpact"].isin(["HIGH", "MODERATE"])
        ]
        out: dict[str, str] = {}
        for mid, grp in sub.groupby("ModelID"):
            tags = [f"{r.HugoSymbol}:{r.ProteinChange}" for r in grp.itertuples() if pd.notna(r.ProteinChange)]
            out[mid] = ";".join(sorted(set(tags)))
        return out

    ras_ptpn11_map = comut_str({"NRAS", "KRAS", "PTPN11"})
    aml_comut_map = comut_str({"NPM1", "DNMT3A", "IDH1", "IDH2", "TP53", "WT1", "RUNX1", "CEBPA", "KIT"})

    # Merge master table (outer join of DepMap 24Q4 CRISPRGeneEffect + Open Targets 26.12)
    master = pd.merge(ge_raw, ot_df, on="ModelID", how="outer")
    master = master.merge(
        model_df[
            [
                "ModelID",
                "PatientID",
                "CellLineName",
                "OncotreeLineage",
                "OncotreePrimaryDisease",
                "OncotreeSubtype",
                "Sex",
                "Age",
                "RRID",
            ]
        ],
        on="ModelID",
        how="left",
    )
    master = master.merge(exp_raw, on="ModelID", how="left")
    master = master.merge(cn_raw, on="ModelID", how="left")

    master["CellLineName"] = master["CellLineName"].fillna(master["OT_CellLineName"])
    master["FLT3_Mutation"] = master["ModelID"].map(flt3_mut_by_model).fillna("")
    master["FLT3_MutClass"] = master["ModelID"].map(flt3_class_by_model).fillna("WT")
    master["KMT2A_Fusion"] = master["ModelID"].map(kmt2a_by_model).fillna("")
    master["FLT3_Fusion"] = master["ModelID"].map(flt3_fus_by_model).fillna("")
    master["RAS_PTPN11_Mut"] = master["ModelID"].map(ras_ptpn11_map).fillna("")
    master["Other_AML_Mut"] = master["ModelID"].map(aml_comut_map).fillna("")
    master["Is_KMT2A_r"] = master["KMT2A_Fusion"].ne("")
    master["Has_RAS_PTPN11"] = master["RAS_PTPN11_Mut"].ne("")
    master["Is_Heme_AML_BALL"] = master["OncotreePrimaryDisease"].isin(
        ["Acute Myeloid Leukemia", "B-Lymphoblastic Leukemia/Lymphoma"]
    )

    # Classify every model using DepMap 24Q4 OncoTree metadata, falling back to Open Targets
    # disease/tissue for OT-only models absent from 24Q4 Model.csv (e.g., ACH-003590 B-ALL).
    def assign_stratum(r: pd.Series) -> str:
        lin = str(r.get("OncotreeLineage", "")) if pd.notna(r.get("OncotreeLineage")) else ""
        dis = str(r.get("OncotreePrimaryDisease", "")) if pd.notna(r.get("OncotreePrimaryDisease")) else ""
        ot_dis = str(r.get("OT_Disease", "")) if pd.notna(r.get("OT_Disease")) else ""
        ot_tis = str(r.get("OT_Tissue", "")) if pd.notna(r.get("OT_Tissue")) else ""
        mc = r["FLT3_MutClass"]
        kmt = bool(r["Is_KMT2A_r"])
        ras = bool(r["Has_RAS_PTPN11"])
        if dis in {"Acute Myeloid Leukemia", "B-Lymphoblastic Leukemia/Lymphoma"}:
            if mc in {"FLT3-ITD", "FLT3-TKD", "FLT3-JM-SNV"}:
                return f"Heme_{mc}"
            if mc == "FLT3-Other-SNV":
                return "Heme_FLT3_Other_SNV"
            if kmt:
                return "Heme_WT_FLT3_KMT2A-r"
            if ras:
                return "Heme_WT_FLT3_RAS_PTPN11"
            return "Heme_WT_FLT3_Other"
        if lin in {"Myeloid", "Lymphoid"}:
            return "Other_Hematologic"
        if not dis and not lin:
            ot_joined = f"{ot_dis} {ot_tis}".lower()
            if any(k in ot_joined for k in ["leukemia", "leukaemia", "lymphoma", "myeloma", "myeloid", "lymphoid", "blood"]):
                return "Other_Hematologic"
        return "Solid_Tumor"

    master["Biomarker_Stratum"] = master.apply(assign_stratum, axis=1)

    # Cross-release correlation: DepMap 24Q4 vs Open Targets 26.12
    both = master.dropna(subset=["GE_FLT3", "FLT3_OT_26_12"])
    r_cross, p_r_cross = pearsonr(both["GE_FLT3"], both["FLT3_OT_26_12"])
    rho_cross, p_rho_cross = spearmanr(both["GE_FLT3"], both["FLT3_OT_26_12"])

    # Export curated model summary: all AML + B-ALL + all models with FLT3_24Q4 < -0.45 or OT_26_12 < -0.45
    sel_models = master[
        master["Is_Heme_AML_BALL"]
        | (master["GE_FLT3"] < -0.45)
        | (master["FLT3_OT_26_12"] < -0.45)
        | (master["FLT3_MutClass"].isin(["FLT3-ITD", "FLT3-TKD", "FLT3-JM-SNV"]))
    ].copy()
    sel_models = sel_models.sort_values(by=["FLT3_OT_26_12", "GE_FLT3"], na_position="last")
    model_out_cols = [
        "ModelID", "PatientID", "CellLineName", "RRID", "OncotreeLineage",
        "OncotreePrimaryDisease", "OncotreeSubtype", "Biomarker_Stratum",
        "FLT3_MutClass", "FLT3_Mutation", "KMT2A_Fusion", "FLT3_Fusion",
        "RAS_PTPN11_Mut", "Other_AML_Mut", "GE_FLT3", "FLT3_OT_26_12",
        "EXP_FLT3", "FLT3_AbsCN", "GE_STAT5A", "GE_STAT5B", "GE_MCL1",
        "GE_BCL2", "GE_MEN1", "GE_KMT2A", "GE_CRBN", "GE_VHL", "GE_MDM2",
        "EXP_CRBN", "EXP_VHL", "EXP_MDM2",
    ]
    sel_models[model_out_cols].to_csv(BASE_DIR / "depmap_flt3_models_summary.csv", index=False)

    # 2. Stratum-level summary (both model-level and PatientID donor-deduplicated!)
    dep24 = master.dropna(subset=["GE_FLT3"]).copy()
    # Donor-deduplicated table: average gene effect & expression per PatientID within stratum
    dep24["DonorKey"] = dep24["PatientID"].fillna(dep24["ModelID"])
    donor_dep24 = (
        dep24.groupby(["Biomarker_Stratum", "DonorKey"], as_index=False)
        .agg(
            GE_FLT3=("GE_FLT3", "mean"),
            FLT3_OT_26_12=("FLT3_OT_26_12", "mean"),
            EXP_FLT3=("EXP_FLT3", "mean"),
            n_models=("ModelID", "count"),
        )
    )

    strata_order = [
        "Heme_FLT3-ITD",
        "Heme_FLT3-TKD",
        "Heme_FLT3-JM-SNV",
        "Heme_WT_FLT3_KMT2A-r",
        "Heme_WT_FLT3_RAS_PTPN11",
        "Heme_WT_FLT3_Other",
        "Heme_FLT3_Other_SNV",
        "Other_Hematologic",
        "Solid_Tumor",
    ]
    solid_vals = dep24.loc[dep24["Biomarker_Stratum"] == "Solid_Tumor", "GE_FLT3"].values
    solid_donor_vals = donor_dep24.loc[donor_dep24["Biomarker_Stratum"] == "Solid_Tumor", "GE_FLT3"].values

    stratum_rows = []
    for st in strata_order:
        sub = dep24[dep24["Biomarker_Stratum"] == st]
        dsub = donor_dep24[donor_dep24["Biomarker_Stratum"] == st]
        vals = sub["GE_FLT3"].values
        dvals = dsub["GE_FLT3"].values
        ot_matched = sub["FLT3_OT_26_12"].dropna().values
        ot_all = master.loc[master["Biomarker_Stratum"] == st, "FLT3_OT_26_12"].dropna().values
        exp_vals = sub["EXP_FLT3"].dropna().values
        if st != "Solid_Tumor" and len(vals) >= 1:
            _, p_mwu = mannwhitneyu(vals, solid_vals, alternative="less")
            cd = cliffs_delta(vals, solid_vals)
            _, p_mwu_d = mannwhitneyu(dvals, solid_donor_vals, alternative="less")
            cd_d = cliffs_delta(dvals, solid_donor_vals)
        else:
            p_mwu, cd, p_mwu_d, cd_d = np.nan, np.nan, np.nan, np.nan
        stratum_rows.append(
            {
                "Biomarker_Stratum": st,
                "N_Models_24Q4": int(len(sub)),
                "N_Unique_Donors_24Q4": int(len(dsub)),
                "N_Models_OT_Matched": int(len(ot_matched)),
                "N_Models_OT_All": int(len(ot_all)),
                "Median_GE_24Q4": round(float(np.median(vals)), 4) if len(vals) else np.nan,
                "Median_GE_24Q4_Donors": round(float(np.median(dvals)), 4) if len(dvals) else np.nan,
                "Mean_GE_24Q4": round(float(np.mean(vals)), 4) if len(vals) else np.nan,
                "Min_GE_24Q4": round(float(np.min(vals)), 4) if len(vals) else np.nan,
                "N_Essential_lt_neg05_24Q4": int(np.sum(vals < -0.5)),
                "N_Essential_lt_neg05_OT_Matched": int(np.sum(ot_matched < -0.5)),
                "N_Essential_lt_neg05_OT_All": int(np.sum(ot_all < -0.5)),
                "Median_OT_26_12": round(float(np.median(ot_matched)), 4) if len(ot_matched) else np.nan,
                "Median_OT_26_12_All": round(float(np.median(ot_all)), 4) if len(ot_all) else np.nan,
                "Median_FLT3_Log2TPM": round(float(np.median(exp_vals)), 4) if len(exp_vals) else np.nan,
                "MWU_p_vs_Solid_Models": p_mwu,
                "Cliffs_Delta_Models": round(cd, 4) if pd.notna(cd) else np.nan,
                "MWU_p_vs_Solid_Donors": p_mwu_d,
                "Cliffs_Delta_Donors": round(cd_d, 4) if pd.notna(cd_d) else np.nan,
            }
        )

    # Combined FLT3-mutant (ITD + TKD + JM-SNV) vs all KMT2A-r vs non-KMT2A strictly WT AML/B-ALL
    for label, mask in [
        ("ALL_FLT3_Activating_Mutant", dep24["FLT3_MutClass"].isin(["FLT3-ITD", "FLT3-TKD", "FLT3-JM-SNV"]) & dep24["Is_Heme_AML_BALL"]),
        ("ALL_KMT2A_Rearranged_AML_BALL", dep24["Is_KMT2A_r"] & dep24["Is_Heme_AML_BALL"]),
        ("NonKMT2A_WT_FLT3_AML_BALL", (~dep24["Is_KMT2A_r"]) & (dep24["FLT3_MutClass"] == "WT") & dep24["Is_Heme_AML_BALL"]),
    ]:
        sub = dep24[mask]
        dsub = sub.groupby("DonorKey", as_index=False).agg(GE_FLT3=("GE_FLT3", "mean"), EXP_FLT3=("EXP_FLT3", "mean"))
        vals = sub["GE_FLT3"].values
        dvals = dsub["GE_FLT3"].values
        ot_matched = sub["FLT3_OT_26_12"].dropna().values
        _, p_mwu = mannwhitneyu(vals, solid_vals, alternative="less")
        _, p_mwu_d = mannwhitneyu(dvals, solid_donor_vals, alternative="less")
        stratum_rows.append(
            {
                "Biomarker_Stratum": label,
                "N_Models_24Q4": int(len(sub)),
                "N_Unique_Donors_24Q4": int(len(dsub)),
                "N_Models_OT_Matched": int(len(ot_matched)),
                "N_Models_OT_All": int(len(ot_matched)),
                "Median_GE_24Q4": round(float(np.median(vals)), 4),
                "Median_GE_24Q4_Donors": round(float(np.median(dvals)), 4),
                "Mean_GE_24Q4": round(float(np.mean(vals)), 4),
                "Min_GE_24Q4": round(float(np.min(vals)), 4),
                "N_Essential_lt_neg05_24Q4": int(np.sum(vals < -0.5)),
                "N_Essential_lt_neg05_OT_Matched": int(np.sum(ot_matched < -0.5)),
                "N_Essential_lt_neg05_OT_All": int(np.sum(ot_matched < -0.5)),
                "Median_OT_26_12": round(float(np.median(ot_matched)), 4) if len(ot_matched) else np.nan,
                "Median_OT_26_12_All": round(float(np.median(ot_matched)), 4) if len(ot_matched) else np.nan,
                "Median_FLT3_Log2TPM": round(float(np.median(sub["EXP_FLT3"].dropna())), 4),
                "MWU_p_vs_Solid_Models": p_mwu,
                "Cliffs_Delta_Models": round(cliffs_delta(vals, solid_vals), 4),
                "MWU_p_vs_Solid_Donors": p_mwu_d,
                "Cliffs_Delta_Donors": round(cliffs_delta(dvals, solid_donor_vals), 4),
            }
        )

    stratum_df = pd.DataFrame(stratum_rows)
    valid_p = stratum_df["MWU_p_vs_Solid_Models"].notna()
    stratum_df.loc[valid_p, "BH_FDR_Models"] = multipletests(
        stratum_df.loc[valid_p, "MWU_p_vs_Solid_Models"], method="fdr_bh"
    )[1]
    valid_pd = stratum_df["MWU_p_vs_Solid_Donors"].notna()
    stratum_df.loc[valid_pd, "BH_FDR_Donors"] = multipletests(
        stratum_df.loc[valid_pd, "MWU_p_vs_Solid_Donors"], method="fdr_bh"
    )[1]
    stratum_df.to_csv(BASE_DIR / "depmap_flt3_lineage_summary.csv", index=False)

    # 3. 28-gene co-dependency & E3-ligase panel
    heme24 = dep24[dep24["Is_Heme_AML_BALL"]].copy()
    flt3_dep8 = heme24[heme24["GE_FLT3"] < -0.5].copy()
    flt3_indep = heme24[heme24["GE_FLT3"] >= -0.5].copy()
    codep_rows = []
    for g, role in PANEL_GENES:
        gcol = f"GE_{g}"
        ecol = f"EXP_{g}"
        if gcol not in dep24.columns:
            continue
        sub_all = dep24.dropna(subset=["GE_FLT3", gcol])
        r_all, p_all = pearsonr(sub_all["GE_FLT3"], sub_all[gcol])
        rho_all, prho_all = spearmanr(sub_all["GE_FLT3"], sub_all[gcol])

        sub_h = heme24.dropna(subset=["GE_FLT3", gcol])
        r_h, p_h = pearsonr(sub_h["GE_FLT3"], sub_h[gcol])
        rho_h, prho_h = spearmanr(sub_h["GE_FLT3"], sub_h[gcol])

        dep8_vals = flt3_dep8[gcol].dropna().values
        indep_vals = flt3_indep[gcol].dropna().values
        _, p_diff = mannwhitneyu(dep8_vals, indep_vals, alternative="two-sided") if len(dep8_vals) and len(indep_vals) else (np.nan, np.nan)
        exp_dep8 = flt3_dep8[ecol].dropna().values if ecol in flt3_dep8.columns else np.array([])
        exp_indep = flt3_indep[ecol].dropna().values if ecol in flt3_indep.columns else np.array([])

        codep_rows.append(
            {
                "Gene": g,
                "Biological_Role": role,
                "Common_Essential_24Q4": g in common_ess,
                "PanCancer_N": int(len(sub_all)),
                "PanCancer_Pearson_r": round(float(r_all), 4),
                "PanCancer_Pearson_p": float(p_all),
                "PanCancer_Spearman_rho": round(float(rho_all), 4),
                "Heme_AML_BALL_N": int(len(sub_h)),
                "Heme_Pearson_r": round(float(r_h), 4),
                "Heme_Pearson_p": float(p_h),
                "Heme_Spearman_rho": round(float(rho_h), 4),
                "Heme_Spearman_p": float(prho_h),
                "Median_GE_FLT3_Dep8": round(float(np.median(dep8_vals)), 4) if len(dep8_vals) else np.nan,
                "Median_GE_Heme_Indep": round(float(np.median(indep_vals)), 4) if len(indep_vals) else np.nan,
                "MWU_p_Dep8_vs_Indep": float(p_diff) if pd.notna(p_diff) else np.nan,
                "Median_Log2TPM_FLT3_Dep8": round(float(np.median(exp_dep8)), 4) if len(exp_dep8) else np.nan,
                "Median_Log2TPM_Heme_Indep": round(float(np.median(exp_indep)), 4) if len(exp_indep) else np.nan,
            }
        )

    codep_df = pd.DataFrame(codep_rows)
    non_self = codep_df["Gene"] != "FLT3"
    codep_df.loc[non_self, "PanCancer_BH_FDR"] = multipletests(codep_df.loc[non_self, "PanCancer_Pearson_p"], method="fdr_bh")[1]
    codep_df.loc[non_self, "Heme_BH_FDR"] = multipletests(codep_df.loc[non_self, "Heme_Pearson_p"], method="fdr_bh")[1]
    codep_df.loc[non_self, "Diff_BH_FDR"] = multipletests(codep_df.loc[non_self, "MWU_p_Dep8_vs_Indep"], method="fdr_bh")[1]
    codep_df.to_csv(BASE_DIR / "depmap_flt3_codependencies.csv", index=False)

    # 4. E3 ligase paired Wilcoxon CRBN vs VHL vs MDM2 (model-level + donor-deduplicated n=6 sensitivity)
    flt3_dep8_donors = (
        flt3_dep8.groupby("DonorKey", as_index=False)
        .agg(
            GE_CRBN=("GE_CRBN", "mean"),
            GE_VHL=("GE_VHL", "mean"),
            GE_MDM2=("GE_MDM2", "mean"),
            EXP_CRBN=("EXP_CRBN", "mean"),
            EXP_VHL=("EXP_VHL", "mean"),
            EXP_MDM2=("EXP_MDM2", "mean"),
        )
    )
    e3_rows = []
    for cohort_name, df_sub in [
        ("FLT3_Dependent_Heme_n8", flt3_dep8),
        ("FLT3_Dependent_Heme_Donors_n6", flt3_dep8_donors),
        ("All_AML_BALL_n41", heme24),
        ("PanCancer_n1178", dep24),
    ]:
        for a, b in [("CRBN", "VHL"), ("CRBN", "MDM2"), ("VHL", "MDM2")]:
            pair_ge = df_sub.dropna(subset=[f"GE_{a}", f"GE_{b}"])
            _, p_ge = wilcoxon(pair_ge[f"GE_{a}"], pair_ge[f"GE_{b}"])
            pair_exp = df_sub.dropna(subset=[f"EXP_{a}", f"EXP_{b}"])
            _, p_exp = wilcoxon(pair_exp[f"EXP_{a}"], pair_exp[f"EXP_{b}"])
            e3_rows.append(
                {
                    "Cohort": cohort_name,
                    "Ligase_A": a,
                    "Ligase_B": b,
                    "N_GE": int(len(pair_ge)),
                    "Median_GE_A": round(float(pair_ge[f"GE_{a}"].median()), 4),
                    "Median_GE_B": round(float(pair_ge[f"GE_{b}"].median()), 4),
                    "Wilcoxon_p_GE": float(p_ge),
                    "N_EXP": int(len(pair_exp)),
                    "Median_Log2TPM_A": round(float(pair_exp[f"EXP_{a}"].median()), 4),
                    "Median_Log2TPM_B": round(float(pair_exp[f"EXP_{b}"].median()), 4),
                    "Wilcoxon_p_EXP": float(p_exp),
                }
            )
    pd.DataFrame(e3_rows).to_csv(BASE_DIR / "depmap_flt3_e3_asymmetry.csv", index=False)

    # 5. FLT3 mRNA expression correlation audit across strata (including donor-deduplicated WT KMT2A-r n=7)
    wt_kmt2a_donors = (
        heme24[(heme24["FLT3_MutClass"] == "WT") & (heme24["Is_KMT2A_r"])]
        .groupby("DonorKey", as_index=False)
        .agg(GE_FLT3=("GE_FLT3", "mean"), EXP_FLT3=("EXP_FLT3", "mean"))
    )
    expr_rows = []
    for label, df_sub in [
        ("All_DepMap_24Q4", dep24),
        ("All_Hematologic_Myeloid_Lymphoid", dep24[dep24["OncotreeLineage"].isin(["Myeloid", "Lymphoid"])]),
        ("AML_and_BALL_All", heme24),
        ("WT_FLT3_AML_and_BALL", heme24[heme24["FLT3_MutClass"] == "WT"]),
        ("WT_FLT3_KMT2A_r_AML_BALL", heme24[(heme24["FLT3_MutClass"] == "WT") & (heme24["Is_KMT2A_r"])]),
        ("WT_FLT3_KMT2A_r_AML_BALL_Donors", wt_kmt2a_donors),
        ("KMT2A_r_All_AML_BALL", heme24[heme24["Is_KMT2A_r"]]),
        ("Solid_Tumors", dep24[dep24["Biomarker_Stratum"] == "Solid_Tumor"]),
    ]:
        s = df_sub.dropna(subset=["GE_FLT3", "EXP_FLT3"])
        if len(s) >= 3:
            rp, pp = pearsonr(s["EXP_FLT3"], s["GE_FLT3"])
            rs, ps = spearmanr(s["EXP_FLT3"], s["GE_FLT3"])
        else:
            rp = pp = rs = ps = np.nan
        expr_rows.append(
            {
                "Cohort": label,
                "N_Models": int(len(s)),
                "Median_FLT3_Log2TPM": round(float(s["EXP_FLT3"].median()), 4) if len(s) else np.nan,
                "Median_GE_FLT3": round(float(s["GE_FLT3"].median()), 4) if len(s) else np.nan,
                "Pearson_r_Expr_vs_Dep": round(float(rp), 4) if pd.notna(rp) else np.nan,
                "Pearson_p": float(pp) if pd.notna(pp) else np.nan,
                "Spearman_rho_Expr_vs_Dep": round(float(rs), 4) if pd.notna(rs) else np.nan,
                "Spearman_p": float(ps) if pd.notna(ps) else np.nan,
            }
        )
    pd.DataFrame(expr_rows).to_csv(BASE_DIR / "depmap_flt3_expression_correlation.csv", index=False)

    # 6. Guide-level sgRNA exon mapping audit (Avana, KY, Humagne) against canonical ENST00000241453
    ens = load_ensembl_flt3()
    canon_tx = None
    for tx in ens.get("Transcript", []):
        if tx.get("is_canonical") == 1 or tx.get("id") == "ENST00000241453":
            canon_tx = tx
            break
    exons = sorted(canon_tx["Exon"], key=lambda e: e["start"], reverse=True)  # FLT3 is on chr13 reverse strand (-)
    exon_bounds = [(i + 1, e["start"], e["end"], e["id"]) for i, e in enumerate(exons)]

    def map_pos_to_exon(pos: int) -> tuple[int | None, str]:
        for enum, st, en, eid in exon_bounds:
            if st <= pos <= en:
                # FLT3 domain architecture (NM_004119.3, 24 exons):
                # Exons 1-12: Extracellular Ig-like domains 1-5; Exon 13: TM; Exon 14-15: JM/ITD; Exon 15-24: TKD1/KID/TKD2
                if enum <= 12:
                    dom = "Extracellular_Ig_Domain"
                elif enum == 13:
                    dom = "Transmembrane_Domain"
                elif enum in (14, 15):
                    dom = "Juxtamembrane_ITD_Region"
                else:
                    dom = "Tyrosine_Kinase_Domain"
                return enum, dom
        return None, "Intronic_or_Unmapped"

    sgrna_rows = []
    for lib_name, fname in [("Avana", "AvanaGuideMap.csv"), ("KY", "KYGuideMap.csv"), ("Humagne", "HumagneGuideMap.csv")]:
        gdf = pd.read_csv(CACHE_DIR / fname)
        sub = gdf[gdf["Gene"].fillna("").str.startswith("FLT3 ")].copy()
        has_pair = ("sgRNA2" in sub.columns) and ("GenomeAlignment2" in sub.columns)
        for idx_r, r in enumerate(sub.itertuples(), 1):
            reagent_id = f"{lib_name}_{getattr(r, 'Set', idx_r)}"
            slots = [(1, r.sgRNA, r.GenomeAlignment)]
            if has_pair and pd.notna(getattr(r, "sgRNA2", None)) and pd.notna(getattr(r, "GenomeAlignment2", None)):
                slots.append((2, r.sgRNA2, r.GenomeAlignment2))
            for slot_num, seq, aln_raw in slots:
                aln = str(aln_raw)
                parts = aln.split("_")
                chrom = parts[0] if len(parts) >= 2 else ""
                pos = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else -1
                strand = parts[2] if len(parts) >= 3 else ""
                enum, dom = map_pos_to_exon(pos) if pos > 0 else (None, "Unmapped")
                sgrna_rows.append(
                    {
                        "Library": lib_name,
                        "Reagent_ID": reagent_id,
                        "Guide_Slot": slot_num,
                        "sgRNA": seq,
                        "GenomeAlignment": aln,
                        "Chromosome": chrom,
                        "GRCh38_Pos": pos,
                        "Cut_Strand": strand,
                        "Canonical_Exon_ENST00000241453": enum,
                        "Protein_Domain": dom,
                        "UsedByChronos": bool(r.UsedByChronos),
                        "Targets_ITD_Exon14_15": enum in (14, 15),
                    }
                )
    sgrna_df = pd.DataFrame(sgrna_rows)
    sgrna_df.to_csv(BASE_DIR / "depmap_flt3_sgrna_audit.csv", index=False)

    # Print crisp audit summary
    print("=== PILLAR 1: DEPMAP 24Q4 & OPEN TARGETS 26.12 FLT3 AUDIT COMPLETE ===")
    print(f"DepMap 24Q4 models: {len(dep24)} | Open Targets 26.12 models: {len(ot_df)} | Overlap: {len(both)}")
    print(f"Cross-release correlation (24Q4 vs OT 26.12): Pearson r = {r_cross:.4f} (p={p_r_cross:.2e}), Spearman rho = {rho_cross:.4f} (p={p_rho_cross:.2e})")
    print("\n--- Stratum Summary ---")
    print(stratum_df[["Biomarker_Stratum", "N_Models_24Q4", "N_Unique_Donors_24Q4", "Median_GE_24Q4", "N_Essential_lt_neg05_24Q4", "Median_FLT3_Log2TPM", "BH_FDR_Models", "BH_FDR_Donors"]].to_string(index=False))
    print("\n--- Top Co-Dependencies in AML/B-ALL (n=41) ---")
    print(codep_df.sort_values("Heme_Pearson_r", ascending=False)[["Gene", "Biological_Role", "Heme_Pearson_r", "Heme_BH_FDR", "Median_GE_FLT3_Dep8", "Median_GE_Heme_Indep", "Median_Log2TPM_FLT3_Dep8"]].head(15).to_string(index=False))
    print("\n--- Expression vs Dependency Correlation ---")
    print(pd.DataFrame(expr_rows).to_string(index=False))
    print("\n--- E3 Ligase Asymmetry ---")
    print(pd.DataFrame(e3_rows).to_string(index=False))
    print("\n--- sgRNA Exon Mapping ---")
    print(sgrna_df.to_string(index=False))


if __name__ == "__main__":
    main()
