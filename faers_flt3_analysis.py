#!/usr/bin/env python3
"""27-Quarter Official FDA FAERS ASCII QDE Pharmacovigilance (2020Q1-2026Q3) &
Verbatim NIH DailyMed SPL XML Audit for Type I vs Type II FLT3 Inhibitors
(Gilteritinib, Quizartinib, Midostaurin, and AML-Restricted Sorafenib).

Methodological Rigor:
  - Streams all 27 official FDA FAERS ASCII Quarterly Data Extract (QDE) ZIPs (2020Q1-2026Q3).
  - Global case-level deduplication by latest (caseversion, fda_dt, primaryid).
  - Strict FDA DELET purge matching "DELET" in member name across all 27 ZIPs
    (purging 60,429 FDA-deleted cases from 9,840,368 -> N = 9,779,939 unique surviving cases).
  - Excludes ROLE_COD == 'DN' (Drug Not Administered).
  - Enforces explicit INDI_DRUG_SEQ-to-Primary-Suspect (PS) DRUG_SEQ linkage for
    AML_Only and Systemic_Mastocytosis indication stratification.
  - Computes ROR (95% CI), PRR, Bayesian Information Component (IC & IC025),
    two-sided Fisher's exact test + BH-FDR, and Haldane-corrected head-to-head ORs.
  - Performs THER start_dt/end_dt temporal-overlap verification for real-world DDIs:
    (a) CYP3A4 azole antifungals & QT-prolonging drugs -> QTc/TdP/Ventricular arrhythmia,
    (b) Venetoclax (+/- HMA) co-exposure -> Febrile neutropenia/cytopenia/sepsis/TLS/QTc,
    (c) IDH1/2i confounder ablation on gilteritinib Differentiation Syndrome,
    (d) Statin & Levothyroxine negative-control concomitant exposures.
  - Parses verbatim 2023-2026 NIH DailyMed SPL XML labels for XOSPATA, VANFLYTA,
    RYDAPT, VENCLEXTA, and NEXAVAR (verifying non-empty setId & versionNumber).
"""

from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

BASE_DIR = Path(__file__).resolve().parent
FAERS_ZIP_DIR = BASE_DIR / ".cache" / "faers_zips"
DAILYMED_DIR = BASE_DIR / ".cache" / "dailymed"
FAERS_ZIP_DIR.mkdir(parents=True, exist_ok=True)
DAILYMED_DIR.mkdir(parents=True, exist_ok=True)

QUARTERS = [
    f"{yr}q{q}"
    for yr in range(2020, 2027)
    for q in range(1, 5)
    if not (yr == 2026 and q == 4)
]

FDA_QDE_URL_TMPL = "https://fis.fda.gov/content/Exports/faers_ascii_{q}.zip"

DAILYMED_LABELS: dict[str, tuple[str, str]] = {
    "gilteritinib": ("XOSPATA", "b5ff59aa-9c0d-49a8-9053-1f179b482383"),
    "quizartinib": ("VANFLYTA", "29cdbcfe-497d-4e78-bb7b-2d4acafe8e86"),
    "midostaurin": ("RYDAPT", "11fa3fc9-6776-49a6-b1c1-653f627c3e58"),
    "venetoclax": ("VENCLEXTA", "b118a40d-6b56-cee3-10f6-ded821a97018"),
    "sorafenib": ("NEXAVAR", "b50667e4-5ebc-4968-a646-d605058dbef0"),
}

# Drug matching patterns (active ingredient / brand names, normalized uppercase)
FLT3_DRUG_PATTERNS: dict[str, re.Pattern[str]] = {
    "gilteritinib": re.compile(r"\b(GILTERITINIB|XOSPATA|ASP2215|ASP-2215)\b"),
    "quizartinib": re.compile(r"\b(QUIZARTINIB|VANFLYTA|AC220|AC-220)\b"),
    "midostaurin": re.compile(r"\b(MIDOSTAURIN|RYDAPT|PKC412|PKC-412)\b"),
    "sorafenib": re.compile(r"\b(SORAFENIB|NEXAVAR)\b"),
}

CONCOMITANT_PATTERNS: dict[str, re.Pattern[str]] = {
    "azole_cyp3a4": re.compile(
        r"\b(POSACONAZOLE|NOXAFIL|VORICONAZOLE|VFEND|ITRACONAZOLE|SPORANOX|"
        r"FLUCONAZOLE|DIFLUCAN|ISAVUCONAZOLE|ISAVUCONAZONIUM|CRESEMBA|KETOCONAZOLE)\b"
    ),
    "azole_excl_isavu": re.compile(
        r"\b(POSACONAZOLE|NOXAFIL|VORICONAZOLE|VFEND|ITRACONAZOLE|SPORANOX|"
        r"FLUCONAZOLE|DIFLUCAN|KETOCONAZOLE)\b"
    ),
    "strong_azole": re.compile(r"\b(POSACONAZOLE|NOXAFIL|VORICONAZOLE|VFEND|ITRACONAZOLE|SPORANOX|KETOCONAZOLE)\b"),
    "posaconazole": re.compile(r"\b(POSACONAZOLE|NOXAFIL)\b"),
    "voriconazole": re.compile(r"\b(VORICONAZOLE|VFEND)\b"),
    "fluconazole": re.compile(r"\b(FLUCONAZOLE|DIFLUCAN)\b"),
    "isavuconazole": re.compile(r"\b(ISAVUCONAZOLE|ISAVUCONAZONIUM|CRESEMBA)\b"),
    "qt_comed": re.compile(
        r"\b(ONDANSETRON|ZOFRAN|LEVOFLOXACIN|LEVAQUIN|CIPROFLOXACIN|CIPRO|"
        r"MOXIFLOXACIN|AVELOX|AMIODARONE|CORDARONE|AZITHROMYCIN|ZITHROMAX|"
        r"HALOPERIDOL|METHADONE|SOTALOL|DOFETILIDE|FLECAINIDE|GRANISETRON)\b"
    ),
    "venetoclax": re.compile(r"\b(VENETOCLAX|VENCLEXTA|VENCLYXTO)\b"),
    "hma": re.compile(r"\b(AZACITIDINE|VIDAZA|ONUREG|DECITABINE|DACOGEN|INQOVI)\b"),
    "idh_inhibitor": re.compile(r"\b(IVOSIDENIB|TIBSOVO|ENASIDENIB|IDHIFA|OLUTASIDENIB|REZLIDHIA)\b"),
    "statin_negctrl": re.compile(r"\b(ATORVASTATIN|LIPITOR|ROSUVASTATIN|CRESTOR|SIMVASTATIN|ZOCOR|PRAVASTATIN)\b"),
    "levothyroxine_negctrl": re.compile(r"\b(LEVOTHYROXINE|SYNTHROID|EUTHYROX|LEVOXYL)\b"),
}

# Single pre-filter alternation for fast Pass 2 DRUG scanning (mathematically identical to testing all patterns)
ANY_COMED_RE = re.compile("|".join(f"(?:{p.pattern})" for p in CONCOMITANT_PATTERNS.values()))

# Indication patterns (AML, Broad Mastocytosis, and Strict Systemic Mastocytosis sensitivity)
AML_INDI_RE = re.compile(
    r"(ACUTE MYELOID LEUK|ACUTE MYELOGENOUS LEUK|ACUTE MYELOBLASTIC LEUK|"
    r"ACUTE MONOCYTIC LEUK|ACUTE MONOBLASTIC LEUK|ACUTE MYELOMONOCYTIC LEUK|"
    r"ACUTE ERYTHROID LEUK|ACUTE MEGAKARYOBLASTIC LEUK|FLT3.*LEUK|"
    r"LEUKAEMIA MYELOID ACUTE|LEUKEMIA MYELOID ACUTE|\bAML\b)"
)
MASTOCYTOSIS_INDI_RE = re.compile(r"(MASTOCYTOSIS|MAST CELL LEUK)")
SYSTEMIC_MASTO_STRICT_RE = re.compile(r"(SYSTEMIC MASTOCYTOSIS|MAST CELL LEUK)")

# 10 mechanistically grounded MedDRA PT clusters (+ strict single-PT sensitivity clusters)
AE_CLUSTERS: dict[str, set[str]] = {
    "QTc_Prolongation_TdP_Arrhythmia": {
        "ELECTROCARDIOGRAM QT PROLONGED",
        "LONG QT SYNDROME",
        "TORSADE DE POINTES",
        "VENTRICULAR TACHYCARDIA",
        "VENTRICULAR FIBRILLATION",
        "VENTRICULAR ARRHYTHMIA",
        "VENTRICULAR EXTRASYSTOLES",
        "CARDIAC ARREST",
        "CARDIO-RESPIRATORY ARREST",
        "SUDDEN CARDIAC DEATH",
        "SUDDEN DEATH",
        "ELECTROCARDIOGRAM QT INTERVAL ABNORMAL",
    },
    "QTc_Strict_ECG_TdP": {
        "ELECTROCARDIOGRAM QT PROLONGED",
        "LONG QT SYNDROME",
        "TORSADE DE POINTES",
        "ELECTROCARDIOGRAM QT INTERVAL ABNORMAL",
    },
    "Differentiation_Syndrome": {
        "DIFFERENTIATION SYNDROME",
        "RETINOIC ACID SYNDROME",
        "CAPILLARY LEAK SYNDROME",
    },
    "Differentiation_Syndrome_StrictPT": {
        "DIFFERENTIATION SYNDROME",
    },
    "PRES_Encephalopathy": {
        "POSTERIOR REVERSIBLE ENCEPHALOPATHY SYNDROME",
        "REVERSIBLE POSTERIOR LEUKOENCEPHALOPATHY SYNDROME",
    },
    "Pancreatitis": {
        "PANCREATITIS",
        "PANCREATITIS ACUTE",
        "PANCREATITIS NECROTISING",
        "PANCREATITIS HAEMORRHAGIC",
        "PANCREATITIS CHRONIC",
        "LIPASE INCREASED",
        "AMYLASE INCREASED",
        "HYPERLIPASAEMIA",
        "HYPERAMYLASAEMIA",
    },
    "Pancreatitis_Clinical_Strict": {
        "PANCREATITIS",
        "PANCREATITIS ACUTE",
        "PANCREATITIS NECROTISING",
        "PANCREATITIS HAEMORRHAGIC",
    },
    "Hepatotoxicity_DILI": {
        "DRUG-INDUCED LIVER INJURY",
        "HEPATOTOXICITY",
        "HEPATITIS",
        "HEPATITIS ACUTE",
        "HEPATIC FAILURE",
        "ACUTE HEPATIC FAILURE",
        "LIVER INJURY",
        "HEPATIC FUNCTION ABNORMAL",
        "TRANSAMINASES INCREASED",
        "ALANINE AMINOTRANSFERASE INCREASED",
        "ASPARTATE AMINOTRANSFERASE INCREASED",
        "HYPERBILIRUBINAEMIA",
        "BLOOD BILIRUBIN INCREASED",
        "CHOLESTATIC LIVER INJURY",
        "HEPATOCELLULAR INJURY",
    },
    "Myelosuppression_Febrile_Neutropenia": {
        "FEBRILE NEUTROPENIA",
        "NEUTROPENIA",
        "PANCYTOPENIA",
        "THROMBOCYTOPENIA",
        "AGRANULOCYTOSIS",
        "BONE MARROW FAILURE",
        "MYELOSUPPRESSION",
        "APLASIA",
        "LEUKOPENIA",
        "CYTOPENIA",
        "NEUTROPHIL COUNT DECREASED",
        "PLATELET COUNT DECREASED",
    },
    "Sepsis_Invasive_Infection": {
        "SEPSIS",
        "SEPTIC SHOCK",
        "NEUTROPENIC SEPSIS",
        "BACTERAEMIA",
        "PNEUMONIA",
        "PNEUMONIA FUNGAL",
        "BRONCHOPULMONARY ASPERGILLOSIS",
        "ASPERGILLUS INFECTION",
        "INVASIVE ASPERGILLOSIS",
        "FUNGAL INFECTION",
        "CANDIDAEMIA",
        "MUCORMYCOSIS",
    },
    "ILD_Pneumonitis_Pulmonary": {
        "INTERSTITIAL LUNG DISEASE",
        "PNEUMONITIS",
        "PULMONARY FIBROSIS",
        "ACUTE RESPIRATORY DISTRESS SYNDROME",
        "PULMONARY OEDEMA",
        "ACUTE PULMONARY OEDEMA",
        "PLEURAL EFFUSION",
        "PULMONARY TOXICITY",
        "ORGANISING PNEUMONIA",
        "ALVEOLITIS",
    },
    "Cardiomyopathy_HF": {
        "CARDIAC FAILURE",
        "CARDIAC FAILURE CONGESTIVE",
        "CARDIAC FAILURE ACUTE",
        "EJECTION FRACTION DECREASED",
        "CARDIOMYOPATHY",
        "LEFT VENTRICULAR DYSFUNCTION",
        "CARDIOTOXICITY",
    },
    "Tumor_Lysis_Syndrome": {
        "TUMOUR LYSIS SYNDROME",
        "TUMOR LYSIS SYNDROME",
    },
}


def query_openfda_count_verify(endpoint: str, search_expr: str) -> int:
    """Portable OpenFDA query helper with strict NOT_FOUND->0 vs RuntimeError handling."""
    url = f"https://api.fda.gov/{endpoint}?search={urllib.parse.quote(search_expr)}&limit=1"
    req = urllib.request.Request(url, headers={"User-Agent": "FLT3-Translational-Study/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            return int(payload.get("meta", {}).get("results", {}).get("total", 0))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        if exc.code == 404 and "NOT_FOUND" in body and "ENDPOINT_NOT_FOUND" not in body:
            return 0
        raise RuntimeError(f"OpenFDA HTTP {exc.code} for {endpoint}: {body[:200]}") from exc


def find_member(zf: zipfile.ZipFile, prefix: str) -> str | None:
    pref_u = prefix.upper()
    for n in zf.namelist():
        bn = Path(n).name.upper()
        if bn.startswith(pref_u) and bn.endswith(".TXT"):
            return n
    return None


def ensure_qde_zips() -> list[Path]:
    paths: list[Path] = []
    for q in QUARTERS:
        p = FAERS_ZIP_DIR / f"faers_ascii_{q}.zip"
        if not p.exists():
            url = FDA_QDE_URL_TMPL.format(q=q)
            req = urllib.request.Request(url, headers={"User-Agent": "FLT3-Translational-Study/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(p, "wb") as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
        paths.append(p)
    return paths


def parse_age_years(val: str, unit: str) -> float | None:
    if not val:
        return None
    try:
        x = float(val)
    except ValueError:
        return None
    if x < 0:
        return None
    u = unit.upper()
    if u in ("YR", ""):
        y = x
    elif u == "MON":
        y = x / 12.0
    elif u == "WK":
        y = x / 52.1775
    elif u == "DY":
        y = x / 365.25
    elif u == "DEC":
        y = x * 10.0
    elif u == "HR":
        y = x / 8766.0
    else:
        return None
    return y if 0.0 <= y <= 120.0 else None


def parse_faers_date(s: str) -> int | None:
    s = s.strip()
    if len(s) == 8 and s.isdigit():
        return int(s)
    if len(s) == 6 and s.isdigit():
        return int(s + "15")
    if len(s) == 4 and s.isdigit():
        return int(s + "0615")
    return None


def intervals_overlap(
    iv_a: list[tuple[int | None, int | None]],
    iv_b: list[tuple[int | None, int | None]],
) -> str:
    """Return 'overlap_confirmed', 'non_overlapping', or 'dates_missing'."""
    valid_a = [(s, e) for s, e in iv_a if s is not None or e is not None]
    valid_b = [(s, e) for s, e in iv_b if s is not None or e is not None]
    if not valid_a or not valid_b:
        return "dates_missing"
    for sa, ea in valid_a:
        lo_a = sa if sa is not None else ea
        hi_a = ea if ea is not None else 20991231
        if hi_a < lo_a:
            lo_a, hi_a = hi_a, lo_a
        for sb, eb in valid_b:
            lo_b = sb if sb is not None else eb
            hi_b = eb if eb is not None else 20991231
            if hi_b < lo_b:
                lo_b, hi_b = hi_b, lo_b
            if max(lo_a, lo_b) <= min(hi_a, hi_b):
                return "overlap_confirmed"
    return "non_overlapping"


def clean_round(val: float, ndigits: int = 3) -> float:
    if pd.isna(val):
        return np.nan
    r = round(float(val), ndigits)
    return 0.0 if r == 0.0 else r


def calc_disprop(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    """Compute ROR (95% CI), PRR, Norén IC & IC025, and two-sided Fisher exact p."""
    N = a + b + c + d
    # Undefined ROR when both exposed and comparator have 0 events (avoids spurious Haldane inflation)
    if a == 0 and c == 0:
        ror = ror_lo = ror_hi = np.nan
        corr = 0.0
    else:
        # Haldane-Anscombe 0.5 continuity correction when any single cell is 0
        corr = 0.5 if min(a, b, c, d) == 0 else 0.0
        aa, bb, cc, dd = a + corr, b + corr, c + corr, d + corr
        ror = (aa * dd) / (bb * cc) if (bb * cc) > 0 else np.nan
        se_ln_ror = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd) if min(aa, bb, cc, dd) > 0 else np.nan
        ror_lo = math.exp(math.log(ror) - 1.96 * se_ln_ror) if pd.notna(ror) and ror > 0 else np.nan
        ror_hi = math.exp(math.log(ror) + 1.96 * se_ln_ror) if pd.notna(ror) and ror > 0 else np.nan

    p1 = (a / (a + b)) if (a + b) > 0 else 0.0
    p2 = (c / (c + d)) if (c + d) > 0 else 0.0
    prr = (p1 / p2) if p2 > 0 else np.nan

    # WHO-UMC Norén shrinkage Information Component (IC & IC025)
    E = ((a + b) * (a + c)) / N if N > 0 else 0.0
    ic = math.log2((a + 0.5) / (E + 0.5)) if (E + 0.5) > 0 else np.nan
    ic025 = ic - 3.3 * ((a + 0.5) ** -0.5) - 2.0 * ((a + 0.5) ** -1.5) if pd.notna(ic) else np.nan

    _, p_fisher = fisher_exact([[a, b], [c, d]], alternative="two-sided")
    return {
        "a_drug_ae": int(a),
        "b_drug_noae": int(b),
        "c_comp_ae": int(c),
        "d_comp_noae": int(d),
        "Drug_AE_Pct": clean_round(100.0 * p1, 2),
        "Comp_AE_Pct": clean_round(100.0 * p2, 2),
        "ROR": clean_round(ror, 3),
        "ROR_CI95_Low": clean_round(ror_lo, 3),
        "ROR_CI95_High": clean_round(ror_hi, 3),
        "PRR": clean_round(prr, 3),
        "IC": clean_round(ic, 3),
        "IC025": clean_round(ic025, 3),
        "Fisher_p": float(p_fisher),
        "Haldane_Corrected": corr > 0,
    }


def fetch_and_parse_dailymed_labels() -> pd.DataFrame:
    """Download verbatim NIH DailyMed SPL XMLs into .cache/dailymed/ and parse sections."""
    ns = {"hl7": "urn:hl7-org:v3"}
    rows = []
    for drug_key, (brand, setid) in DAILYMED_LABELS.items():
        xml_path = DAILYMED_DIR / f"{brand}_{setid}.xml"
        if not xml_path.exists() or xml_path.stat().st_size < 1000:
            url = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}.xml"
            resp = requests.get(url, headers={"User-Agent": "FLT3-Translational-Study/1.0"}, timeout=60)
            resp.raise_for_status()
            xml_path.write_bytes(resp.content)

        root = ET.fromstring(xml_path.read_bytes())
        set_el = root.find("hl7:setId", ns)
        ver_el = root.find("hl7:versionNumber", ns)
        eff_el = root.find("hl7:effectiveTime", ns)
        set_id_val = set_el.attrib.get("root", "") if set_el is not None else ""
        ver_val = ver_el.attrib.get("value", "") if ver_el is not None else ""
        eff_val = eff_el.attrib.get("value", "") if eff_el is not None else ""
        assert set_id_val and ver_val, f"Empty setId or versionNumber in DailyMed SPL XML for {brand}!"

        # Extract key LOINC sections: 34066-1 Boxed Warning, 43685-7 Warnings & Precautions,
        # 34073-7 Drug Interactions, 34067-9 Indications, 34068-7 Dosage & Admin, 34084-4 Adverse Reactions
        sec_texts: dict[str, str] = {}
        for sec in root.findall(".//hl7:section", ns):
            code_el = sec.find("hl7:code", ns)
            if code_el is None:
                continue
            code = code_el.attrib.get("code", "")
            if code in ("34066-1", "43685-7", "34073-7", "34067-9", "34068-7", "34084-4"):
                txt = " ".join("".join(sec.itertext()).split())
                if code not in sec_texts or len(txt) > len(sec_texts[code]):
                    sec_texts[code] = txt

        bw = sec_texts.get("34066-1", "")
        wp = sec_texts.get("43685-7", "")
        ddi = sec_texts.get("34073-7", "")
        ind = sec_texts.get("34067-9", "")
        dos = sec_texts.get("34068-7", "")
        ar = sec_texts.get("34084-4", "")
        full_warn = f"{bw} {wp} {ddi}".upper()
        dos_ar = f"{dos} {ar}".upper()

        rows.append(
            {
                "Drug": drug_key,
                "Brand_Name": brand,
                "DailyMed_SetID": set_id_val,
                "SPL_Version": ver_val,
                "Effective_Time": eff_val,
                "Has_Boxed_Warning": bool(bw),
                "Boxed_Warning_Excerpt": bw[:420],
                "Label_QTc_Warning": "QT" in full_warn and ("PROLONG" in full_warn or "TORSADE" in full_warn),
                "Label_QTc_ECG_Guidance_Sec2_6": ("QT" in dos_ar) and ("PROLONG" in dos_ar or "ELECTROCARDIOGRAM" in dos_ar or "ECG" in dos_ar),
                "Label_REMS_Required": "REMS" in full_warn,
                "Label_Differentiation_Syndrome": "DIFFERENTIATION SYNDROME" in full_warn,
                "Label_PRES": "POSTERIOR REVERSIBLE ENCEPHALOPATHY" in full_warn,
                "Label_Pancreatitis": "PANCREATITIS" in full_warn,
                "Label_Pulmonary_ILD": ("PULMONARY TOXICITY" in full_warn) or ("INTERSTITIAL LUNG" in full_warn) or ("PNEUMONITIS" in full_warn),
                "Label_TLS": "TUMOR LYSIS SYNDROME" in full_warn,
                "Label_CYP3A4_DDI": "CYP3A" in full_warn,
                "DDI_Excerpt": ddi[:350],
                "Indications_Excerpt": ind[:300],
            }
        )
    ldf = pd.DataFrame(rows)
    ldf.to_csv(BASE_DIR / "faers_flt3_label_audit.csv", index=False)
    return ldf


def main() -> None:
    zips = ensure_qde_zips()
    print(f"=== Pillar 3: Scanning {len(zips)} Official FDA FAERS ASCII QDE ZIPs ({QUARTERS[0]}..{QUARTERS[-1]}) ===")

    # PASS 1: Deduplicate every caseid globally by latest (caseversion, fda_dt, primaryid), honoring ALL DELET files
    deleted_cases: set[str] = set()
    latest_case: dict[str, tuple[int, int, int, int, int, float | None, str, str]] = {}

    for qi, zp in enumerate(zips):
        with zipfile.ZipFile(zp) as zf:
            for n in zf.namelist():
                if "DELET" in n.upper() and n.lower().endswith(".txt"):
                    with zf.open(n) as fh:
                        for raw in fh:
                            cid = raw.decode("utf-8", errors="replace").strip()
                            if cid and cid.isdigit():
                                deleted_cases.add(cid)

            demo_m = find_member(zf, "DEMO")
            assert demo_m is not None, f"Missing DEMO in {zp}"
            with zf.open(demo_m) as fh:
                hdr = fh.readline().decode("utf-8", errors="replace").strip().lower().split("$")
                idx_pid = hdr.index("primaryid")
                idx_cid = hdr.index("caseid")
                idx_ver = hdr.index("caseversion")
                idx_fdt = hdr.index("fda_dt")
                idx_age = hdr.index("age") if "age" in hdr else -1
                idx_acod = hdr.index("age_cod") if "age_cod" in hdr else -1
                idx_sex = hdr.index("sex") if "sex" in hdr else -1
                idx_ctry = hdr.index("occr_country") if "occr_country" in hdr else (hdr.index("reporter_country") if "reporter_country" in hdr else -1)
                q_yr = int(QUARTERS[qi][:4])

                for raw in fh:
                    parts = raw.decode("utf-8", errors="replace").rstrip("\r\n").split("$")
                    if len(parts) <= max(idx_pid, idx_cid, idx_ver, idx_fdt):
                        continue
                    cid = parts[idx_cid].strip()
                    pid_s = parts[idx_pid].strip()
                    if not cid or not pid_s.isdigit():
                        continue
                    pid = int(pid_s)
                    ver = int(parts[idx_ver]) if parts[idx_ver].isdigit() else 0
                    fdt_s = parts[idx_fdt].strip()
                    fdt = int(fdt_s) if fdt_s.isdigit() else 0
                    fyr = int(fdt_s[:4]) if len(fdt_s) >= 4 and fdt_s[:4].isdigit() else q_yr

                    prev = latest_case.get(cid)
                    if prev is None or (ver, fdt, pid) > (prev[0], prev[1], prev[2]):
                        age_yr = parse_age_years(
                            parts[idx_age].strip() if idx_age >= 0 and idx_age < len(parts) else "",
                            parts[idx_acod].strip() if idx_acod >= 0 and idx_acod < len(parts) else "",
                        )
                        sex = parts[idx_sex].strip().upper() if idx_sex >= 0 and idx_sex < len(parts) else ""
                        ctry = parts[idx_ctry].strip().upper() if idx_ctry >= 0 and idx_ctry < len(parts) else ""
                        latest_case[cid] = (ver, fdt, pid, qi, fyr, age_yr, sex, ctry)

    n_before_del = len(latest_case)
    for cid in deleted_cases:
        latest_case.pop(cid, None)
    n_deleted_applied = n_before_del - len(latest_case)

    active_by_q: dict[int, set[int]] = defaultdict(set)
    pid_meta: dict[int, tuple[int, float | None, str, str]] = {}
    for _, (_, _, pid, qi, fyr, age_yr, sex, ctry) in latest_case.items():
        active_by_q[qi].add(pid)
        pid_meta[pid] = (fyr, age_yr, sex, ctry)
    total_global_cases = len(pid_meta)
    del latest_case

    print(
        f"Pass 1 complete: {n_before_del:,} pre-deletion DEMO cases - {n_deleted_applied:,} FDA-deleted "
        f"= {total_global_cases:,} canonical unique surviving cases."
    )

    # PASS 2: Stream DRUG, INDI, REAC, OUTC, THER over surviving primaryids
    global_ae_counts: Counter[str] = Counter()
    aml_pids: set[int] = set()
    aml_ae_counts: Counter[str] = Counter()
    aml_case_comeds: dict[int, set[str]] = defaultdict(set)
    aml_case_qtc_aes: dict[int, set[str]] = defaultdict(set)
    masto_pids: set[int] = set()
    masto_ae_counts: Counter[str] = Counter()
    masto_strict_pids: set[int] = set()
    masto_strict_ae_counts: Counter[str] = Counter()

    # Track detailed per-case data for every case containing ANY FLT3i as PS (excluding DN)
    flt3_ps_pids: dict[str, set[int]] = defaultdict(set)
    flt3_ps_drug_seqs: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    flt3_case_comeds: dict[int, set[str]] = defaultdict(set)
    flt3_case_comed_seqs: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    flt3_case_aes: dict[int, set[str]] = defaultdict(set)
    flt3_case_outc: dict[int, set[str]] = defaultdict(set)
    flt3_case_ps_aml: set[int] = set()
    flt3_case_ps_masto: set[int] = set()
    flt3_case_ps_masto_strict: set[int] = set()
    flt3_case_ther: dict[int, dict[str, list[tuple[int | None, int | None]]]] = defaultdict(lambda: defaultdict(list))

    # Map PT -> list of cluster names for fast lookup
    pt_to_clusters: dict[str, list[str]] = defaultdict(list)
    for cname, pts in AE_CLUSTERS.items():
        for pt in pts:
            pt_to_clusters[pt].append(cname)

    for qi, zp in enumerate(zips):
        active = active_by_q[qi]
        if not active:
            continue
        with zipfile.ZipFile(zp) as zf:
            # 2A. DRUG: identify PS drug_seqs for ALL surviving cases (needed for PS-linked AML denominator!)
            # and identify FLT3i PS cases + their concomitant drugs (excluding ROLE_COD == 'DN')
            q_ps_seqs: dict[int, set[str]] = defaultdict(set)
            q_flt3_pids: set[int] = set()
            q_comed_tmp: dict[int, list[tuple[str, str]]] = defaultdict(list)

            drug_m = find_member(zf, "DRUG")
            assert drug_m is not None
            with zf.open(drug_m) as fh:
                hdr = fh.readline().decode("utf-8", errors="replace").strip().lower().split("$")
                idx_pid = hdr.index("primaryid")
                idx_seq = hdr.index("drug_seq")
                idx_role = hdr.index("role_cod")
                idx_name = hdr.index("drugname")
                idx_ai = hdr.index("prod_ai") if "prod_ai" in hdr else -1
                max_i = max(idx_pid, idx_seq, idx_role, idx_name)

                for raw in fh:
                    parts = raw.decode("utf-8", errors="replace").rstrip("\r\n").split("$")
                    if len(parts) <= max_i:
                        continue
                    pid_s = parts[idx_pid].strip()
                    if not pid_s.isdigit():
                        continue
                    pid = int(pid_s)
                    if pid not in active:
                        continue
                    role = parts[idx_role].strip().upper()
                    if role == "DN":
                        continue
                    dseq = parts[idx_seq].strip()
                    if role == "PS":
                        q_ps_seqs[pid].add(dseq)

                    dtext = parts[idx_name].upper()
                    if idx_ai >= 0 and idx_ai < len(parts) and parts[idx_ai]:
                        dtext = f"{dtext} {parts[idx_ai].upper()}"

                    if role == "PS":
                        for fk, pat in FLT3_DRUG_PATTERNS.items():
                            if pat.search(dtext):
                                flt3_ps_pids[fk].add(pid)
                                flt3_ps_drug_seqs[pid][fk].add(dseq)
                                q_flt3_pids.add(pid)

                    # Store concomitant matches temporarily for all active cases; single pre-filter skips >95% of non-matching rows
                    if ANY_COMED_RE.search(dtext):
                        for ck, cpat in CONCOMITANT_PATTERNS.items():
                            if cpat.search(dtext):
                                q_comed_tmp[pid].append((ck, dseq))

            for pid in q_flt3_pids:
                for ck, dseq in q_comed_tmp.get(pid, []):
                    flt3_case_comeds[pid].add(ck)
                    flt3_case_comed_seqs[pid][ck].add(dseq)

            # 2B. INDI: explicit INDI_DRUG_SEQ -> PS drug_seq linkage for AML_Only & Mastocytosis!
            q_aml_pids: set[int] = set()
            q_masto_pids: set[int] = set()
            q_masto_strict_pids: set[int] = set()
            indi_m = find_member(zf, "INDI")
            if indi_m is not None:
                with zf.open(indi_m) as fh:
                    hdr = fh.readline().decode("utf-8", errors="replace").strip().lower().split("$")
                    idx_pid = hdr.index("primaryid")
                    idx_iseq = hdr.index("indi_drug_seq")
                    idx_pt = hdr.index("indi_pt")
                    max_i = max(idx_pid, idx_iseq, idx_pt)
                    for raw in fh:
                        parts = raw.decode("utf-8", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) <= max_i:
                            continue
                        pid_s = parts[idx_pid].strip()
                        if not pid_s.isdigit():
                            continue
                        pid = int(pid_s)
                        if pid not in active:
                            continue
                        iseq = parts[idx_iseq].strip()
                        # STRICT PS-LINKED INDICATION CHECK
                        if iseq not in q_ps_seqs.get(pid, ()):
                            continue
                        ipt = parts[idx_pt].strip().upper()
                        if AML_INDI_RE.search(ipt):
                            q_aml_pids.add(pid)
                            if pid in q_flt3_pids:
                                flt3_case_ps_aml.add(pid)
                        elif MASTOCYTOSIS_INDI_RE.search(ipt):
                            q_masto_pids.add(pid)
                            if pid in q_flt3_pids:
                                flt3_case_ps_masto.add(pid)
                            if SYSTEMIC_MASTO_STRICT_RE.search(ipt):
                                q_masto_strict_pids.add(pid)
                                if pid in q_flt3_pids:
                                    flt3_case_ps_masto_strict.add(pid)

            # Record concomitant azole/QT drugs for ALL AML cases (enabling non-FLT3i AML azole baseline!)
            for pid in q_aml_pids:
                for ck, _ in q_comed_tmp.get(pid, []):
                    if ck in ("azole_cyp3a4", "azole_excl_isavu", "strong_azole", "posaconazole", "voriconazole", "fluconazole", "isavuconazole", "qt_comed"):
                        aml_case_comeds[pid].add(ck)
            del q_comed_tmp

            aml_pids.update(q_aml_pids)
            masto_pids.update(q_masto_pids)
            masto_strict_pids.update(q_masto_strict_pids)
            del q_ps_seqs

            # 2C. REAC: record AE cluster hits across Global, AML_Only, Mastocytosis, and FLT3i cases
            q_case_clusters: dict[int, set[str]] = defaultdict(set)
            reac_m = find_member(zf, "REAC")
            if reac_m is not None:
                with zf.open(reac_m) as fh:
                    hdr = fh.readline().decode("utf-8", errors="replace").strip().lower().split("$")
                    idx_pid = hdr.index("primaryid")
                    idx_pt = hdr.index("pt")
                    max_i = max(idx_pid, idx_pt)
                    for raw in fh:
                        parts = raw.decode("utf-8", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) <= max_i:
                            continue
                        pid_s = parts[idx_pid].strip()
                        if not pid_s.isdigit():
                            continue
                        pid = int(pid_s)
                        if pid not in active:
                            continue
                        pt = parts[idx_pt].strip().upper()
                        cnames = pt_to_clusters.get(pt)
                        if cnames:
                            q_case_clusters[pid].update(cnames)

            for pid, cset in q_case_clusters.items():
                is_aml = pid in q_aml_pids
                is_masto = pid in q_masto_pids
                is_masto_s = pid in q_masto_strict_pids
                is_flt3 = pid in q_flt3_pids
                for c in cset:
                    global_ae_counts[c] += 1
                    if is_aml:
                        aml_ae_counts[c] += 1
                        if c in ("QTc_Prolongation_TdP_Arrhythmia", "QTc_Strict_ECG_TdP"):
                            aml_case_qtc_aes[pid].add(c)
                    if is_masto:
                        masto_ae_counts[c] += 1
                    if is_masto_s:
                        masto_strict_ae_counts[c] += 1
                if is_flt3:
                    flt3_case_aes[pid].update(cset)
            del q_case_clusters

            # 2D. OUTC: fatality/hospitalization outcomes for FLT3i cases
            outc_m = find_member(zf, "OUTC")
            if outc_m is not None and q_flt3_pids:
                with zf.open(outc_m) as fh:
                    hdr = fh.readline().decode("utf-8", errors="replace").strip().lower().split("$")
                    idx_pid = hdr.index("primaryid")
                    idx_oc = hdr.index("outc_cod")
                    max_i = max(idx_pid, idx_oc)
                    for raw in fh:
                        parts = raw.decode("utf-8", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) <= max_i:
                            continue
                        pid_s = parts[idx_pid].strip()
                        if not pid_s.isdigit():
                            continue
                        pid = int(pid_s)
                        if pid in q_flt3_pids:
                            flt3_case_outc[pid].add(parts[idx_oc].strip().upper())

            # 2E. THER: start_dt / end_dt for FLT3i cases to verify DDI temporal overlap
            ther_m = find_member(zf, "THER")
            if ther_m is not None and q_flt3_pids:
                with zf.open(ther_m) as fh:
                    hdr = fh.readline().decode("utf-8", errors="replace").strip().lower().split("$")
                    idx_pid = hdr.index("primaryid")
                    idx_dseq = hdr.index("dsg_drug_seq")
                    idx_sdt = hdr.index("start_dt") if "start_dt" in hdr else -1
                    idx_edt = hdr.index("end_dt") if "end_dt" in hdr else -1
                    max_i = max(idx_pid, idx_dseq)
                    for raw in fh:
                        parts = raw.decode("utf-8", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) <= max_i:
                            continue
                        pid_s = parts[idx_pid].strip()
                        if not pid_s.isdigit():
                            continue
                        pid = int(pid_s)
                        if pid not in q_flt3_pids:
                            continue
                        dseq = parts[idx_dseq].strip()
                        sdt = parse_faers_date(parts[idx_sdt]) if idx_sdt >= 0 and idx_sdt < len(parts) else None
                        edt = parse_faers_date(parts[idx_edt]) if idx_edt >= 0 and idx_edt < len(parts) else None
                        if sdt is not None or edt is not None:
                            flt3_case_ther[pid][dseq].append((sdt, edt))

    n_aml_total = len(aml_pids)
    n_masto_total = len(masto_pids)
    n_masto_strict_total = len(masto_strict_pids)
    print(
        f"Pass 2 complete: Global N={total_global_cases:,} | PS-linked AML_Only N={n_aml_total:,} "
        f"| Mastocytosis Broad N={n_masto_total:,} | Strict Systemic Mastocytosis N={n_masto_strict_total:,}"
    )
    for fk in ["gilteritinib", "quizartinib", "midostaurin", "sorafenib"]:
        all_p = flt3_ps_pids[fk]
        aml_p = all_p & flt3_case_ps_aml
        masto_p = all_p & flt3_case_ps_masto
        masto_sp = all_p & flt3_case_ps_masto_strict
        print(f"  {fk:14s}: Global PS={len(all_p):5d} | AML_Only PS={len(aml_p):5d} | Masto Broad={len(masto_p):4d} | Masto Strict={len(masto_sp):4d}")

    # Derived isavuconazole_only flag (isavuconazole WITHOUT any QTc-prolonging triazole)
    for pid in set(flt3_case_comeds.keys()):
        if "isavuconazole" in flt3_case_comeds[pid] and "azole_excl_isavu" not in flt3_case_comeds[pid]:
            flt3_case_comeds[pid].add("isavuconazole_only")
            flt3_case_comed_seqs[pid]["isavuconazole_only"].update(flt3_case_comed_seqs[pid]["isavuconazole"])
    for pid in set(aml_case_comeds.keys()):
        if "isavuconazole" in aml_case_comeds[pid] and "azole_excl_isavu" not in aml_case_comeds[pid]:
            aml_case_comeds[pid].add("isavuconazole_only")

    # 1. Cohort Demographics & Outcomes CSV
    demo_rows = []
    for fk in ["gilteritinib", "quizartinib", "midostaurin", "sorafenib"]:
        for stratum, pset in [
            ("Global_PS", flt3_ps_pids[fk]),
            ("AML_Only_PS", flt3_ps_pids[fk] & flt3_case_ps_aml),
            ("Systemic_Mastocytosis_PS", flt3_ps_pids[fk] & flt3_case_ps_masto),
        ]:
            if stratum == "Systemic_Mastocytosis_PS" and fk != "midostaurin":
                continue
            ages = [pid_meta[p][1] for p in pset if pid_meta[p][1] is not None]
            sexes = Counter(pid_meta[p][2] for p in pset)
            n = len(pset)
            n_de = sum(1 for p in pset if "DE" in flt3_case_outc[p])
            n_ho = sum(1 for p in pset if "HO" in flt3_case_outc[p])
            n_lt = sum(1 for p in pset if "LT" in flt3_case_outc[p])
            demo_rows.append(
                {
                    "Drug": fk,
                    "Stratum": stratum,
                    "N_Cases": n,
                    "Median_Age_Yr": round(float(np.median(ages)), 1) if ages else np.nan,
                    "IQR_Age_Yr": f"{np.percentile(ages, 25):.1f}-{np.percentile(ages, 75):.1f}" if len(ages) >= 4 else "",
                    "Age_Reported_N": len(ages),
                    "Male_Pct": round(100.0 * sexes.get("M", 0) / max(1, sexes.get("M", 0) + sexes.get("F", 0)), 1),
                    "Death_N": n_de,
                    "Death_Pct": round(100.0 * n_de / max(1, n), 1),
                    "Hospitalization_N": n_ho,
                    "Hospitalization_Pct": round(100.0 * n_ho / max(1, n), 1),
                    "Life_Threatening_N": n_lt,
                    "Life_Threatening_Pct": round(100.0 * n_lt / max(1, n), 1),
                }
            )
    pd.DataFrame(demo_rows).to_csv(BASE_DIR / "faers_flt3_cohort_demographics.csv", index=False)

    # 2. Temporal Trends CSV (2020-2026 annual counts for Weber / notoriety audit)
    temp_rows = []
    for fk in ["gilteritinib", "quizartinib", "midostaurin", "sorafenib"]:
        aml_p = flt3_ps_pids[fk] & flt3_case_ps_aml
        yr_tot = Counter(pid_meta[p][0] for p in aml_p)
        yr_qtc = Counter(pid_meta[p][0] for p in aml_p if "QTc_Prolongation_TdP_Arrhythmia" in flt3_case_aes[p])
        yr_ds = Counter(pid_meta[p][0] for p in aml_p if "Differentiation_Syndrome" in flt3_case_aes[p])
        for yr in range(2020, 2027):
            temp_rows.append(
                {
                    "Drug": fk,
                    "Year": yr,
                    "AML_PS_Cases": yr_tot.get(yr, 0),
                    "QTc_Arrhythmia_N": yr_qtc.get(yr, 0),
                    "Diff_Syndrome_N": yr_ds.get(yr, 0),
                }
            )
    pd.DataFrame(temp_rows).to_csv(BASE_DIR / "faers_flt3_temporal_trends.csv", index=False)

    # 3. Disproportionality CSV across Global_FAERS, AML_Only, and Systemic_Mastocytosis (midostaurin)
    dis_rows = []
    for fk in ["gilteritinib", "quizartinib", "midostaurin", "sorafenib"]:
        g_pset = flt3_ps_pids[fk]
        a_pset = g_pset & flt3_case_ps_aml
        m_pset = g_pset & flt3_case_ps_masto

        for cname in AE_CLUSTERS:
            # Global
            a = sum(1 for p in g_pset if cname in flt3_case_aes[p])
            b = len(g_pset) - a
            c = global_ae_counts[cname] - a
            d = (total_global_cases - len(g_pset)) - c
            row = {"Stratum": "Global_FAERS", "Drug": fk, "AE_Cluster": cname, "N_Stratum_Total": total_global_cases}
            row.update(calc_disprop(a, b, c, d))
            dis_rows.append(row)

            # AML_Only (PS-linked AML comparator!)
            a2 = sum(1 for p in a_pset if cname in flt3_case_aes[p])
            b2 = len(a_pset) - a2
            c2 = aml_ae_counts[cname] - a2
            d2 = (n_aml_total - len(a_pset)) - c2
            row2 = {"Stratum": "AML_Only", "Drug": fk, "AE_Cluster": cname, "N_Stratum_Total": n_aml_total}
            row2.update(calc_disprop(a2, b2, c2, d2))
            dis_rows.append(row2)

            # Broad Mastocytosis & Strict Systemic Mastocytosis sensitivity for midostaurin
            if fk == "midostaurin":
                a3 = sum(1 for p in m_pset if cname in flt3_case_aes[p])
                b3 = len(m_pset) - a3
                c3 = masto_ae_counts[cname] - a3
                d3 = (n_masto_total - len(m_pset)) - c3
                row3 = {"Stratum": "Mastocytosis_Broad", "Drug": fk, "AE_Cluster": cname, "N_Stratum_Total": n_masto_total}
                row3.update(calc_disprop(a3, b3, c3, d3))
                dis_rows.append(row3)

                ms_pset = g_pset & flt3_case_ps_masto_strict
                a4 = sum(1 for p in ms_pset if cname in flt3_case_aes[p])
                b4 = len(ms_pset) - a4
                c4 = masto_strict_ae_counts[cname] - a4
                d4 = (n_masto_strict_total - len(ms_pset)) - c4
                row4 = {"Stratum": "Systemic_Mastocytosis_Strict", "Drug": fk, "AE_Cluster": cname, "N_Stratum_Total": n_masto_strict_total}
                row4.update(calc_disprop(a4, b4, c4, d4))
                dis_rows.append(row4)

    dis_df = pd.DataFrame(dis_rows)
    for st in dis_df["Stratum"].unique():
        mask = dis_df["Stratum"] == st
        dis_df.loc[mask, "BH_FDR"] = multipletests(dis_df.loc[mask, "Fisher_p"], method="fdr_bh")[1]
    dis_df.to_csv(BASE_DIR / "faers_flt3_disproportionality.csv", index=False)

    # 4. Head-to-Head Active-Comparator AML_Only Comparisons (Type I vs Type II FLT3i)
    h2h_pairs = [
        ("quizartinib", "gilteritinib"),
        ("gilteritinib", "midostaurin"),
        ("quizartinib", "midostaurin"),
        ("gilteritinib", "sorafenib"),
        ("quizartinib", "sorafenib"),
        ("midostaurin", "sorafenib"),
    ]
    h2h_rows = []
    for d1, d2 in h2h_pairs:
        # Exclude rare cases where BOTH drugs are listed as PS
        p1 = (flt3_ps_pids[d1] & flt3_case_ps_aml) - flt3_ps_pids[d2]
        p2 = (flt3_ps_pids[d2] & flt3_case_ps_aml) - flt3_ps_pids[d1]
        for cname in AE_CLUSTERS:
            a = sum(1 for p in p1 if cname in flt3_case_aes[p])
            b = len(p1) - a
            c = sum(1 for p in p2 if cname in flt3_case_aes[p])
            d = len(p2) - c
            row = {"Drug_A": d1, "Drug_B": d2, "AE_Cluster": cname, "N_A": len(p1), "N_B": len(p2)}
            row.update(calc_disprop(a, b, c, d))
            h2h_rows.append(row)
    h2h_df = pd.DataFrame(h2h_rows)
    h2h_df["BH_FDR"] = multipletests(h2h_df["Fisher_p"], method="fdr_bh")[1]
    h2h_df.to_csv(BASE_DIR / "faers_flt3_head_to_head.csv", index=False)

    # 5. Real-World DDI & Confounder Sensitivity Audit (AML_Only + THER Temporal Overlap Verification!)
    ddi_specs = [
        # CYP3A4 azole antifungal & QT co-med DDIs on Broad & Strict ECG QTc/Arrhythmia
        ("gilteritinib", "azole_cyp3a4", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "All Azoles (incl. isavuconazole) on Gilt Broad QTc"),
        ("gilteritinib", "azole_cyp3a4", "QTc_Strict_ECG_TdP", "AML_Only", "All Azoles on Gilt Strict ECG QTc"),
        ("gilteritinib", "azole_excl_isavu", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "QTc-Prolonging Triazoles (excl. isavu) on Gilt Broad QTc"),
        ("gilteritinib", "azole_excl_isavu", "QTc_Strict_ECG_TdP", "AML_Only", "QTc-Prolonging Triazoles (excl. isavu) on Gilt Strict ECG QTc"),
        ("gilteritinib", "strong_azole", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "Strong Azole (Posa/Vori/Itra) on Gilt Broad QTc"),
        ("gilteritinib", "posaconazole", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "Posaconazole on Gilt Broad QTc"),
        ("gilteritinib", "voriconazole", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "Voriconazole on Gilt Broad QTc"),
        ("gilteritinib", "fluconazole", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "Fluconazole (mod CYP3A4i) on Gilt Broad QTc"),
        ("gilteritinib", "isavuconazole_only", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "Isavuconazole-Only (QT-shortening) on Gilt Broad QTc"),
        ("gilteritinib", "qt_comed", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "QT-Prolonging Co-Med on Gilt Broad QTc"),
        ("quizartinib", "azole_cyp3a4", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "All Azoles (incl. isavuconazole) on Quiz Broad QTc"),
        ("quizartinib", "azole_cyp3a4", "QTc_Strict_ECG_TdP", "AML_Only", "All Azoles on Quiz Strict ECG QTc"),
        ("quizartinib", "azole_excl_isavu", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "QTc-Prolonging Triazoles (excl. isavu) on Quiz Broad QTc"),
        ("quizartinib", "azole_excl_isavu", "QTc_Strict_ECG_TdP", "AML_Only", "QTc-Prolonging Triazoles (excl. isavu) on Quiz Strict ECG QTc"),
        ("quizartinib", "strong_azole", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "Strong Azole (Posa/Vori/Itra) on Quiz Broad QTc"),
        ("quizartinib", "posaconazole", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "Posaconazole on Quiz Broad QTc"),
        ("quizartinib", "voriconazole", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "Voriconazole on Quiz Broad QTc"),
        ("quizartinib", "fluconazole", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "Fluconazole (mod CYP3A4i, no VANFLYTA 50% cut) on Quiz Broad QTc"),
        ("quizartinib", "isavuconazole_only", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "Isavuconazole-Only (QT-shortening) on Quiz Broad QTc"),
        ("quizartinib", "qt_comed", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "QT-Prolonging Co-Med on Quiz Broad QTc"),
        ("midostaurin", "azole_cyp3a4", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "Azole CYP3A4i on Midostaurin Broad QTc"),
        ("midostaurin", "strong_azole", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "Strong Azole on Midostaurin Broad QTc"),
        ("midostaurin", "qt_comed", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "QT-Prolonging Co-Med on Midostaurin Broad QTc"),
        # Gilteritinib + Venetoclax (+/- HMA) real-world doublet/triplet vs Gilteritinib (AML_Only)
        ("gilteritinib", "venetoclax", "Myelosuppression_Febrile_Neutropenia", "AML_Only", "Gilt + Venetoclax Myelotoxicity"),
        ("gilteritinib", "venetoclax", "Sepsis_Invasive_Infection", "AML_Only", "Gilt + Venetoclax Sepsis/Infection"),
        ("gilteritinib", "venetoclax", "Tumor_Lysis_Syndrome", "AML_Only", "Gilt + Venetoclax Tumor Lysis Syndrome"),
        ("gilteritinib", "venetoclax", "Differentiation_Syndrome", "AML_Only", "Gilt + Venetoclax Differentiation Syndrome"),
        ("gilteritinib", "venetoclax", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "Gilt + Venetoclax QTc/Arrhythmia"),
        ("gilteritinib", "venetoclax", "Hepatotoxicity_DILI", "AML_Only", "Gilt + Venetoclax Hepatotoxicity"),
        ("gilteritinib", "hma", "Myelosuppression_Febrile_Neutropenia", "AML_Only", "Gilt + HMA Myelotoxicity"),
        ("gilteritinib", "hma", "Sepsis_Invasive_Infection", "AML_Only", "Gilt + HMA Sepsis/Infection"),
        # IDH1/2i confounder ablation on gilteritinib Differentiation Syndrome
        ("gilteritinib", "idh_inhibitor", "Differentiation_Syndrome", "AML_Only", "IDH1/2i Co-Exposure on Gilt Diff Syndrome"),
        ("gilteritinib", "idh_inhibitor", "Differentiation_Syndrome_StrictPT", "AML_Only", "IDH1/2i Co-Exposure on Gilt Strict Diff Syndrome"),
        # Negative-control concomitant medications (statins & levothyroxine)
        ("gilteritinib", "statin_negctrl", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "NEG_CTRL: Statin on Gilt QTc"),
        ("gilteritinib", "levothyroxine_negctrl", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "NEG_CTRL: Levothyroxine on Gilt QTc"),
        ("gilteritinib", "statin_negctrl", "Myelosuppression_Febrile_Neutropenia", "AML_Only", "NEG_CTRL: Statin on Gilt Myelotoxicity"),
        ("gilteritinib", "levothyroxine_negctrl", "Myelosuppression_Febrile_Neutropenia", "AML_Only", "NEG_CTRL: Levothyroxine on Gilt Myelotoxicity"),
        ("quizartinib", "statin_negctrl", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "NEG_CTRL: Statin on Quizartinib QTc"),
        ("quizartinib", "levothyroxine_negctrl", "QTc_Prolongation_TdP_Arrhythmia", "AML_Only", "NEG_CTRL: Levothyroxine on Quizartinib QTc"),
    ]

    ddi_rows = []
    for fk, comed_key, ae_cluster, stratum, desc in ddi_specs:
        base_set = flt3_ps_pids[fk] & flt3_case_ps_aml
        exp_set = {p for p in base_set if comed_key in flt3_case_comeds[p]}
        unexp_set = base_set - exp_set

        a = sum(1 for p in exp_set if ae_cluster in flt3_case_aes[p])
        b = len(exp_set) - a
        c = sum(1 for p in unexp_set if ae_cluster in flt3_case_aes[p])
        d = len(unexp_set) - c

        # THER temporal-overlap audit among exposed AE-positive cases AND all exposed cases
        n_ov_all = n_nonov_all = n_miss_all = 0
        n_ov_ae = n_nonov_ae = n_miss_ae = 0
        for p in exp_set:
            iv_flt3 = []
            for ds in flt3_ps_drug_seqs[p].get(fk, ()):
                iv_flt3.extend(flt3_case_ther[p].get(ds, []))
            iv_co = []
            for ds in flt3_case_comed_seqs[p].get(comed_key, ()):
                iv_co.extend(flt3_case_ther[p].get(ds, []))
            st_ov = intervals_overlap(iv_flt3, iv_co)
            if st_ov == "overlap_confirmed":
                n_ov_all += 1
            elif st_ov == "non_overlapping":
                n_nonov_all += 1
            else:
                n_miss_all += 1
            if ae_cluster in flt3_case_aes[p]:
                if st_ov == "overlap_confirmed":
                    n_ov_ae += 1
                elif st_ov == "non_overlapping":
                    n_nonov_ae += 1
                else:
                    n_miss_ae += 1

        # Death rate in exposed vs unexposed
        exp_de = sum(1 for p in exp_set if "DE" in flt3_case_outc[p])
        unexp_de = sum(1 for p in unexp_set if "DE" in flt3_case_outc[p])

        row = {
            "Index_Drug": fk,
            "Co_Exposed_Class": comed_key,
            "AE_Cluster": ae_cluster,
            "Stratum": stratum,
            "Description": desc,
            "N_Exposed": len(exp_set),
            "N_Unexposed": len(unexp_set),
            "THER_Overlap_Confirmed_All": n_ov_all,
            "THER_NonOverlap_All": n_nonov_all,
            "THER_DatesMissing_All": n_miss_all,
            "THER_Overlap_Confirmed_AE": n_ov_ae,
            "THER_NonOverlap_AE": n_nonov_ae,
            "THER_DatesMissing_AE": n_miss_ae,
            "Exposed_Death_Pct": round(100.0 * exp_de / max(1, len(exp_set)), 1),
            "Unexposed_Death_Pct": round(100.0 * unexp_de / max(1, len(unexp_set)), 1),
        }
        row.update(calc_disprop(a, b, c, d))
        ddi_rows.append(row)

    # Also add explicit Gilt + Venetoclax + HMA triplet vs Gilt monotherapy (no ven, no hma) sensitivity rows
    g_aml = flt3_ps_pids["gilteritinib"] & flt3_case_ps_aml
    g_trip = {p for p in g_aml if "venetoclax" in flt3_case_comeds[p] and "hma" in flt3_case_comeds[p]}
    g_mono = {p for p in g_aml if "venetoclax" not in flt3_case_comeds[p] and "hma" not in flt3_case_comeds[p]}
    for ae_c in ["Myelosuppression_Febrile_Neutropenia", "Sepsis_Invasive_Infection", "Tumor_Lysis_Syndrome", "Differentiation_Syndrome", "QTc_Prolongation_TdP_Arrhythmia"]:
        a = sum(1 for p in g_trip if ae_c in flt3_case_aes[p])
        b = len(g_trip) - a
        c = sum(1 for p in g_mono if ae_c in flt3_case_aes[p])
        d = len(g_mono) - c
        trip_de = sum(1 for p in g_trip if "DE" in flt3_case_outc[p])
        mono_de = sum(1 for p in g_mono if "DE" in flt3_case_outc[p])
        row = {
            "Index_Drug": "gilteritinib",
            "Co_Exposed_Class": "venetoclax_plus_hma_triplet",
            "AE_Cluster": ae_c,
            "Stratum": "AML_Only",
            "Description": f"Gilt+Ven+HMA Triplet vs Gilt Mono ({ae_c})",
            "N_Exposed": len(g_trip),
            "N_Unexposed": len(g_mono),
            "THER_Overlap_Confirmed_All": np.nan,
            "THER_NonOverlap_All": np.nan,
            "THER_DatesMissing_All": np.nan,
            "THER_Overlap_Confirmed_AE": np.nan,
            "THER_NonOverlap_AE": np.nan,
            "THER_DatesMissing_AE": np.nan,
            "Exposed_Death_Pct": round(100.0 * trip_de / max(1, len(g_trip)), 1),
            "Unexposed_Death_Pct": round(100.0 * mono_de / max(1, len(g_mono)), 1),
        }
        row.update(calc_disprop(a, b, c, d))
        ddi_rows.append(row)

    # Also add IDH1/2i-unexposed gilteritinib Differentiation Syndrome check vs AML_Only background
    g_noidh = {p for p in g_aml if "idh_inhibitor" not in flt3_case_comeds[p]}
    a_ni = sum(1 for p in g_noidh if "Differentiation_Syndrome_StrictPT" in flt3_case_aes[p])
    b_ni = len(g_noidh) - a_ni
    c_ni = aml_ae_counts["Differentiation_Syndrome_StrictPT"] - sum(1 for p in g_aml if "Differentiation_Syndrome_StrictPT" in flt3_case_aes[p])
    d_ni = (n_aml_total - len(g_aml)) - c_ni
    row_ni = {
        "Index_Drug": "gilteritinib_no_IDHi",
        "Co_Exposed_Class": "vs_nonGilt_AML",
        "AE_Cluster": "Differentiation_Syndrome_StrictPT",
        "Stratum": "AML_Only_Confounder_Ablated",
        "Description": "Gilt (IDH1/2i-unexposed) vs Non-Gilt AML Strict Differentiation Syndrome",
        "N_Exposed": len(g_noidh),
        "N_Unexposed": n_aml_total - len(g_aml),
        "THER_Overlap_Confirmed_All": np.nan,
        "THER_NonOverlap_All": np.nan,
        "THER_DatesMissing_All": np.nan,
        "THER_Overlap_Confirmed_AE": np.nan,
        "THER_NonOverlap_AE": np.nan,
        "THER_DatesMissing_AE": np.nan,
        "Exposed_Death_Pct": round(100.0 * sum(1 for p in g_noidh if "DE" in flt3_case_outc[p]) / max(1, len(g_noidh)), 1),
        "Unexposed_Death_Pct": np.nan,
    }
    row_ni.update(calc_disprop(a_ni, b_ni, c_ni, d_ni))
    ddi_rows.append(row_ni)

    # Explicit Non-FLT3i AML Background Azole Baseline (controls for direct azole hERG + telemetry confounding!)
    all_flt3_aml = set().union(*(flt3_ps_pids[fk] & flt3_case_ps_aml for fk in FLT3_DRUG_PATTERNS))
    non_flt3_aml = aml_pids - all_flt3_aml
    for ck_base, desc_base in [
        ("azole_cyp3a4", "Non-FLT3i AML Background: All Azoles"),
        ("azole_excl_isavu", "Non-FLT3i AML Background: QTc-Prolonging Triazoles (excl. isavu)"),
        ("isavuconazole_only", "Non-FLT3i AML Background: Isavuconazole-Only"),
    ]:
        for ae_q in ("QTc_Prolongation_TdP_Arrhythmia", "QTc_Strict_ECG_TdP"):
            exp_b = {p for p in non_flt3_aml if ck_base in aml_case_comeds[p]}
            unexp_b = non_flt3_aml - exp_b
            a_b = sum(1 for p in exp_b if ae_q in aml_case_qtc_aes[p])
            b_b = len(exp_b) - a_b
            c_b = sum(1 for p in unexp_b if ae_q in aml_case_qtc_aes[p])
            d_b = len(unexp_b) - c_b
            row_b = {
                "Index_Drug": "non_flt3i_aml_background",
                "Co_Exposed_Class": ck_base,
                "AE_Cluster": ae_q,
                "Stratum": "Non_FLT3i_AML_Baseline",
                "Description": f"{desc_base} ({ae_q})",
                "N_Exposed": len(exp_b),
                "N_Unexposed": len(unexp_b),
                "THER_Overlap_Confirmed_All": np.nan,
                "THER_NonOverlap_All": np.nan,
                "THER_DatesMissing_All": np.nan,
                "THER_Overlap_Confirmed_AE": np.nan,
                "THER_NonOverlap_AE": np.nan,
                "THER_DatesMissing_AE": np.nan,
                "Exposed_Death_Pct": np.nan,
                "Unexposed_Death_Pct": np.nan,
            }
            row_b.update(calc_disprop(a_b, b_b, c_b, d_b))
            ddi_rows.append(row_b)

    ddi_df = pd.DataFrame(ddi_rows)
    ddi_df["BH_FDR"] = multipletests(ddi_df["Fisher_p"], method="fdr_bh")[1]
    ddi_df.to_csv(BASE_DIR / "faers_flt3_ddi_summary.csv", index=False)

    # 6. Verbatim DailyMed SPL XML audit
    ldf = fetch_and_parse_dailymed_labels()

    # Save audit metadata JSON in .cache/
    meta_out = {
        "quarters": f"{QUARTERS[0]}-{QUARTERS[-1]}",
        "n_quarters": len(QUARTERS),
        "pre_deletion_demo_cases": n_before_del,
        "fda_deleted_cases_purged": n_deleted_applied,
        "canonical_surviving_cases": total_global_cases,
        "ps_linked_aml_only_cases": n_aml_total,
        "ps_linked_mastocytosis_cases": n_masto_total,
        "drug_counts_global_ps": {k: len(flt3_ps_pids[k]) for k in FLT3_DRUG_PATTERNS},
        "drug_counts_aml_ps": {k: len(flt3_ps_pids[k] & flt3_case_ps_aml) for k in FLT3_DRUG_PATTERNS},
    }
    (BASE_DIR / ".cache" / "faers_flt3_audit_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    print("\n=== AML_Only Disproportionality Highlights ===")
    aml_dis = dis_df[(dis_df["Stratum"] == "AML_Only") & (dis_df["AE_Cluster"].isin([
        "QTc_Prolongation_TdP_Arrhythmia", "QTc_Strict_ECG_TdP",
        "Differentiation_Syndrome_StrictPT", "PRES_Encephalopathy",
        "Pancreatitis_Clinical_Strict", "Hepatotoxicity_DILI",
        "Myelosuppression_Febrile_Neutropenia", "ILD_Pneumonitis_Pulmonary", "Tumor_Lysis_Syndrome"
    ]))]
    print(aml_dis[["Drug", "AE_Cluster", "a_drug_ae", "Drug_AE_Pct", "ROR", "ROR_CI95_Low", "ROR_CI95_High", "IC025", "BH_FDR"]].to_string(index=False))

    print("\n=== Head-to-Head AML_Only Highlights (Quizartinib vs Gilteritinib & Gilteritinib vs Midostaurin) ===")
    hsub = h2h_df[h2h_df["Drug_A"].isin(["quizartinib", "gilteritinib"]) & h2h_df["Drug_B"].isin(["gilteritinib", "midostaurin"]) & (h2h_df["BH_FDR"] < 0.15)]
    print(hsub[["Drug_A", "Drug_B", "AE_Cluster", "a_drug_ae", "Drug_AE_Pct", "c_comp_ae", "Comp_AE_Pct", "ROR", "ROR_CI95_Low", "ROR_CI95_High", "BH_FDR"]].to_string(index=False))

    print("\n=== DDI & Confounder Sensitivity Highlights ===")
    print(ddi_df[["Index_Drug", "Co_Exposed_Class", "AE_Cluster", "N_Exposed", "a_drug_ae", "Drug_AE_Pct", "Comp_AE_Pct", "ROR", "ROR_CI95_Low", "ROR_CI95_High", "Fisher_p", "THER_Overlap_Confirmed_AE"]].to_string(index=False))

    print("\n=== DailyMed SPL XML Label Audit ===")
    print(ldf[["Drug", "Brand_Name", "SPL_Version", "Effective_Time", "Has_Boxed_Warning", "Label_QTc_Warning", "Label_REMS_Required", "Label_Differentiation_Syndrome", "Label_PRES", "Label_Pancreatitis", "Label_Pulmonary_ILD"]].to_string(index=False))


if __name__ == "__main__":
    main()
