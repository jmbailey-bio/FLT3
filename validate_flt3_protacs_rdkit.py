#!/usr/bin/env python3
"""Standalone 100% Offline RDKit Physicochemical, Stereochemical, hERG/QTc Risk,
and Negative-Control Validation Suite for Crystal-Anchored FLT3 PROTAC Degraders.

Validates:
  - 6 Clinical & Literature Reference Benchmarks (Gilteritinib C6F, Quizartinib P30,
    FF-10101 F6M, Midostaurin, Crenolanib, and Burslem-2018 Quizartinib-VHL PROTAC
    benchmark [PMID: 30427680]).
  - 6 Crystal-Anchored FLT3 PROTAC Hypotheses (FLT3-P1 through FLT3-P6) anchored to
    solvent-exposed exit vectors verified in 6JQR (C25 = 64.91 A^2), 4RT7 (C44 = 36.98 A^2),
    and 5X02 (C26 = 54.34 A^2), across both authentic C4-(S)-lenalidomide (CRBN) and
    Hyp(2S,4R)/tLeu(S) VH032 (VHL) E3-ligase recruiters.
  - 12 Automated RDKit Unit Tests including 6 Negative Controls explicitly rejecting
    C5/C7 lenalidomide regioisomers, wrong (R)-glutarimide epimers, inactive cis-Hyp
    VHL diastereomers, unassigned stereocenters, and invalid valences.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, FilterCatalog, Lipinski, QED, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

RDLogger.DisableLog("rdApp.*")

BASE_DIR = Path(__file__).resolve().parent

# Authentic C4-(S)-lenalidomide SMARTS (substituent strictly at C4 adjacent to isoindolinone CH2)
C4_LEN_SMARTS = Chem.MolFromSmarts("[#6;H2]1-[#7](-[#6;H1]2-[#6;H2]-[#6;H2]-[#6](=O)-[#7]-[#6]2=O)-[#6](=O)-c2cccc([!#1])c21")
GLUTARIMIDE_CHIRAL_SMARTS = Chem.MolFromSmarts("[#6;H1]1(-[#7]2-[#6;H2]-c3ccccc3-[#6]2=O)-[#6;H2]-[#6;H2]-[#6](=O)-[#7]-[#6]1=O")

# Authentic unmethylated (2S,4R)-VH032 core SMARTS (tLeu(S)-Hyp(2S,4R)-unmethylated benzylic [CH2] methylthiazolebenzylamide;
# PubChem CID 89702519 amine / CID 77232228 Ac-amide; strictly rejects benzylic-methylated Me-VH032 CID 122422951!)
VH032_CORE_SMARTS = Chem.MolFromSmarts("CC(C)(C)[CH]([NH]C=O)C(=O)N1C[CH](O)C[CH]1C(=O)[NH][CH2]c2ccc(-c3scnc3C)cc2")

# Warhead heteroaromatic core SMARTS for automated warhead-preservation validation (protac_matches_core == True)
WARHEAD_CORE_SMARTS: dict[str, Chem.Mol] = {
    "gilteritinib": Chem.MolFromSmarts("CCc1nc(C(N)=O)c(Nc2ccc(N3CCC(CC3)N4CCNCC4)c(OC)c2)nc1NC5CCOCC5"),
    "quizartinib": Chem.MolFromSmarts("CC(C)(C)c1onc(NC(=O)Nc2ccc(-c3cn4c(sc5cc(O)ccc45)n3)cc2)c1"),
    "ff10101_rev": Chem.MolFromSmarts("CCCNc1nc(Nc2ccc(C#N)cc2)ncc1C#CCCCNC(=O)[C@H](C)N(C)C=O"),
    "crenolanib": Chem.MolFromSmarts("CC1(COC1)COc2ccc3c(c2)ncn3-c4nc5c(cccc5N6CCC(N)CC6)cc4"),
}

# Basic aliphatic amine at pH 7.4 (protonatable non-amide, non-sulfonamide, non-aniline N -> key hERG pharmacophore)
BASIC_ALIPH_AMINE_SMARTS = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N-a);!$(N=C);!$(N#C)]")

COMPOUNDS: list[dict[str, Any]] = [
    # --- 6 Clinical & Literature Benchmarks ---
    {
        "ID": "REF-Gilt",
        "Name": "Gilteritinib (C6F, Type I)",
        "Class": "Clinical_Ref_TypeI",
        "PDB_Anchor": "6JQR",
        "E3_Ligase": "None",
        "Mutant_Coverage": "FLT3-ITD + D835 TKD (weak vs F691L)",
        "SMILES": "CCc1nc(C(N)=O)c(Nc2ccc(N3CCC(CC3)N4CCN(C)CC4)c(OC)c2)nc1NC5CCOCC5",
    },
    {
        "ID": "REF-Quiz",
        "Name": "Quizartinib (P30, Type II)",
        "Class": "Clinical_Ref_TypeII",
        "PDB_Anchor": "4RT7/4XUF",
        "E3_Ligase": "None",
        "Mutant_Coverage": "FLT3-ITD only (vulnerable to D835 & F691L)",
        "SMILES": "CC(C)(C)c1onc(NC(=O)Nc2ccc(cc2)c3cn4c(sc5cc(OCCN6CCOCC6)ccc45)n3)c1",
    },
    {
        "ID": "REF-FF10101",
        "Name": "FF-10101 (F6M, Covalent C695)",
        "Class": "Clinical_Ref_Covalent",
        "PDB_Anchor": "5X02",
        "E3_Ligase": "None",
        "Mutant_Coverage": "FLT3-ITD + D835 + F691L (irreversible C695)",
        "SMILES": "CCCNc1nc(Nc2ccc(cc2)C#N)ncc1C#CCCCNC(=O)[C@H](C)N(C)C(=O)/C=C/CN(C)C",
    },
    {
        "ID": "REF-Mido",
        "Name": "Midostaurin (RYDAPT, Multi-Kinase)",
        "Class": "Clinical_Ref_TypeI",
        "PDB_Anchor": "N/A",
        "E3_Ligase": "None",
        "Mutant_Coverage": "FLT3-ITD + D835 (broad multi-kinase)",
        "SMILES": "C[C@@]12[C@@H]([C@@H](C[C@@H](O1)N3C4=CC=CC=C4C5=C6C(=C7C8=CC=CC=C8N2C7=C53)CNC6=O)N(C)C(=O)C9=CC=CC=C9)OC",
    },
    {
        "ID": "REF-Creno",
        "Name": "Crenolanib (Type I)",
        "Class": "Clinical_Ref_TypeI",
        "PDB_Anchor": "N/A",
        "E3_Ligase": "None",
        "Mutant_Coverage": "FLT3-ITD + D835 (partial F691L tolerance)",
        "SMILES": "CC1(COC1)COC2=CC3=C(C=C2)N(C=N3)C4=NC5=C(C=CC=C5N6CCC(CC6)N)C=C4",
    },
    {
        "ID": "REF-Burslem18",
        "Name": "Quizartinib-PEG3-VH032 Ref (CID:135172387)",
        "Class": "Literature_PROTAC_Ref",
        "PDB_Anchor": "4RT7",
        "E3_Ligase": "VHL",
        "Warhead_Core": "quizartinib",
        "Mutant_Coverage": "FLT3-ITD (Type II VHL benchmark, PMID:30427680)",
        "SMILES": "CC1=C(SC=N1)C2=CC=C(C=C2)CNC(=O)[C@@H]3C[C@H](CN3C(=O)[C@H](C(C)(C)C)NC(=O)CCOCCOCCOC4=CC5=C(C=C4)N6C=C(N=C6S5)C7=CC=C(C=C7)NC(=O)NC8=NOC(=C8)C(C)(C)C)O",
    },
    # --- 6 Crystal-Anchored FLT3 PROTAC Hypotheses ---
    {
        "ID": "FLT3-P1",
        "Name": "Gilt-PEG2-C4Len (Type I CRBN)",
        "Class": "Novel_PROTAC_TypeI_CRBN",
        "PDB_Anchor": "6JQR (C25=64.9A^2)",
        "E3_Ligase": "CRBN",
        "Warhead_Core": "gilteritinib",
        "Mutant_Coverage": "FLT3-ITD + D835 TKD (catalytic turnover)",
        "SMILES": "CCc1nc(C(N)=O)c(Nc2ccc(N3CCC(N4CCN(C(=O)COCCOCC(=O)Nc5cccc6c5CN([C@H]5CCC(=O)NC5=O)C6=O)CC4)CC3)c(OC)c2)nc1NC1CCOCC1",
    },
    {
        "ID": "FLT3-P2",
        "Name": "Gilt-PipRigid-C4Len (Type I Oral-Like CRBN)",
        "Class": "Novel_PROTAC_TypeI_CRBN",
        "PDB_Anchor": "6JQR (C25=64.9A^2)",
        "E3_Ligase": "CRBN",
        "Warhead_Core": "gilteritinib",
        "Mutant_Coverage": "FLT3-ITD + D835 TKD (rigidified low-RotB)",
        "SMILES": "CCc1nc(C(N)=O)c(Nc2ccc(N3CCC(N4CCN(C(=O)C5CCN(CC(=O)Nc6cccc7c6CN([C@H]6CCC(=O)NC6=O)C7=O)CC5)CC4)CC3)c(OC)c2)nc1NC1CCOCC1",
    },
    {
        "ID": "FLT3-P3",
        "Name": "Gilt-PEG3-VH032 (Type I VHL)",
        "Class": "Novel_PROTAC_TypeI_VHL",
        "PDB_Anchor": "6JQR (C25=64.9A^2)",
        "E3_Ligase": "VHL",
        "Warhead_Core": "gilteritinib",
        "Mutant_Coverage": "FLT3-ITD + D835 TKD (bypasses CRBN-loss)",
        "SMILES": "CCc1nc(C(N)=O)c(Nc2ccc(N3CCC(N4CCN(C(=O)COCCOCCOCC(=O)N[C@H](C(=O)N5C[C@H](O)C[C@H]5C(=O)NCc5ccc(-c6scnc6C)cc5)C(C)(C)C)CC4)CC3)c(OC)c2)nc1NC1CCOCC1",
    },
    {
        "ID": "FLT3-P4",
        "Name": "Quiz-PEG2-C4Len (Type II CRBN)",
        "Class": "Novel_PROTAC_TypeII_CRBN",
        "PDB_Anchor": "4RT7 (C44=37.0A^2)",
        "E3_Ligase": "CRBN",
        "Warhead_Core": "quizartinib",
        "Mutant_Coverage": "FLT3-ITD (Type II CRBN comparator)",
        "SMILES": "CC(C)(C)c1onc(NC(=O)Nc2ccc(-c3cn4c(sc5cc(OCCOCC(=O)Nc6cccc7c6CN([C@H]6CCC(=O)NC6=O)C7=O)ccc45)n3)cc2)c1",
    },
    {
        "ID": "FLT3-P5",
        "Name": "FF10101-RevCore-PEG2-C4Len (CRBN)",
        "Class": "Novel_PROTAC_F691L_CRBN",
        "PDB_Anchor": "5X02 (C26=54.3A^2)",
        "E3_Ligase": "CRBN",
        "Warhead_Core": "ff10101_rev",
        "Mutant_Coverage": "Type I non-electrophilic (covalent C695 affinity trade-off)",
        "SMILES": "CCCNc1nc(Nc2ccc(C#N)cc2)ncc1C#CCCCNC(=O)[C@H](C)N(C)C(=O)CCOCCOCC(=O)Nc1cccc2c1CN([C@H]1CCC(=O)NC1=O)C2=O",
    },
    {
        "ID": "FLT3-P6",
        "Name": "Creno-PEG3-VH032 (Authentic 2,8-Quinoline VHL)",
        "Class": "Novel_PROTAC_TypeI_VHL",
        "PDB_Anchor": "Crenolanib 4-Aminopiperidine Exit",
        "E3_Ligase": "VHL",
        "Warhead_Core": "crenolanib",
        "Mutant_Coverage": "FLT3-ITD + D835 + F691L-tolerant (VHL)",
        "SMILES": "CC1(COC1)COc2ccc3c(c2)ncn3-c4nc5c(cccc5N6CCC(NC(=O)COCCOCCOCC(=O)N[C@H](C(=O)N7C[C@H](O)C[C@H]7C(=O)NCc7ccc(-c8scnc8C)cc7)C(C)(C)C)CC6)cc4",
    },
]


def verify_c4_s_lenalidomide(mol: Chem.Mol) -> tuple[bool, str]:
    if not mol.HasSubstructMatch(C4_LEN_SMARTS):
        return False, "Missing C4-substituted isoindolinone (CH2-adjacent) motif"
    # Verify exact CIP (S) on the glutarimide chiral carbon attached to isoindolinone N
    matches = mol.GetSubstructMatches(GLUTARIMIDE_CHIRAL_SMARTS)
    if not matches:
        return False, "Missing glutarimide-isoindolinone core"
    chiral_dict = dict(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    glut_c_idx = matches[0][0]
    cfg = chiral_dict.get(glut_c_idx, "MISSING")
    if cfg != "S":
        return False, f"Glutarimide stereocenter is {cfg}, expected (S)"
    return True, "Authentic C4-(S)-lenalidomide"


def verify_vh032_stereochem(mol: Chem.Mol) -> tuple[bool, str]:
    matches = mol.GetSubstructMatches(VH032_CORE_SMARTS)
    if not matches:
        return False, "Missing authentic unmethylated VH032 tLeu-Hyp-benzylamide core (rejects methylated Me-VH032)"
    chiral_dict = dict(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    m = matches[0]
    tLeu_cfg = chiral_dict.get(m[4], "MISSING")
    hyp4_cfg = chiral_dict.get(m[12], "MISSING")
    hyp2_cfg = chiral_dict.get(m[15], "MISSING")
    if (tLeu_cfg, hyp4_cfg, hyp2_cfg) != ("S", "R", "S"):
        return False, f"VH032 stereocenters are tLeu({tLeu_cfg})/Hyp4({hyp4_cfg})/Hyp2({hyp2_cfg}), expected (S, R, S)"
    return True, "Authentic unmethylated VH032 tLeu(S)/Hyp(2S,4R)"


def verify_warhead_core(mol: Chem.Mol, core_key: str) -> tuple[bool, str]:
    if not core_key:
        return True, "N/A (Reference)"
    patt = WARHEAD_CORE_SMARTS[core_key]
    ok = mol.HasSubstructMatch(patt, useChirality=True)
    return ok, (f"Matches parent {core_key} core" if ok else f"FAIL: does not match parent {core_key} heteroaromatic core")


def herg_qtc_risk_tier(clogp: float, basic_n: int, tpsa: float, mw: float) -> tuple[str, float]:
    """Strictly monotonic empirical physicochemical hERG alert index (NOT a validated clinical
    probability or patch-clamp IC50; encodes classic Waring/Jamieson/Aronov risk drivers):
      score = 2.0 * basic_aliphatic_N + 0.6 * max(0, cLogP - 3.0) + (0.8 if TPSA < 110 else 0.0)
    Tiers map strictly monotonically to score cutoffs (zero score-vs-tier inversions):
      Low (< 1.25), Moderate (1.25 to < 3.50), High (>= 3.50).
    """
    score_raw = (
        2.0 * basic_n
        + max(0.0, clogp - 3.0) * 0.6
        + (0.8 if tpsa < 110.0 else 0.0)
    )
    score = round(max(0.0, score_raw), 2)
    if score >= 3.50:
        tier = "High"
    elif score >= 1.25:
        tier = "Moderate"
    else:
        tier = "Low"
    return tier, score


def run_unit_tests(df: pd.DataFrame) -> list[dict[str, Any]]:
    tests: list[dict[str, Any]] = []

    def rec(tid: str, desc: str, passed: bool, detail: str) -> None:
        tests.append({"Test_ID": tid, "Description": desc, "Passed": passed, "Detail": detail})
        assert passed, f"RDKit Unit Test FAILED [{tid}]: {desc} -> {detail}"

    # T1: All 12 valid compounds sanitize cleanly
    rec("T1_Sanitization", "All 12 compounds parse, sanitize, and produce canonical SMILES/InChIKey", len(df) == 12 and df["Canonical_SMILES"].notna().all(), f"n={len(df)}")

    # T2: Zero unassigned stereocenters across all 12 compounds
    unass = int(df["Unassigned_Stereocenters"].sum())
    rec("T2_Zero_Unassigned_Stereo", "Zero unassigned chiral centers across all 12 compounds", unass == 0, f"unassigned_total={unass}")

    # T3: Authentic C4-(S)-lenalidomide on all CRBN PROTACs
    crbn_df = df[df["E3_Ligase"] == "CRBN"]
    crbn_ok = all(crbn_df["E3_Stereo_Check"].str.startswith("Authentic C4-(S)"))
    rec("T3_Authentic_C4_S_Lenalidomide", "All CRBN PROTACs carry authentic C4-(S)-lenalidomide (CH2-adjacent)", crbn_ok and len(crbn_df) == 4, f"n_crbn={len(crbn_df)}")

    # T4: Authentic unmethylated Hyp(2S,4R)/tLeu(S) VH032 on all VHL PROTACs
    vhl_df = df[df["E3_Ligase"] == "VHL"]
    vhl_ok = all(vhl_df["E3_Stereo_Check"].str.startswith("Authentic unmethylated VH032"))
    rec("T4_Authentic_VH032_Stereo", "All VHL PROTACs carry authentic unmethylated Hyp(2S,4R)/tLeu(S) VH032", vhl_ok and len(vhl_df) == 3, f"n_vhl={len(vhl_df)}")

    # T4b: Warhead core preservation & exact primary-source identity checks (REF-Burslem18 CID 135172387 & FLT3-P6 crenolanib CID 10366136)
    protac_df = df[df["E3_Ligase"].isin(["CRBN", "VHL"])]
    cores_ok = bool(protac_df["Warhead_Core_Match"].all())
    burslem_ik = str(df.loc[df["ID"] == "REF-Burslem18", "InChIKey"].iloc[0])
    creno_ik = str(df.loc[df["ID"] == "REF-Creno", "InChIKey"].iloc[0])
    rec(
        "T4b_Warhead_Core_and_PubChem_Parity",
        "All 7 PROTACs preserve authentic parent warhead core; REF-Burslem18 matches CID 135172387 & REF-Creno matches CID 10366136",
        cores_ok and burslem_ik == "IKJBYQODYFQASC-YKCITUTQSA-N" and creno_ik == "DYNHJHQFHQTFTP-UHFFFAOYSA-N",
        f"cores_ok={cores_ok}, burslem_ik={burslem_ik}, creno_ik={creno_ik}",
    )

    # T4c: Strict monotonicity of hERG empirical alert score vs risk tier (zero inversions!)
    low_s = df.loc[df["hERG_QTc_Risk_Tier"] == "Low", "hERG_QTc_Risk_Score"]
    mod_s = df.loc[df["hERG_QTc_Risk_Tier"] == "Moderate", "hERG_QTc_Risk_Score"]
    hi_s = df.loc[df["hERG_QTc_Risk_Tier"] == "High", "hERG_QTc_Risk_Score"]
    mono_ok = (low_s.max() < mod_s.min()) and (mod_s.max() < hi_s.min())
    rec(
        "T4c_Monotonic_hERG_Alert_Tiers",
        "Empirical hERG alert scores map strictly monotonically to Low < Moderate < High tiers (zero inversions)",
        bool(mono_ok),
        f"Low_max={low_s.max()}, Mod=[{mod_s.min()},{mod_s.max()}], High_min={hi_s.min()}",
    )

    # T5: Zero de novo PAINS alerts beyond FDA-approved gilteritinib's anil_di_alk_A(478) warhead;
    # FF-10101 Michael_acceptor_1 ablated in catalytic FLT3-P5
    nov = df[df["ID"].str.startswith("FLT3-P")]
    non_gilt_pains = int(nov[~nov["ID"].isin(["FLT3-P1", "FLT3-P2", "FLT3-P3"])]["PAINS_Alerts"].sum())
    gilt_pains_only_inherited = all(
        str(x) == "anil_di_alk_A(478)"
        for x in nov[nov["ID"].isin(["FLT3-P1", "FLT3-P2", "FLT3-P3"])]["PAINS_Details"]
    )
    ff_michael = "michael_acceptor" in str(df.loc[df["ID"] == "REF-FF10101", "Brenk_Details"].iloc[0]).lower()
    p5_michael = "michael_acceptor" in str(df.loc[df["ID"] == "FLT3-P5", "Brenk_Details"].iloc[0]).lower()
    rec(
        "T5_PAINS_and_Electrophile",
        "Zero de novo PAINS on FLT3-P1..P6 (P1-P3 inherit only FDA-approved gilteritinib anil_di_alk_A) & Michael_acceptor_1 ablated in FLT3-P5",
        non_gilt_pains == 0 and gilt_pains_only_inherited and ff_michael and not p5_michael,
        f"non_gilt_pains={non_gilt_pains}, gilt_inherited_only={gilt_pains_only_inherited}, ff_michael={ff_michael}, p5_michael={p5_michael}",
    )

    # T6: Exit-vector basic amine neutralization reduces basic N vs parent gilteritinib
    gilt_bn = int(df.loc[df["ID"] == "REF-Gilt", "Basic_Aliphatic_N"].iloc[0])
    p1_bn = int(df.loc[df["ID"] == "FLT3-P1", "Basic_Aliphatic_N"].iloc[0])
    p4_bn = int(df.loc[df["ID"] == "FLT3-P4", "Basic_Aliphatic_N"].iloc[0])
    p6_bn = int(df.loc[df["ID"] == "FLT3-P6", "Basic_Aliphatic_N"].iloc[0])
    rec("T6_Basic_Amine_Neutralization", "Exit-vector N-acylation reduces protonatable basic N in FLT3-P1/P4/P6 vs parents", p1_bn < gilt_bn and p4_bn == 0 and p6_bn == 0, f"Gilt={gilt_bn}, P1={p1_bn}, P4={p4_bn}, P6={p6_bn}")

    # T7 (NC1): Reject C5-lenalidomide regioisomer
    m_c5 = Chem.MolFromSmiles("O=C1CC[C@H](N2Cc3cc(NC(=O)C)ccc3C2=O)C(=O)N1")
    ok_c5, msg_c5 = verify_c4_s_lenalidomide(m_c5)
    rec("T7_NC1_Reject_C5_Lenalidomide", "Negative control: C5-lenalidomide regioisomer MUST be rejected", not ok_c5, msg_c5)

    # T8 (NC2): Reject C7-lenalidomide regioisomer (adjacent to C=O)
    m_c7 = Chem.MolFromSmiles("O=C1CC[C@H](N2Cc3cccc(NC(=O)C)c3C2=O)C(=O)N1")
    ok_c7, msg_c7 = verify_c4_s_lenalidomide(m_c7)
    rec("T8_NC2_Reject_C7_Lenalidomide", "Negative control: C7-lenalidomide regioisomer (carbonyl-adjacent) MUST be rejected", not ok_c7, msg_c7)

    # T9 (NC3): Reject wrong (R)-glutarimide lenalidomide epimer
    m_r = Chem.MolFromSmiles("O=C1CC[C@@H](N2Cc3c(NC(=O)C)cccc3C2=O)C(=O)N1")
    ok_r, msg_r = verify_c4_s_lenalidomide(m_r)
    rec("T9_NC3_Reject_R_Epimer_Len", "Negative control: inactive (R)-glutarimide lenalidomide epimer MUST be rejected", not ok_r, msg_r)

    # T10 (NC4): Reject inactive cis-Hyp(2S,4S) VHL diastereomer
    m_vhl_bad = Chem.MolFromSmiles("CC(=O)N[C@H](C(=O)N1C[C@@H](O)C[C@H]1C(=O)NCc1ccc(-c2scnc2C)cc1)C(C)(C)C")
    ok_vbad, msg_vbad = verify_vh032_stereochem(m_vhl_bad)
    rec("T10_NC4_Reject_cisHyp_VHL", "Negative control: inactive cis-Hyp(2S,4S) VHL diastereomer MUST be rejected", not ok_vbad, msg_vbad)

    # T10b (NC5): Reject benzylic-methylated (S)-Me-VH032 (PubChem CID 122422951) when requiring unmethylated VH032
    m_me_vh032 = Chem.MolFromSmiles("CC1=C(SC=N1)C2=CC=C(C=C2)[C@H](C)NC(=O)[C@@H]3C[C@H](CN3C(=O)[C@H](C(C)(C)C)NC(=O)C)O")
    ok_me_vh, msg_me_vh = verify_vh032_stereochem(m_me_vh032)
    rec("T10b_NC5_Reject_Methylated_VH032", "Negative control: benzylic-methylated Me-VH032 (CID 122422951) MUST be rejected by unmethylated VH032 check", not ok_me_vh, msg_me_vh)

    # T10c (NC6): Reject corrupted 2,4-quinazoline warhead substitution for crenolanib
    m_corrupt_p6 = Chem.MolFromSmiles("CC1(COC1)COc1ccc2c(c1)ncn2-c1nc2ccccc2c(N2CCC(NC(=O)C)CC2)n1")
    ok_cp6, msg_cp6 = verify_warhead_core(m_corrupt_p6, "crenolanib")
    rec("T10c_NC6_Reject_Corrupted_Warhead", "Negative control: corrupted 2,4-quinazoline isomer of crenolanib MUST be rejected", not ok_cp6, msg_cp6)

    # T11 (NC7): Reject racemic / unassigned stereocenter
    m_rac = Chem.MolFromSmiles("O=C1CCC(N2Cc3c(N)cccc3C2=O)C(=O)N1")
    cc_rac = Chem.FindMolChiralCenters(m_rac, includeUnassigned=True)
    has_unass = any(cfg == "?" for _, cfg in cc_rac)
    rec("T11_NC7_Reject_Unassigned_Stereo", "Negative control: racemic unassigned stereocenter MUST be flagged", has_unass, f"chiral={cc_rac}")

    # T12 (NC8): Reject invalid pentavalent carbon SMILES
    m_inv = Chem.MolFromSmiles("C(C)(C)(C)(C)C")
    rec("T12_NC8_Reject_Invalid_Valence", "Negative control: pentavalent carbon SMILES MUST return None", m_inv is None, f"mol={m_inv}")

    return tests


def main() -> None:
    pains_params = FilterCatalog.FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(pains_params)

    brenk_params = FilterCatalog.FilterCatalogParams()
    brenk_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    brenk_cat = FilterCatalog.FilterCatalog(brenk_params)

    rows: list[dict[str, Any]] = []
    for c in COMPOUNDS:
        mol = Chem.MolFromSmiles(c["SMILES"])
        assert mol is not None, f"Invalid SMILES for {c['ID']}"
        Chem.SanitizeMol(mol)
        can_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        inchikey = MolToInchiKey(mol)

        chiral = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
        n_defined = sum(1 for _, cfg in chiral if cfg in ("R", "S"))
        n_unassigned = sum(1 for _, cfg in chiral if cfg == "?")

        if c["E3_Ligase"] == "CRBN":
            ok_e3, msg_e3 = verify_c4_s_lenalidomide(mol)
            assert ok_e3, f"{c['ID']} failed CRBN stereo/regio check: {msg_e3}"
        elif c["E3_Ligase"] == "VHL":
            ok_e3, msg_e3 = verify_vh032_stereochem(mol)
            assert ok_e3, f"{c['ID']} failed VHL stereo check: {msg_e3}"
        else:
            msg_e3 = "N/A (Monovalent Inhibitor)"

        core_key = c.get("Warhead_Core", "")
        ok_core, msg_core = verify_warhead_core(mol, core_key)
        assert ok_core, f"{c['ID']} failed warhead core preservation: {msg_core}"

        mw_raw = float(Descriptors.MolWt(mol))
        clogp_raw = float(Crippen.MolLogP(mol))
        tpsa_raw = float(rdMolDescriptors.CalcTPSA(mol))
        mw = round(mw_raw, 2)
        clogp = round(clogp_raw, 2)
        tpsa = round(tpsa_raw, 2)
        hbd = int(Lipinski.NumHDonors(mol))
        hba = int(Lipinski.NumHAcceptors(mol))
        rotb = int(Lipinski.NumRotatableBonds(mol))
        arom_rings = int(rdMolDescriptors.CalcNumAromaticRings(mol))
        fsp3 = round(float(rdMolDescriptors.CalcFractionCSP3(mol)), 3)
        qed_val = round(float(QED.qed(mol)), 3)
        basic_n = len(mol.GetSubstructMatches(BASIC_ALIPH_AMINE_SMARTS))
        # AbbVie Multi-Parameter Score computed on unrounded cLogP
        abbvie_mps = round(abs(clogp_raw - 3.0) + arom_rings + rotb, 2)
        # bRo5 DeGoey oral PROTAC bounds: MW <= 1000, cLogP <= 7.5, HBD <= 6, TPSA <= 250, RotB <= 20
        bro5_viol = sum([mw_raw > 1000, clogp_raw > 7.5, hbd > 6, tpsa_raw > 250, rotb > 20])
        herg_tier, herg_score = herg_qtc_risk_tier(clogp_raw, basic_n, tpsa_raw, mw_raw)

        pains_hits = [m.GetDescription() for m in pains_cat.GetMatches(mol)]
        brenk_hits = [m.GetDescription() for m in brenk_cat.GetMatches(mol)]

        rows.append(
            {
                "ID": c["ID"],
                "Name": c["Name"],
                "Class": c["Class"],
                "PDB_Anchor": c["PDB_Anchor"],
                "E3_Ligase": c["E3_Ligase"],
                "Mutant_Coverage": c["Mutant_Coverage"],
                "Warhead_Core_Match": ok_core,
                "MW": mw,
                "cLogP": clogp,
                "TPSA": tpsa,
                "HBD": hbd,
                "HBA": hba,
                "RotBonds": rotb,
                "AromRings": arom_rings,
                "Fsp3": fsp3,
                "QED": qed_val,
                "Basic_Aliphatic_N": basic_n,
                "hERG_QTc_Risk_Score": herg_score,
                "hERG_QTc_Risk_Tier": herg_tier,
                "AbbVie_MPS": abbvie_mps,
                "bRo5_Violations": bro5_viol,
                "PAINS_Alerts": len(pains_hits),
                "PAINS_Details": ";".join(sorted(set(pains_hits))),
                "Brenk_Alerts": len(brenk_hits),
                "Brenk_Details": ";".join(sorted(set(brenk_hits))),
                "Defined_Stereocenters": n_defined,
                "Unassigned_Stereocenters": n_unassigned,
                "E3_Stereo_Check": msg_e3,
                "InChIKey": inchikey,
                "Canonical_SMILES": can_smi,
            }
        )

    df = pd.DataFrame(rows)
    tests = run_unit_tests(df)
    df.to_csv(BASE_DIR / "flt3_protac_candidates.csv", index=False)
    pd.DataFrame(tests).to_csv(BASE_DIR / "flt3_protac_unit_tests.csv", index=False)

    print(f"=== PILLAR 5: STANDALONE OFFLINE RDKIT FLT3 PROTAC VALIDATION COMPLETE ({len(tests)}/{len(tests)} TESTS PASSED) ===")
    print(
        df[
            [
                "ID", "E3_Ligase", "MW", "cLogP", "TPSA", "HBD", "RotBonds",
                "Basic_Aliphatic_N", "hERG_QTc_Risk_Score", "hERG_QTc_Risk_Tier",
                "bRo5_Violations", "PAINS_Alerts", "Brenk_Alerts", "Defined_Stereocenters", "E3_Stereo_Check",
            ]
        ].to_string(index=False)
    )
    print("\n--- Automated Unit Test & Negative-Control Suite ---")
    print(pd.DataFrame(tests).to_string(index=False))


if __name__ == "__main__":
    main()
