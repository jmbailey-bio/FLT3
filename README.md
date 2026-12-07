# KMT2A-Coupled Genetic Dependency, Multi-Cohort Transcriptomic Calibration, AML-Stratified Pharmacovigilance, and 3D Exit-Vector PROTAC Design for Human FLT3

[![Verified Reproducible](https://github.com/jmbailey-bio/FLT3/actions/workflows/verify.yml/badge.svg)](https://github.com/jmbailey-bio/FLT3/actions/workflows/verify.yml)

**Author:** Jacob M. Bailey (Independent Researcher) · ORCID: [0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772)  
**Target:** Human *FLT3* (`ENSG00000122025`, UniProt `P36888`)  
**Preprint:** [FLT3_Translational_Pharmacology_Preprint.pdf](FLT3_Translational_Pharmacology_Preprint.pdf) · [FLT3_Translational_Pharmacology_Preprint.md](FLT3_Translational_Pharmacology_Preprint.md)  
**Preprint DOI:** `[ZENODO_DOI_PLACEHOLDER]`  

## Key Quantitative Findings

1. **Functional Genomics (Broad DepMap `24Q4` & Open Targets `26.12`, `N = 1,178–1,361`):**
   - `100%` (`8/8` models; `6/6` unique donors) of hematologic *FLT3*-essential cell lines (`Chronos < −0.5`) harbor *KMT2A* rearrangements (*KMT2A::AFF1*, *KMT2A::MLLT3*, or *KMT2A::MLLT1*), whereas `0/27` (`0%`) non-*KMT2A* WT-*FLT3* AML/B-ALL models are essential.
   - *FLT3* mRNA expression tightly tracks dependency even in WT-*FLT3* *KMT2A*-rearranged leukemias (*ρ* = −0.8333, *p* = 0.0102), whereas solid-tumor hits (`SNU-1544`, `SMS-CTR`, `UACC-893`, `NCI-H2052`) are zero-expression artifacts (`0.00–0.06` log2[TPM+1]).
   - Identifies `HB11;19` (`ACH-001736`) OncoTree misannotation (`Model.csv` lists `ETV6-RUNX1` despite `KMT2A::MLLT1` + `FLT3 p.D835H`), establishes `MEN1` (*r* = 0.6980, *q* = `1.1 × 10⁻⁵`), `KMT2A` (*r* = 0.6362), and `IKZF1` (*r* = 0.5111) as top co-dependencies, and proves E3-ligase asymmetry (`CRBN +0.0725` dispensable vs `VHL −0.5402` essential, Wilcoxon *p* = 0.0078).
2. **Six-Cohort Human AML RNA-seq & Empirical Calibration (`GSE149049`, `GSE163930`, `GSE202229`, `GSE185519`, `GSE246783`, `GSE337051`):**
   - WT-*FLT3* `OCI-AML3` negative control yields `0` DEGs under quizartinib (`1,774` DEGs in `MV4-11`); menin co-inhibition (`MI-3454`) expands gilteritinib DEGs `28.2×` (`79 → 2,228`) in `MOLM-13` and `3.35×` (`172 → 577`) in primary adult *NUP98-HOXA9* PDX; bone-marrow stromal conditioned media reverses `MYC`/`PIM1`/`CCND2` collapse.
   - Empirical calibration of 5 local `CellGemma` runs confirms significant directional concordance for `gilteritinib` (`72.57%`, *p* = `1.7 × 10⁻⁶`) and `FLT3 PROTAC` (`62.39%`, *p* = 0.0124) while diagnosing a sign-inverted 24-gene heat-shock chaperone artifact (`37.40%`, *p* = 0.0066) in `FLT3 CRISPR KO`.
3. **27-Quarter FDA FAERS (`2020Q1–2026Q3`; `N = 9,779,939` Canonical Surviving Cases; `AML_Only N = 38,222`) & Verbatim 2024–2026 DailyMed SPL XMLs:**
   - Gilteritinib (`ROR = 8.25`) and quizartinib (`ROR = 7.86`) share ~8-fold strict ECG QTc/TdP disproportionality in AML (`quiz vs gilt ROR = 1.30`, *q* = 0.48), both exceeding midostaurin (`ROR = 2.65–3.45`).
   - Concomitant CYP3A4 azole antifungals amplify QTc/arrhythmia reporting **`12.29-fold`** on quizartinib (`30.77%` vs `3.49%`, *q* = `5.8 × 10⁻⁵`) and **`2.60-fold`** on gilteritinib (`8.88%` vs `3.62%`, *q* = `5.8 × 10⁻⁵`); statin (`ROR = 0.72`, *p* = 1.00) and levothyroxine (`0/22`, *p* = 0.62) negative controls are null.
   - Differentiation syndrome is gilteritinib-specific (`2.52%`, `ROR = 4.78`, persisting at `ROR = 4.71` after excluding `IDH1/2i` co-exposure); `gilteritinib + venetoclax + HMA` triplet (`n = 250`) raises febrile neutropenia/myelosuppression (`55.20%` vs `39.74%`, `ROR = 1.87`, *q* = `3.6 × 10⁻⁵`) without excess QTc, sepsis, or fatal reporting (`26.4%` vs `26.9%`).
4. **11-Structure 3D PDB Atlas (`UniProt P36888`) & True Space-Group Crystal-Lattice SASA:**
   - All `7/7` human FLT3 kinase crystal structures adopt a Modi–Dunbrack DFG-out backbone (`D1 = 15.39–18.07 Å`), while back-pocket distance cleanly separates Type I ATP-cleft scaffolds (`6JQR`, `5X02`, `6IL3`, `8XB1`; `Lig–L668 = 11.35–13.50 Å`) from Type II quizartinib (`4RT7`, `4XUF`; `Lig–E661 = 2.43–2.84 Å`).
   - True `gemmi` symmetry-mate lattice packing reveals `67.22 Å²` (`41.4%`) morpholine burial and `K706`/`K797` crystal masking in `4XUF` (`P 21 21 21`) vs `0.00 Å²` in `4RT7` (`P 32 2 1`), whereas `6JQR` exposes `353.68 Å²` (`C25 = 64.91 Å²`) beside four unmasked lysines (`K706`, `K709`, `K823`, `K614`; catalytic `K644` buried at `12.83 Å²`).
5. **Offline RDKit PROTAC Validation (`12/12` Unit Tests & `6/6` Negative Controls Passed):**
   - Six stereochemically verified FLT3 PROTAC hypotheses (`FLT3-P1`–`FLT3-P6`) demonstrate exit-vector amine neutralization to de-risk hERG/QTc liability, prioritizing `FLT3-P5` (`FF-10101` non-electrophilic C4-(*S*)-lenalidomide analog; `0` bRo5 violations, hERG proxy `0.00`) and `FLT3-P6` (crenolanib–VH032 VHL backup; hERG proxy `1.01`).

## Repository Layout & Reproducibility

| Script / Deliverable | Pillar / Purpose | Tracked CSV / Output Files |
|---|---|---|
| `depmap_flt3_analysis.py` | Pillar 1: DepMap `24Q4` + Open Targets `26.12` | `depmap_flt3_models_summary.csv`, `depmap_flt3_lineage_summary.csv`, `depmap_flt3_codependencies.csv`, `depmap_flt3_e3_asymmetry.csv`, `depmap_flt3_expression_correlation.csv`, `depmap_flt3_sgrna_audit.csv` |
| `geo_flt3_rnaseq_audit.py` | Pillar 2: 6-cohort GEO RNA-seq + CellGemma audit | `geo_flt3_cohort_metadata.csv`, `geo_flt3_rnaseq_summary.csv`, `cellgemma_flt3_token_qc.csv`, `cellgemma_flt3_concordance_audit.csv`, `cellgemma_flt3_predictions.json` |
| `faers_flt3_analysis.py` | Pillar 3: 27-quarter FAERS QDEs + DailyMed SPL XML | `faers_flt3_cohort_demographics.csv`, `faers_flt3_disproportionality.csv`, `faers_flt3_head_to_head.csv`, `faers_flt3_ddi_summary.csv`, `faers_flt3_temporal_trends.csv`, `faers_flt3_label_audit.csv` |
| `pdb_flt3_structure_sasa.py` | Pillar 4: 11-PDB structural & crystal-lattice SASA | `flt3_pdb_sasa_summary.csv`, `flt3_pdb_exit_vectors.csv`, `flt3_pdb_lysines.csv` |
| `validate_flt3_protacs_rdkit.py` | Pillar 5: Offline RDKit PROTACs + 12 unit tests | `flt3_protac_candidates.csv`, `flt3_protac_unit_tests.csv` |
| `make_flt3_figures.py` | 300-DPI Figures 1–5 (reads tracked CSVs only) | `figures/fig1_*.png` .. `figures/fig5_*.png` |
| `build_pdf.py` | Headless Chrome US Letter PDF compiler | `FLT3_Translational_Pharmacology_Preprint.pdf` |

All scripts use relative `Path(__file__).resolve().parent` paths and cache raw external downloads in `.cache/` for 100% offline re-execution.

## License

Manuscript and figures: **CC BY 4.0**. Analysis code: **MIT License**.
