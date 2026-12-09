# Functional Genomics, Transcriptomic Calibration, AML-Stratified Pharmacovigilance, and 3D Exit-Vector PROTAC Design for Human FLT3

Not yet passed internal AI review.

[![Source and artifact checks](https://github.com/jmbailey-bio/FLT3/actions/workflows/verify.yml/badge.svg)](https://github.com/jmbailey-bio/FLT3/actions/workflows/verify.yml)

**Author:** Jacob M. Bailey (Independent Researcher) · ORCID: [0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772)  
**Target:** Human *FLT3* (`ENSG00000122025`, UniProt `P36888`)  
**Preprint:** [FLT3_Translational_Pharmacology_Preprint.pdf](FLT3_Translational_Pharmacology_Preprint.pdf) · [FLT3_Translational_Pharmacology_Preprint.md](FLT3_Translational_Pharmacology_Preprint.md)  
**Preprint DOI:** [10.5281/zenodo.24934481](https://doi.org/10.5281/zenodo.24934481)  

## Key Quantitative Findings

1. **Functional Genomics (Broad DepMap `24Q4` & Open Targets `26.12`, `N = 1,178–1,361`):**
   - All `8/8` hematologic *FLT3*-essential cell lines (`6` unique donors; `Chronos < −0.5`) harbor *KMT2A* rearrangements (`0/27` strictly WT non-*KMT2A* AML/B-ALL models essential). Critically, `0/41` screened DepMap 24Q4 AML/B-ALL models represent non-*KMT2A* *NPM1*/*DNMT3A*/*FLT3*-ITD AML, highlighting severe cell-line representation bias.
   - Identifies `HB11;19` (`ACH-001736`) OncoTree misannotation (`KMT2A::MLLT1` + `FLT3 p.D835H`), establishes `MEN1` (*r* = 0.6980, *q* = `1.1 × 10⁻⁵`), `KMT2A` (*r* = 0.6362), and `IKZF1` (*r* = 0.5111) as top co-dependencies, documents E3-ligase asymmetry (`CRBN +0.0725` dispensable vs `VHL −0.5402` essential; Wilcoxon *p* = 0.0078 across 8 models, *p* = 0.0313 across 6 donors), and audits all `12` guide sequences across `10` Chronos-used reagents (`11/12` exons 3–12; `1/12` Humagne Set C partner in exon 15).
2. **Six-Cohort Full-Library Human AML RNA-seq & Empirical Calibration (`GSE149049`, `GSE163930`, `GSE202229`, `GSE185519`, `GSE246783`, `GSE337051`):**
   - Full raw-read library-size CPM normalization before mapping yields `0` DEGs in WT-*FLT3* `OCI-AML3` negative control (`1,776` in `MV4-11`), `28.6×` DEG expansion (`78 → 2,232`) under gilteritinib + `MI-3454` in `MOLM-13`, `3.51×` (`162 → 568`) in primary adult *NUP98-HOXA9* PDX, and direct stromal reversal of `MYC`/`PIM1`/`CCND2` collapse (`896` DEGs).
   - Empirical calibration of 5 local `CellGemma` runs shows cross-drug directional concordance for `gilteritinib` (`72.57%`, *p* = `1.73 × 10⁻⁶` on `GSE163930`; `68.71%`, *p* = `6.67 × 10⁻⁶` on `GSE202229`; null hypergeometric overlap *p* = 0.17–0.83) and `FLT3 PROTAC` (`62.39%` / `61.38%`), while diagnosing a partial 24-gene heat-shock chaperone anti-concordance artifact (`37.40%` / `41.54%`) in `FLT3 CRISPR KO`.
3. **27-Quarter FDA FAERS (`2020Q1–2026Q3`; `N = 9,779,939` Canonical Cases; `AML N = 38,222`) & Verbatim 2023–2026 DailyMed SPL XMLs:**
   - Non-FLT3i-PS AML azole co-exposure (`N = 34,397`, excluding focal FLT3i primary-suspect reports) carries a crude strict ECG QTc odds ratio of `2.73` (*p* = `1.92 × 10⁻⁷`), similar to `gilteritinib + azoles` (`OR = 2.72`; statin/levothyroxine controls null on gilteritinib).
   - Conversely, `quizartinib + azoles` exhibits markedly higher crude QTc disproportionality (`30.77%`, `ROR = 12.29`; `32.00%` excluding QT-shortening isavuconazole, strict `ROR = 14.08`, *q* = `3.00 × 10⁻⁵`), driven `3/8` by moderate-CYP3A4i **fluconazole** (`3/7 = 42.86%`, `ROR = 15.83`, *q* = `0.0093`) outside VANFLYTA's strong-CYP3A4i dosing rules (26.5→17.7 mg or interruption at 17.7 mg) (with sparse `2/8` dated THER overlaps and a non-null `2/3` quizartinib statin control disclosing REMS ECG ascertainment confounding).
   - Strict systemic mastocytosis (`N = 6,654`; `n = 137` midostaurin) confirms a `10.84-fold` pulmonary/ILD cluster signal (*q* = `9.71 × 10⁻⁶`), while `gilteritinib + venetoclax + HMA` (`n = 250`) increases myelosuppression/febrile neutropenia (`55.20%` vs `39.74%`, `ROR = 1.87`, *q* = `2.6 × 10⁻⁵`) with no statistically significant excess in QTc or fatal reporting.
4. **11-Structure 3D PDB Atlas (`UniProt P36888`) & Deposited-Assembly Lattice SASA:**
   - All `7/7` human FLT3 kinase crystals adopt a Modi–Dunbrack DFG-out backbone (`D1 = 15.39–18.07 Å`), while back-pocket distance separates Type I (`6JQR`, `5X02`, `6IL3`, `8XB1`) from Type II (`4RT7`, `4XUF`).
   - True `gemmi` lattice packing reveals `61.02 Å²` (`38.8%`) whole-ligand burial and `K706`/`K797` masking in `4XUF` **Assembly 1 Chain A** (`67.22 Å²`, `41.4%` in Assembly 2 Chain B sensitivity) vs `0.00 Å²` in `4RT7` (dimeric Assembly 1 buries distal `K932` `122.32 → 51.74 Å²`). Strict resolved-`Nζ` (`occ > 0`) filtering identifies `K706` as the sole resolved-`Nζ` nearby lysine in `6JQR` (`K614`/`K709`/`K823` lack resolved `Nζ`), while catalytic `K644` stays buried (`0.75–30.92 Å²`) across all 7 crystals.
5. **Offline RDKit PROTAC Validation (`16/16` Unit Tests & `8/8` Negative Controls Passed):**
   - Verifies authentic `C4-(S)`-lenalidomide, authentic unmethylated `(2S,4R)`-VH032 (rejecting methylated `CID 122422951`), exact `REF-Burslem18` (`CID 135172387`, `MW 1,020.25`), authentic 2,8-quinoline crenolanib warhead (`CID 10366136`) in `FLT3-P6` (`MW 1,060.29`, `cLogP 5.36`, monotonic empirical hERG alert `1.42 [Moderate]`), and non-electrophilic `FLT3-P5` (`0.00 [Low]`, noting covalent C695 affinity trade-off and `8XB1` reversible macrocycle alternative).

## Repository Layout & Reproducibility

| Script / Deliverable | Pillar / Purpose | Tracked CSV / Output Files |
|---|---|---|
| `depmap_flt3_analysis.py` | Pillar 1: DepMap `24Q4` + Open Targets `26.12` | `depmap_flt3_models_summary.csv`, `depmap_flt3_lineage_summary.csv`, `depmap_flt3_codependencies.csv`, `depmap_flt3_e3_asymmetry.csv`, `depmap_flt3_expression_correlation.csv`, `depmap_flt3_sgrna_audit.csv` |
| `geo_flt3_rnaseq_audit.py` | Pillar 2: 6-cohort full-library GEO RNA-seq + CellGemma | `geo_flt3_cohort_metadata.csv`, `geo_flt3_rnaseq_summary.csv`, `cellgemma_flt3_token_qc.csv`, `cellgemma_flt3_concordance_audit.csv`, `cellgemma_flt3_predictions.json` |
| `faers_flt3_analysis.py` | Pillar 3: 27-quarter FAERS QDEs + DailyMed SPL XML | `faers_flt3_cohort_demographics.csv`, `faers_flt3_disproportionality.csv`, `faers_flt3_head_to_head.csv`, `faers_flt3_ddi_summary.csv`, `faers_flt3_temporal_trends.csv`, `faers_flt3_label_audit.csv` |
| `pdb_flt3_structure_sasa.py` | Pillar 4: 11-PDB Assembly 1 + lattice SASA & resolved-Nζ | `flt3_pdb_sasa_summary.csv`, `flt3_pdb_exit_vectors.csv`, `flt3_pdb_lysines.csv` |
| `validate_flt3_protacs_rdkit.py` | Pillar 5: Offline RDKit PROTACs + 16 unit tests | `flt3_protac_candidates.csv`, `flt3_protac_unit_tests.csv` |
| `make_flt3_figures.py` | 300-DPI Figures 1–5 at 7.44 in width (CSVs only) | `figures/fig1_*.png` .. `figures/fig5_*.png` |
| `build_pdf.py` | Headless Chrome US Letter PDF compiler | `FLT3_Translational_Pharmacology_Preprint.pdf` |

All scripts use relative `Path(__file__).resolve().parent` paths and cache raw external downloads in `.cache/` for 100% offline re-execution.

## License

Manuscript and figures: **CC BY 4.0**. Analysis code: **MIT License**.
