# Licensing Scope and Third-Party Notice

This project applies a dual-licence structure separating executable software and synthetic benchmark datasets from original research writing and figures.

---

## 1. Original Software and Synthetic Benchmark Artifacts — MIT License

The **MIT License** ([LICENSE](LICENSE)) governs all original source code, test suites, configuration files, experiment runners, and generated synthetic benchmark datasets in this repository:
- `src/causal_pricing/`
- `tests/`
- `experiments/`
- `configs/`
- `results/*.csv`, `results/*.json` (all sub-stage tables, manifests, and telemetry summaries)
- `docs/claim_evidence_matrix.csv` and SHA-256 manifest files

## 2. Original Manuscript and Research Figures — CC BY 4.0

The **Creative Commons Attribution 4.0 International (CC BY 4.0)** licence ([paper/LICENSE-CC-BY-4.0.txt](paper/LICENSE-CC-BY-4.0.txt); legal code at https://creativecommons.org/licenses/by/4.0/legalcode) governs all original scholarly writing and visualisations authored for this benchmark:
- `paper/main.tex` and `paper/appendix.tex`
- `paper/figures/*.png` (including `fig_architecture.png` and curated visualisations)
- `results/stage2c/figures/*.png`, `results/stage5b/figures/*.png`, `results/stage6/figures/*.png`
- Repository narrative documentation (`README.md`, `docs/*.md`)

## 3. Confirmation Regarding Third-Party Materials

Neither the MIT License nor CC BY 4.0 relicenses any external or upstream third-party material. Specifically:
- **Python Scientific Stack (`requirements.txt`, `requirements-lock.txt`):** `numpy`, `pandas`, `scipy` (and bundled HiGHS solver), `scikit-learn`, `doubleml`, `statsmodels`, `pydantic`, `PyYAML`, `pytest`, `psutil`, and transitive libraries are external dependencies installed by the user under their respective BSD, MIT, Apache, or PSF licences.
- **LaTeX Classes and Packages:** `IEEEtran.cls`, BibTeX styles, and standard TeX Live / CTAN packages referenced by `paper/main.tex` remain subject to LPPL or their respective upstream licences and are not bundled inside the repository unless required locally by Overleaf's standard TeX Live distribution.
- **Public Literature and Regulatory Texts:** Cited academic works (`paper/references.bib`) and public European legislative acts (Regulation (EU) 2019/631 and amending Regulation (EU) 2023/851) remain subject to their respective publishers' rights and EU official-publication terms.
- **Brand / OEM Context:** As stated in `README.md` and `docs/literature_review.md`, all pricing parameters, demand equations, and product tables are 100% synthetic research assumptions; no proprietary third-party data is included.
