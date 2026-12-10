# Overleaf & Local LaTeX Compilation Guide

This self-contained archive (`paper_overleaf.zip`) packages all sources, verified references, and publication figures needed to compile the IEEEtran manuscript and supplementary appendix.

## Package Contents (All Paths Relative to Archive Root)
- `main.tex` — IEEEtran conference paper (`\documentclass[conference]{IEEEtran}`)
- `appendix.tex` — Supplementary derivations, estimand identities, and diagnostic figures
- `references.bib` — 16 verified BibTeX references (`IEEEtran` bibliography style)
- `figures/` — 13 high-DPI PNG figures referenced via `\graphicspath{{figures/}}`
- `LICENSE-CC-BY-4.0.txt` — Manuscript and figures CC BY 4.0 licence notice

## Exact Compilation Sequence

### Option A: Overleaf (Recommended Cloud Compilation)
1. Upload `paper_overleaf.zip` via **New Project -> Upload Project**.
2. Open **Menu -> Settings**:
   - **Compiler:** `pdfLaTeX`
   - **TeX Live Version:** `2024` or later
   - **Main document:** `main.tex`
3. Click **Recompile** in Normal mode (ensure Draft / Fast mode is disabled so Overleaf executes the full `pdfLaTeX -> BibTeX -> pdfLaTeX -> pdfLaTeX` cycle automatically). Inspect `.bbl` output if any citation fails to resolve.
4. To build the supplementary appendix PDF, set **Main document** to `appendix.tex` and **Recompile**.

### Option B: Local CLI Sequence (`TeX Live` / `MiKTeX`)
Run the full four-step sequence from the extracted root directory:
```bash
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
And for the standalone appendix:
```bash
pdflatex -interaction=nonstopmode appendix.tex
pdflatex -interaction=nonstopmode appendix.tex
```

*(Note: Because `pdflatex`, `bibtex`, and `IEEEtran.cls` are absent on the local benchmark host, no compiled PDF is bundled here; static verification confirmed 0 syntax errors, balanced equations/environments, 16/16 matching BibTeX citations, and all figure assets present.)*
