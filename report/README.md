# Technical report

`report.tex` is the source of the technical report, written with the official IEEE conference class (`IEEEtran`, US Letter, two columns, Times in text, equations and figures). `reproduce.py` writes it from the result files, together with `references.bib` (BibTeX, `IEEEtran.bst`) and the data files of the figures (`data/*.dat`, plotted by pgfplots), so every number, table and figure in it comes from `results/`. `report.pdf` is the compiled version. `report.html` (with `report.css`) is an HTML preview of the same content; the PDF built from `report.tex` is the report.

The report is a technical report. It has not been peer reviewed, and it has not been submitted to a journal or a conference.

## Rebuilding the report

1. Run `python reproduce.py` (or only its last steps, if `results/` is already complete: `python tools/build_report.py`). This writes `report/report.tex`, `report/references.bib` and `report/data/`.
2. Compile from this folder (`report/`), so the figures in `../results/figures/` and the data in `data/` are found:

   ```
   pdflatex report
   bibtex report
   pdflatex report
   pdflatex report
   ```

   The log (`report.log`) must have no line starting with `!` and no undefined reference or citation.

Any TeX distribution works (MiKTeX or TeX Live) with these packages, and no others: `IEEEtran` (class and `IEEEtran.bst`), `fontenc`, `newtx` (`newtxtext`, `newtxmath`), `cite`, `amsmath`, `graphicx`, `booktabs`, `multirow`, `array`, `xcolor`, `url`, `siunitx`, `stfloats` and `pgfplots` (with TikZ).

## Contents

- Title, author, affiliation and ORCID; abstract (at most 250 words, checked when the report is built) and index terms.
- I. Introduction; II. Related Work; III. Method (noise model, variance stabilization, filters, parameter selection, metrics); IV. Experimental Setup (study design table, data, exclusions, statistics, pre-registration and deviations); V. Results (one subsection per hypothesis, strata, synthetic noise, cost, the correctness control, the quoted state of the art and a sensitivity analysis); VI. Discussion; VII. Limitations; VIII. Conclusion; Data and Code Availability; References (IEEE style).
- The sensitivity analysis (minimum detectable effect of each comparison, `results/sensitivity.json`) was added after the results were known. It is not part of the pre-registered protocol and it is not "observed power".

Figures from published papers are quoted, never recomputed; the report says so next to each one. The real crop shown in one figure comes from the SID dataset (MIT License).
