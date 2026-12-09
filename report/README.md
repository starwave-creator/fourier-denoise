# Technical report

`report.tex` is the source of the technical report, written with the official IEEE conference class (`IEEEtran`, US Letter, two columns, Times in text, equations and figures). `reproduce.py` writes it from the result files, together with `references.bib` (BibTeX, `IEEEtran.bst`) and the data files of the figures (`data/*.dat`, plotted by pgfplots), so every number, table and figure in it comes from `results/`. `report.pdf` is the compiled version (version 1.1, December 2026).

The report is a technical report. It has not been peer reviewed, and it has not been submitted to a journal or a conference. The first page carries a note with the version, funding, competing interests and a pointer to the statement on the use of generative AI, which is in the Acknowledgment; the DOI is added to that note once the archive reserves one (see `ZENODO-REPORT.md`).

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

Any TeX distribution works (MiKTeX or TeX Live) with these packages, and no others: `IEEEtran` (class and `IEEEtran.bst`), `fontenc`, `newtx` (`newtxtext`, `newtxmath`), `cite`, `amsmath`, `graphicx`, `booktabs`, `multirow`, `array`, `xcolor`, `url`, `siunitx`, `stfloats` and `pgfplots` (with TikZ and its `calc` and `groupplots` libraries). The title and author of the PDF are set with the pdfTeX primitive `\pdfinfo`, which needs no package.

## Contents

- Title, author, affiliation and ORCID; a first-page note (version, peer review, funding, competing interests, pointer to the use of generative AI); abstract (at most 250 words, checked when the report is built) and index terms.
- I. Introduction; II. Related Work; III. Method (noise model, variance stabilization, filters, parameter selection, metrics); IV. Experimental Setup (study design table, data and crop selection, exclusions, statistics, protocol and deviations); V. Results (one subsection per hypothesis, strata, synthetic noise, cost, the correctness control, the quoted state of the art, a sensitivity analysis, exploratory checks and the exploratory second-camera analysis); VI. Discussion; VII. Limitations; VIII. Conclusion; Data and Code Availability; Acknowledgment (with the statement on generative AI and the photo credit); References (IEEE style).
- The sensitivity analysis (minimum detectable effect of each comparison, `results/sensitivity.json`) was added after the results were known. It is not part of the pre-specified protocol and it is not "observed power".
- The exploratory checks (`results/exploratory.json`: spread of the SURE gap, oracle choices at the end of the grid, results without the crops whose alignment is not verified) were added after an external review and are not pre-specified.
- The second-camera analysis (deviation D3 of `PROTOCOL.md`, `results/extra_camera/`) is exploratory, has no reference image and changes no verdict.

Figures from published papers are quoted, never recomputed; the report says so next to each one. Fig. 3 shows a synthetic scene with simulated Poisson-Gaussian noise; the report reproduces no image derived from the SID dataset.

`ZENODO-REPORT.md` lists the fields for archiving this report and the order of the publication steps.
