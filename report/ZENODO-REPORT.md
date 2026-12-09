Published on 2026-12-09: https://zenodo.org/records/25012744

# Archive record of the technical report

Fields for the record of the technical report (`report.pdf`) in the archive. The software (this repository, release v1.1.0) has its own record, described by `../.zenodo.json`. The two records are linked to each other.

## Fields

| Field | Value |
|---|---|
| Resource type | Publication / Report (`publication-report`) |
| Title | Fourier-Domain Denoising of Low-Light Raw Images: A Comparison with a Pre-Specified Protocol on SID Crops |
| Creator | Ramos Lama, Diego |
| ORCID | 0009-0007-8949-9707 |
| Affiliation | Independent Researcher, Lima, Peru |
| Publication date | the date of publication of the record (the report says December 2026) |
| Version | 1.1 |
| License | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Language | English |
| Keywords | image denoising; Fourier transform; Wiener filter; Anscombe transform; raw images; low light; pre-specified protocol |
| Notes | Technical report, not peer reviewed. The protocol was written before any result was computed but was not deposited in a public registry. Fig. 3 shows a synthetic scene; no image derived from the SID dataset is reproduced. The real-noise crops of the exploratory second-camera analysis: anonymous photographer, used with permission; attribution: anonymous, via D. Ramos Lama. Use of generative AI: the code, the text and the figures were generated with Claude (Anthropic); the author made every decision, reviewed all content and takes full responsibility for it (full statement in the Acknowledgment). |
| Funding | none |
| Related works | "Is supplemented by": the DOI of the software record (release v1.1.0 of this repository), added in step 5 below |
| File | `report.pdf` |

## Description (the abstract of the report)

This report tests whether Fourier-domain filters are competitive for denoising low-light raw images, under rules written before any result was computed (protocol not externally registered; its timestamp is not independently verifiable). On 37 crops from 12 scenes of the Sony subset of See-in-the-Dark, ten methods (five Fourier filters, Gaussian blur, median, non-local means and two wavelet shrinkages) ran on each Bayer plane, with and without the generalized Anscombe transform, and were scored in linear PSNR with scenes as the unit of analysis. With each parameter at its best value on the pre-specified grid, the best Fourier filter (Butterworth) gained 11.63 dB over the noisy input (95% CI [9.82, 13.58]) and non-local means 12.47 dB ([10.71, 14.18]): no Fourier filter won; non-local means had the highest PSNR. The Wiener filter with a measured noise spectrum beat only the ideal cut (H1: partially supported). The variance-stabilizing transform did not improve the Fourier filters (H2: not supported). Only one of non-local means and wavelets beat the best Fourier filter in edge zones (H3: partially supported). Parameters chosen by SURE fell short of the best setting by 2.21 dB on average (H4: not supported), but the median gap per filter was 0.15 to 0.34 dB: 91% of the gap comes from three scenes where the noise model underestimates the variance. The residual noise spectrum is not white in three channels (R, G1 and B); in G2 the interval excludes zero but the test is not significant (p = 0.077) (H5: supported).

## Order of the steps

The DOI of the report is already reserved: **10.5281/zenodo.25012744** (published on 2026-12-09). It is written in `REPORT_DOI` (`fourier_denoise/report_tex.py`, shown on the first page of the PDF), in `../CITATION.cff` (`doi` and `url` under `preferred-citation`) and in `../.zenodo.json` (related identifier, `isSupplementTo`). Remaining steps:

1. Rebuild and compile the final `report.pdf` and check that its first page shows the DOI.
2. Upload that `report.pdf` to the existing draft, fill in the fields above and publish the report record.
3. Set `date-released` in `../CITATION.cff` to the day of the release.
4. Create release v1.1.0 of the repository on GitHub; the archive creates the software record from `../.zenodo.json`.
5. Edit the report record and add, under related works, "Is supplemented by" with the DOI of the software record.
