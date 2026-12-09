# fourier-denoise

A comparison, with a pre-specified protocol, of Fourier-domain filters with spatial and wavelet methods for denoising low-light raw images, on crops of the See-in-the-Dark (SID) dataset. From the crops, `python reproduce.py` recomputes every result file (data checks, noise calibration, the parameter sweep, statistics, figures, the exploratory analyses and the LaTeX source of the technical report), and every result file carries its SHA-256 sum. The SID crops are not in this repository: they have to be rebuilt first from a local copy of the dataset (see [Reproducing the study](#reproducing-the-study)). The PDF of the report is compiled separately with LaTeX.

**Main finding.** On 37 crops from 12 scenes, no Fourier filter was the best method: non-local means reached the highest PSNR. The Fourier filters removed most of the noise when their parameter was tuned against the reference, but the generalized Anscombe transform did not improve them, and choosing the parameter with SURE (without the reference) lost 2.21 dB on average; the median loss per filter was only 0.15 to 0.34 dB, and 91 % of the loss comes from three scenes where the noise model underestimates the variance.

The technical report is in [`report/`](report/) (`report.pdf`, version 1.1). It has not been peer reviewed.

**About the protocol.** `PROTOCOL.md` was written on 2026-12-08 at 07:05 (Lima, UTC−5), before any result was computed. That time is recorded only in the author's private version history: the first public commit of this repository holds the protocol and the results together, and the protocol was not deposited in an external registry, so its timestamp cannot be checked independently. The study therefore follows a pre-specified protocol; it was not registered in advance in a public registry.

## What it does and what it does not do

It does:

- calibrate a Poisson-Gaussian noise model per camera channel and ISO from pairs of short and long exposures;
- run ten methods on each Bayer plane, in the linear domain and after the generalized Anscombe transform: five Fourier filters (ideal, Gaussian and Butterworth low-pass, Wiener with a measured noise spectrum, Wiener with white noise), Gaussian blur, the median, non-local means and two wavelet shrinkages (Haar and D4, BayesShrink);
- choose each parameter four ways (oracle on the pre-specified grid, physical cut, Monte-Carlo SURE, leave-one-scene-out) and score PSNR and SSIM on whole crops, edge zones and flat zones;
- decide five hypotheses with the criteria fixed in [`PROTOCOL.md`](PROTOCOL.md), with scenes as the unit of analysis, two-stage cluster bootstrap intervals, exact Wilcoxon tests and the Holm correction.

It does not:

- run BM3D or learned denoisers (their published figures are quoted for orientation and are not comparable);
- process JPEG or other already processed images;
- claim anything about other cameras: all crops of the study come from one Sony α7S II (a second camera appears only in an exploratory check without a reference, below).

## Results

Oracle parameter (the best value on the pre-specified grid), VST domain, mean over crops; gain over the noisy input with its 95% cluster bootstrap interval. The noisy input has 27.70 dB and SSIM 0.212. Values copied from `results/analysis.json`.

| Method | Family | PSNR (dB) | Gain (dB) [95% CI] | SSIM | PSNR at edges (dB) | PSNR with SURE (dB) |
|---|---|---|---|---|---|---|
| Ideal low-pass | Fourier | 37.69 | 10.58 [8.68, 12.59] | 0.702 | 33.56 | 35.50 |
| Gaussian low-pass | Fourier | 38.54 | 11.46 [9.56, 13.38] | 0.728 | 34.12 | 36.52 |
| Butterworth | Fourier | 38.75 | 11.63 [9.82, 13.58] | 0.732 | 34.47 | 36.70 |
| Wiener (measured spectrum) | Fourier | 38.47 | 11.28 [9.55, 13.09] | 0.723 | 33.73 | 36.49 |
| Wiener (white noise) | Fourier | 38.57 | 11.41 [9.64, 13.26] | 0.714 | 33.95 | 36.55 |
| Gaussian blur | Spatial | 38.54 | 11.45 [9.59, 13.40] | 0.728 | 34.12 | 36.62 |
| Median | Spatial | 36.48 | 9.17 [7.73, 10.61] | 0.598 | 32.86 | 36.24 |
| Non-local means | Spatial | 39.65 | 12.47 [10.71, 14.18] | 0.749 | 35.29 | – |
| Wavelet (Haar) | Wavelet | 35.94 | 8.76 [6.66, 11.00] | 0.591 | 31.68 | 35.94 |
| Wavelet (D4) | Wavelet | 36.66 | 9.43 [7.17, 11.83] | 0.614 | 32.81 | 36.66 |

Hypotheses (from `results/verdicts.json`):

| | Statement | Verdict |
|---|---|---|
| H1 | The Wiener filter with the measured noise spectrum beats the fixed cuts (ideal, Gaussian, Butterworth) in PSNR. | partially supported (it beat only the ideal cut) |
| H2 | The generalized Anscombe transform improves the Fourier filters, and more so at higher ISO. | not supported |
| H3 | Non-local means and wavelets beat the Fourier filters in edge zones. | partially supported |
| H4 | The parameter chosen with SURE stays within 0.5 dB of the oracle. | not supported |
| H5 | The real sensor noise is not white (the residual spectrum is not flat). | supported (by the interval criterion in all four channels; in G2 the Wilcoxon test is not significant, p = 0.077) |

Exploratory checks added after an external review (`results/exploratory.json`, not pre-specified): the median and range of the SURE gap per filter, how often the oracle choice sits at the end of its grid (VST domain: non-local means 47 % of the planes, wavelets 91 to 95 %), and the main comparisons without the 12 kept crops whose alignment could not be verified. See the report, Section V.

## Real noise from a second camera

An exploratory check, added after the study and outside the confirmatory analysis (`PROTOCOL.md`, deviation D3): six crops of real sensor noise from a Sony α7R V at ISO 10000 and 1/1000 s (`data/extra-camera/`, see `DATA.md`), filtered in the linear domain with Wiener (white noise, alpha 3), the Gaussian low-pass (sigma 1.7), Butterworth (physical cut, order 2) and non-local means (leave-one-scene-out choice). There is no reference image, so there is no PSNR or SSIM, only no-reference measures in `results/extra_camera/`.

Each image below is a PNG strip written by `tools/extra_camera_denoise.py`; from left to right: noisy input, Wiener, Gaussian low-pass, Butterworth, non-local means. The SVG files with the same name add the titles and the numbers.

![Second camera, crop extra_04 (striped traffic cone): noisy input, Wiener, Gaussian low-pass, Butterworth and non-local means](results/extra_camera/fig_extra_04.png)

<details>
<summary>All six crops (PNG strips; labelled vector versions in <code>results/extra_camera/*.svg</code>)</summary>

**extra_01: traffic cone and asphalt**

![Second camera, crop extra_01 (traffic cone and asphalt)](results/extra_camera/fig_extra_01.png)

**extra_02: building wall**

![Second camera, crop extra_02 (building wall)](results/extra_camera/fig_extra_02.png)

**extra_03: asphalt**

![Second camera, crop extra_03 (asphalt)](results/extra_camera/fig_extra_03.png)

**extra_04: striped traffic cone**

![Second camera, crop extra_04 (striped traffic cone)](results/extra_camera/fig_extra_04.png)

**extra_05: wet pavement**

![Second camera, crop extra_05 (wet pavement)](results/extra_camera/fig_extra_05.png)

**extra_06: brick pavement**

![Second camera, crop extra_06 (brick pavement)](results/extra_camera/fig_extra_06.png)

</details>

What it shows, honestly: this input is mostly noise, since the estimated noise explains 80 % to 96 % of the high-frequency power (and probably more, since the estimate tends to run low at these photon counts). Every filter removes most of the noise in flat areas (16 to 52 dB less noise variance, depending on filter and crop). The filter that removes the most in four of the six crops, Wiener with alpha 3, does so by blurring heavily. Non-local means is the only one that keeps the edges sharp to the eye, and the Gaussian low-pass leaves blotchy noise. Without a reference these measures mix noise and detail, so they do not rank the methods. `reproduce.py` runs this analysis as one of its steps, and `python tools/extra_camera_denoise.py` runs it alone; to cut the crops again you need the private raw files, which are not published.

## Installation

The study needs Python and NumPy only (`requirements.txt`). Rebuilding the SID crops also needs `rawpy` (`requirements-optional.txt`).

```
python -m pip install -r requirements.txt
```

Tested environment: the results were produced, and the byte-for-byte check below was confirmed, only with Python 3.15.2 and NumPy 2.5.5 on Windows x64. The code is written for Python 3.10 or later, but no other version, operating system or NumPy build was tested. The check compares files whose numbers are rounded to 10 significant digits, so on another CPU or NumPy build some files may differ in the last digits by rounding, without any error in the computation; in that case compare the numbers of the JSON files with a tolerance instead of the hashes.

## Reproducing the study

1. **Get the data.** Download the Sony subset of SID by hand from the links on the authors' pages (https://cchen156.github.io/SID.html and https://github.com/cchen156/Learning-to-See-in-the-Dark) and keep a local copy. The authors ask for exactly this: "Please download the data manually and save a copy locally. Avoid re-downloading the data per experiment run." (README of their repository, update of September 2025).
2. **Rebuild the crops** from your local copy:

   ```
   python tools/sid_prepare.py --sid PATH/TO/SID
   ```

   It reads `data/sid-crops/manifest.json` (included), checks the SHA-256 of each source ARW file against the manifest, cuts the Bayer planes at the recorded positions, writes `data/sid-crops/crops/*.bin` and compares each crop with the SHA-256 published in `results/data_check.json`. It never rewrites the manifest. This mode has not been run end to end with the published package, because that needs the full dataset; see `DATA.md` for how the crops of the study were made.
3. **Check them:** `python tools/verify_data.py` (sizes, shapes, levels and the published hashes).
4. **Run everything:**

   ```
   python reproduce.py --workers 3
   ```

   The sweep writes one partial file per crop in `results/partial/`, so an interrupted run resumes where it stopped; `results/progress.log` shows the progress. With three processes the sweep takes about half an hour on a desktop computer. The same command also runs the exploratory second-camera analysis, the sensitivity analysis and the exploratory checks, and writes the LaTeX source of the report.
5. **Compare with the published results:** `python reproduce.py --results results --verify path/to/published/SHA256SUMS.txt` (or run into a new folder with `--results` and compare it with `results/SHA256SUMS.txt`; the report of such a run goes to its own `report/` subfolder). `SHA256SUMS.txt` has LF line ends, so `sha256sum -c` works on it from inside `results/`. `timing.json` and the cost figure depend on the machine and are left out of the sums.
6. **Unit tests:** `python -m unittest discover -s tests -t .`.

**How the crops were chosen** (documentation, not a step of the reproduction): the selection was made on 2026-12-08, before the protocol, by `tools/sid_prepare.py --select-from`, reading the authors' zip through HTTP range requests (package `remotezip`). It keeps the scenes of the official test list, drops the three scenes the authors flag as misaligned, picks 4 scenes per exposure ratio with seed 20261208, and in each scene keeps the 4 non-overlapping windows with the most contrast among 80 random windows. The details are in `DATA.md`; the resulting positions and hashes are in the manifest.

## Compiling the technical report

`reproduce.py` (or, with a complete `results/`, `python tools/build_report.py`) writes the LaTeX source of the report: `report/report.tex` (official IEEE conference class `IEEEtran`), `report/references.bib` and the data of the figures in `report/data/`. `build_report.py` also writes `results/sensitivity.json` (a sensitivity analysis added after the results: minimum detectable effect of each comparison; not pre-specified, not "observed power") and `results/exploratory.json` (exploratory checks from the published per-crop results; not pre-specified). Compile the PDF from `report/` with MiKTeX or TeX Live:

```
cd report
pdflatex report
bibtex report
pdflatex report
pdflatex report
```

Packages used (and no others): `IEEEtran` (class and `IEEEtran.bst`), `fontenc`, `newtx` (`newtxtext`, `newtxmath`), `cite`, `amsmath`, `graphicx`, `booktabs`, `multirow`, `array`, `xcolor`, `url`, `siunitx`, `stfloats` and `pgfplots` (with TikZ and its `calc` and `groupplots` libraries). Details in [`report/README.md`](report/README.md).

## Denoising your own raw photo

```
python tools/denoise_raw.py PHOTO.dng --method wiener_white --crop 512 --out out/
```

It reads the Bayer planes and the black level from the file, estimates the Poisson-Gaussian noise of each plane from the photo itself (robust median absolute deviation of a high-pass residual by brightness bins), applies the generalized Anscombe transform, picks the filter parameter with Monte-Carlo SURE, inverts the transform and writes the planes (`.npy`) and a before/after PNG. Given the results above, `wiener_white` or `butterworth` are reasonable choices; non-local means is better but slower and is not offered there. It needs `rawpy`.

## Limitations

- Few scenes (12): the intervals are wide and one hard scene weighs a lot.
- One dataset with a reference (SID, one Sony α7S II); the second camera is only an exploratory check without a reference.
- The crops were placed where the long exposure has the most contrast, so they over-represent textured regions and edges.
- 12 of the 37 kept crops have a phase-correlation peak below 0.1, so their alignment is not verified (the exploratory checks give the results without them).
- The noise model misfits some scenes (exploratory check in `results/noise_calibration.json`), which affects every rule that uses the noise level.
- The oracle results are the best values on the pre-specified grids and need the reference; for non-local means and the wavelets the best value often lies at the end of the grid. Only the physical cut, SURE and leave-one-scene-out can be used without a reference.
- The exposure gain and black-level offsets were fitted with the reference, which makes the absolute PSNR values optimistic (for every method alike).
- The reference is the long exposure, which has some noise of its own.

## Repository layout

- `PROTOCOL.md`: hypotheses, methods, grids, statistics and criteria, written before any result; deviations at the end, dated.
- `fourier_denoise/`: the package (data, noise, filters, selection, metrics, statistics, exploratory checks, figures and the LaTeX report).
- `reproduce.py`: recomputes every result file from the crops; `tools/`: data check, rebuilding the SID crops (`sid_prepare.py`), raw photo denoising, report rebuild (`build_report.py`), the second-camera crops and their exploratory analysis (`extra_camera_crops.py`, `extra_camera_denoise.py`) and a check of the public files (`check_public.py`).
- `results/`: result files, figures and `SHA256SUMS.txt`; `report/`: the technical report (`report.tex`, `references.bib`, `data/` with the figure data, `report.pdf`) and the fields of its archive record (`ZENODO-REPORT.md`).
- `data/`: the manifest of the SID crops (metadata only) and the second-camera crops.
- `tests/`: unit tests.

## How to cite

If you use this code or its results, please cite it as described in [`CITATION.cff`](CITATION.cff). The report and the software have their own records in Zenodo.

The report:

Diego Ramos Lama, "Fourier-Domain Denoising of Low-Light Raw Images: A Comparison with a Pre-Specified Protocol on SID Crops," Technical report, version 1.1, Zenodo, 2026. https://doi.org/10.5281/zenodo.25012744

The software:

Diego Ramos Lama, "fourier-denoise: code and results of a comparison of Fourier-domain denoising of low-light raw images with a pre-specified protocol," Zenodo, 2026. https://doi.org/10.5281/zenodo.25013927 (all versions; it always resolves to the latest). The exact version 1.1.0 is https://doi.org/10.5281/zenodo.25013928. Code: https://github.com/starwave-creator/fourier-denoise.

Please also cite the data:

Chen Chen, Qifeng Chen, Jia Xu and Vladlen Koltun, "Learning to See in the Dark," in *Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2018.

## License

- Code (the `fourier_denoise` package, the tests, the tools and the scripts): MIT License ([`LICENSE`](LICENSE)).
- Texts, figures made by the code, result files and the report: CC BY 4.0 ([`LICENSE-docs`](LICENSE-docs)).
- Second-camera crops in `data/extra-camera/` and the figures in `results/extra_camera/`: CC BY 4.0; credit: anonymous photographer, used with permission; attribution: anonymous, via D. Ramos Lama.
- SID data: not part of this repository and not covered by these licenses. No image derived from SID data is redistributed; the crop manifest holds only metadata (file names, positions, levels and hashes). The SID project page states no license for the data, and the README of the authors' repository asks: "If you use our code and dataset for research, please cite our paper" (see `DATA.md`).

## Use of generative AI

The code, the text of the report and the figures were generated with Claude (Anthropic), using models of the Claude family through Claude Code and claude.ai; the tool also helped to draft the research question and the protocol and to search for the references, which were afterwards checked against their primary sources. The author designed the question and the protocol with the tool, made every decision, ran the study, reviewed all content and takes full responsibility for it. The full statement is in the Acknowledgment of the report.
