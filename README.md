# fourier-denoise

A pre-registered comparison of Fourier-domain filters with spatial and wavelet methods for denoising low-light raw images, on crops of the See-in-the-Dark (SID) dataset. Everything (data checks, noise calibration, the parameter sweep, statistics, figures and the technical report) is recomputed by one command, and every result file carries its SHA-256 sum.

**Main finding.** On 37 crops from 12 scenes, no Fourier filter was the best method: non-local means reached the highest PSNR. The Fourier filters removed most of the noise when their parameter was tuned against the reference, but the generalized Anscombe transform did not improve them, and choosing the parameter with SURE (without the reference) lost 2.21 dB on average, mostly in scenes where the noise model underestimates the variance.

The technical report is in [`report/`](report/) (`report.pdf`). It has not been peer reviewed.

## What it does and what it does not do

It does:

- calibrate a Poisson-Gaussian noise model per camera channel and ISO from pairs of short and long exposures;
- run ten methods on each Bayer plane, in the linear domain and after the generalized Anscombe transform: five Fourier filters (ideal, Gaussian and Butterworth low-pass, Wiener with a measured noise spectrum, Wiener with white noise), Gaussian blur, the median, non-local means and two wavelet shrinkages (Haar and D4, BayesShrink);
- choose each parameter four ways (oracle, physical cut, Monte-Carlo SURE, leave-one-scene-out) and score PSNR and SSIM on whole crops, edge zones and flat zones;
- decide five hypotheses with the criteria fixed in [`PROTOCOL.md`](PROTOCOL.md), with scenes as the unit of analysis, two-stage cluster bootstrap intervals, exact Wilcoxon tests and the Holm correction.

It does not:

- run BM3D or learned denoisers (their published figures are quoted for orientation and are not comparable);
- process JPEG or other already processed images;
- claim anything about other cameras: all crops of the study come from one Sony α7S II (a second camera appears only in an exploratory check without a reference, below).

## Results

Oracle parameter, VST domain, mean over crops; gain over the noisy input with its 95% cluster bootstrap interval. The noisy input has 27.70 dB and SSIM 0.212. Values copied from `results/analysis.json`.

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
| H1 | The Wiener filter with the measured noise spectrum beats the fixed cuts (ideal, Gaussian, Butterworth) in PSNR. | partially supported |
| H2 | The generalized Anscombe transform improves the Fourier filters, and more so at higher ISO. | not supported |
| H3 | Non-local means and wavelets beat the Fourier filters in edge zones. | partially supported |
| H4 | The parameter chosen with SURE stays within 0.5 dB of the oracle. | not supported |
| H5 | The real sensor noise is not white (the residual spectrum is not flat). | supported |

## Real noise from a second camera

An exploratory check, added after the study and outside the pre-registered analysis (`PROTOCOL.md`, deviation D3): six crops of real sensor noise from a Sony α7R V at ISO 10000 and 1/1000 s (`data/extra-camera/`, see `DATA.md`), filtered in the linear domain with Wiener (white noise, alpha 3), the Gaussian low-pass (sigma 1.7), Butterworth (physical cut, order 2) and non-local means (leave-one-scene-out choice). There is no reference image, so there is no PSNR or SSIM, only no-reference measures in `results/extra_camera/`.

![Second camera, crop extra_04: noisy input, Wiener, Gaussian low-pass, Butterworth and non-local means](results/extra_camera/fig_extra_04.png)

<details>
<summary>All six crops (PNG; vector versions in <code>results/extra_camera/*.svg</code>)</summary>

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

**extra_06: brick floor**

![Second camera, crop extra_06 (brick floor)](results/extra_camera/fig_extra_06.png)

</details>

What it shows, honestly: this input is mostly noise, since the estimated noise explains 80 % to 96 % of the high-frequency power (and probably more, since the estimate tends to run low at these photon counts). Every filter removes most of the noise in flat areas (16 to 52 dB less noise variance, depending on filter and crop). The filter that removes the most, Wiener with alpha 3, does so by blurring heavily. Non-local means is the only one that keeps the edges sharp to the eye, and the Gaussian low-pass leaves blotchy noise. Without a reference these measures mix noise and detail, so they do not rank the methods. `python tools/extra_camera_denoise.py` recomputes the files; to rebuild the crops you need the private raw files, which are not published.

## Installation

Python and NumPy only; the results were produced with Python 3.15 and NumPy 2.5 (pinned in `requirements.txt`). The code needs Python 3.10 or later; older NumPy versions were not tested. Nothing else is needed for the study.

```
python -m pip install -r requirements.txt
```

`rawpy` (in `requirements-optional.txt`) is only needed to read your own DNG or ARW files with `tools/denoise_raw.py`.

## Reproducing the study

1. Get the data (see [`DATA.md`](DATA.md)): download the Sony subset of SID and build the crops with `tools/sid_prepare.py`, which reads the ARW files listed in `data/sid-crops/manifest.json` (included in this repository) and writes `data/sid-crops/crops/*.bin`.
2. Check them: `python tools/verify_data.py`.
3. Run everything:

```
python reproduce.py --workers 3
```

The sweep writes one partial file per crop in `results/partial/`, so an interrupted run resumes where it stopped; `results/progress.log` shows the progress. With three processes the sweep takes about half an hour on a desktop computer.

4. Compare with the published results: `python reproduce.py --results results --verify path/to/published/SHA256SUMS.txt` (or run into a new folder with `--results` and compare it with `results/SHA256SUMS.txt`; the report of such a run goes to its own `report/` subfolder). `timing.json` and the cost figure depend on the machine and are left out of the sums.

5. Unit tests: `python -m unittest discover -s tests -t .`.

## Compiling the technical report

`reproduce.py` (or, with a complete `results/`, `python tools/build_report.py`) writes the LaTeX source of the report: `report/report.tex` (official IEEE conference class `IEEEtran`), `report/references.bib` and the data of the figures in `report/data/`. It also writes `results/sensitivity.json`, a sensitivity analysis added after the results (minimum detectable effect of each comparison; not pre-registered, not "observed power"). Compile the PDF from `report/` with MiKTeX or TeX Live:

```
cd report
pdflatex report
bibtex report
pdflatex report
pdflatex report
```

Packages used (and no others): `IEEEtran` (class and `IEEEtran.bst`), `fontenc`, `newtx` (`newtxtext`, `newtxmath`), `cite`, `amsmath`, `graphicx`, `booktabs`, `multirow`, `array`, `xcolor`, `url`, `siunitx`, `stfloats` and `pgfplots` (with TikZ). Details in [`report/README.md`](report/README.md).

## Denoising your own raw photo

```
python tools/denoise_raw.py PHOTO.dng --method wiener_white --crop 512 --out out/
```

It reads the Bayer planes and the black level from the file, estimates the Poisson-Gaussian noise of each plane from the photo itself (robust median absolute deviation of a high-pass residual by brightness bins), applies the generalized Anscombe transform, picks the filter parameter with Monte-Carlo SURE, inverts the transform and writes the planes (`.npy`) and a before/after PNG. Given the results above, `wiener_white` or `butterworth` are reasonable choices; non-local means is better but slower and is not offered there.

## Limitations

- Few scenes (12): the intervals are wide and one hard scene weighs a lot.
- One camera and one dataset.
- The noise model misfits some scenes (exploratory check in `results/noise_calibration.json`), which affects every rule that uses the noise level.
- The oracle results are upper bounds; only the physical cut, SURE and leave-one-scene-out can be used without a reference.
- The reference is the long exposure, which has some noise of its own.

## Repository layout

- `PROTOCOL.md`: hypotheses, methods, grids, statistics and criteria, written before any result; deviations at the end, dated.
- `fourier_denoise/`: the package (data, noise, filters, selection, metrics, statistics, figures and report).
- `reproduce.py`: the single command; `tools/`: data check, data preparation, raw photo denoising, report rebuild (`build_report.py`), the second-camera crops and their exploratory analysis (`extra_camera_crops.py`, `extra_camera_denoise.py`) and a check of the public files.
- `results/`: result files, figures and `SHA256SUMS.txt`; `report/`: the technical report (`report.tex`, `references.bib`, `data/` with the figure data, `report.pdf`, and an HTML preview).
- `tests/`: unit tests.

## Citation

If you use this code or its results, please cite it as described in [`CITATION.cff`](CITATION.cff):

Diego Ramos Lama, "Fourier-Domain Denoising of Low-Light Raw Images: A Pre-Registered Comparison on SID Crops," technical report, 2026. https://github.com/starwave-creator/fourier-denoise

and cite the data:

Chen Chen, Qifeng Chen, Jia Xu and Vladlen Koltun, "Learning to See in the Dark," in *Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2018.

## License

Code: MIT License ([`LICENSE`](LICENSE)). Text, figures and report: CC BY 4.0 ([`LICENSE-docs`](LICENSE-docs)). The SID data and the images derived from them keep the dataset's own MIT License notice (see `DATA.md`). The second-camera crops in `data/extra-camera/` and the figures in `results/extra_camera/` are CC BY 4.0, credit: anonymous photographer, used with permission.
