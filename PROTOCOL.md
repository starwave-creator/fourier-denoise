# Pre-specified protocol

**Note on this heading (2026-12-09, wording only).** The heading said "Pre-registered protocol". The time below is recorded in the author's private version history; the first public commit holds this protocol and the results together, and the protocol was not deposited in an external registry, so "pre-registered" could not be checked by a reader and the heading now says "pre-specified". Also, Section 1 says the SID data are under the MIT License "according to the project page": that is not correct. The project page states no license for the data; the MIT License is that of the authors' code repository, and the authors ask that their paper be cited when the code or the data are used (`DATA.md`). Section 1 and everything below it are left exactly as written; no method, criterion or result changes.

**Written:** 2026-12-08, 07:05 (Lima, UTC−5), before any denoising, calibration or metric was computed. The only code run on the data before this moment was the integrity check (`tools/verify_data.py`: 48 crops, 12 scenes, 0 problems), which reads file sizes, shapes, black and white levels and raw minima and maxima.

**Rule:** this file is not edited after the first result is computed. Any change goes, dated and justified, in the section *Deviations* at the end, and the report lists every deviation.

**Base seed:** `20261208`. Every random draw derives from it through `numpy.random.SeedSequence([20261208, tag])`, where `tag` is a fixed integer per use (listed in `fourier_denoise/config.py`).

## 1. Data

- Source: the Sony α7S II subset of the See-in-the-Dark (SID) dataset (Chen, Chen, Xu and Koltun, *Learning to See in the Dark*, CVPR 2018; MIT License according to the project page).
- Selection (made before this protocol, recorded in `manifest.json`): 12 scenes of the official SID test list, 4 per exposure ratio (×100, ×250, ×300), seed 20261208; 4 crops of 512 × 512 sensor pixels per scene (256 × 256 per Bayer plane), 48 crops in total. Each crop holds the short exposure (noisy input) and the long exposure (reference), planes R, G1, B, G2, raw values without black subtraction.
- Exclusions before this protocol: scenes 10034, 10045 and 10172, flagged as misaligned by the dataset authors.
- Normalization: `x = (raw − black) / (white − black)` with black 512 and white 16 383; values below black stay negative.
- **Exposure gain per pair.** The nominal ratios are approximate. For each scene (one short/long raw pair), the gain `k` is fitted by least squares of the short exposure on the long one, over the 4 crops and 4 planes, using pixels with long value in [0.002, 0.90]: `k = Σ l² / Σ s·l`. The long exposure plays the role of the regressor because its noise is 100 to 300 times smaller in relative terms. The noisy input is `y = k·s` and the reference is `x = l`. This brightness match uses the reference; it is applied identically to every method and does not favour any of them.
- **Saturation.** Pixels whose reference value is ≥ 0.98 in a plane are left out of every metric of that plane.

## 2. Alignment audit

For each crop, the mean of the 4 planes of `y` and of `x` are smoothed with a Gaussian of σ = 1 pixel, their means removed, multiplied by a 2-D Hann window, and compared by phase correlation. The peak is refined with a 3-point parabola on each axis. A crop whose shift magnitude exceeds **0.5 plane pixels** is excluded from every analysis and reported. A scene is excluded only if all its crops are excluded.

## 3. Noise model and calibration

- Poisson-Gaussian model per channel `c` (R, G1, B, G2), in normalized short-exposure units: `Var[s | μ] = a·μ + b`, with `a = α_c·ISO` (gain proportional to ISO) and `b = β0_c + β1_c·ISO²` (read noise after and before the gain stage). Twelve parameters in total, fitted jointly on all scenes.
- Clean-signal estimate: `μ = l / k`. Residual `r = s − l/k`, whose variance is `a·μ·(1 + 1/k) + b·(1 + 1/k²)` (the second terms account for the noise of the long exposure, taken with the same ISO).
- Binning: per scene and plane, pixels with `l < 0.90` that are not in the edge mask (Section 7) are split into 16 quantile bins of `μ`; the variance of `r` in each bin is the squared normalized median absolute deviation, `(1.4826·MAD)²`.
- Fit: weighted least squares of the bin variances on the linear model, weights `n_bin / v_bin²` (relative error), with the three parameters of each channel constrained to be non-negative (exhaustive active-set search over the 8 subsets).
- **Out-of-sample use.** The parameters used to denoise a scene are fitted on the other 11 scenes (leave-one-scene-out calibration). The calibration reported as a result (figures, H5) uses all 12 scenes.
- Noise parameters of the input `y = k·s`: `a' = k·a`, `b' = k²·b`.
- Reported from the residuals: the residual power spectrum (Section 10, H5), the correlation between G1 and G2 residuals at the same site, and the fraction of outlier pixels (`|r| > 6·σ_model`).
- Synthetic noise: `s_syn = a·Poisson(μ/a) + N(0, b)` with the calibrated parameters, applied to `μ = l/k`.

## 4. Variance-stabilizing transform

Generalized Anscombe transform (GAT) on `z = y/a'` with `σ_g² = b'/a'²`: `f(z) = 2·sqrt(max(z + 3/8 + σ_g², 0))`. The noise of `f(z)` is close to unit variance. Inverse: the exact unbiased inverse (the value `λ` such that `E[f(z) | λ] = D`), tabulated numerically per plane on a grid of `λ` in [0, 200] (Poisson sum and 32-point Gauss-Hermite quadrature for the Gaussian part); above 200 the asymptotic form `(D/2)² − 1/8 − σ_g²` is used; below `E[f | 0]` the output is 0. The output is `a'·λ`.

Every method runs in two domains: **linear** (directly on `y`) and **VST** (on `f(z)`, then the inverse). The **primary domain is VST** for H1, H3 and H4, because all the filters assume additive noise of constant variance, which only the VST provides. H2 compares the two domains.

Noise level given to the methods: 1 in the VST domain; in the linear domain, the plane mean of `a'·max(g(y), 0) + b'`, where `g` is a Gaussian smoothing of σ = 1 pixel (no reference involved).

## 5. Methods and parameter grids

All methods act on each Bayer plane (256 × 256) separately. Frequency-domain filters use a mirror (half-sample symmetric) extension to 512 × 512 before the FFT and crop back afterwards. The radial frequency is `ρ = sqrt(u² + v²)`, in cycles per plane pixel.

| Method | Transfer function or rule | Grid |
|---|---|---|
| Ideal low-pass | `H = 1` if `ρ ≤ ρc`, else 0 | ρc ∈ {0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.26, 0.30, 0.35, 0.40, 0.50, 0.71} |
| Gaussian low-pass | `H = exp(−2π²σ²ρ²)` (σ in pixels) | σ ∈ {0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.7, 2.0, 2.5, 3.0, 4.0} |
| Butterworth | `H = 1 / (1 + (ρ/ρc)^(2n))` | ρc ∈ the ideal grid without 0.71; n ∈ {1, 2, 4, 8} |
| Wiener, measured noise spectrum | `H = max(0, 1 − α·N(u,v) / P(u,v))`, `P` = periodogram of the input smoothed by a Gaussian of 1.5 frequency bins; `N` = noise level × measured spectral shape (mean 1) of the standardized residuals of the other 11 scenes, same channel | α ∈ {0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4, 6} |
| Wiener, white noise | same, with a flat `N` | same α grid |
| Gaussian blur (space) | separable sampled Gaussian kernel, radius ⌈5σ⌉, normalized to sum 1, mirror boundary | the Gaussian σ grid |
| Median | square window, mirror boundary | 3, 5, 7 |
| Non-local means | weights `exp(−max(d² − 2σ², 0)/h²)`, `d²` = mean squared difference between patches, `h = c·σ` | patch 3 or 5; search window 11 or 21; c ∈ {0.3, 0.45, 0.6, 0.8, 1.0, 1.3} |
| Wavelets | orthogonal DWT (Haar, or the 4-tap Daubechies wavelet D4, called `db2` in PyWavelets), periodized on the 512 × 512 mirror extension; BayesShrink soft threshold per detail subband, `T = σ²/σ_x`, `σ_x = sqrt(max(mean(w²) − σ², 0))` (all coefficients set to 0 when `σ_x = 0`) | levels 1 to 5 |

The five frequency-domain filters (ideal, Gaussian, Butterworth and the two Wiener filters) are called **Fourier filters** below.

## 6. Parameter selection

- **Oracle:** per plane, the grid value with the lowest mean squared error against the reference. Upper bound; primary for H1 to H3 ("each filter at its best setting").
- **Physical cut:** the radially averaged periodogram of the input (64 bins up to ρ = 0.5, smoothed over 3 bins) is compared with the white noise level of the domain; `ρ_phys` is the smallest ρ where the input power falls to twice the noise power (signal power = noise power). Ideal: ρc = ρ_phys. Butterworth: ρc = ρ_phys, n = 2. Gaussian: the σ with `H(ρ_phys) = 0.5`. Both Wiener filters: α = 1. If there is no crossing, ρ_phys = 0.5. Values are used as computed, not snapped to the grid.
- **SURE:** Stein's unbiased risk estimate with a Monte-Carlo divergence (one probe `b ~ N(0, 1)` per plane, step ε = 10⁻³ times the noise standard deviation). VST domain: `SURE = ‖f(z) − z‖²/N − 1 + 2·div/N`. Linear domain: heteroscedastic Gaussian approximation with per-pixel variance `a'·max(g(y), 0) + b'`. Computed for every method except non-local means (cost).
- **Leave-one-scene-out cross-validation (LOSO):** for each held-out scene, the single grid value (shared by the four planes) with the best mean crop PSNR on the other 11 scenes.

## 7. Metrics

- **PSNR** on linear data, peak 1 (the normalized white level): `10·log10(1 / MSE)`, with the MSE over the 4 planes of a crop (per plane for the channel analysis). No clipping.
- **SSIM** per plane on linear data, Gaussian window σ = 1.5, K1 = 0.01, K2 = 0.03, data range `L` = 99.5th percentile of the reference crop (the four planes); mean of the four planes. Reported at the PSNR-selected parameter.
- **Edge and flat zones (fixed mask):** from the reference only: mean of the 4 planes, Gaussian smoothing σ = 1, gradient magnitude by central differences; **edges** = top 15 % of the crop, **flat** = bottom 50 %. PSNR is computed over each zone.
- **Error per radial band:** 8 bands of width 0.0625 in ρ (the last one also takes the corners above 0.5), energy of the error spectrum of the estimate divided by that of the noisy input, per plane.
- **Compute time:** median of 5 runs per method on one fixed plane at its median oracle parameter. It depends on the machine; it is stored apart (`results/timing.json`) and is not part of the reproducibility hash check.

## 8. Unit of analysis and statistics

- **Unit of analysis: the scene** (12, minus any alignment exclusion). Crop-level differences are averaged within each scene.
- **Intervals:** two-stage cluster bootstrap (scenes with replacement, then crops with replacement within each drawn scene), 10 000 resamples, percentile 95 % interval, seed tag fixed.
- **Tests:** exact two-sided Wilcoxon signed-rank test on the scene-level differences (zeros dropped, average ranks for ties, exact distribution by enumeration of sign patterns). Holm correction within each hypothesis family. α = 0.05.
- **Effect size:** mean difference in dB with its interval, and the matched-pairs rank-biserial correlation.
- **Trend with ISO (H2):** Spearman correlation between the scene-level gain and the ISO, one-sided permutation test (10 000 permutations).

## 9. Hypotheses and criteria

**H1.** The Wiener filter with the measured noise spectrum beats the fixed cuts (ideal, Gaussian, Butterworth) in PSNR.
*Test:* VST domain, oracle; three paired comparisons (Wiener measured − each cut), Holm family of 3.
*Supported* if the three mean differences are positive with Holm-adjusted p < 0.05; *partially supported* if one or two are; *not supported* otherwise. If not supported, the report says which cut is better or equivalent, with its interval.

**H2.** The generalized Anscombe transform improves the Fourier filters, and more so at higher ISO.
*Test:* for each of the five Fourier filters, PSNR(VST) − PSNR(linear), oracle; Holm family of 5. Trend: Spearman correlation between the scene-level gain (mean over the five filters) and the ISO.
*Supported* if the five gains are positive with Holm-adjusted p < 0.05 **and** the correlation is positive with p < 0.05; *partially supported* if only the first part holds (or only some filters improve); *not supported* if no filter improves. If the trend goes the other way (larger gain at low ISO), the report says so.

**H3.** Non-local means and wavelets beat the Fourier filters in edge zones.
*Test:* edge-zone PSNR, VST domain, oracle. Comparisons: non-local means − best Fourier filter; best wavelet − best Fourier filter. "Best" = the highest mean crop PSNR over all crops (rule fixed here, applied to the results). Holm family of 2.
*Supported* if both differences are positive with Holm-adjusted p < 0.05; *partially* if one; *not supported* otherwise.

**H4.** The parameter chosen with SURE stays within 0.5 dB of the oracle.
*Test:* for each of the five Fourier filters (VST domain), the crop-level gap PSNR(oracle) − PSNR(SURE), scene-level mean with its bootstrap interval.
*Supported* if the upper bound of the 95 % interval is below 0.5 dB for all five filters; *partially* if for some; *not supported* if for none.

**H5.** The real sensor noise is not white (the residual spectrum is not flat).
*Test:* standardized residuals `r / σ_model` (all-scene calibration) in flat tiles: 32 × 32 tiles whose mean reference gradient is in the lowest third of the crop; tile mean removed, Hann window, periodogram, radial average. Statistic per channel: `log2(P_low / P_high)`, with low = 0 < ρ ≤ 0.125 and high = 0.375 ≤ ρ ≤ 0.5. White noise gives 0.
*Supported* if the 95 % bootstrap interval excludes 0 in the four channels; *partially* if in one to three; *not supported* if in none. Also reported: the same statistic on whole crops, the power on the two frequency axes relative to the rest (row and column patterns), the G1–G2 residual correlation and the outlier fraction.

## 10. Secondary comparisons (all with intervals and tests)

1. Frequency against space: best Fourier filter against Gaussian blur, median and non-local means.
2. With and without the GAT, for every method.
3. Wiener with the measured spectrum against Wiener with white noise.
4. Fourier filters against wavelets.
5. Gaussian low-pass against Gaussian blur (correctness control): at every common σ ≥ 1.5, the per-plane PSNR difference must stay within 0.05 dB in absolute value; if not, the report flags a defect.
6. Oracle against physical cut against SURE, and LOSO cross-validation.
7. By exposure ratio, by ISO range (low ≤ 500, medium 800 to 2000, high ≥ 4000) and by channel.
8. Synthetic against real noise: residual spectrum and two-sample Kolmogorov-Smirnov statistic `D` on standardized residuals in flat pixels, per channel. `D < 0.05` is read as close; the p-value is reported but, with this many pixels, it is not used for the conclusion.
9. Quality against compute cost.
10. Published state of the art: figures quoted from their sources (SID and BM3D), never recomputed, with an explicit note that they are not comparable one to one (different images, sRGB output of a full pipeline, different metrics domain).

## 11. What is reported in every case

Every hypothesis gets its verdict (supported, partially supported, not supported) with the effect, its interval and the adjusted p-value, whatever the direction. If the Fourier filters do not win, the report says so in the abstract. No method is described as learned or intelligent; none is.

## 12. Unit tests fixed in advance

- Own radix-2 FFT against `numpy.fft.fft2` on random 256 × 256 data: maximum absolute error ≤ 10⁻⁹ × max |X|.
- Gaussian low-pass in frequency against Gaussian blur in space (convolution theorem), σ ∈ {1.5, 2, 3}, mirror extension: maximum absolute difference ≤ 10⁻³ and RMS difference ≤ 10⁻⁴ (data in [0, 1]).
- GAT: algebraic round trip exact to 10⁻¹²; exact unbiased inverse recovers λ within 1 % on simulated Poisson-Gaussian data for λ ≥ 1.
- Wiener (α = 1, white) on the synthetic scene with known white noise: PSNR gain ≥ 3 dB over the noisy input.
- Noise calibration on synthetic data with known parameters: α within 5 %, read-noise variance within 10 %.

## Deviations

**D1 (2026-12-08, 07:18 Lima, before any calibration, filter or metric was computed on the real data).** Section 3 used the squared normalized median absolute deviation as the per-bin variance. The unit test of Section 12 (recovery of known parameters on synthetic Poisson-Gaussian data) failed: with fewer than one photon per pixel, as in the darkest bins at high ISO, the distribution is discrete and the MAD underestimates the variance by up to 70 % (`alpha` came out 68 % low), while the plain variance stays unbiased. **Change:** the per-bin variance is the plain sample variance after an iterative clip (3 passes) of residuals farther than 10 standard deviations from the bin median, which removes only gross outliers such as hot pixels. Everything else in Section 3 is unchanged.

**D2 (2026-12-08, 07:21 Lima, after the data preparation and before any filter or metric was computed).** A diagnostic of the data preparation (not of any denoising result) showed that the short exposures carry a black-level offset: in regions where the long exposure is dark, the short exposure averages 0.8 to 3.8 raw units *below* the declared black level of 512, while the useful signal of the short exposure is only a few raw units (its crop mean is below 1 raw unit in three scenes). With the gain of Section 1 fitted through the origin, that offset inflates the gain (for example ×476 for a nominal ×250). **Change:** per scene, the gain and one offset per plane are fitted jointly by least squares of the short exposure on the long one, `s_p = l_p / k + c_p`, over the pixels with long value ≤ 0.90; the input is `y = k·(s − c_p)` and the noise calibration uses `s − c_p`. The fitted gains fall within about 10 % of the nominal ratios. The report lists, per scene, the gain without and with the offset, and the offsets.

**D3 (2026-12-08, after all confirmatory results, the verdicts and the report were final).** An exploratory analysis was added: six crops of real sensor noise from a second camera (Sony ILCE-7RM5, ISO 10000, 1/1000 s; `data/extra-camera/`, see `DATA.md`), filtered with Wiener with a white-noise spectrum (alpha 3), the Gaussian low-pass (sigma 1.7 pixels), Butterworth with the physical cut (order 2) and non-local means with the most frequent leave-one-scene-out choice, all in the linear domain (`tools/extra_camera_denoise.py`, outputs in `results/extra_camera/`). These crops have no long-exposure reference, so there is no PSNR or SSIM, only no-reference measures (noise variance in flat areas, power kept per frequency band, method noise). The noise level is estimated from each crop with the median absolute deviation, which, as D1 explains, underestimates the variance at very low photon counts. **This analysis is outside the confirmatory analysis:** it does not change any hypothesis, criterion, result file, verdict or figure of the study, and no conclusion of the study rests on it.
