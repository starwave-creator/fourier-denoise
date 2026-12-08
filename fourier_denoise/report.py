"""Build the technical report (IEEE conference layout, two columns) as HTML from the result files.

Every number in the report is read from results/*.json at build time; the
prose that depends on a verdict is chosen from the verdict itself. The HTML
is printed to PDF with a Chromium-based browser (see report/README.md).
"""

from __future__ import annotations

import html
import re
from pathlib import Path

from . import config
from .io import PLANES
from .tables import read_json, text_bytes

L = config.METHOD_LABELS
REPORT_DIR = Path(__file__).resolve().parents[1] / "report"
TITLE = "Fourier-Domain Denoising of Low-Light Raw Images: A Pre-Registered Comparison on SID Crops"
AUTHOR = "Diego Ramos Lama"
AFFILIATION = "Independent Researcher, Lima, Peru"
ORCID = "0009-0007-8949-9707"
REPO = "https://github.com/starwave-creator/fourier-denoise"

REFERENCES = [
    ("sid", 'C. Chen, Q. Chen, J. Xu, and V. Koltun, "Learning to see in the dark," in <i>Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2018, pp. 3291&ndash;3300.'),
    ("wiener", "N. Wiener, <i>Extrapolation, Interpolation, and Smoothing of Stationary Time Series</i>. Cambridge, MA, USA: MIT Press, 1949."),
    ("gonzalez", "R. C. Gonzalez and R. E. Woods, <i>Digital Image Processing</i>, 4th ed. New York, NY, USA: Pearson, 2018."),
    ("butterworth", 'S. Butterworth, "On the theory of filter amplifiers," <i>Wireless Engineer</i>, vol. 7, pp. 536&ndash;541, 1930.'),
    ("cooley", 'J. W. Cooley and J. W. Tukey, "An algorithm for the machine calculation of complex Fourier series," <i>Math. Comput.</i>, vol. 19, no. 90, pp. 297&ndash;301, 1965.'),
    ("foi2008", 'A. Foi, M. Trimeche, V. Katkovnik, and K. Egiazarian, "Practical Poissonian-Gaussian noise modeling and fitting for single-image raw-data," <i>IEEE Trans. Image Process.</i>, vol. 17, no. 10, pp. 1737&ndash;1754, Oct. 2008.'),
    ("wei", 'K. Wei, Y. Fu, J. Yang, and H. Huang, "A physics-based noise formation model for extreme low-light raw denoising," in <i>Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2020, pp. 2758&ndash;2767.'),
    ("anscombe", 'F. J. Anscombe, "The transformation of Poisson, binomial and negative-binomial data," <i>Biometrika</i>, vol. 35, no. 3/4, pp. 246&ndash;254, 1948.'),
    ("murtagh", 'F. Murtagh, J.-L. Starck, and A. Bijaoui, "Image restoration with noise suppression using a multiresolution support," <i>Astron. Astrophys. Suppl. Ser.</i>, vol. 112, pp. 179&ndash;189, 1995.'),
    ("makitalo", 'M. M&auml;kitalo and A. Foi, "Optimal inversion of the generalized Anscombe transformation for Poisson-Gaussian noise," <i>IEEE Trans. Image Process.</i>, vol. 22, no. 1, pp. 91&ndash;103, Jan. 2013.'),
    ("buades", 'A. Buades, B. Coll, and J.-M. Morel, "A non-local algorithm for image denoising," in <i>Proc. IEEE Comput. Soc. Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2005, vol. 2, pp. 60&ndash;65.'),
    ("daubechies", 'I. Daubechies, "Orthonormal bases of compactly supported wavelets," <i>Commun. Pure Appl. Math.</i>, vol. 41, no. 7, pp. 909&ndash;996, 1988.'),
    ("chang", 'S. G. Chang, B. Yu, and M. Vetterli, "Adaptive wavelet thresholding for image denoising and compression," <i>IEEE Trans. Image Process.</i>, vol. 9, no. 9, pp. 1532&ndash;1546, Sep. 2000.'),
    ("bm3d", 'K. Dabov, A. Foi, V. Katkovnik, and K. Egiazarian, "Image denoising by sparse 3-D transform-domain collaborative filtering," <i>IEEE Trans. Image Process.</i>, vol. 16, no. 8, pp. 2080&ndash;2095, Aug. 2007.'),
    ("stein", 'C. M. Stein, "Estimation of the mean of a multivariate normal distribution," <i>Ann. Statist.</i>, vol. 9, no. 6, pp. 1135&ndash;1151, 1981.'),
    ("ramani", 'S. Ramani, T. Blu, and M. Unser, "Monte-Carlo SURE: A black-box optimization of regularization parameters for general denoising algorithms," <i>IEEE Trans. Image Process.</i>, vol. 17, no. 9, pp. 1540&ndash;1554, Sep. 2008.'),
    ("ssim", 'Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, "Image quality assessment: From error visibility to structural similarity," <i>IEEE Trans. Image Process.</i>, vol. 13, no. 4, pp. 600&ndash;612, Apr. 2004.'),
    ("wilcoxon", 'F. Wilcoxon, "Individual comparisons by ranking methods," <i>Biometrics Bull.</i>, vol. 1, no. 6, pp. 80&ndash;83, 1945.'),
    ("holm", 'S. Holm, "A simple sequentially rejective multiple test procedure," <i>Scand. J. Statist.</i>, vol. 6, no. 2, pp. 65&ndash;70, 1979.'),
    ("davison", "A. C. Davison and D. V. Hinkley, <i>Bootstrap Methods and Their Application</i>. Cambridge, U.K.: Cambridge Univ. Press, 1997."),
    ("massey", 'F. J. Massey, "The Kolmogorov-Smirnov test for goodness of fit," <i>J. Amer. Statist. Assoc.</i>, vol. 46, no. 253, pp. 68&ndash;78, 1951.'),
    ("brooks", 'T. Brooks, B. Mildenhall, T. Xue, J. Chen, D. Sharlet, and J. T. Barron, "Unprocessing images for learned raw denoising," in <i>Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2019, pp. 11036&ndash;11045.'),
    ("sidd", 'A. Abdelhamed, S. Lin, and M. S. Brown, "A high-quality denoising dataset for smartphone cameras," in <i>Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2018, pp. 1692&ndash;1700.'),
]


# ---------------------------------------------------------------------------- formatting helpers
def n(v, d=2) -> str:
    """Fixed decimals with a typographic minus; a value that rounds to zero has no sign."""
    s = f"{v:.{d}f}"
    if s.startswith("-"):
        s = s[1:] if float(s) == 0 else "&minus;" + s[1:]
    return s


def ci(r: dict, d=2, lo="low", hi="high") -> str:
    return f"[{n(r[lo], d)}, {n(r[hi], d)}]"


def pv(p) -> str:
    if p is None:
        return "&ndash;"
    return "&lt;0.001" if p < 0.001 else f"{p:.3f}"


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


COUNT_WORDS = {9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}


def p_eq(p) -> str:
    """'p = 0.012' or 'p &lt; 0.001' inside a sentence."""
    return "<i>p</i> &lt; 0.001" if p < 0.001 else f"<i>p</i> = {p:.3f}"


def in_sentence(label: str) -> str:
    """A method label inside a sentence: lower case, except names of people (Butterworth, Wiener)."""
    return label if label.split()[0] in ("Butterworth", "Wiener") else label[0].lower() + label[1:]


class Cites:
    """IEEE numbering in order of first citation."""

    def __init__(self):
        self.order: list[str] = []
        self.keys = {k for k, _ in REFERENCES}

    def __call__(self, *keys: str) -> str:
        nums = []
        for k in keys:
            if k not in self.keys:
                raise KeyError(k)
            if k not in self.order:
                self.order.append(k)
            nums.append(self.order.index(k) + 1)
        return "[" + "], [".join(str(x) for x in nums) + "]"

    def listing(self) -> str:
        text = dict(REFERENCES)
        unused = [k for k, _ in REFERENCES if k not in self.order]
        if unused:
            raise ValueError(f"references never cited: {unused}")
        items = "\n".join(f'<li><span class="refnum">[{i + 1}]</span> {text[k]}</li>' for i, k in enumerate(self.order))
        return f'<ol class="refs">\n{items}\n</ol>'


class Numbering:
    def __init__(self):
        self.fig = 0
        self.tab = 0
        self.eq = 0

    def figure(self) -> int:
        self.fig += 1
        return self.fig

    def table(self) -> int:
        self.tab += 1
        return self.tab

    def equation(self) -> int:
        self.eq += 1
        return self.eq


ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


def table_html(num: int, caption: str, head: list[str], rows: list[list[str]], wide: bool = False, align=None) -> str:
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "\n".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    cls = "table wide" if wide else "table"
    return (f'<div class="{cls}"><div class="tcap">TABLE {ROMAN[num - 1] if num <= 10 else num}<br><span class="sc">{caption}</span></div>\n'
            f"<table><thead><tr>{th}</tr></thead><tbody>\n{body}\n</tbody></table></div>")


def figure_html(num: int, src: str, caption: str, wide: bool = False, alt: str = "") -> str:
    cls = "fig wide" if wide else "fig"
    return f'<figure class="{cls}"><img src="{src}" alt="{esc(alt or caption)}"><figcaption>Fig. {num}. {caption}</figcaption></figure>'


def equation(num: int, mathml: str) -> str:
    return f'<div class="eq"><math display="block">{mathml}</math><span class="eqn">({num})</span></div>'


# ---------------------------------------------------------------------------- the report
def build_report(results: Path) -> Path:
    R = {name: read_json(results / f"{name}.json") for name in
         ("analysis", "verdicts", "noise_results", "noise_calibration", "data_preparation", "timing", "state_of_the_art", "figure_data", "selections")}
    an, vd, nz, cal, dp = R["analysis"], R["verdicts"], R["noise_results"], R["noise_calibration"], R["data_preparation"]
    cite = Cites()
    num = Numbering()
    # The package's results/ feed report/; any other results folder gets its own report/ inside it,
    # so a run into a new folder never overwrites the published report and never writes absolute paths.
    same_package = results.resolve().parent == REPORT_DIR.parent
    out_dir = REPORT_DIR if same_package else results / "report"
    fig_dir = f"../{results.name}/figures" if same_package else "../figures"
    summ = {(r["domain"], r["method"]): r for r in an["summary"]}
    bf, bw = an["best_fourier"], an["best_wavelet"]
    n_crops = len(dp["included_crops"])
    n_scenes = len([s for s, v in dp["scenes"].items() if v["crops_included"] > 0])
    n_excl = len(dp["excluded_crops"])
    h = {k: v["verdict"] for k, v in vd.items()}
    best_overall = max((r for r in an["summary"] if r["domain"] == "vst"), key=lambda r: r["psnr_mean"])
    fourier_wins = best_overall["method"] in config.FOURIER_METHODS
    noisy = an["noisy"]
    c1 = {r["against"]: r for r in an["comparisons"]["C1"]}
    c3 = {r["domain"]: r for r in an["comparisons"]["C3"]}
    c4 = {r["method"]: r for r in an["comparisons"]["C4"]}
    c2 = {r["method"]: r for r in an["comparisons"]["C2"]}
    c6 = {(e["domain"], e["method"]): e for e in an["comparisons"]["C6"]}
    h1 = {r["against"]: r for r in an["hypotheses"]["H1"]["tests"]}
    h2 = {r["method"]: r for r in an["hypotheses"]["H2"]["tests"]}
    h3 = {r["method"]: r for r in an["hypotheses"]["H3"]["tests"]}
    h4 = {r["method"]: r for r in an["hypotheses"]["H4"]["tests"]}
    trend = an["hypotheses"]["H2"]["trend"]
    h5 = {t["channel"]: t for t in nz["H5"]["tests"]}
    per_scene = cal["per_scene_fit_exploratory"]
    misfit = sorted((s for s, v in per_scene.items() if v["median_variance_ratio"] > 1.25), key=lambda s: -per_scene[s]["median_variance_ratio"])
    sure_gap_mean = sum(r["mean"] for r in h4.values()) / len(h4)

    # ------------------------------------------------------------------ abstract
    nlm_gain = summ[("vst", "nlm")]["gain"]
    bf_gain = summ[("vst", bf)]["gain"]
    abstract = (
        f"This report tests whether classical Fourier-domain filters are competitive for denoising low-light raw images, "
        f"under rules written before any result was computed. On {n_crops} crops from {n_scenes} scenes of the Sony subset of the "
        f"See-in-the-Dark dataset, {COUNT_WORDS[len(config.ALL_METHODS)]} methods (ideal, Gaussian and Butterworth low-pass filters, two Wiener filters, Gaussian blur, "
        f"median, non-local means and two wavelet shrinkages) were run on each Bayer plane, with and without the generalized Anscombe "
        f"transform, and scored in PSNR on linear data with scenes as the unit of analysis. "
        f"With each parameter at its best value, the best Fourier filter ({L[bf]}) gained {n(bf_gain['mean'])} dB over the noisy input "
        f"(95% CI {ci(bf_gain)}), and non-local means gained {n(nlm_gain['mean'])} dB ({ci(nlm_gain)}). "
        + ("The Fourier filters were the best family. " if fourier_wins else
           f"The Fourier filters did not win: {in_sentence(L[best_overall['method']])} had the highest PSNR. ")
        + {"supported": "The Wiener filter with a measured noise spectrum beat the three fixed cuts",
           "partially supported": "The Wiener filter with a measured noise spectrum beat only some of the fixed cuts",
           "not supported": "The Wiener filter with a measured noise spectrum did not beat the fixed cuts"}[h["H1"]] + f" (H1: {h['H1']}). "
        + {"supported": "The variance-stabilizing transform improved the Fourier filters, more so at high ISO",
           "partially supported": "The variance-stabilizing transform improved some Fourier filters, without a larger effect at high ISO",
           "not supported": "The variance-stabilizing transform did not improve the Fourier filters"}[h["H2"]] + f" (H2: {h['H2']}). "
        + {"supported": "Non-local means and wavelets beat the best Fourier filter in edge zones",
           "partially supported": "Only one of non-local means and wavelets beat the best Fourier filter in edge zones",
           "not supported": "Neither non-local means nor wavelets beat the best Fourier filter in edge zones with statistical support"}[h["H3"]] + f" (H3: {h['H3']}). "
        + (f"Parameters chosen by SURE stayed within 0.5 dB of the best setting (H4: {h['H4']}). " if h["H4"] == "supported" else
           f"Parameters chosen by SURE fell short of the best setting by {n(sure_gap_mean)} dB on average (H4: {h['H4']})"
           + (", a gap concentrated in scenes where the noise model underestimates the variance. " if misfit else ". "))
        + {"supported": "The residual noise spectrum is not white in any channel",
           "partially supported": "The residual noise spectrum departs from white in some channels",
           "not supported": "The residual noise spectrum is consistent with white noise"}[h["H5"]] + f" (H5: {h['H5']})."
    )
    words = len(re.sub(r"<[^>]+>|&\w+;", " ", abstract).split())
    if words > 250:
        raise ValueError(f"abstract has {words} words")

    # ------------------------------------------------------------------ tables
    method_rows = []
    for m in config.ALL_METHODS:
        v, li = summ[("vst", m)], summ[("linear", m)]
        method_rows.append([L[m], n(v["psnr_mean"]), f"{n(v['gain']['mean'])} {ci(v['gain'])}", n(v["ssim_mean"], 3), n(v["psnr_edge_mean"]), n(li["psnr_mean"])])
    method_rows.append([L["noisy"], n(noisy["psnr_mean"]), "&ndash;", n(noisy["ssim_mean"], 3), n(noisy["psnr_edge_mean"]), n(noisy["psnr_mean"])])

    def hyp_rows():
        rows = []
        for m, r in h1.items():
            rows.append(["H1", f"Wiener (measured) &minus; {L[m]}", f"{n(r['mean'])} {ci(r)}", pv(r["p_holm"])])
        for m, r in h2.items():
            rows.append(["H2", f"{L[m]}: VST &minus; linear", f"{n(r['mean'])} {ci(r)}", pv(r["p_holm"])])
        rows.append(["H2", "Spearman &rho; (gain, ISO)", n(trend["rho"]), pv(trend["p_one_sided"]) + " (one-sided)"])
        for m, r in h3.items():
            rows.append(["H3", f"Edges: {L[m]} &minus; {L[bf]}", f"{n(r['mean'])} {ci(r)}", pv(r["p_holm"])])
        for m, r in h4.items():
            rows.append(["H4", f"{L[m]}: oracle &minus; SURE", f"{n(r['mean'])} {ci(r)}", "&ndash;"])
        for ch, t in h5.items():
            rows.append(["H5", f"{ch}: log<sub>2</sub>(P<sub>low</sub>/P<sub>high</sub>)", f"{n(t['mean'], 3)} {ci(t, 3)}", pv(t["p_holm"])])
        return rows

    scene_rows = []
    for s, v in sorted(dp["scenes"].items(), key=lambda kv: (kv[1]["nominal_ratio"], kv[0])):
        ps = per_scene.get(s)
        scene_rows.append([s, str(v["iso"]), f"&times;{v['nominal_ratio']}", n(v["gain_through_origin"], 1), n(v["gain_with_offset"], 1),
                           n(sum(v["offsets_raw_units"]) / 4, 2), f"{v['crops_included']}/4", n(ps["median_variance_ratio"], 2) if ps else "&ndash;"])

    sel_rows = []
    for m in config.FOURIER_METHODS + ("blur", "median", "nlm", "wavelet_haar", "wavelet_d4"):
        e = c6[("vst", m)]
        cells = [L[m], n(e["oracle_psnr"])]
        for rule in ("physical", "sure", "loso"):
            cells.append(f"{n(e[rule + '_psnr'])} ({n(e[rule]['mean'])})" if rule in e else "&ndash;")
        sel_rows.append(cells)

    c7 = an["comparisons"]["C7"]
    focus = [bf, "nlm", bw]
    strat_rows = []
    for group, label in (("ratio", "Ratio &times;"), ("iso", "ISO "), ("channel", "")):
        for key, d in c7[group].items():
            name = {"low": "ISO &le; 500", "medium": "ISO 800&ndash;2000", "high": "ISO &ge; 4000"}.get(key, f"{label}{key}") if group != "channel" else f"Channel {key}"
            strat_rows.append([name, str(d[focus[0]]["scenes"])] + [f"{n(d[m]['mean'])} {ci(d[m])}" for m in focus])

    timing = {r["method"]: r for r in R["timing"]["methods"]}
    cost_rows = [[L[m], f"{timing[m]['median_seconds'] * 1000:.1f}", n(summ[("vst", m)]["gain"]["mean"]), esc(timing[m]["params"].replace("|", ", "))] for m in config.ALL_METHODS]

    ks_rows = []
    for ch in PLANES:
        k = nz["C8"][ch]
        ks_rows.append([ch, n(k["ks"]["d"], 4), "yes" if k["ks"]["close"] else "no", n(k["real_std"], 3), n(k["synthetic_std"], 3),
                        f"{n(k['log2_ratio_real_minus_synthetic']['mean'], 3)} {ci(k['log2_ratio_real_minus_synthetic'], 3)}"])

    sota_rows = [[esc(q["method"]), esc(q["data"]), n(q["psnr_db"]), n(q["ssim"], 3) if q["ssim"] is not None else "&ndash;"] for q in R["state_of_the_art"]["quoted"]]

    c5 = an["comparisons"]["C5"]
    c5_max = max(r["max_abs_db"] for r in c5["rows"] if r["sigma"] >= config.CONTROL_SIGMA_MIN)
    vis = R["figure_data"]["visual"]
    vis_psnr = {p["method"]: p["psnr_mean_plane_db"] for p in vis["panels"]}
    excl_rows = [[a["crop"], n(a["dy"]), n(a["dx"]), n(a["shift"]), n(a["peak"], 3)] for a in dp["alignment"] if a["excluded"]]
    low_peak = sum(1 for a in dp["alignment"] if a["excluded"] and a["peak"] < 0.1)

    def verdict_sentence(key):
        return {"supported": "is supported", "partially supported": "is partially supported", "not supported": "is not supported"}[h[key]]

    # ------------------------------------------------------------------ body
    body = []
    add = body.append
    add('<h2>I. Introduction</h2>')
    add(f"<p>Photographs taken in very low light are dominated by photon shot noise and read noise. Convolutional networks trained on pairs of short and long exposures can turn such raw data into clean images {cite('sid')}, but they are large, need training data from the same sensor and are hard to inspect. Classical filters are small and transparent: a Fourier-domain filter multiplies the spectrum of the image by a transfer function, which by the convolution theorem is the same as convolving the image with a fixed kernel {cite('gonzalez')}. The question addressed here is narrow: <em>on real low-light raw data, how much of the noise do Fourier-domain filters remove, compared with spatial and wavelet methods, and does the choice of noise model or parameter rule matter?</em></p>")
    add(f"<p>The study was pre-registered: hypotheses, metrics, statistical tests and decision criteria were written down before any denoising result was computed, and every later change is listed as a dated deviation (Section IV-E). The answer is reported whatever its direction{'' if fourier_wins else '; in this data the Fourier filters were not the best family'}. Nothing here is a learned method: all filters are fixed formulas with at most three parameters.</p>")

    add('<h2>II. Related Work</h2>')
    add(f"<p>The Wiener filter {cite('wiener')} is the linear minimum mean squared error estimator for a stationary signal in additive noise; with an estimated signal spectrum it becomes an empirical frequency-domain shrinkage. Ideal, Gaussian and Butterworth {cite('butterworth')} low-pass filters are the textbook fixed cuts {cite('gonzalez')}; all are computed here with the fast Fourier transform {cite('cooley')}. Raw sensor noise is well described by a Poisson-Gaussian model {cite('foi2008')}, although real low-light data also contain row patterns, quantization and other components {cite('wei')}. The Anscombe transform {cite('anscombe')} and its generalized form for Poisson-Gaussian data {cite('murtagh')} make the noise approximately Gaussian with unit variance; the exact unbiased inverse {cite('makitalo')} avoids the bias of the algebraic inverse at low counts.</p>")
    add(f"<p>Non-local means {cite('buades')} averages pixels with similar neighbourhoods; wavelet shrinkage with compactly supported wavelets {cite('daubechies')} and the BayesShrink threshold {cite('chang')} adapts to each subband; BM3D {cite('bm3d')} combines both ideas. Stein's unbiased risk estimate {cite('stein')}, computed with a Monte-Carlo divergence {cite('ramani')}, chooses parameters without a clean reference. Learned raw denoisers are trained on synthetic {cite('brooks')} or real pairs {cite('sid', 'sidd')}; they are outside the scope of this study.</p>")

    add('<h2>III. Method</h2>')
    add('<h3>A. Noise model</h3>')
    e1 = num.equation()
    add(f"<p>For a channel <i>c</i> and normalized short-exposure value <i>s</i> with clean mean &mu;, the variance is modelled as</p>")
    add(equation(e1, "<mrow><mi>Var</mi><mo>[</mo><mi>s</mi><mo>|</mo><mi>&mu;</mi><mo>]</mo><mo>=</mo><msub><mi>&alpha;</mi><mi>c</mi></msub><mi>I</mi><mi>&mu;</mi><mo>+</mo><msub><mi>&beta;</mi><mrow><mn>0</mn><mi>c</mi></mrow></msub><mo>+</mo><msub><mi>&beta;</mi><mrow><mn>1</mn><mi>c</mi></mrow></msub><msup><mi>I</mi><mn>2</mn></msup></mrow>"))
    add(f"<p>where <i>I</i> is the ISO setting: the shot-noise factor grows with the analog gain, and the read noise has parts after and before the gain stage. With the long exposure <i>l</i> and the fitted exposure gain <i>k</i>, the residual <i>r</i> = <i>s</i> &minus; <i>l</i>/<i>k</i> has variance</p>")
    e2 = num.equation()
    add(equation(e2, "<mrow><mi>Var</mi><mo>[</mo><mi>r</mi><mo>]</mo><mo>=</mo><mi>a</mi><mi>&mu;</mi><mo>(</mo><mn>1</mn><mo>+</mo><mfrac><mn>1</mn><mi>k</mi></mfrac><mo>)</mo><mo>+</mo><mi>b</mi><mo>(</mo><mn>1</mn><mo>+</mo><mfrac><mn>1</mn><msup><mi>k</mi><mn>2</mn></msup></mfrac><mo>)</mo></mrow>"))
    add(f"<p>with <i>a</i> = &alpha;<sub><i>c</i></sub><i>I</i> and <i>b</i> = &beta;<sub>0<i>c</i></sub> + &beta;<sub>1<i>c</i></sub><i>I</i><sup>2</sup>. The twelve parameters are fitted by weighted least squares on binned residual variances, with non-negativity enforced by an exhaustive active-set search; the parameters used on a scene come from the other scenes.</p>")
    add('<h3>B. Variance stabilization</h3>')
    e3 = num.equation()
    add(f"<p>For the gain-scaled input <i>y</i> = <i>ks</i> with parameters <i>a</i>&prime; = <i>ka</i> and <i>b</i>&prime; = <i>k</i><sup>2</sup><i>b</i>, the generalized Anscombe transform {cite('murtagh')} of <i>z</i> = <i>y</i>/<i>a</i>&prime; with &sigma;<sub><i>g</i></sub><sup>2</sup> = <i>b</i>&prime;/<i>a</i>&prime;<sup>2</sup> is</p>")
    add(equation(e3, "<mrow><mi>f</mi><mo>(</mo><mi>z</mi><mo>)</mo><mo>=</mo><mn>2</mn><msqrt><mrow><mi>max</mi><mo>(</mo><mi>z</mi><mo>+</mo><mfrac><mn>3</mn><mn>8</mn></mfrac><mo>+</mo><msubsup><mi>&sigma;</mi><mi>g</mi><mn>2</mn></msubsup><mo>,</mo><mn>0</mn><mo>)</mo></mrow></msqrt></mrow>"))
    e4 = num.equation()
    add(f"<p>and the estimate is mapped back with the exact unbiased inverse {cite('makitalo')}: the value &lambda; such that</p>")
    add(equation(e4, "<mrow><mi>E</mi><mo>[</mo><mi>f</mi><mo>(</mo><mi>z</mi><mo>)</mo><mo>|</mo><mi>&lambda;</mi><mo>]</mo><mo>=</mo><mi>D</mi></mrow>"))
    add("<p>where <i>D</i> is the denoised value; the expectation is tabulated with a Poisson sum and 32-point Gauss-Hermite quadrature. Every method runs in the linear domain (on <i>y</i>) and in the VST domain (on <i>f</i>(<i>z</i>)).</p>")
    add('<h3>C. Filters</h3>')
    e5 = num.equation()
    add("<p>Each Bayer plane (256 &times; 256) is extended by half-sample mirror symmetry to 512 &times; 512, transformed, multiplied by a transfer function <i>H</i>(<i>u</i>, <i>v</i>) and transformed back. With &rho; = (<i>u</i><sup>2</sup> + <i>v</i><sup>2</sup>)<sup>1/2</sup> in cycles per pixel, the Gaussian and Butterworth transfer functions are</p>")
    add(equation(e5, "<mrow><msub><mi>H</mi><mi>G</mi></msub><mo>=</mo><msup><mi>e</mi><mrow><mo>&minus;</mo><mn>2</mn><msup><mi>&pi;</mi><mn>2</mn></msup><msup><mi>&sigma;</mi><mn>2</mn></msup><msup><mi>&rho;</mi><mn>2</mn></msup></mrow></msup><mo>,</mo><mspace width='1em'/><msub><mi>H</mi><mi>B</mi></msub><mo>=</mo><mfrac><mn>1</mn><mrow><mn>1</mn><mo>+</mo><msup><mrow><mo>(</mo><mi>&rho;</mi><mo>/</mo><msub><mi>&rho;</mi><mi>c</mi></msub><mo>)</mo></mrow><mrow><mn>2</mn><mi>n</mi></mrow></msup></mrow></mfrac></mrow>"))
    e6 = num.equation()
    add("<p>and the ideal filter keeps &rho; &le; &rho;<sub><i>c</i></sub>. The empirical Wiener filter is</p>")
    add(equation(e6, "<mrow><msub><mi>H</mi><mi>W</mi></msub><mo>=</mo><mi>max</mi><mo>(</mo><mn>0</mn><mo>,</mo><mn>1</mn><mo>&minus;</mo><mi>&alpha;</mi><mfrac><mrow><mi>N</mi><mo>(</mo><mi>u</mi><mo>,</mo><mi>v</mi><mo>)</mo></mrow><mrow><mi>P</mi><mo>(</mo><mi>u</mi><mo>,</mo><mi>v</mi><mo>)</mo></mrow></mfrac><mo>)</mo></mrow>"))
    add("<p>where <i>P</i> is the smoothed periodogram of the input and <i>N</i> is either flat (white noise) or the measured spectral shape of the standardized residuals of the other scenes. Gaussian blur, median filtering, non-local means and orthogonal wavelet shrinkage (Haar and the 4-tap Daubechies wavelet) are the spatial and wavelet comparators. The parameter grids are those of the protocol (153 settings per plane and domain).</p>")
    add('<h3>D. Parameter selection</h3>')
    e7 = num.equation()
    add(f"<p>Four rules choose each filter&rsquo;s parameter: the <em>oracle</em> (lowest error against the reference; an upper bound); the <em>physical cut</em> (&rho;<sub><i>c</i></sub> where the radial input power falls to twice the noise power); <em>SURE</em> {cite('stein', 'ramani')}, which in the VST domain is</p>")
    add(equation(e7, "<mrow><mi>SURE</mi><mo>=</mo><mfrac><mn>1</mn><mi>N</mi></mfrac><msup><mrow><mo>&#8214;</mo><mi>g</mi><mo>(</mo><mi>z</mi><mo>)</mo><mo>&minus;</mo><mi>z</mi><mo>&#8214;</mo></mrow><mn>2</mn></msup><mo>&minus;</mo><mn>1</mn><mo>+</mo><mfrac><mn>2</mn><mi>N</mi></mfrac><mfrac><mrow><msup><mi>b</mi><mi>T</mi></msup><mo>(</mo><mi>g</mi><mo>(</mo><mi>z</mi><mo>+</mo><mi>&epsilon;</mi><mi>b</mi><mo>)</mo><mo>&minus;</mo><mi>g</mi><mo>(</mo><mi>z</mi><mo>)</mo><mo>)</mo></mrow><mi>&epsilon;</mi></mfrac></mrow>"))
    add("<p>with a Gaussian probe <i>b</i>; and <em>leave-one-scene-out cross-validation</em> (LOSO), the single setting with the best mean PSNR on the other scenes.</p>")
    add('<h3>E. Metrics</h3>')
    e8 = num.equation()
    add(f"<p>PSNR is computed on linear data with peak 1 (the normalized white level), over the four planes of a crop and without clipping:</p>")
    add(equation(e8, "<mrow><mi>PSNR</mi><mo>=</mo><mn>10</mn><msub><mi>log</mi><mn>10</mn></msub><mfrac><mn>1</mn><mi>MSE</mi></mfrac></mrow>"))
    add(f"<p>SSIM {cite('ssim')} uses a Gaussian window (&sigma; = 1.5) and the 99.5th percentile of the reference as data range. Edge and flat zones are the top 15% and bottom 50% of the reference gradient. Pixels with reference &ge; 0.98 are excluded.</p>")

    add('<h2>IV. Experimental Setup</h2>')
    add('<h3>A. Data</h3>')
    add(f"<p>Forty-eight crops of 512 &times; 512 sensor pixels were taken from 12 scenes of the official test list of the Sony &alpha;7S II subset of SID {cite('sid')} (4 per exposure ratio &times;100, &times;250 and &times;300; MIT License according to the project page). Scenes the dataset authors flag as misaligned were left out beforehand. The short exposure is the input and the long exposure the reference. Because the short exposures carry a black-level offset of a few raw units, the exposure gain and one offset per plane were fitted jointly per scene (deviation D2); Table {ROMAN[num.tab]} lists them.</p>")
    t_scene = num.table()
    add(table_html(t_scene, "Scenes: ISO, nominal ratio, fitted gain without and with offset, mean offset (raw units), crops kept and observed/model variance (exploratory)",
                   ["Scene", "ISO", "Ratio", "<i>k</i><sub>0</sub>", "<i>k</i>", "Offset", "Kept", "Var. ratio"], scene_rows, wide=True))
    add('<h3>B. Exclusions</h3>')
    t_excl = num.table()
    add(f"<p>The pre-registered alignment audit (phase correlation of the gain-matched input and the reference, threshold 0.5 plane pixels) excluded {n_excl} of 48 crops (Table {ROMAN[t_excl - 1]}); no scene lost all its crops, so {n_crops} crops from {n_scenes} scenes were analysed. In {low_peak} of the {n_excl} excluded crops the correlation peak was below 0.1, so the measured shift is probably driven by noise rather than by a real displacement; the rule was applied as written.</p>")
    add(table_html(t_excl, "Crops excluded by the alignment audit (shift in plane pixels)", ["Crop", "<i>dy</i>", "<i>dx</i>", "Shift", "Peak"], excl_rows))
    add('<h3>C. Statistics</h3>')
    add(f"<p>The unit of analysis is the scene. Intervals are 95% percentile intervals of a two-stage cluster bootstrap (scenes, then crops within scenes; 10&thinsp;000 resamples) {cite('davison')}. Tests are exact two-sided Wilcoxon signed-rank tests on scene means {cite('wilcoxon')}, Holm-corrected within each hypothesis family {cite('holm')}, &alpha; = 0.05. The ISO trend uses Spearman&rsquo;s &rho; with a one-sided permutation test, and synthetic against real noise uses the two-sample Kolmogorov-Smirnov distance {cite('massey')}. With {n_scenes} scenes the smallest attainable exact two-sided Wilcoxon p-value is 2/2<sup>{n_scenes}</sup>.</p>")
    add('<h3>D. Hypotheses</h3>')
    add("<p>H1: the Wiener filter with the measured noise spectrum beats the ideal, Gaussian and Butterworth cuts in PSNR. H2: the VST improves the Fourier filters, more so at higher ISO. H3: non-local means and wavelets beat the best Fourier filter in edge zones. H4: SURE stays within 0.5 dB of the oracle. H5: the real noise is not white. The criteria for &ldquo;supported&rdquo;, &ldquo;partially supported&rdquo; and &ldquo;not supported&rdquo; are those of the protocol.</p>")
    add('<h3>E. Pre-registration and deviations</h3>')
    add("<p>The protocol (<span class='mono'>PROTOCOL.md</span> in the repository) was written on 2026-12-08 at 07:05 (Lima), before any calibration, filter or metric was computed. Two deviations were made before any filter or metric was computed: D1 replaced the median absolute deviation by a clipped sample variance in the calibration, because the former underestimated the variance at low photon counts in the pre-registered unit test; D2 added a per-plane black-level offset to the gain fit. No other deviation was made. The per-scene variance ratio in Table I and the discussion of misfit scenes are exploratory, not pre-registered.</p>")

    add('<h2>V. Results</h2>')
    t_main = num.table()
    add(f"<p>Table {ROMAN[t_main - 1]} summarizes all methods at their oracle parameter. The noisy input has a mean PSNR of {n(noisy['psnr_mean'])} dB. In the VST domain the best method was {in_sentence(L[best_overall['method']])} ({n(best_overall['psnr_mean'])} dB) and the best Fourier filter was {L[bf]} ({n(summ[('vst', bf)]['psnr_mean'])} dB).</p>")
    add(table_html(t_main, "PSNR (dB) and SSIM at the oracle parameter, mean over crops; gain over the noisy input with 95% cluster bootstrap interval",
                   ["Method", "PSNR VST", "Gain VST [95% CI]", "SSIM VST", "Edges VST", "PSNR linear"], method_rows, wide=True))
    f_psnr = num.figure()
    add(figure_html(f_psnr, f"{fig_dir}/fig_psnr_ssim.svg", "PSNR gain over the noisy input and SSIM per method (VST domain, oracle parameter). Dots: means over scenes; bars: 95% two-stage bootstrap intervals.", wide=True))
    t_h = num.table()
    add(f"<p>Table {ROMAN[t_h - 1]} gives every pre-registered test.</p>")
    add(table_html(t_h, "Pre-registered tests: mean difference in dB (H5: log<sub>2</sub> ratio) with 95% interval and Holm-adjusted p-value",
                   ["", "Comparison", "Effect [95% CI]", "<i>p</i> (Holm)"], hyp_rows(), wide=True))
    add('<h3>A. H1: measured-spectrum Wiener against fixed cuts</h3>')
    add(f"<p>H1 {verdict_sentence('H1')}. The measured-spectrum Wiener filter differed from the ideal cut by {n(h1['ideal']['mean'])} dB {ci(h1['ideal'])}, from the Gaussian low-pass by {n(h1['gaussian']['mean'])} dB {ci(h1['gaussian'])} and from the Butterworth filter by {n(h1['butterworth']['mean'])} dB {ci(h1['butterworth'])}. Against white noise, the measured spectrum changed PSNR by {n(c3['vst']['mean'])} dB {ci(c3['vst'])} in the VST domain and {n(c3['linear']['mean'])} dB {ci(c3['linear'])} in the linear domain.</p>")
    add('<h3>B. H2: variance stabilization</h3>')
    gains = ", ".join(f"{in_sentence(L[m])} {n(r['mean'])} dB" for m, r in h2.items())
    add(f"<p>H2 {verdict_sentence('H2')}. The VST minus linear differences were: {gains}. The Spearman correlation between the scene-level gain and ISO was {n(trend['rho'])} (one-sided p = {pv(trend['p_one_sided'])}){'; the gain was smaller, not larger, at high ISO' if trend['rho'] < 0 else ''}. For non-local means the VST changed PSNR by {n(c2['nlm']['mean'])} dB {ci(c2['nlm'])} (Fig. {f_psnr + 1}).</p>")
    f_vst = num.figure()
    add(figure_html(f_vst, f"{fig_dir}/fig_vst_gain_iso.svg", "Gain of the VST over the linear domain per scene against ISO (mean of the five Fourier filters)."))
    add('<h3>C. H3: edge zones</h3>')
    add(f"<p>H3 {verdict_sentence('H3')}. In edge zones, non-local means differed from {L[bf]} by {n(h3['nlm']['mean'])} dB {ci(h3['nlm'])} (Holm {p_eq(h3['nlm']['p_holm'])}) and the {in_sentence(L[bw])} by {n(h3[bw]['mean'])} dB {ci(h3[bw])} (Holm {p_eq(h3[bw]['p_holm'])}). Over whole crops, {L[bf]} differed from non-local means by {n(c1['nlm']['mean'])} dB {ci(c1['nlm'])}, from Gaussian blur by {n(c1['blur']['mean'])} dB {ci(c1['blur'])} and from the median filter by {n(c1['median']['mean'])} dB {ci(c1['median'])}; the Fourier filters minus the {in_sentence(L[bw])} differed by {', '.join(n(c4[m]['mean']) for m in config.FOURIER_METHODS)} dB (ideal, Gaussian, Butterworth, Wiener measured, Wiener white).</p>")
    f_vis = num.figure()
    vis_caption = (f"Crop {vis['crop']} (ISO {vis['iso']}, ratio &times;{vis['ratio']}), mean of the four planes, gamma 1/2.2, same white point for all panels: noisy input, "
                   f"Wiener (measured), Gaussian low-pass, non-local means, D4 wavelet and reference (PSNR of the mean plane: "
                   + ", ".join(f"{n(vis_psnr[m])} dB" for m in VISUAL_ORDER if vis_psnr.get(m) is not None)
                   + "). Data: SID [1], MIT License.")
    imgs = "".join(f'<img src="{fig_dir}/visual_{m}.png" alt="{esc(L.get(m, m.title()))}">' for m in VISUAL_ORDER + ("reference",))
    add(f'<figure class="fig wide"><div class="strip">{imgs}</div><figcaption>Fig. {f_vis}. {vis_caption}</figcaption></figure>')
    f_band = num.figure()
    add(figure_html(f_band, f"{fig_dir}/fig_band_error.svg", "Error energy per radial frequency band relative to the noisy input (VST, oracle). Below 1, the method removed error in that band."))
    add('<h3>D. H4 and the selection rules</h3>')
    t_sel = num.table()
    add(f"<p>H4 {verdict_sentence('H4')}. The mean oracle&minus;SURE gap of the Fourier filters ranged from {n(min(r['mean'] for r in h4.values()))} to {n(max(r['mean'] for r in h4.values()))} dB, with upper interval bounds up to {n(max(r['high'] for r in h4.values()))} dB. Table {ROMAN[t_sel - 1]} compares the four rules. The gap is concentrated in the scenes where the observed noise variance exceeds the model (" + ", ".join(f"{s}: &times;{n(per_scene[s]['median_variance_ratio'], 2)}" for s in misfit) + "): there the noise level given to SURE is too low, so it chooses too little smoothing (Fig. " + str(f_band + 1) + ").</p>")
    add(table_html(t_sel, "Selection rules, VST domain: mean PSNR (dB) and mean gap to the oracle in parentheses", ["Method", "Oracle", "Physical", "SURE", "LOSO"], sel_rows, wide=True))
    f_sure = num.figure()
    add(figure_html(f_sure, f"{fig_dir}/fig_oracle_sure.svg", "Crop PSNR with the SURE-selected parameter against the oracle, Fourier filters, VST domain."))
    add('<h3>E. H5: the noise spectrum</h3>')
    add(f"<p>H5 {verdict_sentence('H5')}. In flat tiles the low/high band power ratio of the standardized residuals was " + ", ".join(f"{ch} {n(t['mean'], 3)} {ci(t, 3)}" for ch, t in h5.items()) + f" (log<sub>2</sub> units; 0 for white noise). The G1&ndash;G2 residual correlation was {n(nz['H5']['g1_g2_correlation']['mean'], 3)} {ci(nz['H5']['g1_g2_correlation'], 3)}. Fig. {f_sure + 1} shows the radial spectra of an example crop with its physical cut, and Fig. {f_sure + 2} the mean two-dimensional residual spectrum.</p>")
    f_rad = num.figure()
    add(figure_html(f_rad, f"{fig_dir}/fig_radial_spectrum.svg", f"Radial power spectrum of the input, the reference and the noise for crop {R['figure_data']['spectrum_example']['crop']} (G1, VST domain), with the physical cut."))
    f_2d = num.figure()
    add(figure_html(f_2d, f"{fig_dir}/fig_residual_spectrum_2d.svg", "Mean power spectrum of the standardized residuals in flat 32 &times; 32 tiles, G1 channel, zero frequency at the centre (log<sub>2</sub> relative to the mean)."))
    f_cal = num.figure()
    add(figure_html(f_cal, f"{fig_dir}/fig_noise_transfer.svg", "Binned residual variance against the clean signal level per channel (dots) and the fitted model (lines), coloured by ISO range.", wide=True))
    add('<h3>F. Strata, synthetic noise, cost and the control</h3>')
    t_strat = num.table()
    add(f"<p>Table {ROMAN[t_strat - 1]} breaks down the gain over the noisy input by exposure ratio, ISO range and channel. The Gaussian low-pass and the Gaussian blur, which are the same operation by the convolution theorem, differed by at most {n(c5_max, 4)} dB per plane for &sigma; &ge; 1.5 (tolerance 0.05 dB): the correctness control {'passed' if c5['passed'] else 'failed'}.</p>")
    add(table_html(t_strat, f"Gain over the noisy input (dB, VST, oracle) by stratum: {L[bf]}, non-local means and {L[bw]}", ["Stratum", "Scenes", L[bf], L["nlm"], L[bw]], strat_rows, wide=True))
    t_ks = num.table()
    n_close = sum(nz["C8"][ch]["ks"]["close"] for ch in PLANES)
    sd_real = [nz["C8"][ch]["real_std"] for ch in PLANES]
    add(f"<p>By the pre-registered criterion (D &lt; 0.05), synthetic Poisson-Gaussian noise with the calibrated parameters was close to the real standardized residuals in {n_close} of 4 channels (Table {ROMAN[t_ks - 1]}). The standard deviation of the real residuals ranged from {n(min(sd_real), 3)} to {n(max(sd_real), 3)} (1 under the model), against about 1 for the synthetic ones.</p>")
    add(table_html(t_ks, "Synthetic against real noise in flat pixels: Kolmogorov-Smirnov D (close if D &lt; 0.05), standard deviations and difference in spectral ratio", ["Ch.", "D", "Close", "SD real", "SD synth.", "&Delta; log<sub>2</sub> ratio [95% CI]"], ks_rows))
    t_cost = num.table()
    add(f"<p>Table {ROMAN[t_cost - 1]} and Fig. {f_cal + 1} relate quality to compute time on one 256 &times; 256 plane (machine-dependent).</p>")
    add(table_html(t_cost, "Median time per plane (ms, VST domain, including the transform and its inverse) and PSNR gain", ["Method", "Time (ms)", "Gain (dB)", "Parameter"], cost_rows))
    f_cost = num.figure()
    add(figure_html(f_cost, f"{fig_dir}/fig_quality_cost.svg", "Quality against compute cost: PSNR gain (VST, oracle) against the median time per plane."))
    add('<h3>G. Published state of the art</h3>')
    t_sota = num.table()
    add(f"<p>Table {ROMAN[t_sota - 1]} quotes published figures {cite('sid', 'bm3d')} for orientation only. {esc(R['state_of_the_art']['note'])}</p>")
    add(table_html(t_sota, "Quoted published figures (not recomputed, not comparable one to one)", ["Method", "Data", "PSNR", "SSIM"], sota_rows, wide=True))

    add('<h2>VI. Discussion</h2>')
    add(f"<p>With the parameter at its best value, every Fourier filter removed most of the noise: gains of {n(min(summ[('vst', m)]['gain']['mean'] for m in config.FOURIER_METHODS))} to {n(max(summ[('vst', m)]['gain']['mean'] for m in config.FOURIER_METHODS))} dB over the input. The differences among the Fourier filters, and between them and Gaussian blur, were small compared with the scene-to-scene spread, which is why H1 was {h['H1']}. "
        + (f"Non-local means was the best method overall, by {n(c1['nlm']['mean'] * -1)} dB over {L[bf]} on whole crops, which is consistent with the idea that a fixed transfer function cannot follow edges. " if best_overall["method"] == "nlm" else "")
        + (f"The wavelet shrinkages, which take their threshold from the noise level without tuning, were {n(c4[bf]['mean'])} dB below {L[bf]}, so the comparison of families depends on giving each method its own parameter search.</p>"
           if c4[bf]["mean"] > 0 else f"The best wavelet shrinkage was within {n(abs(c4[bf]['mean']))} dB of {L[bf]}.</p>"))
    vst_helps_nlm = c2["nlm"]["mean"] > 0
    if h["H2"] == "not supported":
        add(f"<p>The VST did not improve the Fourier filters, contrary to the hypothesis{', while it did improve non-local means' if vst_helps_nlm else ''}. A plausible reason is that these filters are linear and act on the whole plane: the transform compresses the bright parts of the image, which carry most of the squared error in linear PSNR, so a cut tuned in the VST domain is not the cut that minimizes linear error{'. The negative trend with ISO points the same way' if trend['rho'] < 0 else ''}. This is an interpretation, not something the study tested.</p>")
    else:
        add(f"<p>The VST improved {'all' if h['H2'] == 'supported' else 'some of'} the Fourier filters; the trend with ISO had Spearman &rho; = {n(trend['rho'])}.</p>")
    if h["H4"] != "supported":
        add(f"<p>The most practical finding concerns parameter choice. The oracle is not available in practice, and SURE was {n(sure_gap_mean)} dB below it on average."
            + (f" The gap is not uniform: it comes mostly from {len(misfit)} scene{'s' if len(misfit) != 1 else ''} where the observed noise variance exceeds the calibrated model, especially in dark regions. In such scenes any rule that trusts the noise level (SURE, the physical cut, the wavelet thresholds) under-smooths. A noise model fitted per scene, or one that includes the extra components reported for low-light sensors {cite('wei')}, would be needed before these rules can be relied on." if misfit else "")
            + "</p>")
    else:
        add(f"<p>SURE tracked the oracle within the pre-registered margin, so a reference-free choice of the cut is feasible with this noise model {cite('wei')}.</p>")

    add('<h2>VII. Limitations</h2>')
    add(f"<ul><li>Small sample: {n_scenes} scenes, so the exact Wilcoxon test cannot reach very small p-values and the intervals are wide.</li>"
        f"<li>One camera (Sony &alpha;7S II) and one dataset; the conclusions may not carry over to other sensors.</li>"
        f"<li>The alignment audit excluded {n_excl} crops, mostly with a low correlation peak; some exclusions may be noise rather than misalignment, and the remaining crops may still carry small shifts that lower every method&rsquo;s PSNR equally.</li>"
        f"<li>The reference is the long exposure, which has its own (small) noise; PSNR is measured on linear raw planes, not on processed images.</li>"
        f"<li>The noise model misfits some scenes (exploratory check), which affects every method that uses the noise level.</li>"
        f"<li>The oracle results are upper bounds; only SURE, the physical cut and LOSO are usable without a reference.</li>"
        f"<li>BM3D and learned methods were not run; their published figures are not comparable with these.</li></ul>")

    add('<h2>Data and Code Availability</h2>')
    add(f"<p>Code (MIT License), the protocol, all result files with their SHA-256 sums, the figures and this report (CC BY 4.0) are at <span class='mono'>{REPO}</span>. One command (<span class='mono'>python reproduce.py</span>) recomputes everything from the crops. The SID data are not redistributed; they are available from the dataset authors under the MIT License {cite('sid')}, and <span class='mono'>DATA.md</span> describes how to rebuild the crops.</p>")
    add('<h2>References</h2>')
    add(cite.listing())

    out_html = PAGE.format(title=esc(TITLE), author=esc(AUTHOR), affiliation=esc(AFFILIATION), orcid=ORCID, abstract=abstract,
                           body="\n".join(body), words=words)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not same_package:
        (out_dir / "report.css").write_bytes((REPORT_DIR / "report.css").read_bytes())
    path = out_dir / "report.html"
    path.write_bytes(text_bytes(out_html))
    return path


VISUAL_ORDER = ("noisy", "wiener_measured", "gaussian", "nlm", "wavelet_d4")

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<link rel="stylesheet" href="report.css">
</head>
<body>
<header class="front">
<p class="notice">Technical report. Not peer reviewed.</p>
<h1>{title}</h1>
<p class="author">{author}<br><span class="aff">{affiliation}<br>ORCID {orcid}</span></p>
</header>
<main class="body">
<p class="abstract"><b><i>Abstract</i>&mdash;</b>{abstract}</p>
<p class="index"><b><i>Index Terms</i>&mdash;</b>Image denoising, Fourier transform, Wiener filter, Anscombe transform, raw images, low light, pre-registration.</p>
{body}
</main>
</body>
</html>
"""
