"""Build the technical report as LaTeX (IEEEtran, conference, letter paper) from the result files.

Writes report/report.tex, report/references.bib and the data files of the
figures (report/data/*.dat, read by pgfplots). Every number in the report is
read from results/*.json at build time; the prose that depends on a verdict is
chosen from the verdict itself. Compile with pdflatex, bibtex, pdflatex,
pdflatex (see report/README.md). Only these LaTeX packages are used: IEEEtran,
fontenc, newtxtext, newtxmath, cite, amsmath, graphicx, booktabs, multirow,
array, xcolor, url, siunitx, stfloats and pgfplots.

Figure rules: Times in text, equations and figures; one sober, colour-blind
safe palette (Okabe-Ito) with a marker and a line type per series, so every
figure also reads in black and white; the same colour, marker and line type
per family (Fourier filters, spatial filters, wavelets) in every figure;
powers of ten on logarithmic axes.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from . import config
from .bibliography import KEYS, bibtex
from .io import PLANES
from .tables import read_json, text_bytes

L = config.METHOD_LABELS
REPORT_DIR = Path(__file__).resolve().parents[1] / "report"
TITLE = "Fourier-Domain Denoising of Low-Light Raw Images: A Comparison with a Pre-Specified Protocol on SID Crops"
# The same title with manual line breaks for the PDF (balanced lines at 24 pt).
TITLE_TEX = "Fourier-Domain Denoising of Low-Light\\\\Raw Images: A Comparison with a\\\\Pre-Specified Protocol on SID Crops"
assert TITLE_TEX.replace("\\\\", " ") == TITLE
AUTHOR = "Diego Ramos Lama"
AFFILIATION = "Independent Researcher, Lima, Peru"
ORCID = "0009-0007-8949-9707"
REPO = "https://github.com/starwave-creator/fourier-denoise"
PROTOCOL_WRITTEN = "2026-12-08 at 07:05 (Lima, UTC$-$5)"
KEYWORDS = "Image denoising, Fourier transform, Wiener filter, Anscombe transform, raw images, low light, pre-specified protocol"
# First-page note: version of the report and its DOI (None until the archive assigns one).
REPORT_VERSION = "1.1"
REPORT_DATE = "December 2026"
REPORT_DOI = "10.5281/zenodo.25012744"
# Declaration of the use of generative AI: a pointer in the first-page note and the full paragraph in the Acknowledgment.
AI_NOTE = "Use of generative AI: see the Acknowledgment."
AI_STATEMENT = ("\\emph{Use of generative AI.} The code of the study, the text of this report (written by a script that generates it "
                "from the result files) and its figures were generated with Claude (Anthropic), using models of the Claude family through "
                "Claude Code and claude.ai; the exact model versions were not recorded. The tool was also used to draft the research question "
                "and the protocol together with the author and to search for the references; every reference was afterwards checked against "
                "its primary source in an external audit, itself carried out with the same tool in a separate session. The author designed "
                "the question and the protocol with the tool, made every decision, ran the study, reviewed all content and takes full "
                "responsibility for it.")
# Terms of the SID data: the project page gives no license; the request to cite is quoted from the README of the authors' repository.
SID_DATA_TERMS = ("the project page of the dataset states no license for the data, and the README of the authors' repository asks: "
                  "``If you use our code and dataset for research, please cite our paper''")
EXTRA_CREDIT = "anonymous photographer, used with permission; attribution: anonymous, via D. Ramos Lama"
EXTRA_MANIFEST = Path(__file__).resolve().parents[1] / "data" / "extra-camera" / "manifest.json"
# Fig. 3: the synthetic scene computed by the package (results/figures/synthetic_*.png); no SID image is shown.
SYNTH_ORDER = ("clean", "noisy", "ideal", "gaussian", "wiener_white", "nlm", "wavelet_d4")
RESULT_FILES = ("analysis", "verdicts", "noise_results", "noise_calibration", "data_preparation", "timing", "state_of_the_art",
                "figure_data", "selections", "sensitivity", "exploratory")
# Typesetting of the plain-text cells of state_of_the_art.json (that file is kept byte for byte; only its display changes here).
SOTA_TEX = (("512 x 512", "$512 \\times 512$"), ("sigma = 25", "$\\sigma = 25$"), ("alpha 7S II", "$\\alpha$7S~II"),
            ("block matching and 3-D collaborative filtering", "Block-Matching and 3D filtering"), ("0-255", "0--255"))
COUNT_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
# Reference number at which IEEEtran starts the last column of the reference list (balances the last page); None = off.
TRIGGER_REF = 13

FAMILY = {**{m: "fourier" for m in config.FOURIER_METHODS}, **{m: "spatial" for m in config.SPACE_METHODS},
          **{m: "wavelet" for m in config.WAVELET_METHODS}}
FAMILY_NAME = {"fourier": "Fourier filters", "spatial": "spatial filters", "wavelet": "wavelets"}
# Family style: colour, line type and family marker (used where families are compared).
FAMILY_STYLE = {"fourier": ("cF", "solid", "*"), "spatial": ("cS", "dashed", "square*"), "wavelet": ("cW", "dotted", "triangle*")}
# Method marker (used where single methods are shown; the colour and line type stay those of the family).
# The five Fourier filters mix open and filled shapes so that they stay apart at column width (Fig. 5).
METHOD_MARK = {"ideal": "o", "gaussian": "square*", "butterworth": "triangle*", "wiener_measured": "diamond", "wiener_white": "x",
               "blur": "square*", "median": "x", "nlm": "*", "wavelet_haar": "triangle*", "wavelet_d4": "diamond*"}
ISO_STYLE = {"low": ("cLow", "o", "solid"), "medium": ("cMid", "square", "dashed"), "high": ("cHigh", "triangle", "dotted")}
ISO_NAME = {"low": r"ISO $\le$ 500", "medium": "ISO 800--2000", "high": r"ISO $\ge$ 4000"}


# ---------------------------------------------------------------------------- formatting helpers
def fill(template: str, **kw) -> str:
    """Replace <<name>> tokens (LaTeX braces stay untouched)."""
    return re.sub(r"<<(\w+)>>", lambda m: str(kw[m.group(1)]), template)


def raw(v, d=2) -> str:
    """Plain number for siunitx columns and data files; a value that rounds to zero has no sign."""
    s = f"{v:.{d}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s


def n(v, d=2) -> str:
    """Number in running text: a true minus sign through math mode."""
    s = raw(v, d)
    return f"${s}$" if s.startswith("-") else s


def ci(r: dict, d=2, lo="low", hi="high") -> str:
    return f"[{n(r[lo], d)}, {n(r[hi], d)}]"


def pv(p) -> str:
    if p is None:
        return "--"
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def p_eq(p) -> str:
    return "$p < 0.001$" if p < 0.001 else f"$p = {p:.3f}$"


def esc(s) -> str:
    """Escape LaTeX special characters in text read from the result files."""
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
           "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\u00d7": r"$\times$", "\u2013": "--", "\u2014": "---",
           "\u2212": "$-$", "\u03b1": r"$\alpha$", "\u2264": r"$\le$", "\u2265": r"$\ge$", "\u2019": "'", "\u201c": "``", "\u201d": "''"}
    return "".join(rep.get(c, c) for c in str(s))


def in_sentence(label: str) -> str:
    """A method label inside a sentence: lower case, except names of people (Butterworth, Wiener)."""
    return label if label.split()[0] in ("Butterworth", "Wiener", "Gaussian") else label[0].lower() + label[1:]


def listing(items: list[str]) -> str:
    """'a', 'a and b', 'a, b and c'."""
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def ratio_text(a: float, b: float) -> str:
    """'about 2.1 times' or '1.9 to 2.4 times' (ratios with one decimal)."""
    return f"about {a:.1f} times" if f"{a:.1f}" == f"{b:.1f}" else f"{a:.1f} to {b:.1f} times"


def thou(v: int) -> str:
    """Integer with a thin space between thousands (10\\,000)."""
    return f"{v:,}".replace(",", "\\,")


def words(text: str) -> int:
    plain = re.sub(r"\\[a-zA-Z]+|[{}$\\]", " ", text)
    return len(plain.split())


def pow10_ticks(lo: float, hi: float) -> tuple[float, float, str]:
    """Axis limits at whole powers of ten and the tick list (powers of ten only)."""
    a, b = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
    if b - a < 1:
        b = a + 1
    return 10.0 ** a, 10.0 ** b, ",".join(f"1e{k}" for k in range(a, b + 1))


class Cites:
    """\\cite keys; every reference of the list must be cited."""

    def __init__(self):
        self.used: list[str] = []

    def __call__(self, *keys: str) -> str:
        for k in keys:
            if k not in KEYS:
                raise KeyError(k)
            if k not in self.used:
                self.used.append(k)
        return r"\cite{" + ",".join(keys) + "}"

    def check(self) -> None:
        unused = [k for k in KEYS if k not in self.used]
        if unused:
            raise ValueError(f"references never cited: {unused}")


def dat(path: Path, header: list[str], rows: list[list], blocks: list[list[list]] | None = None) -> None:
    """A whitespace-separated table for pgfplots; `blocks` are separated by an empty line (a jump in a line plot)."""
    lines = [" ".join(header)]
    if blocks is None:
        blocks = [rows]
    for bi, block in enumerate(blocks):
        if bi:
            lines.append("")
        for r in block:
            lines.append(" ".join(str(c) for c in r))
    path.write_bytes(text_bytes("\n".join(lines) + "\n"))


def g(v: float) -> str:
    """Compact number for data files."""
    return f"{float(v):.6g}"


# ---------------------------------------------------------------------------- preamble
PREAMBLE = r"""% Technical report of the fourier-denoise study. Written by fourier_denoise/report_tex.py from results/; do not edit by hand.
% Compile: pdflatex report, bibtex report, pdflatex report, pdflatex report.
\documentclass[conference,letterpaper]{IEEEtran}
\usepackage[T1]{fontenc}
\usepackage{amsmath}
\usepackage{newtxtext,newtxmath}
\usepackage{cite}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{array}
\usepackage{xcolor}
\usepackage{url}
\usepackage{siunitx}
\usepackage{stfloats}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.18}
\graphicspath{{<<figdir>>}}
\sisetup{group-digits=integer, group-minimum-digits=5, group-separator={\,}, table-number-alignment=center}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
% Okabe-Ito colours (colour-blind safe, high contrast on white).
\definecolor{cF}{HTML}{0072B2}
\definecolor{cS}{HTML}{D55E00}
\definecolor{cW}{HTML}{009E73}
\definecolor{cLow}{HTML}{000000}
\definecolor{cMid}{HTML}{CC79A7}
\definecolor{cHigh}{HTML}{E69F00}
\definecolor{cRef}{HTML}{555555}
\pgfplotsset{
  every axis/.append style={font=\footnotesize, line width=0.5pt, tick style={line width=0.4pt}},
  every tick label/.append style={font=\scriptsize},
  every axis label/.append style={font=\footnotesize},
  every axis title/.append style={font=\footnotesize},
  legend style={font=\scriptsize, draw=none, fill=none, cells={anchor=west}},
  scaled ticks=false,
  tick align=outside, tick pos=left,
  /pgf/number format/1000 sep={\,},
  width=0.95\columnwidth, height=0.62\columnwidth,
  empty line=jump,
}
% Centring: the labels and ticks to the left of a plot overhang its axes, so the centred block looked shifted to the
% right. The key ctr sets the axes to their own size (width and height are those of the axes). \axisedges marks the left
% edge (axw) and the right edge (axe) of the axes frame inside an axis (in a group plot: left edge in the first cell, right
% edge in the last). \centeraxes then adds two invisible points so that the picture overhangs the axes by the same amount
% on both sides (the larger of the two overhangs): the figure is centred on its axes. The widths leave room for the
% labels inside the margins. (The keys "trim axis left/right" and \useasboundingbox had no effect with this PGF version.)
\usetikzlibrary{calc}
\pgfplotsset{ctr/.style={scale only axis}}
\newcommand{\axisedgeleft}{\coordinate (axw) at (rel axis cs:0,0);}
\newcommand{\axisedgeright}{\coordinate (axe) at (rel axis cs:1,0);}
\newcommand{\axisedges}{\axisedgeleft\axisedgeright}
\newcommand{\centeraxes}{\path let \p1=(axw), \p2=(axe), \p3=(current bounding box.west), \p4=(current bounding box.east),
  \n1={\x1-\x3}, \n2={\x4-\x2} in (\x2+\n1,\y2) (\x1-\n2,\y1);}
% Float placement: wide floats only at the top or (stfloats) the bottom of a page, never in the middle; no float page
% unless it is nearly full, so no large gaps.
\renewcommand{\topfraction}{0.9}
\renewcommand{\bottomfraction}{0.6}
\renewcommand{\dbltopfraction}{0.9}
\renewcommand{\textfraction}{0.08}
\renewcommand{\floatpagefraction}{0.85}
\renewcommand{\dblfloatpagefraction}{0.85}
\setcounter{topnumber}{3}
\setcounter{dbltopnumber}{2}
\setcounter{totalnumber}{5}
% Columns end where their text ends: with IEEEtran's default flushbottom the glue under a heading stretched into a gap
% of about three lines when a wide float shortened the column.
\raggedbottom
% Document information of the PDF (pdfTeX primitive; no package needed).
\ifdefined\pdfinfo\pdfinfo{/Title (<<pdftitle>>) /Author (<<author>>) /Subject (Technical report, version <<version>>) /Keywords (<<keywords>>)}\fi
\begin{document}
\title{<<title>>}
\author{\IEEEauthorblockN{<<author>>}
\IEEEauthorblockA{<<affiliation>>\\ORCID <<orcid>>}}
\maketitle
% Unnumbered note at the foot of the first column of page 1.
{\renewcommand{\thefootnote}{}\footnotetext{<<firstnote>>}}
"""


# ---------------------------------------------------------------------------- figures
def fig_psnr_ssim(an: dict, ssim_ci: dict, ddir: Path, rel: str) -> str:
    rows = sorted((r for r in an["summary"] if r["domain"] == "vst"), key=lambda r: r["gain"]["mean"])
    plots_a, plots_b = [], []
    for fam in ("fourier", "spatial", "wavelet"):
        body = []
        for i, r in enumerate(rows):
            if FAMILY[r["method"]] != fam:
                continue
            gn, s = r["gain"], ssim_ci[r["method"]]
            body.append([i, g(gn["mean"]), g(gn["high"] - gn["mean"]), g(gn["mean"] - gn["low"]), g(s["mean"]), g(s["high"] - s["mean"]), g(s["mean"] - s["low"])])
        dat(ddir / f"fig1_{fam}.dat", ["idx", "gain", "gp", "gm", "ssim", "sp", "sm"], body)
        col, _, mark = FAMILY_STYLE[fam]
        style = f"only marks, mark={mark}, mark size=2pt, {col}, error bars/.cd, x dir=both, x explicit, error bar style={{{col}, line width=0.7pt}}"
        plots_a.append(f"\\addplot[{style}] table[x=gain, y=idx, x error plus=gp, x error minus=gm] {{{rel}/fig1_{fam}.dat}};\n\\addlegendentry{{{FAMILY_NAME[fam].capitalize()}}}")
        plots_b.append(f"\\addplot[{style}] table[x=ssim, y=idx, x error plus=sp, x error minus=sm] {{{rel}/fig1_{fam}.dat}};")
    lo = math.floor(min(min(r["gain"]["low"] for r in rows), 0))
    hi = math.ceil(max(r["gain"]["high"] for r in rows))
    ss = [ssim_ci[r["method"]] for r in rows] + [ssim_ci["noisy"]]
    slo = math.floor((min(s["low"] for s in ss) - 0.01) * 20) / 20
    shi = min(1.0, math.ceil((max(s["high"] for s in ss) + 0.01) * 20) / 20)
    labels = ",".join("{" + L[r["method"]] + "}" for r in rows)
    k = len(rows)
    return fill(r"""\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 1, horizontal sep=0.5cm}, scale only axis, width=0.29\textwidth, height=0.27\textwidth,
  ymin=-0.6, ymax=<<ymax>>, ytick={0,...,<<ylast>>}, ymajorgrids, major grid style={line width=0.3pt, gray!30}]
\nextgroupplot[xlabel={PSNR gain over the noisy input (dB)}, xmin=<<lo>>, xmax=<<hi>>, yticklabels={<<labels>>},
  legend style={at={(0.5,1.03)}, anchor=south, legend columns=3}]
<<pa>>
\axisedgeleft
\nextgroupplot[xlabel={SSIM (noisy input: dashed line)}, xmin=<<slo>>, xmax=<<shi>>, yticklabels={}]
\draw[cRef, dashed, line width=0.7pt] (axis cs:<<sn>>,-0.6) -- (axis cs:<<sn>>,<<ymax>>);
\axisedgeright
<<pb>>
\end{groupplot}
\centeraxes
\end{tikzpicture}""", ymax=k - 0.4, ylast=k - 1, lo=lo, hi=hi, labels=labels, pa="\n".join(plots_a), slo=slo, shi=shi,
                sn=g(ssim_ci["noisy"]["mean"]), pb="\n".join(plots_b))


def fig_vst_gain_iso(an: dict, ddir: Path, rel: str) -> str:
    h2 = an["hypotheses"]["H2"]
    iso, gain = h2["scene_iso"], h2["scene_delta"]
    # Scenes with the same ISO would hide each other: they are spread sideways by a small factor (stated in the caption).
    shown = []
    for i, v in enumerate(iso):
        same = [j for j, w in enumerate(iso) if w == v]
        k = same.index(i) - (len(same) - 1) / 2
        shown.append(v * 10 ** (ISO_DODGE * k))
    dat(ddir / "fig2_vst_gain_iso.dat", ["iso", "gain"], [[g(v), g(d)] for v, d in zip(shown, gain)])
    xmin, xmax, xt = pow10_ticks(min(iso), max(iso))
    lo, hi = min(gain + [0]), max(gain + [0])
    pad = 0.1 * (hi - lo or 1)
    col, _, _ = FAMILY_STYLE["fourier"]
    return fill(r"""\begin{tikzpicture}
\begin{axis}[ctr, width=0.72\columnwidth, height=0.43\columnwidth, xmode=log, log basis x=10, xmin=<<xmin>>, xmax=<<xmax>>, xtick={<<xt>>}, ymin=<<ymin>>, ymax=<<ymax>>,
  xlabel={ISO setting of the scene}, ylabel={PSNR(VST) $-$ PSNR(linear) (dB)}]
\addplot[cRef, dashed, domain=<<xmin>>:<<xmax>>, samples=2] {0};
\addplot[only marks, mark=o, mark size=2.2pt, line width=0.8pt, <<col>>] table[x=iso, y=gain] {<<rel>>/fig2_vst_gain_iso.dat};
\axisedges
\end{axis}
\centeraxes
\end{tikzpicture}""", xmin=g(xmin), xmax=g(xmax), xt=xt, ymin=g(lo - pad), ymax=g(hi + pad), col=col, rel=rel)


ISO_DODGE = 0.03  # log10 step between scenes that share an ISO value in Fig. 2 (about 7 % per step)


def fig_band_error(an: dict, ddir: Path, rel: str) -> str:
    edges = list(config.BAND_EDGES)
    centers = [0.5 * (edges[i] + edges[i + 1]) for i in range(len(edges) - 1)]
    show = list(dict.fromkeys([an["best_fourier"], "wiener_measured", "blur", "nlm", an["best_wavelet"]]))
    rows = {r["method"]: r for r in an["summary"] if r["domain"] == "vst"}
    vals = [v for m in show for v in rows[m]["bands"] if v > 0]
    ymin, ymax, yt = pow10_ticks(min(vals), max(max(vals), 2.0))
    plots = []
    for m in show:
        dat(ddir / f"fig4_{m}.dat", ["rho", "ratio"], [[g(c), g(v)] for c, v in zip(centers, rows[m]["bands"]) if v > 0])
        col, line, _ = FAMILY_STYLE[FAMILY[m]]
        plots.append(f"\\addplot[{col}, {line}, mark={METHOD_MARK[m]}, mark size=1.8pt, mark options={{solid}}, line width=0.8pt] table[x=rho, y=ratio] {{{rel}/fig4_{m}.dat}};\n\\addlegendentry{{{L[m]}}}")
    return fill(r"""\begin{tikzpicture}
\begin{axis}[ctr, width=0.68\columnwidth, height=0.42\columnwidth, ymode=log, log basis y=10, xmin=0, xmax=0.5, ymin=<<ymin>>, ymax=<<ymax>>, ytick={<<yt>>},
  xlabel={Band centre $\rho$ (cycles per plane pixel)}, ylabel={Error energy / noisy input},
  legend style={at={(0.5,1.03)}, anchor=south, legend columns=2}]
\addplot[cRef, dashed, domain=0:0.5, samples=2, forget plot] {1};
<<plots>>
\axisedges
\end{axis}
\centeraxes
\end{tikzpicture}""", ymin=g(ymin), ymax=g(ymax), yt=yt, plots="\n".join(plots))


def fig_oracle_sure(sel: dict, ddir: Path, rel: str) -> str:
    allv = []
    plots = []
    col, _, _ = FAMILY_STYLE["fourier"]
    for m in config.FOURIER_METHODS:
        o = sel["selections"][f"vst/{m}/oracle"]["psnr"]
        s = sel["selections"][f"vst/{m}/sure"]["psnr"]
        allv += o + s
        dat(ddir / f"fig5_{m}.dat", ["oracle", "sure"], [[g(a), g(b)] for a, b in zip(o, s)])
        plots.append(f"\\addplot[only marks, mark={METHOD_MARK[m]}, mark size=2pt, line width=0.6pt, {col}] table[x=oracle, y=sure] {{{rel}/fig5_{m}.dat}};\n\\addlegendentry{{{L[m]}}}")
    lo, hi = math.floor(min(allv)), math.ceil(max(allv))
    return fill(r"""\begin{tikzpicture}
\begin{axis}[ctr, width=0.74\columnwidth, height=0.74\columnwidth, xmin=<<lo>>, xmax=<<hi>>, ymin=<<lo>>, ymax=<<hi>>,
  xlabel={Crop PSNR, oracle parameter (dB)}, ylabel={Crop PSNR, SURE parameter (dB)},
  legend style={at={(0.5,1.03)}, anchor=south, legend columns=2}]
\addplot[cRef, dashed, domain=<<lo>>:<<hi>>, samples=2, forget plot] {x};
<<plots>>
\axisedges
\end{axis}
\centeraxes
\end{tikzpicture}""", lo=lo, hi=hi, plots="\n".join(plots))


def fig_radial_spectrum(sd: dict, ddir: Path, rel: str) -> str:
    rows = [[g(r), g(a), g(b)] for r, a, b in zip(sd["rho"], sd["input_power"], sd["reference_power"]) if a and b and a > 0 and b > 0]
    dat(ddir / "fig6_radial.dat", ["rho", "input", "reference"], rows)
    vals = [float(v) for r in rows for v in r[1:]]
    ymin, ymax, yt = pow10_ticks(min(vals + [0.5]), max(vals))
    rp = sd["rho_physical"]
    return fill(r"""\begin{tikzpicture}
\begin{axis}[ctr, width=0.68\columnwidth, height=0.42\columnwidth, ymode=log, log basis y=10, xmin=0, xmax=0.5, ymin=<<ymin>>, ymax=<<ymax>>, ytick={<<yt>>},
  xlabel={Radial frequency $\rho$ (cycles per plane pixel)}, ylabel={Power (noise level = 1)},
  legend style={at={(0.5,1.03)}, anchor=south, legend columns=3}]
\addplot[cF, solid, line width=0.9pt] table[x=rho, y=input] {<<rel>>/fig6_radial.dat};
\addlegendentry{Noisy input}
\addplot[cS, dashed, line width=0.9pt] table[x=rho, y=reference] {<<rel>>/fig6_radial.dat};
\addlegendentry{Reference}
\addplot[black, dotted, line width=0.9pt, domain=0:0.5, samples=2] {1};
\addlegendentry{Noise level}
\draw[black, line width=0.6pt] (axis cs:<<rp>>,<<ymin>>) -- (axis cs:<<rp>>,<<ymax>>);
\node[anchor=north west, font=\scriptsize, fill=white, inner sep=1pt] at (axis cs:<<rp>>,<<ymax>>) {physical cut, $\rho = <<rpt>>$};
\axisedges
\end{axis}
\centeraxes
\end{tikzpicture}""", ymin=g(ymin), ymax=g(ymax), yt=yt, rel=rel, rp=g(rp), rpt=f"{rp:.3f}")


def fig_residual_2d(spec: list, ddir: Path, rel: str) -> tuple[str, float]:
    s = np.fft.fftshift(np.array(spec, dtype=float))
    k = s.shape[0]
    logs = np.log2(s / np.mean(s))
    lim = max(0.5, float(np.ceil(np.max(np.abs(logs)) * 2) / 2))
    freqs = (np.arange(k) - k // 2) / k
    rows = [[g(freqs[j]), g(freqs[i]), g(logs[i, j])] for i in range(k) for j in range(k)]
    dat(ddir / "fig7_residual_2d.dat", ["u", "v", "c"], rows)
    half = 0.5 / k
    return fill(r"""\begin{tikzpicture}
\begin{axis}[width=0.80\columnwidth, height=0.80\columnwidth, axis equal image, enlargelimits=false,
  xmin=<<xmin>>, xmax=<<xmax>>, ymin=<<xmin>>, ymax=<<xmax>>, xtick={-0.5,-0.25,0,0.25,0.5}, ytick={-0.5,-0.25,0,0.25,0.5},
  xlabel={Horizontal frequency $u$ (cycles per pixel)}, ylabel={Vertical frequency $v$ (cycles per pixel)},
  colormap/viridis, colorbar, point meta min=-<<lim>>, point meta max=<<lim>>,
  colorbar style={width=0.14cm, ylabel={$\log_2$ power relative to the mean}, ytick={-<<lim>>,0,<<lim>>},
    every tick label/.append style={font=\scriptsize}}]
\addplot[matrix plot*, mesh/cols=<<k>>, point meta=explicit] table[x=u, y=v, meta=c] {<<rel>>/fig7_residual_2d.dat};
\end{axis}
\end{tikzpicture}""", xmin=g(freqs[0] - half), xmax=g(freqs[-1] + half), lim=g(lim), k=k, rel=rel), lim


def fig_noise_transfer(cal: dict, ddir: Path, rel: str) -> str:
    bins = cal["bins"]
    mus = [m for b in bins for m in b["mu"] if m > 0]
    vs = [v for b in bins for v in b["var"] + b["predicted"] if v > 0]
    # A margin of a factor 1.5 keeps the outermost markers inside the axes (none is cut by the frame).
    xmin, xmax, xt = pow10_ticks(min(mus) / 1.5, max(mus) * 1.5)
    ymin, ymax, yt = pow10_ticks(min(vs) / 1.5, max(vs) * 1.5)
    # Panels sit side by side: the end ticks of the x axis would collide with the neighbour's, so only inner powers are labelled.
    xt = ",".join(xt.split(",")[1:-1]) or xt
    panels = []
    for ci_, ch in enumerate(PLANES):
        plots = []
        if ci_ == 0:
            for key, (col, mark, line) in ISO_STYLE.items():
                plots.append(f"\\addlegendimage{{only marks, mark={mark}, mark size=1.4pt, {col}}}\n\\addlegendentry{{{ISO_NAME[key]}: binned variance}}")
            for key, (col, mark, line) in ISO_STYLE.items():
                plots.append(f"\\addlegendimage{{{col}, {line}, line width=0.8pt}}\n\\addlegendentry{{{ISO_NAME[key]}: fitted model}}")
        for key, (col, mark, line) in ISO_STYLE.items():
            blocks = []
            for b in bins:
                if b["channel"] != ch or config.iso_bin(b["iso"]) != key:
                    continue
                blocks.append([[g(m), g(v), g(p)] for m, v, p in zip(b["mu"], b["var"], b["predicted"]) if m > 0 and v > 0 and p > 0])
            if not blocks:
                continue
            name = f"fig8_{ch}_{key}.dat"
            dat(ddir / name, ["mu", "var", "model"], [], blocks)
            plots.append(f"\\addplot[only marks, mark={mark}, mark size=1.1pt, {col}] table[x=mu, y=var] {{{rel}/{name}}};")
            plots.append(f"\\addplot[{col}, {line}, line width=0.7pt, no markers] table[x=mu, y=model] {{{rel}/{name}}};")
        opts = f"title={{{ch}}}" + (", ylabel={Residual variance}, legend to name=noiselegend, legend columns=3" if ci_ == 0 else ", yticklabels={}")
        # Left edge of the axes in the first panel and right edge in the last one: the figure is centred on them.
        if ci_ == 0:
            plots.append("\\axisedgeleft")
        if ci_ == len(PLANES) - 1:
            plots.append("\\axisedgeright")
        panels.append(f"\\nextgroupplot[{opts}]\n" + "\n".join(plots))
    return fill(r"""\begin{tikzpicture}
\begin{groupplot}[group style={group size=4 by 1, horizontal sep=0.25cm}, scale only axis, width=0.195\textwidth, height=0.17\textwidth,
  xmode=log, ymode=log, log basis x=10, log basis y=10, xmin=<<xmin>>, xmax=<<xmax>>, ymin=<<ymin>>, ymax=<<ymax>>,
  xtick={<<xt>>}, ytick={<<yt>>}, xlabel={Clean signal $\mu$ (normalized)}]
<<panels>>
\end{groupplot}
\centeraxes
\end{tikzpicture}\\[2pt]
\ref{noiselegend}""", xmin=g(xmin), xmax=g(xmax), ymin=g(ymin), ymax=g(ymax), xt=xt, yt=yt, panels="\n".join(panels))


# Fig. 9 point labels: offset of the label from its point (pt), anchor of the label, leader line or not, text with
# a manual line break where the label would not fit. Set by eye on the rendered page; the six Fourier and blur points
# sit within a few points of each other, so their labels fan out on both sides with thin leader lines.
COST_LABELS = {
    "butterworth": (-12, 13, "south east", True, "Butterworth"),
    "gaussian": (-16, 2, "east", True, "Gaussian\\\\low-pass"),
    "wiener_white": (-15, -13, "north east", True, "Wiener\\\\(white noise)"),
    "ideal": (5, -1, "west", False, None),
    "blur": (9, 13, "south west", True, None),
    "wiener_measured": (12, -1, "west", True, None),
    "median": (5, -3, "north west", False, None),
    "wavelet_d4": (5, 3, "south west", False, None),
    "wavelet_haar": (-4, 0, "east", False, None),
    "nlm": (4, 0, "west", False, "Non-local\\\\means"),
}


def fig_quality_cost(an: dict, timing: dict, ddir: Path, rel: str) -> str:
    t = {r["method"]: r["median_seconds"] * 1000.0 for r in timing["methods"]}
    rows = [r for r in an["summary"] if r["domain"] == "vst"]
    plots = []
    for fam in ("fourier", "spatial", "wavelet"):
        body = [[g(t[r["method"]]), g(r["gain"]["mean"])] for r in rows if FAMILY[r["method"]] == fam]
        dat(ddir / f"fig9_{fam}.dat", ["ms", "gain"], body)
        col, _, mark = FAMILY_STYLE[fam]
        plots.append(f"\\addplot[only marks, mark={mark}, mark size=2pt, {col}] table[x=ms, y=gain] {{{rel}/fig9_{fam}.dat}};\n\\addlegendentry{{{FAMILY_NAME[fam].capitalize()}}}")
    labels = []
    for r in rows:
        m = r["method"]
        dx, dy, anchor, leader, text = COST_LABELS[m]
        at = f"(axis cs:{g(t[m])},{g(r['gain']['mean'])})"
        node = f"node[anchor={anchor}, inner sep=1pt, font=\\scriptsize, align={'right' if 'east' in anchor else 'left'}, text=black] {{{text or L[m]}}}"
        if leader:
            labels.append(f"\\draw[cRef, line width=0.3pt, shorten <=2.4pt] {at} -- ++({dx}pt,{dy}pt) {node};")
        else:
            labels.append(f"\\path {at} ++({dx}pt,{dy}pt) {node};")
    xmin, xmax, xt = pow10_ticks(min(t.values()), max(t.values()))
    gains = [r["gain"]["mean"] for r in rows]
    return fill(r"""\begin{tikzpicture}
\begin{axis}[ctr, width=0.74\columnwidth, height=0.40\columnwidth, xmode=log, log basis x=10, xmin=<<xmin>>, xmax=<<xmax>>, xtick={<<xt>>}, ymin=<<ymin>>, ymax=<<ymax>>,
  xlabel={Median time per $256 \times 256$ plane (ms)}, ylabel={PSNR gain over the noisy input (dB)},
  legend style={at={(0.5,1.03)}, anchor=south, legend columns=3, /tikz/every even column/.append style={column sep=0.6em}}]
<<plots>>
<<labels>>
\axisedges
\end{axis}
\centeraxes
\end{tikzpicture}""", xmin=g(xmin), xmax=g(xmax), xt=xt, ymin=math.floor(min(gains)) - 0.5, ymax=math.ceil(max(gains)) + 0.5,
                plots="\n".join(plots), labels="\n".join(labels))


# ---------------------------------------------------------------------------- floats
def table(caption: str, label: str, colspec: str, head: str, body: str, note: str = "", wide: bool = False, place: str | None = None,
          size: str | None = None, sep: str | None = None) -> str:
    """Caption above (IEEE), booktabs rules, notes below in a box as wide as the float.

    Placement: wide floats at the top or (stfloats) the bottom, as given; column floats at the top or the bottom of a column.
    """
    place = place or "!tb"
    env = "table*" if wide else "table"
    width = r"\textwidth" if wide else r"\columnwidth"
    size = size or (r"\footnotesize" if wide else r"\scriptsize")
    sep = sep or ("3.5pt" if wide else "2.5pt")
    note_tex = f"\n\\par\\smallskip\\begin{{minipage}}{{{width}}}\\scriptsize {note}\\end{{minipage}}" if note else ""
    return (f"\\begin{{{env}}}[{place}]\n\\centering\n\\caption{{{caption}}}\\label{{{label}}}\n{size}\n\\setlength{{\\tabcolsep}}{{{sep}}}\n"
            f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}{note_tex}\n\\end{{{env}}}\n")


def figure(body: str, caption: str, label: str, wide: bool = False, place: str | None = None) -> str:
    place = place or "!tb"
    env = "figure*" if wide else "figure"
    return f"\\begin{{{env}}}[{place}]\n\\centering\n{body}\n\\caption{{{caption}}}\\label{{{label}}}\n\\end{{{env}}}\n"


def rows_tex(rows: list[list[str]]) -> str:
    return "\n".join(" & ".join(r) + r" \\" for r in rows)


# ---------------------------------------------------------------------------- the report
def build_report_tex(results: Path) -> Path:
    missing = [name for name in RESULT_FILES if not (results / f"{name}.json").exists()]
    if missing:
        raise FileNotFoundError(f"missing result files: {missing}")
    R = {name: read_json(results / f"{name}.json") for name in RESULT_FILES}
    an, vd, nz, cal, dp, sens = R["analysis"], R["verdicts"], R["noise_results"], R["noise_calibration"], R["data_preparation"], R["sensitivity"]
    cite = Cites()
    same_package = results.resolve().parent == REPORT_DIR.parent
    out_dir = REPORT_DIR if same_package else results / "report"
    figdir = f"../{results.name}/figures/" if same_package else "../figures/"
    ddir = out_dir / "data"
    ddir.mkdir(parents=True, exist_ok=True)
    rel = "data"

    summ = {(r["domain"], r["method"]): r for r in an["summary"]}
    bf, bw = an["best_fourier"], an["best_wavelet"]
    n_crops = len(dp["included_crops"])
    n_scenes = len([s for s, v in dp["scenes"].items() if v["crops_included"] > 0])
    n_excl = len(dp["excluded_crops"])
    n_total = len(dp["alignment"])
    h = {k: v["verdict"] for k, v in vd.items()}
    best_overall = max((r for r in an["summary"] if r["domain"] == "vst"), key=lambda r: r["psnr_mean"])
    fourier_wins = best_overall["method"] in config.FOURIER_METHODS
    noisy = an["noisy"]
    c1 = {r["against"]: r for r in an["comparisons"]["C1"]}
    c2 = {r["method"]: r for r in an["comparisons"]["C2"]}
    c3 = {r["domain"]: r for r in an["comparisons"]["C3"]}
    c4 = {r["method"]: r for r in an["comparisons"]["C4"]}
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
    ex = R["exploratory"]
    h4s = ex["h4_spread"]
    h4_medians = [v["median_db"] for v in h4s["per_filter"].values()]
    h4_max = max(v["max_db"] for v in h4s["per_filter"].values())
    top3 = h4s["top_scenes"]
    top3_share = h4s["top_scenes_share_of_summed_gap"]
    # H1: which fixed cuts the measured-spectrum Wiener filter beat (positive with Holm p < alpha).
    h1_beaten = [m for m, r in h1.items() if r["mean"] > 0 and r["p_holm"] < config.ALPHA]
    # H5: channels where the criterion holds and the test agrees, and channels where only the interval excludes zero.
    h5_strong = [ch for ch, t in h5.items() if t["excludes_zero"] and t["p_holm"] < config.ALPHA]
    h5_weak = [ch for ch, t in h5.items() if t["excludes_zero"] and t["p_holm"] >= config.ALPHA]
    scene_ids = sorted(dp["scenes"])
    h5_top = {ch: max(zip(t["scene_means"], scene_ids)) for ch, t in h5.items()}
    axis_ratio = [nz["H5"]["per_channel"][ch]["axis_power_ratio"]["mean"] for ch in PLANES]
    included = set(dp["included_crops"])
    kept_peaks = [a["peak"] for a in dp["alignment"] if a["crop"] in included]
    kept_low = [p for p in kept_peaks if p < 0.1]
    min_p = sens["smallest_exact_p"]
    fam_size = {"H1": len(h1), "H2": len(h2), "H3": len(h3), "H4": len(h4)}
    nlm_gain = summ[("vst", "nlm")]["gain"]
    bf_gain = summ[("vst", bf)]["gain"]
    one_crop = sorted((s for s, v in dp["scenes"].items() if v["crops_included"] == 1), key=lambda s: dp["scenes"][s]["iso"])
    # Exploratory second-camera analysis (deviation D3): only when its result file and the crop manifest are present.
    extra_file = results / "extra_camera" / "no_reference_metrics.json"
    extra = (read_json(extra_file), read_json(EXTRA_MANIFEST)) if extra_file.exists() and EXTRA_MANIFEST.exists() else None

    # ------------------------------------------------------------------ abstract
    h1_sentence = {"supported": "The Wiener filter with a measured noise spectrum beat the three fixed cuts",
                   "not supported": "The Wiener filter with a measured noise spectrum did not beat the fixed cuts"}.get(
        h["H1"], f"The Wiener filter with a measured noise spectrum beat only the {listing([in_sentence(L[m]).replace(' low-pass', '').replace('ideal', 'ideal cut') for m in h1_beaten])}")
    h5_sentence = ("The residual noise spectrum is consistent with white noise" if not (h5_strong or h5_weak) else
                   f"The residual noise spectrum is not white in {COUNT_WORDS.get(len(h5_strong), str(len(h5_strong))) if len(h5_strong) < len(PLANES) else 'all four'} channels"
                   + (f" ({listing(h5_strong)})" if len(h5_strong) < len(PLANES) else "")
                   + "".join(f"; in {ch} the interval excludes zero but the test is not significant ($p = {h5[ch]['p_holm']:.3f}$)" for ch in h5_weak))
    abstract = (
        f"This report tests whether Fourier-domain filters are competitive for denoising low-light raw images, "
        f"under rules written before any result was computed (protocol not externally registered; its timestamp is not independently verifiable). "
        f"On {n_crops} crops from {n_scenes} scenes of the Sony subset of "
        f"See-in-the-Dark, {COUNT_WORDS[len(config.ALL_METHODS)]} methods ({COUNT_WORDS[len(config.FOURIER_METHODS)]} Fourier filters, Gaussian blur, "
        f"median, non-local means and two wavelet shrinkages) ran on each Bayer plane, with and without the generalized Anscombe "
        f"transform, and were scored in linear PSNR with scenes as the unit of analysis. "
        f"With each parameter at its best value on the pre-specified grid, the best Fourier filter ({L[bf]}) gained {n(bf_gain['mean'])}~dB over the noisy input "
        f"(95\\% CI {ci(bf_gain)}) and non-local means {n(nlm_gain['mean'])}~dB ({ci(nlm_gain)})"
        + (": the Fourier filters were the best family. " if fourier_wins else
           f": no Fourier filter won; {in_sentence(L[best_overall['method']])} had the highest PSNR. ")
        + h1_sentence + f" (H1: {h['H1']}). "
        + {"supported": "The variance-stabilizing transform improved the Fourier filters, more so at high ISO",
           "partially supported": "The variance-stabilizing transform improved some Fourier filters, without a larger effect at high ISO",
           "not supported": "The variance-stabilizing transform did not improve the Fourier filters"}[h["H2"]] + f" (H2: {h['H2']}). "
        + {"supported": "Non-local means and wavelets beat the best Fourier filter in edge zones",
           "partially supported": "Only one of non-local means and wavelets beat the best Fourier filter in edge zones",
           "not supported": "Neither non-local means nor wavelets beat the best Fourier filter in edge zones with statistical support"}[h["H3"]] + f" (H3: {h['H3']}). "
        + (f"Parameters chosen by SURE stayed within {n(config.H4_MAX_GAP_DB, 1)}~dB of the best setting (H4: {h['H4']}). " if h["H4"] == "supported" else
           f"Parameters chosen by SURE fell short of the best setting by {n(sure_gap_mean)}~dB on average (H4: {h['H4']}), but the median gap per filter was "
           f"{n(min(h4_medians))} to {n(max(h4_medians))}~dB: {round(100 * top3_share)}\\% of the gap comes from {COUNT_WORDS[len(top3)]} scenes"
           + (" where the noise model underestimates the variance. " if set(top3) <= set(misfit) else ". "))
        + h5_sentence + f" (H5: {h['H5']})."
    )
    if words(abstract) > 250:
        raise ValueError(f"abstract has {words(abstract)} words")

    first_note = (f"Technical report, version {REPORT_VERSION} ({REPORT_DATE}). Not peer reviewed. "
                  + (f"DOI: {esc(REPORT_DOI)}. " if REPORT_DOI else "")
                  + f"Funding: none. Competing interests: none. {AI_NOTE}")
    out = [fill(PREAMBLE, figdir=figdir, title=TITLE_TEX, author=AUTHOR, affiliation=AFFILIATION, orcid=ORCID,
                pdftitle=TITLE, version=REPORT_VERSION, keywords=KEYWORDS, firstnote=first_note)]
    add = out.append
    add("\\begin{abstract}\n" + abstract + "\n\\end{abstract}\n")
    add(f"\\begin{{IEEEkeywords}}\n{KEYWORDS}.\n\\end{{IEEEkeywords}}\n")

    # ------------------------------------------------------------------ I, II
    add("\\section{Introduction}")
    add(f"Photographs taken in very low light are dominated by photon shot noise and read noise. Convolutional networks trained on pairs of short and long exposures can turn such raw data into clean images {cite('sid')}, but they are large, need training data from the same sensor and are hard to inspect. Classical filters are small and transparent: a Fourier-domain filter multiplies the spectrum of the image by a transfer function, which by the convolution theorem is the same as convolving the image with a fixed kernel {cite('gonzalez')}. The question addressed here is narrow: \\emph{{on real low-light raw data, how much of the noise do Fourier-domain filters remove, compared with spatial and wavelet methods, and does the choice of noise model or parameter rule matter?}}\n")
    add("The study followed a pre-specified protocol: hypotheses, metrics, statistical tests and decision criteria were written down before any denoising result was computed, and every later change is listed as a dated deviation (Section~\\ref{sec:prereg}). The answer is reported whatever its direction" + ("" if fourier_wins else "; in this data the Fourier filters were not the best family") + ". Nothing here is a learned method: all filters are fixed formulas with at most three parameters.\n")
    add("\\section{Related Work}")
    add(f"The Wiener filter {cite('wiener')} is the linear minimum mean squared error estimator for a stationary signal in additive noise; with an estimated signal spectrum it becomes an empirical frequency-domain shrinkage. Ideal, Gaussian and Butterworth {cite('butterworth')} low-pass filters are the textbook fixed cuts {cite('gonzalez')}; all are computed here with the fast Fourier transform {cite('cooley')}. Raw sensor noise is well described by a Poisson-Gaussian model {cite('foi2008')}, although real low-light data also contain row patterns, quantization and other components {cite('wei')}. The Anscombe transform {cite('anscombe')} and its generalized form for Poisson-Gaussian data {cite('murtagh')} make the noise approximately Gaussian with unit variance; the exact unbiased inverse {cite('makitalo')} avoids the bias of the algebraic inverse at low counts.\n")
    add(f"Non-local means {cite('buades')} averages pixels with similar neighbourhoods; wavelet shrinkage with compactly supported wavelets {cite('daubechies')} and the BayesShrink threshold {cite('chang')} adapts to each subband; BM3D {cite('bm3d')} combines both ideas. Stein's unbiased risk estimate (SURE) {cite('stein')}, computed with a Monte-Carlo divergence {cite('ramani')}, chooses parameters without a clean reference. Learned raw denoisers are trained on synthetic {cite('brooks')} or real pairs {cite('sid', 'sidd')}; they are outside the scope of this study.\n")

    # ------------------------------------------------------------------ III
    add("\\section{Method}")
    add("\\subsection{Noise model}")
    add("For a channel $c$ and normalized short-exposure value $s$ with clean mean $\\mu$, the variance is modelled as\n\\begin{equation}\n\\mathrm{Var}[s \\mid \\mu] = \\alpha_c I \\mu + \\beta_{0c} + \\beta_{1c} I^2\n\\end{equation}\nwhere $I$ is the ISO setting: the shot-noise factor grows with the analog gain, and the read noise has parts after and before the gain stage. With the long exposure $l$ and the fitted exposure gain $k$, the residual $r = s - l/k$ has variance\n\\begin{equation}\n\\mathrm{Var}[r] = a\\mu\\left(1 + \\frac{1}{k}\\right) + b\\left(1 + \\frac{1}{k^2}\\right)\\label{eq:residual}\n\\end{equation}\n" + f"with $a = \\alpha_c I$ and $b = \\beta_{{0c}} + \\beta_{{1c}} I^2$. The {COUNT_WORDS[3 * len(PLANES)]} parameters are fitted by weighted least squares on binned residual variances, with non-negativity enforced by an exhaustive active-set search; the parameters used on a scene come from the other scenes.\n")
    add("\\subsection{Variance stabilization}")
    add(f"For the gain-scaled input $y = ks$ with parameters $a' = ka$ and $b' = k^2 b$, the generalized Anscombe transform (GAT) {cite('murtagh')} of $z = y/a'$ with $\\sigma_g^2 = b'/a'^2$ is\n\\begin{{equation}}\nf(z) = 2\\sqrt{{\\max\\left(z + \\tfrac{{3}}{{8}} + \\sigma_g^2,\\, 0\\right)}}\n\\end{{equation}}\nand the estimate is mapped back with the exact unbiased inverse {cite('makitalo')}: the value $\\lambda$ such that\n\\begin{{equation}}\nE[f(z) \\mid \\lambda] = D\n\\end{{equation}}\nwhere $D$ is the denoised value; the expectation is tabulated with a Poisson sum and {config.GAT_HERMITE_NODES}-point Gauss-Hermite quadrature. Every method runs in the linear domain (on $y$) and in the variance-stabilized (VST) domain (on $f(z)$).\n")
    add("\\subsection{Filters}")
    add("Each Bayer plane ($256 \\times 256$) is extended by half-sample mirror symmetry to $512 \\times 512$, transformed, multiplied by a transfer function $H(u, v)$ and transformed back. With $\\rho = (u^2 + v^2)^{1/2}$ in cycles per pixel, the Gaussian and Butterworth transfer functions are\n\\begin{equation}\n\\begin{gathered}\nH_G = e^{-2\\pi^2\\sigma^2\\rho^2},\\\\\nH_B = \\frac{1}{1 + (\\rho/\\rho_c)^{2n}}\n\\end{gathered}\n\\end{equation}\nand the ideal filter keeps $\\rho \\le \\rho_c$. The empirical Wiener filter is\n\\begin{equation}\nH_W = \\max\\left(0,\\, 1 - \\alpha \\frac{N(u, v)}{P(u, v)}\\right)\n\\end{equation}\nwhere $P$ is the smoothed periodogram of the input and $N$ is either flat (white noise) or the measured spectral shape of the standardized residuals of the other scenes; that shape is interpolated onto the frequency grid without the smoothing applied to $P$. Gaussian blur, median filtering, non-local means and orthogonal wavelet shrinkage (Haar and the 4-tap Daubechies wavelet D4) are the spatial and wavelet comparators. The parameter grids are those of the protocol; for some methods the best value often lies at an end of the grid (Section~\\ref{sec:grid}).\n")
    add("\\subsection{Parameter selection}")
    add(f"Four rules choose each filter's parameter: the \\emph{{oracle}} (lowest error against the reference: the best value on the pre-specified grid, not usable in practice); the \\emph{{physical cut}} ($\\rho_c$ where the radial input power falls to twice the noise power); \\emph{{SURE}} {cite('stein', 'ramani')}, which in the VST domain, for the stabilized plane $\\mathbf{{v}} = f(z)$, is\n\\begin{{equation}}\n\\begin{{split}}\n\\mathrm{{SURE}} &= \\frac{{1}}{{M}}\\lVert h(\\mathbf{{v}}) - \\mathbf{{v}} \\rVert^2 - 1\\\\\n&\\quad + \\frac{{2}}{{M}}\\,\\frac{{\\mathbf{{w}}^{{T}}\\left(h(\\mathbf{{v}} + \\epsilon \\mathbf{{w}}) - h(\\mathbf{{v}})\\right)}}{{\\epsilon}}\n\\end{{split}}\n\\end{{equation}}\nwhere $h$ is the denoiser, $M$ the number of pixels and $\\mathbf{{w}}$ a Gaussian probe (new symbols, so that $z$, $b$ and $N$ keep their earlier meaning); and \\emph{{leave-one-scene-out cross-validation}} (LOSO), the single setting with the best mean PSNR on the other scenes. SURE estimates the error in the VST domain, whereas the oracle minimizes the error on linear data, so part of any gap between the two is a difference of criterion.\n")
    add("\\subsection{Metrics}")
    add(f"PSNR is computed on linear data with peak 1 (the normalized white level), over the four planes of a crop and without clipping:\n\\begin{{equation}}\n\\mathrm{{PSNR}} = 10 \\log_{{10}} \\frac{{1}}{{\\mathrm{{MSE}}}}\n\\end{{equation}}\nSSIM {cite('ssim')} uses a Gaussian window ($\\sigma = {config.SSIM_SIGMA}$) and the {config.SSIM_RANGE_PERCENTILE}th percentile of the reference as data range. Edge and flat zones are the top {round(config.EDGE_TOP * 100)}\\% and bottom {round(config.FLAT_BOTTOM * 100)}\\% of the reference gradient. Pixels with reference $\\ge {config.SATURATION}$ are excluded.\n")

    # ------------------------------------------------------------------ IV
    add("\\section{Experimental Setup}")
    add("\\subsection{Study design and hypotheses}")
    add(f"Table~\\ref{{tab:design}} gives the design of the study for each hypothesis: H1, the Wiener filter with the measured noise spectrum beats the ideal, Gaussian and Butterworth cuts in PSNR; H2, the VST improves the Fourier filters, more so at higher ISO; H3, non-local means and wavelets beat the best Fourier filter in edge zones; H4, SURE stays within {n(config.H4_MAX_GAP_DB, 1)}~dB of the oracle; H5, the real noise is not white. No power analysis was done before the study: the sample is the set of test scenes chosen before the protocol, and the sensitivity of each comparison is examined afterwards, as a separate, non-pre-specified analysis (Section~\\ref{{sec:sens}}).\n")
    samp = f"{n_scenes} scenes ({n_crops} crops after the alignment audit; {n_total} before); crop results averaged within each scene"
    rat = "Sample fixed by the test scenes chosen before the protocol; no power analysis in advance; minimum detectable effects computed afterwards (Table~\\ref{tab:sens})"
    design_rows = [
        ["H1", "Does a measured noise spectrum help a Fourier filter?",
         "Wiener with the measured noise spectrum beats the ideal, Gaussian and Butterworth cuts in PSNR (VST domain, oracle parameter).",
         samp, f"{COUNT_WORDS[fam_size['H1']].capitalize()} paired differences; exact two-sided Wilcoxon test on scene means; Holm family of {fam_size['H1']}; $\\alpha = {config.ALPHA}$; 95\\% bootstrap CI.",
         rat, "Supported if all differences are positive with Holm $p < 0.05$; partially supported if some are; otherwise not supported, and the better or equivalent cut is reported.",
         "That shaping the filter to the coloured sensor noise beats a fixed cut on raw low-light data."],
        ["H2", "Must signal-dependent noise be stabilized before a linear filter?",
         "The GAT improves each Fourier filter, more so at higher ISO.",
         samp, f"{COUNT_WORDS[fam_size['H2']].capitalize()} differences VST $-$ linear; Wilcoxon, Holm family of {fam_size['H2']}; Spearman $\\rho$ of scene gain and ISO, one-sided permutation test ({thou(config.PERMUTATIONS)} permutations).",
         rat, "Supported if all gains are positive with Holm $p < 0.05$ and $\\rho > 0$ with $p < 0.05$; partially if only some filters improve or there is no trend; not supported if none improves. A reversed trend is reported.",
         "That the noise must be made stationary before a Fourier filter can use it."],
        ["H3", "Do adaptive methods keep edges better than a fixed transfer function?",
         "Non-local means and the best wavelet beat the best Fourier filter in edge-zone PSNR.",
         samp, f"{COUNT_WORDS[fam_size['H3']].capitalize()} differences in edge-zone PSNR; Wilcoxon, Holm family of {fam_size['H3']}; ``best'' = highest mean crop PSNR.",
         rat, "Supported if both differences are positive with Holm $p < 0.05$; partially if one is; otherwise not supported.",
         "That a space-invariant cut blurs edges more than adaptive methods."],
        ["H4", "Can the cut be chosen without a clean reference?",
         f"SURE stays within {n(config.H4_MAX_GAP_DB, 1)}~dB of the oracle for each Fourier filter.",
         samp, f"Gap oracle $-$ SURE per Fourier filter; criterion: upper bound of the 95\\% bootstrap CI below {n(config.H4_MAX_GAP_DB, 1)}~dB (no test).",
         rat, "Supported if the criterion holds for all five filters; partially if for some; not supported if for none.",
         "That SURE with the calibrated Poisson-Gaussian model is a reliable reference-free rule on real raw data."],
        ["H5", "Is the real raw noise white?",
         "The spectrum of the standardized residuals is not flat.",
         f"Same scenes; flat ${config.H5_TILE} \\times {config.H5_TILE}$ tiles of the residuals.",
         "Statistic $\\log_2(P_\\mathrm{low}/P_\\mathrm{high})$ per channel with 95\\% bootstrap CI; Holm-adjusted Wilcoxon $p$ also reported.",
         "Sample fixed in advance; no power analysis.", "Supported if the CI excludes 0 in the four channels; partially in one to three; not supported in none.",
         "That a white Poisson-Gaussian model describes the sensor noise well enough."],
    ]
    add(table("Study design (one row per hypothesis)", "tab:design",
              "@{}L{0.03\\textwidth}L{0.10\\textwidth}L{0.13\\textwidth}L{0.11\\textwidth}L{0.15\\textwidth}L{0.11\\textwidth}L{0.15\\textwidth}L{0.11\\textwidth}@{}",
              "& Question & Hypothesis & Sampling plan & Analysis plan & Rationale for sensitivity & Interpretation given different outcomes & Theory that could be shown wrong",
              "\n\\addlinespace\n".join(" & ".join(r) + r" \\" for r in design_rows),
              note=f"Adapted from the study design template of Peer Community In Registered Reports (PCI RR); this report is not a Registered Report and was not submitted to PCI RR. The table summarizes the protocol written on {PROTOCOL_WRITTEN}, before any denoising result was computed; deviations D1 and D2 were made before any filter or metric was computed, D3 (an exploratory analysis) after the results, and all three are described in Section~\\ref{{sec:prereg}}. GAT: generalized Anscombe transform; VST: variance-stabilized domain; oracle: the parameter with the lowest error against the reference; SURE: Stein's unbiased risk estimate; CI: confidence interval.",
              wide=True, size="\\scriptsize"))
    add("\\subsection{Data}\\label{sec:data}")
    scene_rows = []
    for s, v in sorted(dp["scenes"].items(), key=lambda kv: (kv[1]["nominal_ratio"], kv[0])):
        ps = per_scene.get(s)
        scene_rows.append([esc(s), str(v["iso"]), str(v["nominal_ratio"]), raw(v["gain_through_origin"], 1), raw(v["gain_with_offset"], 1),
                           raw(sum(v["offsets_raw_units"]) / len(v["offsets_raw_units"]), 2), f"{v['crops_included']}/{n_total // len(dp['scenes'])}", raw(ps["median_variance_ratio"], 2) if ps else "{--}"])
    ratios = sorted({v["nominal_ratio"] for v in dp["scenes"].values()})
    per_ratio = sorted({sum(1 for v in dp["scenes"].values() if v["nominal_ratio"] == r) for r in ratios})
    ratio_list = ", ".join(f"$\\times${r}" for r in ratios[:-1]) + f" and $\\times${ratios[-1]}"
    add(f"{n_total} crops of $512 \\times 512$ sensor pixels were taken from {len(dp['scenes'])} scenes of the official test list of the Sony $\\alpha$7S~II subset of SID {cite('sid')} ({'/'.join(str(c) for c in per_ratio)} scenes per exposure ratio, {ratio_list}; {n_total // len(dp['scenes'])} crops per scene; terms of use in the Data and Code Availability section). Scenes the dataset authors flag as misaligned were left out beforehand. The crops were placed before the protocol by a fixed rule: in each scene, 80 windows were drawn at random with a fixed seed, windows with more than 0.1\\% of pixels near saturation in the long exposure were dropped, and the {n_total // len(dp['scenes'])} non-overlapping windows with the largest standard deviation of the long exposure were kept. The crops therefore favour textured regions with edges, which matters for comparisons between fixed and adaptive filters (Section~\\ref{{sec:limits}}). The short exposure is the input and the long exposure the reference. Because the short exposures carry a black-level offset of a few raw units, the exposure gain and one offset per plane were fitted jointly per scene (deviation D2); Table~\\ref{{tab:scenes}} lists them.\n")
    add(table("Scenes, exposure gains and offsets", "tab:scenes",
              "@{}lS[table-format=5.0]S[table-format=3.0]S[table-format=3.1]S[table-format=3.1]S[table-format=-1.2]cS[table-format=1.2]@{}",
              "Scene & {ISO} & {Ratio} & {$k_0$} & {$k$} & {Offset} & {Kept} & {Var. ratio}", rows_tex(scene_rows),
              note="One row per scene of the SID Sony test list, sorted by nominal exposure ratio (long/short exposure time). $k_0$: exposure gain fitted through the origin (the pre-specified rule); $k$: gain fitted jointly with one black-level offset per plane (deviation D2), used in the study. Offset: mean of the four plane offsets, in raw units (white minus black = 15\\,871). Kept: crops left after the alignment audit, of 4. Var. ratio: median ratio of the observed residual variance to the calibrated model (exploratory, not pre-specified; above 1 the model underestimates the noise); it uses the calibration fitted on all scenes, not the leave-one-scene-out calibration with which each scene was filtered, so the ratio for the model actually used differs slightly.",
              sep="2pt"))
    add("\\subsection{Exclusions}")
    excl_rows = [[esc(a["crop"]), raw(a["dy"]), raw(a["dx"]), raw(a["shift"]), raw(a["peak"], 3)] for a in dp["alignment"] if a["excluded"]]
    low_peak = sum(1 for a in dp["alignment"] if a["excluded"] and a["peak"] < 0.1)
    add(f"The pre-specified alignment audit (phase correlation of the gain-matched input and the reference, threshold {config.ALIGN_MAX_SHIFT} plane pixels) excluded {n_excl} of {n_total} crops (Table~\\ref{{tab:excl}}); no scene lost all its crops, so {n_crops} crops from {n_scenes} scenes were analysed. In {low_peak} of the {n_excl} excluded crops the correlation peak was below 0.1, so the measured shift is probably driven by noise rather than by a real displacement; the rule was applied as written. The same caveat holds for the crops that were kept: {len(kept_low)} of the {n_crops} included crops also have a peak below 0.1 ({sum(1 for p in kept_low if p < 0.05)} below 0.05; minimum {min(kept_peaks):.3f}), so for them a measured shift below {config.ALIGN_MAX_SHIFT} is not reliable either. An exploratory check restricted to the crops with a peak of at least 0.1 is given in Section~\\ref{{sec:robust}}.\n")
    add(table("Crops excluded by the alignment audit", "tab:excl", "@{}lS[table-format=-2.2]S[table-format=-2.2]S[table-format=2.2]S[table-format=1.3]@{}",
              "Crop & {$dy$} & {$dx$} & {Shift} & {Peak}", rows_tex(excl_rows),
              note=f"Crop: scene, exposure ratio and crop number. $dy$, $dx$: vertical and horizontal shift of the input relative to the reference, in plane pixels; Shift: its magnitude (excluded if above {config.ALIGN_MAX_SHIFT}). Peak: height of the phase-correlation peak (1 = perfect match); a low peak means the shift estimate is unreliable."))
    add("\\subsection{Statistics}")
    add(f"The unit of analysis is the scene. Intervals are 95\\% percentile intervals of a two-stage cluster bootstrap (scenes, then crops within scenes; {thou(config.BOOTSTRAP_RESAMPLES)} resamples) {cite('davison')}. Tests are exact two-sided Wilcoxon signed-rank tests on scene means {cite('wilcoxon')}, Holm-corrected within each hypothesis family {cite('holm')}, $\\alpha = {config.ALPHA}$. The ISO trend uses Spearman's $\\rho$ with a one-sided permutation test, and synthetic against real noise uses the two-sample Kolmogorov-Smirnov distance $D$ {cite('smirnov')}. With {n_scenes} scenes the smallest attainable exact two-sided Wilcoxon $p$-value is $2/2^{{{n_scenes}}} = {min_p:.5f}$, whatever the size of the effect.\n")
    extra_ref = "Section~\\ref{sec:extra}" if extra else "the repository"
    add("\\subsection{Protocol and deviations}\\label{sec:prereg}")
    add(f"The protocol (\\texttt{{PROTOCOL.md}} in the repository) was written on {PROTOCOL_WRITTEN}, before any result was computed; that time is recorded in the author's private version history, and the protocol was not deposited in an external registry. Two deviations were made before any filter or metric was computed: D1 replaced the median absolute deviation by a clipped sample variance in the calibration, because the former underestimated the variance at low photon counts in the pre-specified unit test; D2 added a per-plane black-level offset to the gain fit. D3 was added after all confirmatory results and verdicts were final: an exploratory analysis of crops from a second camera without a reference ({extra_ref}), which changes no hypothesis, criterion, result or verdict. The per-scene variance ratio in Table~\\ref{{tab:scenes}}, the discussion of misfit scenes, the sensitivity analysis of Section~\\ref{{sec:sens}}, the checks of Section~\\ref{{sec:robust}} (added after an external review, from the published per-crop results) and the second-camera analysis are exploratory, not pre-specified.\n")

    # ------------------------------------------------------------------ V
    add("\\section{Results}")
    method_rows = []
    for m in config.ALL_METHODS:
        v, li = summ[("vst", m)], summ[("linear", m)]
        method_rows.append([L[m], raw(v["psnr_mean"]), raw(v["gain"]["mean"]), ci(v["gain"]), raw(v["ssim_mean"], 3), raw(v["psnr_edge_mean"]), raw(li["psnr_mean"])])
    method_rows.append([L["noisy"], raw(noisy["psnr_mean"]), "{--}", "--", raw(noisy["ssim_mean"], 3), raw(noisy["psnr_edge_mean"]), raw(noisy["psnr_mean"])])
    best_row = summ[("vst", best_overall["method"])]
    add(f"Table~\\ref{{tab:main}} summarizes all methods at their oracle parameter. The noisy input has a mean PSNR of {n(noisy['psnr_mean'])}~dB. In the VST domain the best method was {in_sentence(L[best_overall['method']])} ({n(best_overall['psnr_mean'])}~dB) and the best Fourier filter was {L[bf]} ({n(summ[('vst', bf)]['psnr_mean'])}~dB). "
        f"The PSNR values are means over the {n_crops} crops, whereas each gain is a mean over the {n_scenes} scenes (as are all tests), so a gain is not the difference of two PSNR values: for {in_sentence(L[best_overall['method']])}, {n(best_row['psnr_mean'])} $-$ {n(noisy['psnr_mean'])} = {n(float(raw(best_row['psnr_mean'])) - float(raw(noisy['psnr_mean'])))}~dB, against a gain of {n(best_row['gain']['mean'])}~dB. "
        f"Fig.~\\ref{{fig:psnr}} shows the gains and SSIM with their intervals, and Table~\\ref{{tab:tests}} every pre-specified test.\n")
    add(table("Quality of every method at its oracle parameter", "tab:main",
              "@{}lS[table-format=2.2]S[table-format=2.2]cS[table-format=1.3]S[table-format=2.2]S[table-format=2.2]@{}",
              "Method & {PSNR VST} & {Gain VST} & 95\\% CI of gain & {SSIM VST} & {Edges VST} & {PSNR linear}", rows_tex(method_rows),
              note=f"One row per method, each at the parameter with the lowest error against the reference (oracle: the best value on the pre-specified grid, which needs the reference). PSNR VST, PSNR linear: mean crop PSNR (dB, linear data, peak 1) with the method run in the variance-stabilized (VST) or linear domain. Gain VST: mean over scenes of PSNR(method) $-$ PSNR(noisy input), dB, with its 95\\% two-stage cluster bootstrap confidence interval (CI). SSIM VST: structural similarity (1 = identical). Edges VST: PSNR (dB) over the top {round(config.EDGE_TOP * 100)}\\% of the reference gradient. PSNR, SSIM and Edges are means over the {n_crops} crops; the gain is a mean over the {n_scenes} scenes (each scene weighs the same, whatever its number of crops), so it differs from the difference of the PSNR column and the noisy-input row. Data: {n_crops} crops, {n_scenes} scenes.",
              wide=True))
    add(figure(fig_psnr_ssim(an, R["figure_data"]["ssim_intervals"], ddir, rel),
               f"Gain in PSNR over the noisy input (left, dB) and SSIM (right) for each method, VST domain, oracle parameter, sorted by gain. Markers: mean over the {n_scenes} scenes; bars: 95\\% two-stage cluster bootstrap intervals. Colour and marker give the family: Fourier filters (blue circles), spatial filters (vermilion squares), wavelets (green triangles). The dashed line on the right is the SSIM of the noisy input, also a mean over scenes ({raw(R['figure_data']['ssim_intervals']['noisy']['mean'], 3)}); Table~\\ref{{tab:main}} gives means over crops, hence its {raw(noisy['ssim_mean'], 3)} for the noisy input. Data: \\texttt{{analysis.json}} and \\texttt{{figure\\_data.json}}.",
               "fig:psnr", wide=True))

    # tests table
    def grp(text):
        return f"\\addlinespace\n\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{text}}}}} \\\\"

    def yes(b):
        return "yes" if b else "no"

    trows = [grp(f"H1 ({h['H1']}): Wiener (measured spectrum) beats the fixed cuts. Positive = Wiener better; dB.")]
    for m, r in h1.items():
        trows.append(f"Wiener (measured) $-$ {L[m]} & {raw(r['mean'])} & {ci(r)} & {pv(r['p_holm'])} & {yes(r['mean'] > 0 and r['p_holm'] < config.ALPHA)} \\\\")
    trows.append(grp(f"H2 ({h['H2']}): the VST improves the Fourier filters, more at high ISO. Positive = VST better; dB."))
    for m, r in h2.items():
        trows.append(f"{L[m]}: VST $-$ linear & {raw(r['mean'])} & {ci(r)} & {pv(r['p_holm'])} & {yes(r['mean'] > 0 and r['p_holm'] < config.ALPHA)} \\\\")
    trows.append(f"Spearman $\\rho$, scene ISO and VST gain\\textsuperscript{{a}} & {raw(trend['rho'])} & -- & {pv(trend['p_one_sided'])}\\textsuperscript{{b}} & {yes(trend['rho'] > 0 and trend['p_one_sided'] < config.ALPHA)} \\\\")
    trows.append(grp(f"H3 ({h['H3']}): adaptive methods beat the best Fourier filter in edge zones. Positive = adaptive better; dB."))
    for m, r in h3.items():
        trows.append(f"Edges: {L[m]} $-$ {L[bf]} & {raw(r['mean'])} & {ci(r)} & {pv(r['p_holm'])} & {yes(r['mean'] > 0 and r['p_holm'] < config.ALPHA)} \\\\")
    trows.append(grp(f"H4 ({h['H4']}): SURE within {raw(config.H4_MAX_GAP_DB, 1)} dB of the oracle. Positive = SURE worse; dB; criterion: CI upper bound below {raw(config.H4_MAX_GAP_DB, 1)}."))
    for m, r in h4.items():
        trows.append(f"{L[m]}: oracle $-$ SURE & {raw(r['mean'])} & {ci(r)} & -- & {yes(r['high'] < config.H4_MAX_GAP_DB)} \\\\")
    trows.append(grp(f"H5 ({h['H5']}): the noise is not white. $\\log_2(P_\\mathrm{{low}}/P_\\mathrm{{high}})$, 0 for white noise; criterion: CI excludes 0."))
    for ch, t in h5.items():
        trows.append(f"Channel {ch} & {raw(t['mean'], 3)} & {ci(t, 3)} & {pv(t['p_holm'])} & {yes(t['excludes_zero'])} \\\\")
    add(table("Pre-specified tests, grouped by hypothesis", "tab:tests", "@{}lS[table-format=-1.3]ccc@{}",
              "Comparison (first $-$ second) & {Mean} & 95\\% CI & Holm $p$ & Criterion met", "\n".join(trows),
              note=(f"Each row is a paired difference between two settings, first minus second, computed per crop, averaged within each of the {n_scenes} scenes and then over scenes (VST domain and oracle parameter unless the row says otherwise). The line above each group states the hypothesis, its verdict and what a positive value means. "
                    f"CI: 95\\% percentile interval of a two-stage cluster bootstrap ({thou(config.BOOTSTRAP_RESAMPLES)} resamples). Holm $p$: exact two-sided Wilcoxon signed-rank $p$-value, adjusted by the Holm method within the hypothesis family; the smallest attainable unadjusted value with {n_scenes} scenes is $2/2^{{{n_scenes}}} = {min_p:.5f}$. "
                    f"\\textsuperscript{{a}}Spearman rank correlation between the ISO of each scene and its VST gain in dB (PSNR in the VST domain minus PSNR in the linear domain, mean of the five Fourier filters); a negative value means the VST helps less at higher ISO, the opposite of H2. \\textsuperscript{{b}}One-sided permutation $p$-value ({thou(config.PERMUTATIONS)} permutations) for $\\rho > 0$."),
              wide=True))

    def verdict_sentence(key):
        return {"supported": "is supported", "partially supported": "is partially supported", "not supported": "is not supported"}[h[key]]

    add("\\subsection{H1: measured-spectrum Wiener against fixed cuts}")
    add(f"H1 {verdict_sentence('H1')}. The measured-spectrum Wiener filter differed from the ideal cut by {n(h1['ideal']['mean'])}~dB {ci(h1['ideal'])}, from the Gaussian low-pass by {n(h1['gaussian']['mean'])}~dB {ci(h1['gaussian'])} and from the Butterworth filter by {n(h1['butterworth']['mean'])}~dB {ci(h1['butterworth'])}"
        + (f"; it beat only the {listing([in_sentence(L[m]) for m in h1_beaten])}, and against the others the differences were not significant after the Holm correction" if h["H1"] == "partially supported" else "")
        + f". Against white noise, the measured spectrum changed PSNR by {n(c3['vst']['mean'])}~dB {ci(c3['vst'])} in the VST domain and {n(c3['linear']['mean'])}~dB {ci(c3['linear'])} in the linear domain.\n")
    add("\\subsection{H2: variance stabilization}")
    gains = ", ".join(f"{in_sentence(L[m])} {n(r['mean'])}~dB" for m, r in h2.items())
    add(f"H2 {verdict_sentence('H2')}. The VST minus linear differences were: {gains}. The Spearman correlation between the ISO of each scene and its VST gain was {n(trend['rho'])} (one-sided permutation {p_eq(trend['p_one_sided'])}){'; the gain was smaller, not larger, at high ISO' if trend['rho'] < 0 else ''} (Fig.~\\ref{{fig:vst}}). For non-local means the VST changed PSNR by {n(c2['nlm']['mean'])}~dB {ci(c2['nlm'])}.\n")
    add(figure(fig_vst_gain_iso(an, ddir, rel),
               f"VST gain per scene against the ISO of the scene (logarithmic axis). Each marker is one of the {n_scenes} scenes (scenes with the same ISO are shifted slightly sideways so that all markers are visible); the vertical axis is PSNR in the VST domain minus PSNR in the linear domain (dB, oracle parameter), averaged over the five Fourier filters; above the dashed line the VST helps. The Spearman rank correlation between ISO and this gain is $\\rho = {raw(trend['rho'])}$ (one-sided permutation {p_eq(trend['p_one_sided'])} for $\\rho > 0$): negative means the VST helps less at higher ISO, the opposite of H2. Data: \\texttt{{analysis.json}}.",
               "fig:vst"))
    add("\\subsection{H3: edge zones}")
    add(f"H3 {verdict_sentence('H3')}. In edge zones, non-local means differed from {L[bf]} by {n(h3['nlm']['mean'])}~dB {ci(h3['nlm'])} (Holm {p_eq(h3['nlm']['p_holm'])}) and the {in_sentence(L[bw])} by {n(h3[bw]['mean'])}~dB {ci(h3[bw])} (Holm {p_eq(h3[bw]['p_holm'])}). Over whole crops, {L[bf]} differed from non-local means by {n(c1['nlm']['mean'])}~dB {ci(c1['nlm'])}, from Gaussian blur by {n(c1['blur']['mean'])}~dB {ci(c1['blur'])} and from the median filter by {n(c1['median']['mean'])}~dB {ci(c1['median'])}; the Fourier filters minus the {in_sentence(L[bw])} differed by {', '.join(n(c4[m]['mean']) for m in config.FOURIER_METHODS)}~dB (ideal, Gaussian, Butterworth, Wiener measured, Wiener white). Fig.~\\ref{{fig:visual}} illustrates the methods on a synthetic scene with a known clean image (no real crop is shown, because the SID data are not redistributed), and Fig.~\\ref{{fig:band}} shows where in frequency each method removes error on the real crops.\n")
    syn = R["figure_data"]["synthetic"]
    cells = []
    for m in SYNTH_ORDER:
        if m == "clean":
            label, sub = "Clean scene", ""
        elif m == "noisy":
            label, sub = L["noisy"], f"\\\\ {raw(syn['noisy_psnr_db'])} dB"
        else:
            label, sub = L[m], f"\\\\ {raw(syn['methods'][m]['psnr_db'])} dB"
        cells.append(f"\\begin{{minipage}}[t]{{0.136\\textwidth}}\\centering\\includegraphics[width=\\linewidth]{{synthetic_{m}.png}}\\\\[1pt]\\scriptsize {label}{sub}\\end{{minipage}}")
    no_filter = [m for m in SYNTH_ORDER[2:] if abs(syn["methods"][m]["psnr_db"] - syn["noisy_psnr_db"]) < 0.5]
    peak_raw = syn["peak"] * (16383 - 512)
    add(figure("\\hfill".join(cells),
               f"Synthetic illustration, computed by the package (no real image): a $256 \\times 256$ test scene scaled to a peak of {syn['peak']:g} of the white level (about {peak_raw:.0f} raw units), with Poisson-Gaussian noise ($a = {syn['a'] * 1e4:g} \\times 10^{{-4}}$, $b = {syn['b'] * 1e7:g} \\times 10^{{-7}}$), denoised in the VST domain with each method at the parameter that minimizes the error against the known clean scene. Display: gamma 1/2.2, the same white point (the clean peak) in every panel. Below each panel: PSNR against the clean scene, with its peak as reference level (so the values are not comparable with Table~\\ref{{tab:main}})."
               + (f" On this very dark scene the {listing([in_sentence(L[m]) for m in no_filter])} chose almost no filtering, so their panels look like the input." if no_filter else "")
               + " Data: \\texttt{figure\\_data.json} and \\texttt{figures/synthetic\\_*.png}.",
               "fig:visual", wide=True))
    add(figure(fig_band_error(an, ddir, rel),
               "Error energy per radial frequency band, divided by the error energy of the noisy input in the same band (VST domain, oracle parameter, mean over crops; logarithmic axis). Below the dashed line at 1 the method removed error in that band; above it, it added error (for example, by blurring detail). The last band also takes the corners above $\\rho = 0.5$. Colour and line type give the family (blue solid: Fourier; vermilion dashed: spatial; green dotted: wavelet); the marker gives the method. Data: \\texttt{analysis.json}.",
               "fig:band"))
    add("\\subsection{H4 and the selection rules}")
    weak_end = {m: v for m, v in h4s["sure_least_smoothing_end"].items() if v["planes"]}
    add(f"H4 {verdict_sentence('H4')}. The mean oracle$-$SURE gap of the Fourier filters ranged from {n(min(r['mean'] for r in h4.values()))} to {n(max(r['mean'] for r in h4.values()))}~dB, with upper interval bounds up to {n(max(r['high'] for r in h4.values()))}~dB. "
        f"The mean is driven by a few scenes: the median gap over scenes was {n(min(h4_medians))} to {n(max(h4_medians))}~dB depending on the filter, the largest scene gap was {n(h4_max)}~dB, and the {COUNT_WORDS[len(top3)]} scenes with the largest gap ({listing(top3)}) account for {round(100 * top3_share)}\\% of the summed gap (exploratory, Section~\\ref{{sec:robust}}). "
        + ("In those scenes SURE often chose the end of the grid with the least smoothing, that is, almost no filtering ("
           + "; ".join(f"{in_sentence(L[m])}: {v['planes']} of {v['of']} planes, all from scenes {listing(v['scenes'])}" for m, v in weak_end.items()) + "). " if weak_end else "")
        + "Table~\\ref{tab:sel} compares the four rules. The gap is concentrated in the scenes where the observed noise variance exceeds the model (" + ", ".join(f"{esc(s)}: $\\times${raw(per_scene[s]['median_variance_ratio'], 2)}" for s in misfit) + "): there the noise level given to SURE is too low, so it chooses too little smoothing (Fig.~\\ref{fig:sure}). Part of the gap may also come from the difference of criterion between SURE (VST domain) and the oracle (linear data).\n")
    sel_rows = []
    for m in config.FOURIER_METHODS + config.SPACE_METHODS + config.WAVELET_METHODS:
        e = c6[("vst", m)]
        row = [L[m], raw(e["oracle_psnr"])]
        for rule in ("physical", "sure", "loso"):
            row.append(raw(e[rule]["mean"]) if rule in e else ("{--\\textsuperscript{a}}" if rule == "sure" else "{--\\textsuperscript{b}}"))
        sel_rows.append(row)
    add(table("Parameter selection rules, VST domain", "tab:sel", "@{}lS[table-format=2.2]S[table-format=-1.2]S[table-format=-1.2]S[table-format=-1.2]@{}",
              "Method & {Oracle} & {Physical} & {SURE} & {LOSO}", rows_tex(sel_rows),
              note="Oracle: mean crop PSNR (dB) at the parameter with the lowest error against the reference (the best value on the pre-specified grid). Physical, SURE, LOSO: mean gap to the oracle in dB (oracle minus rule; positive = the rule is worse, 0 = it found the oracle). Physical: cut where the input power falls to twice the noise power (Fourier filters only). SURE: Stein's unbiased risk estimate. LOSO: leave-one-scene-out cross-validation. \\textsuperscript{a}Non-local means was excluded from SURE by the protocol, because of its cost. \\textsuperscript{b}No physical cut is defined for spatial and wavelet methods."))
    add(figure(fig_oracle_sure(R["selections"], ddir, rel),
               f"Crop PSNR with the parameter chosen by SURE (vertical) against the oracle parameter (horizontal), for the five Fourier filters in the VST domain; one marker per crop and filter ({n_crops} crops). On the dashed diagonal SURE found the oracle setting; below it SURE lost PSNR. All markers are Fourier filters (blue); the marker shape gives the filter. Data: \\texttt{{selections.json}}.",
               "fig:sure"))
    add("\\subsection{H5: the noise spectrum}")
    add(f"H5 {verdict_sentence('H5')}. In flat tiles the low/high band power ratio of the standardized residuals was " + ", ".join(f"{ch} {n(t['mean'], 3)} {ci(t, 3)}" for ch, t in h5.items()) + f" ($\\log_2$ units; 0 for white noise)."
        + (f" The criterion of the protocol (the interval excludes 0) holds in {'all four channels' if len(h5_strong) + len(h5_weak) == len(PLANES) else listing(h5_strong + h5_weak)}, but the Holm-adjusted Wilcoxon test agrees only in {listing(h5_strong)}: "
           + "; ".join(f"in {ch} the lower bound is only {n(h5[ch]['low'], 3)} and the test is not significant (Holm {p_eq(h5[ch]['p_holm'])})" for ch in h5_weak)
           + "." if h5_weak else "")
        + f" One scene weighs a lot: scene {esc(h5_top['G1'][1])} gives the largest value in G1 ({n(h5_top['G1'][0], 3)})"
        + (f" and in G2 ({n(h5_top['G2'][0], 3)})" if h5_top["G2"][1] == h5_top["G1"][1] else f", scene {esc(h5_top['G2'][1])} in G2 ({n(h5_top['G2'][0], 3)})")
        + f". The power on the two frequency axes relative to the rest was {n(min(axis_ratio))} to {n(max(axis_ratio))} in the four channels, which fits row and column patterns of the sensor; an alternative explanation is discussed in Section~\\ref{{sec:limits}}. The G1--G2 residual correlation was {n(nz['H5']['g1_g2_correlation']['mean'], 3)} {ci(nz['H5']['g1_g2_correlation'], 3)}. Fig.~\\ref{{fig:radial}} shows the radial spectra of an example crop with its physical cut, Fig.~\\ref{{fig:res2d}} the mean two-dimensional residual spectrum and Fig.~\\ref{{fig:noise}} the calibration of the noise model.\n")
    sd = R["figure_data"]["spectrum_example"]
    add(figure(fig_radial_spectrum(sd, ddir, rel),
               f"Radial power spectrum of the noisy input and of the reference for crop {esc(sd['crop'])} (ISO {sd['iso']}, G1 plane, VST domain, logarithmic axis), in units of the noise level (dotted line at 1). Where the input meets the noise level, noise dominates; the vertical line is the physical cut used by the physical selection rule. Data: \\texttt{{figure\\_data.json}}.",
               "fig:radial"))
    fig7, lim = fig_residual_2d(nz["residual_spectrum_2d_G1"], ddir, rel)
    add(figure(fig7,
               f"Mean power spectrum of the standardized noise residuals in flat ${config.H5_TILE} \\times {config.H5_TILE}$ tiles, G1 channel, zero frequency at the centre, in $\\log_2$ units relative to the mean (scale from ${-float(lim):g}$ to ${float(lim):g}$). White noise would give a uniform map at 0; brighter low frequencies mean the noise is correlated between neighbouring pixels. Colour scale: viridis, which keeps its order in greyscale. Data: \\texttt{{noise\\_results.json}}.",
               "fig:res2d"))
    add(figure(fig_noise_transfer(cal, ddir, rel),
               "Noise calibration per Bayer channel (R, G1, B, G2): variance of the residual short $-$ long/$k$ against the clean signal level $\\mu$ (both normalized to the white level; logarithmic axes). Markers: variance in 16 quantile bins of $\\mu$ per scene; lines: the fitted Poisson-Gaussian model of \\eqref{eq:residual}. Colour, marker and line type give the ISO range of the scene. Data: \\texttt{noise\\_calibration.json}.",
               "fig:noise", wide=True))
    add("\\subsection{Strata, synthetic noise, cost and the control}")
    c7 = an["comparisons"]["C7"]
    focus = [bf, "nlm", bw]
    strat_rows = []
    for group in ("ratio", "iso", "channel"):
        for key, d in c7[group].items():
            if group == "ratio":
                name = f"Ratio $\\times${key}"
            elif group == "iso":
                name = ISO_NAME.get(key, key)
            else:
                name = f"Channel {key}"
            strat_rows.append([name, str(d[focus[0]]["scenes"])] + [f"{n(d[m]['mean'])} {ci(d[m])}" for m in focus])
    c5 = an["comparisons"]["C5"]
    c5_max = max(r["max_abs_db"] for r in c5["rows"] if r["sigma"] >= config.CONTROL_SIGMA_MIN)
    add(f"Table~\\ref{{tab:strata}} breaks down the gain over the noisy input by exposure ratio, ISO range and channel. The Gaussian low-pass and the Gaussian blur, which are the same operation by the convolution theorem, differed by {('less than 0.0001' if c5_max < 0.00005 else 'at most ' + n(c5_max, 4))}~dB per plane for $\\sigma \\ge {config.CONTROL_SIGMA_MIN}$ (tolerance {config.CONTROL_MAX_DB}~dB): the correctness control {'passed' if c5['passed'] else 'failed'}.\n")
    add(table("Gain over the noisy input by stratum", "tab:strata", "@{}lcccc@{}",
              f"Stratum & Scenes & {L[bf]} & {L['nlm']} & {L[bw]}", rows_tex(strat_rows),
              note=f"Mean gain in PSNR over the noisy input (dB; VST domain, oracle parameter) with its 95\\% two-stage cluster bootstrap interval, for the best Fourier filter ({L[bf]}), non-local means and the best wavelet ({in_sentence(L[bw])}). Ratio: nominal exposure ratio of the scene; ISO ranges as in the protocol; Channel: Bayer plane (per-plane PSNR). Scenes: number of scenes in the stratum (few scenes give wide intervals).",
              wide=True))
    ks_rows = []
    for ch in PLANES:
        k = nz["C8"][ch]
        lr = k["log2_ratio_real_minus_synthetic"]
        ks_rows.append([ch, raw(k["ks"]["d"], 4), "yes" if k["ks"]["close"] else "no", raw(k["real_std"], 3), raw(k["synthetic_std"], 3), raw(lr["mean"], 3), ci(lr, 3)])
    n_close = sum(nz["C8"][ch]["ks"]["close"] for ch in PLANES)
    sd_real = [nz["C8"][ch]["real_std"] for ch in PLANES]
    add(f"By the pre-specified criterion ($D < {config.KS_CLOSE}$), synthetic Poisson-Gaussian noise with the calibrated parameters was close to the real standardized residuals in {n_close} of {len(PLANES)} channels (Table~\\ref{{tab:ks}}). The standard deviation of the real residuals ranged from {n(min(sd_real), 3)} to {n(max(sd_real), 3)} (1 under the model), against about 1 for the synthetic ones. ``Close'' is the descriptive threshold of the protocol, not a test of equality: with this many pixels the largest Kolmogorov-Smirnov $p$-value of the four channels is {pv(max(nz['C8'][ch]['ks']['p'] for ch in PLANES))}.\n")
    add(table("Synthetic against real noise in flat pixels", "tab:ks", "@{}lS[table-format=1.4]cS[table-format=1.3]S[table-format=1.3]S[table-format=-1.3]c@{}",
              "Ch. & {$D$} & Close & {SD real} & {SD syn.} & {$\\Delta$} & 95\\% CI", rows_tex(ks_rows),
              note=f"Ch.: Bayer channel. $D$: two-sample Kolmogorov-Smirnov distance between real and synthetic standardized residuals (0 = same distribution); Close: $D < {config.KS_CLOSE}$ (pre-specified). SD real, SD syn.: standard deviation of the real and synthetic standardized residuals (1 if the model is right). $\\Delta$: $\\log_2(P_\\mathrm{{low}}/P_\\mathrm{{high}})$ of the real minus the synthetic residuals, with its 95\\% bootstrap interval (positive = the real noise has relatively more low-frequency power).", sep="2pt"))
    timing = {r["method"]: r for r in R["timing"]["methods"]}
    cost_rows = [[L[m], raw(timing[m]["median_seconds"] * 1000, 1), raw(summ[("vst", m)]["gain"]["mean"]), esc(timing[m]["params"].replace("|", ", "))] for m in config.ALL_METHODS]
    add(f"Table~\\ref{{tab:cost}} and Fig.~\\ref{{fig:cost}} relate quality to compute time on one $256 \\times 256$ plane (machine-dependent).\n")
    add(table("Compute time and quality", "tab:cost", "@{}lS[table-format=4.1]S[table-format=2.2]l@{}",
              "Method & {Time (ms)} & {Gain (dB)} & Parameter", rows_tex(cost_rows),
              note=f"Time: median of {config.TIMING_REPEATS} runs on one $256 \\times 256$ plane, in milliseconds, VST domain, including the transform and its inverse; it depends on the machine and is outside the reproducibility check. Gain: mean PSNR gain over the noisy input (dB, oracle). Parameter: the median oracle parameter used for timing (cut or $\\sigma$; Butterworth: cut, order; non-local means: patch, search window, $h$ factor; Wiener: $\\alpha$; wavelets: levels)."))
    add(figure(fig_quality_cost(an, R["timing"], ddir, rel),
               "Quality against compute cost: mean PSNR gain over the noisy input (dB, VST, oracle) against the median time per $256 \\times 256$ plane (ms, logarithmic axis; machine-dependent). Colour and marker give the family; each point is labelled with its method, and the exact times are in Table~\\ref{tab:cost}. Data: \\texttt{analysis.json} and \\texttt{timing.json}.",
               "fig:cost"))
    add("\\subsection{Published state of the art}")
    def sota_tex(text):
        out = esc(text)
        for plain, tex in SOTA_TEX:
            out = out.replace(plain, tex)
        return out

    sota_rows = [[sota_tex(q["method"]), sota_tex(q["data"]) + ("\\textsuperscript{a}" if i == 0 else ""), sota_tex(q["metric_domain"]), raw(q["psnr_db"]),
                  raw(q["ssim"], 3) if q["ssim"] is not None else "{--}"] for i, q in enumerate(R["state_of_the_art"]["quoted"])]
    add(f"Table~\\ref{{tab:sota}} quotes published figures {cite('sid', 'bm3d')} for orientation only. {sota_tex(R['state_of_the_art']['note'])}\n")
    add(table("Published figures, quoted and not recomputed", "tab:sota",
              "@{}L{0.20\\textwidth}L{0.30\\textwidth}L{0.30\\textwidth}S[table-format=2.2]S[table-format=1.3]@{}",
              "Method & Data & Domain of the metric & {PSNR (dB)} & {SSIM}", rows_tex(sota_rows),
              note="Figures quoted from the original publications (first row: SID; second row: BM3D) for orientation only; they are not comparable one to one with this study (different images, noise and metric domain). The SID figures are those of the default pipeline for the Sony set in Table~3 of the original article; the BM3D figure is the one the original article reports for the Lena test image. A dash means the source gives no value. \\textsuperscript{a}Test set and resolution as inferred from the paper; they are not stated in its Table~3, and the dataset authors later asked that images 10034, 10045 and 10172 be left out of quantitative results, after the article was published.",
              wide=True))

    # ------------------------------------------------------------------ sensitivity (post hoc)
    add("\\subsection{Sensitivity analysis (post hoc, not pre-specified)}\\label{sec:sens}")
    srows = sens["comparisons"]
    by_h = {hyp: [r for r in srows if r["hypothesis"] == hyp] for hyp in ("H1", "H2", "H3", "H4")}
    below = [r for r in srows if r["observed_below_mde"]]
    mde_range = {hyp: (min(r["mde_wilcoxon_db"] for r in rs), max(r["mde_wilcoxon_db"] for r in rs)) for hyp, rs in by_h.items() if rs}
    holm_min = {hyp: min(1.0, len(rs) * min_p) for hyp, rs in by_h.items() if rs}
    add(f"This analysis was added after the results were known; it was not pre-specified and it is not ``observed power'': it does not treat the observed differences as the true effects. For each paired comparison of H1 to H4 it asks how large a true mean difference would have to be for the study's own test to detect it with {round(sens['design']['power'] * 100)}\\% power, given the spread between scenes that the study observed. The test is the exact two-sided Wilcoxon signed-rank test on {sens['design']['scenes']} scenes at the most stringent Holm step of its family ($p \\le \\alpha/m$, $\\alpha = {sens['design']['alpha_two_sided']}$). Power is estimated by simulation: the observed scene-level differences are centred on zero, resampled with replacement and shifted by the candidate effect ({thou(sens['design']['draws'])} draws, the same for every effect, seed derived from the base seed); the minimum detectable effect (MDE) is found by bisection. As a check, the paired $t$ approximation $(t_{{1-\\alpha/(2m)}} + t_{{0.80}})\\,\\mathrm{{SD}}/\\sqrt{{n}}$ is also given (Table~\\ref{{tab:sens}}).\n")
    parts = []
    for hyp, (a, b) in mde_range.items():
        parts.append(f"{hyp} {n(a)} to {n(b)}~dB" if abs(a - b) >= 0.005 else f"{hyp} {n(a)}~dB")
    add(f"The MDE ranged by family as follows: {'; '.join(parts)}. With {n_scenes} scenes the smallest attainable exact two-sided $p$-value is $2/2^{{{n_scenes}}} = {min_p:.5f}$, so after Holm the smallest attainable adjusted $p$ is {', '.join(f'{n(v, 4)} for {k} ($m = {len(by_h[k])}$)' for k, v in holm_min.items())}: no effect, however large, could give a smaller value. ")
    # Holm-adjusted p of each tested comparison (H1 to H3), to keep significant and non-significant results apart.
    p_of = {f"H1/{m}": r["p_holm"] for m, r in h1.items()}
    p_of.update({f"H2/{m}": r["p_holm"] for m, r in h2.items()})
    p_of.update({f"H3/{m}": r["p_holm"] for m, r in h3.items()})

    def sens_item(r):
        return f"{esc(r['comparison'])} (observed {n(r['observed_mean_db'])}~dB, MDE {n(r['mde_wilcoxon_db'])}~dB)"

    tested_below = [r for r in below if r["key"] in p_of]
    below_ns = [r for r in tested_below if p_of[r["key"]] >= config.ALPHA]
    below_sig = [r for r in tested_below if p_of[r["key"]] < config.ALPHA]
    if below_ns:
        add(f"Of the tested comparisons (H1 to H3), {len(below_ns)} were not significant and had an observed difference smaller than their MDE: {'; '.join(sens_item(r) for r in below_ns)}. For these, a non-significant result means only that any true difference is probably smaller than the MDE, not that there is none. ")
    if below_sig:
        add(f"{COUNT_WORDS.get(len(below_sig), str(len(below_sig))).capitalize() if len(below_sig) > 1 else 'One'} significant comparison{'s' if len(below_sig) > 1 else ''} also had an observed difference smaller than the MDE ({'; '.join(sens_item(r) for r in below_sig)}): a significant result is possible below the MDE, because the MDE is the effect detected with {round(sens['design']['power'] * 100)}\\% power, not the smallest effect that can be detected at all. ")
    if not below:
        add("Every observed difference was at least as large as its MDE. ")
    h4_rows = by_h.get("H4", [])
    if h4_rows:
        ratio = [r["mde_paired_t_db"] / r["mde_wilcoxon_db"] for r in h4_rows]
        add(f"H4 has no pre-specified test (its criterion is the upper bound of the bootstrap interval); its rows give the resolution of a test of a zero gap. For H4 the paired $t$ approximation gives an MDE {ratio_text(min(ratio), max(ratio))} the simulated Wilcoxon value: the scene gaps are very skewed (a few scenes carry most of the gap, Section~\\ref{{sec:robust}}), which inflates the standard deviation used by the $t$ approximation, whereas the rank test is not driven by the size of the largest gaps.\n")
    else:
        add("\n")
    sens_rows = []
    for hyp in ("H1", "H2", "H3", "H4"):
        for r in by_h[hyp]:
            sens_rows.append([hyp, esc(r["comparison"]), str(r["family_size"]), raw(r["alpha_per_test"], 4), raw(r["sd_between_scenes_db"]),
                              raw(r["observed_mean_db"]), raw(r["mde_wilcoxon_db"]), raw(r["mde_paired_t_db"]), "yes" if r["observed_below_mde"] else "no"])
    add(table("Minimum detectable effect of each comparison (post hoc, not pre-specified)", "tab:sens",
              "@{}llcS[table-format=1.4]S[table-format=2.2]S[table-format=-2.2]S[table-format=2.2]S[table-format=2.2]c@{}",
              "& Comparison (first $-$ second) & $m$ & {$\\alpha/m$} & {SD} & {Observed} & {MDE Wilcoxon} & {MDE $t$} & {Observed $<$ MDE}", rows_tex(sens_rows),
              note=f"Sensitivity analysis added after the results; not part of the protocol and not ``observed power''. $m$: size of the Holm family; $\\alpha/m$: per-test level at the most stringent Holm step ($\\alpha = {sens['design']['alpha_two_sided']}$, two-sided). SD: standard deviation between the {n_scenes} scene-level differences (dB). Observed: mean of those differences (dB; same sign convention as Table~\\ref{{tab:tests}}). MDE Wilcoxon: smallest true mean difference (dB) that the exact Wilcoxon test detects with {round(sens['design']['power'] * 100)}\\% power, by simulation from the observed scene differences. MDE $t$: paired $t$ approximation, as a check. Observed $<$ MDE: the observed difference is smaller than what the study could detect reliably. H4 rows: no pre-specified test (resolution of a test of a zero gap). Data: \\texttt{{sensitivity.json}}.",
              wide=True))

    # ------------------------------------------------------------------ exploratory checks from the per-crop results (not pre-specified)
    add_exploratory_checks(add, ex, an, n_scenes)

    # ------------------------------------------------------------------ exploratory second camera (deviation D3)
    if extra:
        add_extra_camera(add, *extra)

    # ------------------------------------------------------------------ VI to VIII
    add("\\section{Discussion}")
    add(f"With the parameter at its best value, every Fourier filter removed most of the noise: gains of {n(min(summ[('vst', m)]['gain']['mean'] for m in config.FOURIER_METHODS))} to {n(max(summ[('vst', m)]['gain']['mean'] for m in config.FOURIER_METHODS))}~dB over the input. The differences among the Fourier filters, and between them and Gaussian blur, were small compared with the scene-to-scene spread, which is why H1 was {h['H1']}. "
        + (f"Non-local means was the best method overall, by {n(c1['nlm']['mean'] * -1)}~dB over {L[bf]} on whole crops, which is consistent with the idea that a fixed transfer function cannot follow edges. " if best_overall["method"] == "nlm" else "")
        + (f"The wavelet shrinkages, whose BayesShrink threshold is computed from the noise level and whose number of decomposition levels was chosen by the oracle, were {n(c4[bf]['mean'])}~dB below {L[bf]}, so the comparison of families depends on giving each method its own parameter search.\n"
           if c4[bf]["mean"] > 0 else f"The best wavelet shrinkage was within {n(abs(c4[bf]['mean']))}~dB of {L[bf]}.\n")
        + "The same caution applies to non-local means, whose oracle choice often sat at the end of its grid (Section~\\ref{sec:grid}): wider grids could move every method, and the winner most of all.\n")
    vst_helps_nlm = c2["nlm"]["mean"] > 0
    if h["H2"] == "not supported":
        add(f"The VST did not improve the Fourier filters, contrary to the hypothesis{', while it did improve non-local means' if vst_helps_nlm else ''}. A plausible reason is that these filters are linear and act on the whole plane: the transform compresses the bright parts of the image, which carry most of the squared error in linear PSNR, so a cut tuned in the VST domain is not the cut that minimizes linear error{'. The negative trend with ISO points the same way' if trend['rho'] < 0 else ''}. This is an interpretation, not something the study tested.\n")
    else:
        add(f"The VST improved {'all' if h['H2'] == 'supported' else 'some of'} the Fourier filters; the trend with ISO had Spearman $\\rho = {raw(trend['rho'])}$.\n")
    if h["H4"] != "supported":
        add(f"The most practical finding concerns parameter choice. The oracle is not available in practice, and SURE was {n(sure_gap_mean)}~dB below it on average."
            + (f" The gap is not uniform: it comes mostly from {len(misfit)} scene{'s' if len(misfit) != 1 else ''} where the observed noise variance exceeds the calibrated model, especially in dark regions. In such scenes any rule that trusts the noise level (SURE, the physical cut, the wavelet thresholds) under-smooths. A noise model fitted per scene, or one that includes the extra components reported for low-light sensors {cite('wei')}, would be needed before these rules can be relied on." if misfit else "")
            + "\n")
    else:
        add(f"SURE tracked the oracle within the pre-specified margin, so a reference-free choice of the cut is feasible with this noise model {cite('wei')}.\n")

    add("\\section{Limitations}\\label{sec:limits}")
    one_crop_text = ""
    if one_crop:
        isos = [str(dp["scenes"][s]["iso"]) for s in one_crop]
        iso_text = (", ".join(isos[:-1]) + " and " + isos[-1]) if len(isos) > 1 else isos[0]
        one_crop_text = (f"\\item The scene{'s' if len(isos) > 1 else ''} at ISO {iso_text} kept only 1 of 4 crops {'each ' if len(isos) > 1 else ''}after the alignment audit, "
                         "so the highest-noise part of the sample rests on few crops, those that passed the audit; this tilts the sample toward easier crops, "
                         "and each of these scenes weighs as much as a scene with four crops.\n")
    worst = misfit[0] if misfit else None
    h5_item = ""
    if h["H5"] != "not supported":
        h5_item = ("\\item H5 rests on the residual $s - l/k$, which also contains any difference of the scene between the two exposures (sub-pixel misalignment, "
                   "a change of light, a local error of the gain); such differences add low-frequency power, the same sign as the effect. One scene "
                   f"({esc(h5_top['G1'][1])}) gives the largest value in " + ("G1 and G2" if h5_top["G2"][1] == h5_top["G1"][1] else "G1")
                   + (f", and in {listing(h5_weak)} the test is not significant" if h5_weak else "")
                   + f". With {n_scenes} clusters the percentile bootstrap interval probably covers less than 95\\%. The axis power ratio of "
                   f"{n(min(axis_ratio))} to {n(max(axis_ratio))} in every channel speaks for a physical row and column component, but the study cannot separate it from scene differences.\n")
    add("\\begin{itemize}\n"
        f"\\item Small sample: {n_scenes} scenes, so the exact Wilcoxon test cannot give $p$-values below $2/2^{{{n_scenes}}}$, the intervals are wide and differences smaller than the MDE of Table~\\ref{{tab:sens}} could not be detected reliably.\n"
        "\\item One dataset with a reference (SID, Sony $\\alpha$7S~II); the conclusions may not carry over to other sensors. "
        + (f"A second camera was examined only in an exploratory way and without a reference (Section~\\ref{{sec:extra}}).\n" if extra else "\n") +
        "\\item The crops were placed where the long exposure has the most contrast (Section~\\ref{sec:data}), so they over-represent textured regions and edges; "
        "this favours methods that preserve edges over fixed cuts and may not reflect whole images.\n"
        f"\\item The alignment audit excluded {n_excl} crops, mostly with a low correlation peak; some exclusions may be noise rather than misalignment. "
        f"Among the kept crops, {len(kept_low)} also have a peak below 0.1, so their alignment is not verified; the exploratory check of Section~\\ref{{sec:robust}} gives the results without them.\n"
        + one_crop_text +
        "\\item The exposure gain and the four black-level offsets of each scene were fitted with the reference. This helps every method equally, "
        "but the absolute PSNR values are optimistic compared with a setting where the reference is unknown.\n"
        "\\item The reference is the long exposure, which has its own (small) noise; PSNR is measured on linear raw planes, not on processed images.\n"
        "\\item The noise model misfits some scenes (exploratory check), which affects every method that uses the noise level"
        + (f"; in those scenes the excess variance grows as the signal falls (up to $\\times${raw(per_scene[worst]['max_variance_ratio'], 1)} in the darkest bins of scene {esc(worst)}), "
           "which points to an additive component that the model lacks" if worst else "") + ".\n"
        + h5_item +
        "\\item The oracle results are the best values on the pre-specified grids and need the reference; for some methods the best value lies at the end of the grid "
        "(Section~\\ref{sec:grid}). Only SURE, the physical cut and LOSO are usable without a reference, and SURE optimizes a different criterion (VST domain) from the oracle (linear data).\n"
        "\\item BM3D and learned methods were not run; their published figures are not comparable with these.\n"
        "\\end{itemize}\n")

    add("\\section{Conclusion}")
    h1_text = {"supported": "helped the Wiener filter against all three fixed cuts",
               "not supported": "did not help the Wiener filter against the fixed cuts"}.get(
        h["H1"], f"helped the Wiener filter only against the {listing([in_sentence(L[m]) for m in h1_beaten])}")
    h2_text = {"supported": "the variance-stabilizing transform helped the Fourier filters, more at high ISO",
               "partially supported": "the variance-stabilizing transform helped only some Fourier filters",
               "not supported": "the variance-stabilizing transform did not help the Fourier filters"}[h["H2"]]
    h5_text = {"supported": "it is not white in any channel", "partially supported": "it is not white in some channels",
               "not supported": "its spectrum is consistent with white noise"}[h["H5"]]
    h1_mde = mde_range.get("H1")
    add(f"With each filter at its best parameter, Fourier-domain filters removed most of the noise of low-light raw crops ({L[bf]}: {n(bf_gain['mean'])}~dB over the input)"
        + (f", but they were not the best family: {in_sentence(L[best_overall['method']])} gained {n(summ[('vst', best_overall['method'])]['gain']['mean'])}~dB. " if not fourier_wins else ", and they were the best family. ")
        + f"Modelling the measured noise spectrum {h1_text} (H1 {h['H1']}), {h2_text} (H2 {h['H2']}), and choosing the cut without a reference by SURE cost {n(sure_gap_mean)}~dB on average (H4 {h['H4']}), "
        + f"although the median cost per filter was only {n(min(h4_medians))} to {n(max(h4_medians))}~dB and {COUNT_WORDS[len(top3)]} scenes carry most of it. "
        + (f"The noise itself departed from white in {listing(h5_strong)} (H5 {h['H5']}); in {listing(h5_weak)} only the interval criterion held, one scene weighs a lot, and scene differences between the two exposures could produce part of the effect"
           if h5_weak else f"As for the noise itself, {h5_text} (H5 {h['H5']})")
        + (". In several scenes its variance exceeds the calibrated Poisson-Gaussian model, which is where the reference-free rules fail. " if misfit else ". ")
        + "To generalize these results, a study would need more scenes"
        + (f" (with {n_scenes} scenes, differences between Fourier filters smaller than about {n(h1_mde[0])} to {n(h1_mde[1])}~dB could not be detected reliably)" if h1_mde else "")
        + ", more cameras, and a noise model fitted per scene that includes the correlated and row components of real sensors.\n")

    add("\\section*{Data and Code Availability}")
    add(f"Code (MIT License), the protocol, all result files with their SHA-256 sums, the figures and this report (CC BY 4.0) are at \\url{{{REPO}}}. "
        f"The SID data {cite('sid')} and images derived from them are not redistributed; they are available from the dataset authors: {SID_DATA_TERMS}. "
        "The SID crops have to be rebuilt first from a local copy of the dataset with \\texttt{tools/sid\\_prepare.py -{}-sid} (\\texttt{DATA.md}); "
        "from those crops" + (" and the second-camera crops of the repository" if extra else "") + ", \\texttt{python reproduce.py} recomputes every result file, "
        "the figures and the LaTeX source of this report, and \\texttt{python reproduce.py -{}-verify} checks the files against the published SHA-256 sums. "
        "The PDF is compiled separately with LaTeX, and the compute times depend on the machine."
        + (f" The second-camera crops are in the repository under CC BY 4.0 (credit: {EXTRA_CREDIT})." if extra else "") + "\n")
    add("\\section*{Acknowledgment}")
    add(("The second-camera photographs are by an " + EXTRA_CREDIT + " (CC BY 4.0).\n\n" if extra else "") + AI_STATEMENT + "\n")

    cite.check()
    if TRIGGER_REF:
        out.insert(1, f"\\IEEEtriggeratref{{{TRIGGER_REF}}}\n")
    add("\\bibliographystyle{IEEEtran}\n\\bibliography{references}\n\\end{document}\n")
    tex = "\n".join(out)
    check_tex(tex)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "report.tex"
    path.write_bytes(text_bytes(tex))
    (out_dir / "references.bib").write_bytes(text_bytes(bibtex()))
    return path


def add_exploratory_checks(add, ex: dict, an: dict, n_scenes: int) -> None:
    """Subsection with the checks added after an external review (results/exploratory.json); not pre-specified."""
    ge = ex["grid_edge"]["methods"]
    ar = ex["alignment_robustness"]
    add("\\subsection{Exploratory checks (not pre-specified)}\\label{sec:robust}\\label{sec:grid}")
    add("These checks were added after an external review of the results. They are not pre-specified, they use only the published per-crop "
        "results (\\texttt{exploratory.json}, computed from \\texttt{selections.json}, \\texttt{analysis.json} and \\texttt{data\\_preparation.json}) "
        "and they change no result or verdict.\n")
    pct = {k: 100 * v["share_at_most_smoothing_end"] for k, v in ge.items()}
    four = max(pct[f"{d}/{m}"] for d in config.DOMAINS for m in config.FOURIER_METHODS)
    wav = [pct[f"{d}/{m}"] for d in config.DOMAINS for m in config.WAVELET_METHODS]
    add(f"\\emph{{Grid edge.}} The oracle is the best value on the pre-specified grid, which is not always the best value of the method. "
        f"Table~\\ref{{tab:grid}} gives the share of planes whose oracle parameter lies at the end of the grid with the most smoothing. "
        f"Non-local means took its largest $h$ factor in {pct['vst/nlm']:.0f}\\% of the planes in the VST domain and {pct['linear/nlm']:.0f}\\% in the linear domain, "
        f"and the wavelets their largest number of levels in {min(wav):.0f} to {max(wav):.0f}\\%; the Fourier filters reached that end in at most {four:.0f}\\%. "
        "The best method of the study is thus also the one most limited by its grid, and the ranking of the families holds for these grids, not necessarily for wider ones.\n")
    rows = []
    for m in config.ALL_METHODS:
        v, li = ge[f"vst/{m}"], ge[f"linear/{m}"]
        rows.append([L[m], esc(v["parameter"]).replace("sigma", "$\\sigma$").replace("alpha", "$\\alpha$").replace("h factor", "$h$ factor"),
                     f"{v['most_smoothing_value']:g}", raw(100 * v["share_at_most_smoothing_end"], 1), raw(100 * li["share_at_most_smoothing_end"], 1)])
    least = {k: 100 * v["share_at_least_smoothing_end"] for k, v in ge.items() if v["share_at_least_smoothing_end"] > 0}
    least_text = (" The opposite end (least smoothing) was chosen only by " + "; ".join(
        f"{in_sentence(L[k.split('/')[1]])}, {k.split('/')[0].replace('vst', 'VST')} domain, {v:.1f}\\%" for k, v in least.items()) + ".") if least else ""
    add(table("Oracle choices at the edge of the parameter grid (exploratory)", "tab:grid", "@{}llcS[table-format=2.1]S[table-format=2.1]@{}",
              "Method & Parameter & {Edge} & {VST (\\%)} & {Linear (\\%)}", rows_tex(rows),
              note=f"Share of the {ge['vst/ideal']['planes']} planes whose oracle parameter equals the end of the pre-specified grid with the most smoothing (Edge: that value; smallest cut-off, largest $\\sigma$, $\\alpha$, window, $h$ factor or number of levels), in the VST and linear domains. A large share means the grid may have stopped the method short of its best value.{least_text} Exploratory, not pre-specified. Data: \\texttt{{exploratory.json}}.",
              sep="2pt"))
    comps = ar["comparisons"]
    same_sign = all((c["all_crops"]["mean_db"] > 0) == (c["peak_at_least_0_1"]["mean_db"] > 0) for c in comps)
    h4a = [c["all_crops"]["mean_db"] for c in comps if c["group"] == "H4"]
    h4b = [c["peak_at_least_0_1"]["mean_db"] for c in comps if c["group"] == "H4"]
    lost = ar["scenes_lost"]
    top_lost = [s for s in lost if s in ex["h4_spread"]["top_scenes"]]
    add(f"\\emph{{Alignment.}} Keeping only the {ar['crops_kept']} included crops whose phase-correlation peak is at least 0.1 leaves {ar['scenes_kept']} of the {n_scenes} scenes"
        + (f" (scene{'s' if len(lost) > 1 else ''} {listing(lost)} lose{'' if len(lost) > 1 else 's'} all {'their' if len(lost) > 1 else 'its'} crops)" if lost else "")
        + f". Table~\\ref{{tab:robust}} repeats the main comparisons on both sets. "
        + ("Every difference keeps its sign. " if same_sign else "Some differences change sign. ")
        + f"The oracle$-$SURE gap falls from {n(min(h4a))}--{n(max(h4a))}~dB to {n(min(h4b))}--{n(max(h4b))}~dB"
        + (f", mostly because scene{'s' if len(top_lost) > 1 else ''} {listing(top_lost)}, among the worst fitted by the noise model, {'have' if len(top_lost) > 1 else 'has'} no crop with a peak of at least 0.1" if top_lost else "")
        + "; it stays well above the 0.5~dB margin of H4. With fewer scenes the smallest attainable $p$-value is larger, so the $p$-values of the two columns are not comparable one to one.\n")
    rrows = []
    for c in comps:
        a, b = c["all_crops"], c["peak_at_least_0_1"]
        rrows.append([esc(c["comparison"]).replace(" minus ", " $-$ "), raw(a["mean_db"]), pv(a["p"]), raw(b["mean_db"]), pv(b["p"])])
    add(table("Main comparisons with all crops and with reliably aligned crops only (exploratory)", "tab:robust",
              "@{}lS[table-format=-2.2]cS[table-format=-2.2]c@{}",
              f"Comparison & {{All}} & $p$ & {{Peak $\\ge$ 0.1}} & $p$", rows_tex(rrows),
              note=f"All: the {ar['crops_all']} included crops ({n_scenes} scenes). Peak $\\ge$ 0.1: the {ar['crops_kept']} included crops whose phase-correlation peak is at least 0.1 ({ar['scenes_kept']} scenes). Values: mean over scenes of the scene-mean difference (dB; VST domain, oracle parameter unless the row says SURE; same sign conventions as Table~\\ref{{tab:tests}}); the first rows are the gains over the noisy input. $p$: exact two-sided Wilcoxon signed-rank test on the scene means, not adjusted for multiplicity. Exploratory, not pre-specified. Data: \\texttt{{exploratory.json}}.",
              sep="2pt"))


EXTRA_METHODS = ("wiener_white", "gaussian", "butterworth", "nlm")


def add_extra_camera(add, met: dict, man: dict) -> None:
    """Short exploratory subsection on the second camera (no reference; outside the confirmatory analysis)."""
    crops = man["crops"]
    mean = met["mean_over_crops"]
    p = met["parameters"]
    defs = met["definitions"]

    def one(key):
        vals = sorted({c[key] for c in crops})
        return vals[0] if len(vals) == 1 else None

    cam = esc(one("camera") or "two camera models").replace("alpha ", "$\\alpha$")
    iso, exp_s, fnum = one("iso"), one("exposure_s"), one("f_number")
    settings = []
    if iso:
        settings.append(f"ISO {iso}")
    if exp_s:
        settings.append(f"1/{round(1 / exp_s)}~s" if exp_s < 1 else f"{exp_s:g}~s")
    if fnum:
        settings.append(f"f/{fnum:g}")
    settings_text = (" at " + ", ".join(settings[:-1]) + " and " + settings[-1]) if len(settings) > 1 else (" at " + settings[0] if settings else "")
    descs = [esc(met["crops"][c["crop_id"]]["description"]) for c in crops]
    desc_text = ", ".join(descs[:-1]) + " and " + descs[-1]
    patch, search, factor = p["nlm_patch_search_factor"]
    loso = p["nlm_loso_counts"]
    chosen = f"{patch}|{search}|{factor:g}"
    order = re.search(r"order (\d+)", p["butterworth"]).group(1)
    mid = re.search(r"([\d.]+) <= rho < ([\d.]+)", defs["mid_power_kept"]).groups()
    high = re.search(r"rho >= ([\d.]+)", defs["hf_power_kept"]).group(1)
    shares = [met["crops"][c["crop_id"]]["hf_noise_share_input"] * 100 for c in crops]
    largest = [met["crops"][c["crop_id"]]["largest_flat_noise_reduction"] for c in crops]
    nc = len(crops)

    def top(key, reverse=True):
        return sorted(EXTRA_METHODS, key=lambda m: mean[m][key], reverse=reverse)[0]

    t_flat, t_low, t_hf, t_edge = top("flat_noise_reduction_db"), top("flat_noise_reduction_db", False), top("hf_power_kept"), top("edge_highpass_kept")
    detail = (f"{in_sentence(L[t_hf])} kept the most high-frequency and edge detail" if t_hf == t_edge else
              f"{in_sentence(L[t_hf])} kept the most high-frequency power and {in_sentence(L[t_edge])} the most edge detail")

    add("\\subsection{Exploratory analysis: a second camera without reference}\\label{sec:extra}")
    add(f"This analysis is outside the confirmatory analysis: it was added after all confirmatory results were final (deviation D3), it has no reference, "
        f"and it changes no hypothesis, result or verdict. {COUNT_WORDS.get(nc, str(nc)).capitalize()} crops of $512 \\times 512$ sensor pixels ($256 \\times 256$ per Bayer plane) "
        f"were cut from night photos taken with a {cam}{settings_text} ({desc_text}). Four methods ran on each Bayer plane in the linear domain with parameters fixed beforehand: "
        f"{L['wiener_white']} with $\\alpha = {p['wiener_white_alpha']:g}$, the {L['gaussian']} with $\\sigma = {p['gaussian_sigma_px']:g}$ pixels, "
        f"Butterworth with the physical cut of the study (order {order}) and non-local means with patch {patch}, search window {search} and $h$ factor {factor:g}, "
        f"the most frequent leave-one-scene-out choice of the study in the linear domain ({loso[chosen]} of {sum(loso.values())} plane choices). "
        f"Without a long exposure there is no PSNR or SSIM: the noise level of each plane was estimated from the crop itself, with a median absolute deviation "
        f"that underestimates the variance at low photon counts (as D1 explains), and Table~\\ref{{tab:extra}} gives no-reference measures.\n")
    add(f"The estimated noise explains {min(shares):.0f} to {max(shares):.0f}\\% of the input power at $\\rho \\ge {high}$ cycles per pixel, so at high frequencies the input is mostly noise. "
        f"In flat areas, {in_sentence(L[t_flat])} removed the most noise variance on average ({n(mean[t_flat]['flat_noise_reduction_db'])}~dB; the largest reduction in "
        f"{largest.count(t_flat)} of {nc} crops), but it kept only {n(mean[t_flat]['mid_power_kept'] * 100, 1)}\\% of the power in the middle band; "
        f"{detail}; the {in_sentence(L[t_low])} removed the least, {n(mean[t_low]['flat_noise_reduction_db'])}~dB. "
        f"Without a reference these measures mix noise and detail, so they do not rank the methods, and no verdict of the study changes.\n")
    rows = [[L[m], raw(mean[m]["flat_noise_reduction_db"]), raw(mean[m]["mid_power_kept"] * 100), raw(mean[m]["hf_power_kept"] * 100, 3),
             raw(mean[m]["edge_highpass_kept"] * 100, 3), raw(mean[m]["method_noise_ratio_flat"])] for m in EXTRA_METHODS]
    add(table("Second camera, exploratory: no-reference measures", "tab:extra",
              "@{}lS[table-format=2.2]S[table-format=2.2]S[table-format=1.3]S[table-format=1.3]S[table-format=1.2]@{}",
              "Method & {Flat (dB)} & {Middle (\\%)} & {High (\\%)} & {Edges (\\%)} & {MN ratio}", rows_tex(rows),
              note=(f"Exploratory analysis (deviation D3), outside the confirmatory analysis; parameters fixed before this analysis, not pre-specified in the protocol; there is no reference image. One row per method (linear domain, parameters in Section~\\ref{{sec:extra}}); "
                    f"each value is the mean over the {nc} crops of the mean over the four Bayer planes. Flat: noise variance removed in the flat areas (bottom 50\\% of the gradient), "
                    f"10~log$_{{10}}$ of the input over the output variance of the image minus its Gaussian blur ($\\sigma = 4$), dB; higher means more removed, noise or detail. "
                    f"Middle, High: power kept, output over input, in the middle band (${mid[0]} \\le \\rho < {mid[1]}$ cycles per pixel; coarse detail) and in the high band ($\\rho \\ge {high}$), \\%. "
                    f"Edges: variance of the image minus its Gaussian blur ($\\sigma = 1$) kept in the edge areas (top 15\\% of the gradient), \\%. "
                    f"MN ratio: method noise in the flat areas, mean squared input minus output over the mean estimated noise variance (1 if only the estimated noise was removed). "
                    "Data: \\texttt{extra\\_camera/no\\_reference\\_metrics.json}."),
              sep="2pt"))


def check_tex(tex: str) -> None:
    """Fail on things the report must never contain: numbers in exponent form in the text, non-ASCII characters, unbalanced braces.

    Axis options inside tikzpicture environments may use 1e-6 as input (pgfplots prints ticks as powers of ten), so they are skipped.
    """
    body = tex.split("\\begin{document}", 1)[1]
    text = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", "", body, flags=re.S)
    bad = re.findall(r"\b\d+\.?\d*e[-+]?\d+\b", text)
    if bad:
        raise ValueError(f"number in exponent form in the report text: {bad[:5]}")
    non_ascii = sorted({c for c in tex if ord(c) > 127})
    if non_ascii:
        raise ValueError(f"non-ASCII characters in report.tex: {non_ascii}")
    depth = 0
    for i, c in enumerate(tex):
        if c == "{" and (i == 0 or tex[i - 1] != "\\"):
            depth += 1
        elif c == "}" and (i == 0 or tex[i - 1] != "\\"):
            depth -= 1
            if depth < 0:
                raise ValueError(f"unbalanced braces near character {i}")
    if depth:
        raise ValueError("unbalanced braces in report.tex")
