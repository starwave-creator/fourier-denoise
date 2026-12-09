"""Sensitivity analysis helpers, the BibTeX list and the LaTeX report built from the published results."""

import re
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fourier_denoise import sensitivity as sens
from fourier_denoise.bibliography import ENTRIES, bibtex
from fourier_denoise.exploratory import exploratory
from fourier_denoise.report_tex import build_report_tex, n, pow10_ticks
from fourier_denoise.stats import wilcoxon_exact
from fourier_denoise.tables import read_json, write_json

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


class TestSensitivity(unittest.TestCase):
    def test_vectorized_wilcoxon_matches_the_study_test(self):
        gen = np.random.default_rng(1)
        x = np.round(gen.normal(0.3, 1.0, size=(40, 12)), 1)  # rounding creates ties
        x[3, 5] = 0.0  # a zero difference goes through the study's own function
        p, direction = sens.wilcoxon_rows(x)
        for i in range(x.shape[0]):
            w = wilcoxon_exact(x[i])
            self.assertAlmostEqual(p[i], w["p"], places=12)
            self.assertAlmostEqual(direction[i], w["w_plus"] - w["w_minus"], places=9)

    def test_student_t_quantiles(self):
        self.assertAlmostEqual(sens.t_quantile(0.975, 11), 2.200985, places=5)
        self.assertAlmostEqual(sens.t_quantile(0.80, 11), 0.875530, places=5)

    def test_mde_is_close_to_the_t_approximation(self):
        d = list(np.random.default_rng(2).normal(0.0, 1.0, size=12))
        w = sens.mde_wilcoxon(d, 0.05, "test", draws=400)
        t = sens.mde_t(float(np.std(d, ddof=1)), 12, 0.05)
        self.assertGreater(w["power_at_mde"], 0.79)
        self.assertLess(abs(w["mde_db"] / t - 1.0), 0.5)

    def test_smallest_p_with_twelve_scenes(self):
        p, _ = sens.wilcoxon_rows(np.arange(1.0, 13.0)[None, :])
        self.assertAlmostEqual(p[0], 2.0 / 2 ** 12, places=12)


class TestBibliography(unittest.TestCase):
    def test_twenty_three_unique_entries(self):
        keys = [k for k, _, _ in ENTRIES]
        self.assertEqual(len(keys), 23)
        self.assertEqual(len(set(keys)), 23)
        text = bibtex()
        self.assertEqual(text.count("\n@"), 23)
        self.assertEqual(text.count("{"), text.count("}"))


class TestFormatting(unittest.TestCase):
    def test_numbers(self):
        self.assertEqual(n(-0.704), "$-0.70$")
        self.assertEqual(n(-0.001), "0.00")
        self.assertEqual(n(1.5), "1.50")

    def test_log_ticks_are_whole_powers(self):
        lo, hi, ticks = pow10_ticks(3e-6, 2e-4)
        self.assertAlmostEqual(lo / 1e-6, 1.0, places=12)
        self.assertAlmostEqual(hi / 1e-3, 1.0, places=12)
        self.assertEqual(ticks, "1e-6,1e-5,1e-4,1e-3")


@unittest.skipUnless((RESULTS / "analysis.json").exists(), "published results not present")
class TestReportTex(unittest.TestCase):
    def test_report_builds_from_the_results(self):
        old = sens.DRAWS
        sens.DRAWS = 200  # fast; the published sensitivity.json uses the module default
        try:
            with tempfile.TemporaryDirectory() as d:
                res = Path(d) / "results"
                res.mkdir()
                for p in RESULTS.glob("*.json"):
                    shutil.copy(p, res / p.name)
                write_json(res / "exploratory.json", exploratory(res))
                if (RESULTS / "extra_camera").is_dir():
                    shutil.copytree(RESULTS / "extra_camera", res / "extra_camera")
                write_json(res / "sensitivity.json", sens.sensitivity(read_json(res / "analysis.json")))
                path = build_report_tex(res)
                tex = path.read_text(encoding="utf-8")
                self.assertTrue((path.parent / "references.bib").exists())
                self.assertTrue(any((path.parent / "data").glob("*.dat")))
        finally:
            sens.DRAWS = old
        self.assertIn(r"\documentclass[conference,letterpaper]{IEEEtran}", tex)
        self.assertIn(r"\usepackage{newtxtext,newtxmath}", tex)
        self.assertNotIn("Arial", tex)
        labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
        refs = set(re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", tex)) - {"noiselegend"}
        self.assertEqual(refs - labels, set())
        # Wide floats only at the top or the bottom of a page; no float placed "here".
        for env, place in re.findall(r"\\begin\{(table\*|figure\*|table|figure)\}\[([^\]]*)\]", tex):
            self.assertIn(place, ("t", "b", "!t", "!b", "tb", "!tb"), env)
        self.assertNotIn("[h", tex)
        for section in ("Introduction", "Experimental Setup", "Conclusion", "Limitations"):
            self.assertIn(f"\\section{{{section}}}", tex)
        self.assertIn("not pre-specified", tex)
        # The protocol was not deposited in a registry: the report must not claim a registration. "registered" may appear
        # only where the report says what it is not (the design table adapts the template of PCI RR).
        low = tex.lower()
        for allowed in ("peer community in registered reports", "this report is not a registered report", "not externally registered"):
            low = low.replace(allowed, "")
        self.assertNotIn("registered", low)
        self.assertIn("not deposited in an external registry", tex)
        self.assertIn("protocol not externally registered; its timestamp is not independently verifiable", tex)
        self.assertNotIn("No other deviation", tex)
        self.assertIn("Not peer reviewed.", tex)
        # No DOI placeholder: the first-page note shows a DOI only once REPORT_DOI holds the reserved one.
        from fourier_denoise import report_tex
        if report_tex.REPORT_DOI:
            self.assertIn(f"DOI: {report_tex.REPORT_DOI}.", tex)
        else:
            self.assertNotIn("DOI:", tex)
        self.assertNotIn("to be assigned", tex.lower())
        self.assertNotIn("TO-BE" + "-FILLED", tex)
        # The SID data are not shown: Fig. 3 is the synthetic scene, and the false license phrase is gone.
        self.assertNotIn("visual_", tex)
        self.assertIn("synthetic_noisy.png", tex)
        self.assertNotIn("MIT License according", tex)
        # The oracle is the best value on the grid, not an "upper bound"; the phrase may appear only for the H4 criterion
        # (the upper bound of the bootstrap interval).
        self.assertNotIn("upper bound", re.sub(r"upper bounds? of the (?:95\\% )?bootstrap (?:CI|interval)|CI upper bound|upper interval bounds", "", tex))
        # The use of generative AI is declared in the Acknowledgment, naming the tool.
        ack = tex.split("\\section*{Acknowledgment}", 1)[1]
        self.assertIn("Claude (Anthropic)", ack)
        self.assertIn("Use of generative AI: see the Acknowledgment.", tex)
        for label in ("sec:robust", "sec:grid", "sec:limits", "tab:grid", "tab:robust"):
            self.assertIn(f"\\label{{{label}}}", tex)
        if (RESULTS / "extra_camera" / "no_reference_metrics.json").exists():
            self.assertIn(r"\label{sec:extra}", tex)
            self.assertIn("anonymous photographer, used with permission; attribution: anonymous, via D. Ramos Lama (CC BY 4.0)", tex)


if __name__ == "__main__":
    unittest.main()
