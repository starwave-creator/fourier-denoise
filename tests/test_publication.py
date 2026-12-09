"""Files of the release: archive metadata, licenses, hash list, the exploratory checks and the second-camera tool."""

import importlib.util
import json
import os
import re
import tempfile
import unittest
from pathlib import Path

from fourier_denoise.exploratory import exploratory
from fourier_denoise.tables import read_json

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PLACEHOLDER = "TO-BE" + "-FILLED"
TEXT_EXT = {".py", ".md", ".txt", ".json", ".cff", ".tex", ".bib", ".svg", ""}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestArchiveMetadata(unittest.TestCase):
    def test_no_placeholder_anywhere(self):
        """A placeholder in .zenodo.json would be accepted by the archive as an identifier: none may be left."""
        for base, dirs, files in os.walk(ROOT):
            dirs[:] = [d for d in dirs if d not in {"partial", "__pycache__", ".git", "pages", "crops"}]
            for name in files:
                path = Path(base) / name
                if path.suffix.lower() not in TEXT_EXT and not name.startswith("LICENSE"):
                    continue
                self.assertNotIn(PLACEHOLDER, path.read_text(encoding="utf-8", errors="replace"), str(path.relative_to(ROOT)))

    def test_zenodo_json(self):
        z = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
        self.assertEqual(z["upload_type"], "software")
        self.assertEqual(z["license"], "MIT")
        self.assertIn("Claude (Anthropic)", z["description"])
        self.assertIn("CC BY 4.0", z["notes"])
        self.assertIn("SID", z["notes"])
        for rel in z.get("related_identifiers", []):
            if rel["scheme"] == "doi":
                self.assertRegex(rel["identifier"], r"^10\.\d{4,9}/\S+$")
            else:
                self.assertEqual(rel["scheme"], "url")
                self.assertTrue(rel["identifier"].startswith("https://github.com/"), rel["identifier"])

    def test_citation_cff(self):
        text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertTrue(text.startswith("cff-version: 1.2.0"))
        self.assertIn("license: MIT", text)
        self.assertIn('orcid: "https://orcid.org/0009-0007-8949-9707"', text)
        self.assertIn('\ndoi: "10.5281/zenodo.25013927"\n', text)
        self.assertIn('value: "10.5281/zenodo.25013928"', text)
        self.assertIn('date-released: "2026-12-09"', text)
        self.assertIn('  doi: "10.5281/zenodo.25012744"', text)

    def test_readme_cites_both_dois(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        for doi in ("25012744", "25013927", "25013928"):
            self.assertIn("https://doi.org/10.5281/zenodo." + doi, text)
        self.assertNotIn("will have its own DOI", text)

    def test_license_is_plain_mit(self):
        text = (ROOT / "LICENSE").read_text(encoding="utf-8").strip()
        self.assertTrue(text.startswith("MIT License"))
        self.assertTrue(text.endswith("OTHER DEALINGS IN THE\nSOFTWARE."), "LICENSE must hold only the MIT text")

    def test_gitattributes_keeps_bytes(self):
        lines = (ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()
        self.assertIn("* -text", lines)


@unittest.skipUnless((RESULTS / "selections.json").exists(), "published results not present")
class TestExploratory(unittest.TestCase):
    def test_all_crops_column_reproduces_the_published_means(self):
        out = exploratory(RESULTS)
        an = read_json(RESULTS / "analysis.json")
        pub = {f"gain/{r['method']}": r["gain"]["mean"] for r in an["summary"] if r["domain"] == "vst"}
        for h in ("H1", "H3", "H4"):
            for t in an["hypotheses"][h]["tests"]:
                pub[f"{h}/{t.get('against') or t['method']}"] = t["mean"]
        for c in out["alignment_robustness"]["comparisons"]:
            self.assertAlmostEqual(c["all_crops"]["mean_db"], pub[c["key"]], places=5, msg=c["key"])
        self.assertLess(out["alignment_robustness"]["crops_kept"], out["alignment_robustness"]["crops_all"])

    def test_grid_edge_shares_are_fractions(self):
        for k, v in exploratory(RESULTS)["grid_edge"]["methods"].items():
            self.assertGreaterEqual(v["share_at_most_smoothing_end"], 0.0, k)
            self.assertLessEqual(v["share_at_most_smoothing_end"] + v["share_at_least_smoothing_end"], 1.0, k)


class TestHashList(unittest.TestCase):
    def test_update_sums_keeps_other_lines(self):
        tool = load(ROOT / "tools" / "extra_camera_denoise.py", "extra_camera_denoise")
        with tempfile.TemporaryDirectory() as d:
            res = Path(d)
            (res / "extra_camera").mkdir()
            new = res / "extra_camera" / "a.json"
            new.write_bytes(b"new\n")
            sums = res / "SHA256SUMS.txt"
            sums.write_bytes(b"1" * 64 + b"  analysis.json\r\n" + b"2" * 64 + b"  extra_camera/a.json\r\n" + b"3" * 64 + b"  extra_camera/b.png\r\n")
            self.assertEqual(tool.update_sums(str(res), [str(new)]), 1)
            data = sums.read_bytes()
        self.assertNotIn(b"\r", data)
        lines = data.decode("utf-8").splitlines()
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0], "1" * 64 + "  analysis.json")
        self.assertTrue(lines[1].endswith("  extra_camera/a.json") and not lines[1].startswith("2"))
        self.assertEqual(lines[2], "3" * 64 + "  extra_camera/b.png")

    def test_write_hashes_uses_lf_and_skips_retired_files(self):
        rep = load(ROOT / "reproduce.py", "reproduce")
        with tempfile.TemporaryDirectory() as d:
            res = Path(d)
            (res / "figures").mkdir()
            (res / "a.json").write_bytes(b"{}\r\n")
            (res / "figures" / "visual_noisy.png").write_bytes(b"x")
            self.assertEqual(rep.write_hashes(res), 1)
            data = (res / "SHA256SUMS.txt").read_bytes()
        self.assertNotIn(b"\r", data)
        self.assertNotIn(b"visual_", data)
        self.assertTrue(re.fullmatch(rb"[0-9a-f]{64}  a\.json\n", data))


if __name__ == "__main__":
    unittest.main()
