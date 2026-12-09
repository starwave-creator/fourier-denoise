"""Second-camera crops (real noise, no reference): files, manifest, privacy and the plane split."""

import hashlib
import importlib.util
import json
import re
import struct
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "extra-camera"
RESULTS = ROOT / "results" / "extra_camera"

TOP_KEYS = {"source", "license", "credit", "note", "planes_order", "crops"}
CROP_KEYS = {"file", "crop_id", "description", "camera", "iso", "exposure_s", "f_number", "black_levels",
             "white_level", "cfa_pattern", "shape", "dtype", "sha256"}
# Private names (a person and the prefix of the private raw files) as SHA-256 of the lower-case word, so that this
# test does not publish them; tools/check_public.py keeps the same list. A word is also checked by its first four
# characters (file-name prefixes).
PRIVATE_SHA256 = {
    "b6294258947319d888f8630844a6c547acab6f1acf7528c75625b30721d24b56",
    "6d0d164a16577e980ab7b591931438577d6e5d19448b9318d94adde3ee0d8e4e",
}
WORD = re.compile(r"[a-z0-9_]+")
BASE64_PAYLOAD = re.compile(r"base64,[A-Za-z0-9+/=]+")
DATE = re.compile(r"\b(?:19|20)\d{2}[-:/.](?:0[1-9]|1[0-2])[-:/.](?:0[1-9]|[12]\d|3[01])\b")
CLOCK = re.compile(r"\b\d{2}:\d{2}:\d{2}\b")
HEX_HASH = re.compile(r"\b[0-9a-f]{64}\b")
DECIMAL = re.compile(r"\d+\.\d+(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+")
LONG_DIGITS = re.compile(r"\d{7,}")


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def private_words(text):
    words = set(WORD.findall(text.lower()))
    return sorted(w for w in words if hashlib.sha256(w.encode()).hexdigest() in PRIVATE_SHA256
                  or hashlib.sha256(w[:4].encode()).hexdigest() in PRIVATE_SHA256)


def manifest():
    with open(DATA / "manifest.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


@unittest.skipUnless((DATA / "manifest.json").is_file(), "data/extra-camera not present")
class TestExtraCameraData(unittest.TestCase):
    def test_manifest_keys(self):
        m = manifest()
        self.assertEqual(set(m), TOP_KEYS)
        self.assertEqual(m["license"], "CC BY 4.0")
        self.assertEqual(m["credit"], "anonymous photographer, used with permission; attribution: anonymous, via D. Ramos Lama")
        self.assertEqual(m["planes_order"], ["R", "G1", "B", "G2"])
        self.assertEqual(len(m["crops"]), 6)
        for entry in m["crops"]:
            self.assertEqual(set(entry), CROP_KEYS, entry.get("crop_id"))

    def test_shape_dtype_and_hash(self):
        for entry in manifest()["crops"]:
            path = DATA / entry["file"]
            self.assertEqual(entry["shape"], [4, 256, 256])
            self.assertEqual(entry["dtype"], "uint16 little-endian")
            data = path.read_bytes()
            self.assertEqual(len(data), 4 * 256 * 256 * 2, entry["file"])
            planes = np.frombuffer(data, dtype="<u2").reshape(entry["shape"])
            self.assertEqual(planes.dtype, np.dtype("<u2"))
            self.assertLessEqual(int(planes.max()), int(entry["white_level"]))
            self.assertEqual(hashlib.sha256(data).hexdigest(), entry["sha256"], entry["file"])

    def test_only_listed_files(self):
        names = sorted(p.name for p in DATA.iterdir() if p.is_file())
        expected = sorted(["manifest.json"] + [e["file"] for e in manifest()["crops"]])
        self.assertEqual(names, expected)


class TestExtraCameraPrivacy(unittest.TestCase):
    def files(self):
        for folder in (DATA, RESULTS):
            if folder.is_dir():
                yield from (p for p in sorted(folder.rglob("*")) if p.is_file())

    def test_no_private_names_dates_or_serials(self):
        checked = 0
        for path in self.files():
            checked += 1
            raw = path.read_bytes()
            self.assertEqual(private_words(path.name), [], path.name)
            if path.suffix == ".bin":
                continue
            if path.suffix == ".png":
                # Figures written by the package: only the IHDR, IDAT and IEND chunks, no metadata of any kind.
                self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"), path.name)
                pos, kinds = 8, []
                while pos + 8 <= len(raw):
                    length, kind = struct.unpack(">I4s", raw[pos:pos + 8])
                    kinds.append(kind)
                    pos += 12 + length
                self.assertEqual(set(kinds), {b"IHDR", b"IDAT", b"IEND"}, path.name)
                self.assertEqual(pos, len(raw), path.name)
                continue
            text = BASE64_PAYLOAD.sub("", raw.decode("utf-8"))
            self.assertEqual(private_words(text), [], path.name)
            self.assertIsNone(DATE.search(text), path.name)
            self.assertIsNone(CLOCK.search(text), path.name)
            self.assertNotIn("serial", text.lower(), path.name)
            stripped = DECIMAL.sub("", HEX_HASH.sub("", text))
            self.assertIsNone(LONG_DIGITS.search(stripped), path.name)
        if DATA.is_dir():
            self.assertGreater(checked, 0)

    def test_gitignore_keeps_extra_camera_and_blocks_sid(self):
        lines = [ln.strip() for ln in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()]
        star_bin = lines.index("*.bin")
        for rule in ("!data/extra-camera/", "!data/extra-camera/manifest.json", "!data/extra-camera/*.bin"):
            self.assertGreater(lines.index(rule), star_bin, rule)
        self.assertIn("data/sid-crops/*", lines)
        self.assertNotIn("!data/sid-crops/*.bin", lines)


class TestPlaneSplit(unittest.TestCase):
    def setUp(self):
        self.tool = load_tool("extra_camera_crops")

    def test_rggb_order(self):
        window = np.arange(16, dtype=np.uint16).reshape(4, 4)
        planes, blacks, cfa = self.tool.split_planes(window, np.array([[0, 1], [3, 2]]), "RGBG", [10, 11, 12, 13])
        self.assertEqual(cfa, "RGGB")
        self.assertEqual(planes.shape, (4, 2, 2))
        np.testing.assert_array_equal(planes[0], window[0::2, 0::2])  # R
        np.testing.assert_array_equal(planes[1], window[0::2, 1::2])  # G1, on the red row
        np.testing.assert_array_equal(planes[2], window[1::2, 1::2])  # B
        np.testing.assert_array_equal(planes[3], window[1::2, 0::2])  # G2
        self.assertEqual(blacks, [10.0, 11.0, 12.0, 13.0])

    def test_bggr_order(self):
        window = np.arange(16, dtype=np.uint16).reshape(4, 4)
        planes, _, cfa = self.tool.split_planes(window, np.array([[2, 1], [3, 0]]), "RGBG", [0, 0, 0, 0])
        self.assertEqual(cfa, "BGGR")
        np.testing.assert_array_equal(planes[0], window[1::2, 1::2])  # R
        np.testing.assert_array_equal(planes[1], window[1::2, 0::2])  # G1, on the red row
        np.testing.assert_array_equal(planes[2], window[0::2, 0::2])  # B

    def test_even_corner(self):
        self.assertEqual(self.tool.even(5462), 5462)
        self.assertEqual(self.tool.even(5463), 5462)


if __name__ == "__main__":
    unittest.main()
