"""Check that the package is ready to publish: no local paths, personal data, hidden metadata or leftover files.

Walks every file of the package, data/ and results/ included (skipping what
.gitignore keeps out of the repository: caches, resumable sweep files, LaTeX
intermediate files, page renders and the SID crops), and reports:

- in text files: local paths, e-mail addresses, internal decision codes (two
  or three capital letters, a hyphen and a number), lines that look like
  Spanish outside double quotes, the placeholder of an unfilled identifier
  (PLACEHOLDER below), and private
  names of persons or files (kept below only as SHA-256 of the lower-case
  word, so that this check does not publish them);
- in PNG files, and in the PNG images embedded in the SVG figures: any chunk
  other than IHDR, PLTE, IDAT and IEND (text, time, EXIF, provenance or any
  other metadata);
- in the PDF: local paths or e-mail addresses in its uncompressed parts;
- in gzip files: the same text checks on the decompressed content;
- in the raw crops (.bin): a size other than the one their manifest declares;
- files that earlier versions wrote and this version no longer publishes.

Prints one line per finding and exits with 1 if there is any.

Usage: python tools/check_public.py
"""

import base64
import gzip
import hashlib
import json
import os
import re
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Kept out of the repository by .gitignore.
SKIP_DIRS = {"partial", "__pycache__", ".pytest_cache", ".git", "pages", "crops"}
SKIP_EXT = {".pyc", ".aux", ".bbl", ".blg", ".log", ".out"}
TEXT_EXT = {".py", ".md", ".txt", ".json", ".cff", ".svg", ".html", ".css", ".tex", ".bib", ".dat", ".csv", ".gitignore", ".gitattributes", ""}
# Files no longer published (derived from SID data, or the retired HTML version of the report); they must be deleted.
RETIRED = ["report/report.html", "report/report.css", "fourier_denoise/report.py"] + [
    f"results/figures/visual_{m}.png" for m in ("noisy", "wiener_measured", "gaussian", "nlm", "wavelet_d4", "reference")]
# SHA-256 of private words (names of persons, of private files and of internal places); a word is also checked by its
# first four characters, which catches file-name prefixes.
PRIVATE_SHA256 = {
    "b6294258947319d888f8630844a6c547acab6f1acf7528c75625b30721d24b56",
    "6d0d164a16577e980ab7b591931438577d6e5d19448b9318d94adde3ee0d8e4e",
    "b9a748dc7f7c1d44a49f35d2856fbe53ab50271234c8639659e030264f37a642",
    "8e5f39d697ec216a897dde05b7835756df238e4d6d3bccd1b43fa1bc3478a50a",
    "471d81779e00d01677a65f666a9514c4083f8973bb00f90ca8221e2877d2f00a",
}
PNG_ALLOWED = {b"IHDR", b"PLTE", b"IDAT", b"IEND"}
BASE64_PNG = re.compile(r"base64,([A-Za-z0-9+/=]+)")
# The bracketed letters keep this line from matching itself.
LOCAL_PATH = re.compile(r"\b[A-Za-z]:[\\/]+[A-Za-z0-9_$.-]|/hom[e]/|/User[s]/|\\User[s]\\|fil[e]:///", re.IGNORECASE)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
CODE = re.compile(r"\b(?:CO|DC|D|PA|B|V|P|CRM)-\d+\b")
PLACEHOLDER = "TO-BE" + "-FILLED"
WORD = re.compile(r"[a-z0-9_]+")
SPANISH_CHARS = re.compile(r"[ñÑ¿¡]")
SPANISH_WORDS = re.compile(r"\b(?:el|los|las|una|para|que|está|también|según|desde|hasta|pero|como|cuando|datos|archivo|prueba|ruido)\b", re.IGNORECASE)
SPANISH_SUFFIX = re.compile(r"\b\w+(?:ción|ciones|mente)\b", re.IGNORECASE)
QUOTED = re.compile(r'"[^"\n]*"|“[^”\n]*”')


def package_files():
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(files):
            if os.path.splitext(name)[1].lower() in SKIP_EXT or name == "progress.log":
                continue
            yield os.path.join(base, name)


def private_word(text: str) -> bool:
    for w in set(WORD.findall(text.lower())):
        if hashlib.sha256(w.encode()).hexdigest() in PRIVATE_SHA256 or hashlib.sha256(w[:4].encode()).hexdigest() in PRIVATE_SHA256:
            return True
    return False


def png_chunks(data: bytes) -> list[str]:
    """Chunk types of a PNG other than the allowed ones (or a note if the file is not a valid PNG)."""
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ["not a PNG file"]
    bad, pos = [], 8
    while pos + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        if kind not in PNG_ALLOWED:
            bad.append(kind.decode("latin-1"))
        pos += 12 + length
        if kind == b"IEND":
            break
    if pos < len(data):
        bad.append(f"{len(data) - pos} bytes after IEND")
    return bad


def check_line(line: str) -> list[str]:
    found = []
    if LOCAL_PATH.search(line):
        found.append("local path")
    if EMAIL.search(line):
        found.append("e-mail address")
    m = CODE.search(line)
    if m:
        found.append(f"internal code «{m.group(0)}»")
    if PLACEHOLDER in line:
        found.append("placeholder left in the file")
    if private_word(line):
        found.append("private name")
    outside = QUOTED.sub("", line)
    if SPANISH_CHARS.search(outside) or SPANISH_SUFFIX.search(outside) or len(SPANISH_WORDS.findall(outside)) >= 2:
        found.append("looks like Spanish")
    return found


def check_text(text: str) -> list[tuple[int, str, str]]:
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        for payload in BASE64_PNG.findall(line):
            for chunk in png_chunks(base64.b64decode(payload)):
                out.append((i, f"embedded PNG with chunk {chunk}", ""))
        plain = BASE64_PNG.sub("base64,", line)
        for what in check_line(plain):
            out.append((i, what, plain.strip()[:100]))
    return out


def bin_sizes() -> dict:
    """Expected byte size of every raw crop listed in a manifest of data/."""
    sizes = {}
    for sub in ("extra-camera", "sid-crops"):
        path = os.path.join(ROOT, "data", sub, "manifest.json")
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as fh:
            for entry in json.load(fh).get("crops", []):
                n = 1
                for d in entry["shape"]:
                    n *= int(d)
                sizes[os.path.normpath(os.path.join(ROOT, "data", sub, entry["file"]))] = 2 * n
    return sizes


def main() -> int:
    findings = []
    checked = 0
    sizes = bin_sizes()
    for path in package_files():
        rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
        name = os.path.basename(path)
        ext = os.path.splitext(name)[1].lower()
        checked += 1
        with open(path, "rb") as fh:
            data = fh.read()
        if rel in RETIRED:
            findings.append(f"{rel}: retired file still present (delete it before publishing)")
            continue
        if private_word(rel):
            findings.append(f"{rel}: private name in the file name")
        if ext == ".png":
            findings += [f"{rel}: PNG chunk {c}" for c in png_chunks(data)]
        elif ext == ".pdf":
            # Only the uncompressed parts (dictionaries, document information); compressed streams are left out.
            head = re.sub(rb"stream\r?\n.*?endstream", b"", data, flags=re.S).decode("latin-1")
            if LOCAL_PATH.search(head) or EMAIL.search(head):
                findings.append(f"{rel}: local path or e-mail address in the PDF")
        elif ext == ".gz":
            findings += [f"{rel} (decompressed):{i}: {what}" for i, what, _ in check_text(gzip.decompress(data).decode("utf-8"))]
        elif ext == ".bin":
            expected = sizes.get(os.path.normpath(path))
            if expected is None:
                findings.append(f"{rel}: raw file not listed in any manifest")
            elif len(data) != expected:
                findings.append(f"{rel}: {len(data)} bytes, the manifest declares {expected}")
        elif ext in TEXT_EXT or name.startswith("LICENSE"):
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                findings.append(f"{rel}: not UTF-8 text")
                continue
            findings += [f"{rel}:{i}: {what}" + (f": {line}" if line else "") for i, what, line in check_text(text)]
        else:
            findings.append(f"{rel}: unexpected file type")
    for line in findings:
        print(line)
    print(f"Files checked: {checked}; findings: {len(findings)}")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
