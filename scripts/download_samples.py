"""Download the public annual-report PDFs used for real-document testing.

Usage:  python scripts/download_samples.py
Sources are official investor-relations pages; see samples/SOURCES.md.
Uses only the Python standard library.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

SAMPLES = Path(__file__).resolve().parent.parent / "samples"

FILES = {
    "hsbc-strategic-report-2025.pdf":
        "https://www.hsbc.com/-/files/hsbc/investors/hsbc-results/2025/annual/pdfs/hsbc-holdings-plc/"
        "260225-strategic-report-2025.pdf?download=1",
    "hsbc-annual-report-and-accounts-2025.pdf":
        "https://www.hsbc.com/-/files/hsbc/investors/hsbc-results/2025/annual/pdfs/hsbc-holdings-plc/"
        "260225-annual-report-and-accounts-2025.pdf?download=1",
    "standard-chartered-full-year-2025-press-release.pdf":
        "https://www.sc.com/en/uploads/sites/66/content/docs/standard-chartered-plc-full-year-2025-press-release.pdf",
}


def main() -> int:
    SAMPLES.mkdir(exist_ok=True)
    only = set(sys.argv[1:])
    for name, url in FILES.items():
        if only and name not in only:
            continue
        target = SAMPLES / name
        if target.exists() and target.read_bytes()[:5] == b"%PDF-":
            print(f"[skip] {name} already present")
            continue
        print(f"[get ] {name}\n       {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (financial-research-copilot)"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = resp.read()
        if not data.startswith(b"%PDF-"):
            print(f"[fail] {name}: response is not a PDF", file=sys.stderr)
            return 1
        target.write_bytes(data)
        print(f"[ok  ] {len(data) / 1e6:.1f} MB sha256={hashlib.sha256(data).hexdigest()[:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
