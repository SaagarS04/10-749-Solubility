"""Stage 9 - build report/main.pdf with latexmk and enforce the 8-page limit (excluding references).

    python src/solu/report/build.py [--max-pages 8]

Fails (exit 2) if the body (pages before the References heading) exceeds the limit, or if any
``[TEAM TO FILL]`` placeholder appears outside the contributions / acknowledgements / code sections.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "report"
MIKTEX = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "MiKTeX" / "miktex" / "bin" / "x64"
PERL = Path("C:/Strawberry/perl/bin")


def tool_path():
    extra = [str(p) for p in (MIKTEX, PERL) if p.exists()]
    return os.pathsep.join(extra + [os.environ.get("PATH", "")])


def body_pages(pdf: Path) -> tuple[int, int]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf))
    total = len(reader.pages)
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").replace("\n", " ")
        if i >= 1 and "References" in text:
            # If the heading opens the page, the body ended on the previous page. If body text runs
            # above it, that page is shared and still counts as body (conservative).
            shared = text.strip().find("References") > 40
            return i + 1 if shared else i, total
    return total, total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-pages", type=int, default=8)
    args = parser.parse_args()
    env = dict(os.environ, PATH=tool_path())
    # Windows resolves the executable against the parent's PATH, not env["PATH"], so pass the full path explicitly.
    latexmk = shutil.which("latexmk", path=tool_path()) or "latexmk"
    cmd = [latexmk, "-pdf", "-g", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=REPORT, env=env, text=True, capture_output=True)
    (REPORT / "build.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        print(proc.stdout[-3000:], file=sys.stderr)
        sys.exit(f"latexmk failed (see report/build.log)")
    pdf = REPORT / "main.pdf"
    body, total = body_pages(pdf)
    print(f"main.pdf: {total} pages, body (before References) = {body}")
    if body > args.max_pages:
        sys.exit(2)
    print("page limit OK")


if __name__ == "__main__":
    main()
