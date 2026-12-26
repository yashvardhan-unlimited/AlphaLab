"""Add your own books to the AI agents' library.

1. Put .txt, .md or .pdf files into the folder library/ (it is never committed).
2. .venv\\Scripts\\python scripts\\add_books.py
3. The agents have changed, so a new round is needed (this puts everyone back to the original money): run stop.bat, then
   .venv\\Scripts\\python -m alphalab.engine --reset, and open start.bat again.
Use only books you may use. To remove a book, delete its file and run this again.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from alphalab.config import ROOT
from alphalab.library import BOOKS, passages


def read(path: Path) -> str:
    if path.suffix.lower() != ".pdf":
        return path.read_text(encoding="utf-8", errors="replace")
    try:
        from pypdf import PdfReader
    except ImportError:
        raise SystemExit(f"{path.name} is a PDF. Run once:  .venv\\Scripts\\python -m pip install pypdf")
    return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)


folder = ROOT / "library"
folder.mkdir(exist_ok=True)
pages = []
for path in sorted(p for p in folder.iterdir() if p.suffix.lower() in (".txt", ".md", ".pdf")):
    parts = passages(path.stem, read(path))
    print(f"{path.name}: {len(parts)} passages" + ("" if parts else "  (no text found: a scanned PDF?)"))
    pages += parts
BOOKS.parent.mkdir(exist_ok=True)
BOOKS.write_text(json.dumps(pages), encoding="utf-8")
print(f"Saved {len(pages)} passages. Start a new round so that the agents use them (see the top of this file).")
