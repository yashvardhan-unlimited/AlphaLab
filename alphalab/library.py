"""The agents' library (RAG): full-text search over our crypto notes and, if you add them, your own books.

No extra AI model is needed: SQLite's built-in search (FTS5) ranks the passages by the words they share with the question.
Your own books:  put .txt, .md or .pdf files in library/  and run  .venv\\Scripts\\python scripts\\add_books.py
"""
import hashlib
import json
import re
import sqlite3
import threading

from alphalab.config import ROOT

NOTES = ROOT / "alphalab" / "knowledge" / "crypto_notes.md"
BOOKS = ROOT / "data" / "library.json"          # written by scripts/add_books.py
SMALL_WORDS = set("the and for with that this what when how does are was will can should have has not from about after before "
                  "which into its they their than then why who coin coins crypto price prices market".split())


def notes() -> list[dict]:
    out = []
    for part in re.split(r"^## ", NOTES.read_text(encoding="utf-8"), flags=re.M)[1:]:
        head, body = part.split("\n", 1)
        title, words = head.split(" | ")
        out.append({"book": "Crypto notes", "title": title, "words": words, "text": " ".join(body.split())})
    return out


def passages(book: str, text: str, size: int = 110) -> list[dict]:
    """Cut a book into pieces of about `size` words."""
    words = text.split()
    return [{"book": book, "title": f"{book}, part {i // size + 1}", "words": "", "text": " ".join(words[i:i + size])}
            for i in range(0, len(words), size)]


class Library:
    def __init__(self):
        pages = notes() + (json.loads(BOOKS.read_text(encoding="utf-8")) if BOOKS.exists() else [])
        self.books = sorted({p["book"] for p in pages})
        # part of the agents' version: other books = another version
        self.hash = hashlib.sha256(json.dumps(pages, sort_keys=True).encode()).hexdigest()[:12]
        self.lock = threading.Lock()
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.execute("CREATE VIRTUAL TABLE pages USING fts5(title, words, text, tokenize='porter')")
        self.db.executemany("INSERT INTO pages VALUES (:title, :words, :text)", pages)

    def search(self, question: str, n: int = 2) -> list[tuple[str, str]]:
        """The n best passages as (title, text). Any text is safe here: only plain words reach the search."""
        words = {w for w in re.findall(r"[a-z]{3,}", question.lower()) if w not in SMALL_WORDS}
        if not words:
            return []
        query = " OR ".join(f'"{w}"' for w in sorted(words))
        with self.lock:
            return self.db.execute("SELECT title, text FROM pages WHERE pages MATCH ? ORDER BY bm25(pages, 3, 2, 1) LIMIT ?",
                                   (query, n)).fetchall()

    def lookup(self, questions: list[str], n: int = 2, most: int = 5) -> dict[str, str]:
        """Best passages for several questions, without repeats: the best of each question comes first."""
        found = [self.search(q, n) for q in questions]
        out = {}
        for rank in range(n):
            for hits in found:
                if rank < len(hits) and len(out) < most:
                    out.setdefault(hits[rank][0], hits[rank][1][:700])
        return out
