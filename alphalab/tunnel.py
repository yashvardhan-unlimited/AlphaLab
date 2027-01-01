"""Keeps the connection to the computer with the AI model open (an SSH tunnel), and knows whether the AI answers.

The address is yours alone, so it is not in config.yaml: write one line, name@computer, into data/tunnel.txt.
Without that file nothing is opened; the panel then only tells you when the AI is offline.
"""
import re
import shutil
import subprocess
import time
from urllib.parse import urlparse

import httpx

from alphalab.config import ROOT, LLMSettings

ADDRESS = ROOT / "data" / "tunnel.txt"
LOG = ROOT / "logs" / "tunnel.log"
MODEL_PORT = 11434                  # where Ollama listens on the other computer
CHECK_SECONDS = 15

# what ssh says -> what the panel says, and whether trying again makes sense
REASONS = [
    ("Permission denied", "The computer with the AI asks for a password, so AlphaLab can't connect by itself. See “The AI connection” in the README.", False),
    ("Host key verification failed", "The computer with the AI is not the one this laptop knows. Connect once by hand and check it.", False),
    ("timed out|unreachable|No route|Could not resolve", "The computer with the AI can't be reached from this network. AlphaLab keeps trying.", True),
    ("in use|cannot listen|forwarding failed", "Another program is using the port of the AI connection. AlphaLab keeps trying.", True),
]


def answers(url: str) -> bool:
    try:
        return httpx.get(f"{url}/api/version", timeout=5).status_code == 200
    except httpx.HTTPError:
        return False


class TunnelKeeper:
    def __init__(self):
        self.process, self.started_at = None, 0.0
        self.online: bool | None = None          # None = not checked yet
        self.message, self.try_again = "", True

    def check(self, llm: LLMSettings) -> None:
        """Does the AI answer? If not, open the tunnel (again)."""
        if not llm.enabled:
            self.online = None
            return
        self.online = answers(llm.base_url)
        if self.online:
            self.message, self.try_again = "", True
            return
        address = ADDRESS.read_text(encoding="utf-8").strip() if ADDRESS.exists() else ""
        if not re.fullmatch(r"\w[\w.-]*@\w[\w.-]*", address):
            self.message = "The AI model does not answer, and data/tunnel.txt has no address (name@computer) to connect to."
            return
        if self.process and self.process.poll() is None:      # ssh itself notices a dead line and ends
            if time.monotonic() - self.started_at > 2 * CHECK_SECONDS:
                self.message = "Connected to the computer with the AI, but the model does not answer there. Is Ollama running?"
            return
        if self.process:
            self.explain(LOG.read_text(encoding="utf-8", errors="replace"))
        else:
            self.message = "Connecting to the computer with the AI."
        if self.try_again:
            self.open(address, urlparse(llm.base_url).port)

    def explain(self, said: str) -> None:
        for pattern, message, again in REASONS:
            if re.search(pattern, said):
                self.message, self.try_again = message, again
                return
        self.message = "The connection to the computer with the AI was lost. AlphaLab is connecting again."

    def open(self, address: str, port: int) -> None:
        LOG.parent.mkdir(exist_ok=True)
        with open(LOG, "w", encoding="utf-8") as out:         # only the last attempt is kept
            # BatchMode: never ask for a password. ServerAlive: end within 45 s when the line is dead.
            self.process = subprocess.Popen(
                [shutil.which("ssh") or "ssh", "-N", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                 "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
                 "-L", f"localhost:{port}:localhost:{MODEL_PORT}", address],
                stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.started_at = time.monotonic()

    def close(self) -> None:
        """Only the tunnel we opened ourselves, never yours."""
        if self.process and self.process.poll() is None:
            self.process.terminate()

    def watch(self, settings) -> None:
        while True:
            try:
                self.check(settings())
            except Exception as e:
                print(f"AI connection check failed: {e!r}", flush=True)
            time.sleep(CHECK_SECONDS)
