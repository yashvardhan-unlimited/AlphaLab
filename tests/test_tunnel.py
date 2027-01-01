"""The AI connection: opened again by itself, no endless password attempts, and missed rounds are counted."""
import subprocess

import pytest

from alphalab import tunnel, web
from alphalab.config import load_config
from tests.test_web import api, get, rig, session  # noqa: F401  (fixtures)


class FakeSSH:
    def __init__(self, command, stdout=None, **_):
        self.command, self.code = command, None

    def poll(self):
        return self.code

    def terminate(self):
        self.code = 1


@pytest.fixture
def line(tmp_path, monkeypatch):
    """A keeper with a fake ssh: .started = every attempt, .end("...") = ssh gives up with these words."""
    monkeypatch.setattr(tunnel, "ADDRESS", tmp_path / "tunnel.txt")
    monkeypatch.setattr(tunnel, "LOG", tmp_path / "logs" / "tunnel.log")
    (tmp_path / "tunnel.txt").write_text("me@example\n")
    k = tunnel.TunnelKeeper()
    k.started, k.up, k.llm = [], False, load_config().crypto.llm
    monkeypatch.setattr(tunnel, "answers", lambda url: k.up)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: k.started.append(FakeSSH(*a, **kw)) or k.started[-1])

    def end(words):
        tunnel.LOG.write_text(words)
        k.process.code = 255
    k.end, k.look = end, lambda: k.check(k.llm)
    return k


def test_a_lost_connection_is_opened_again(line):
    line.look()
    assert not line.online and len(line.started) == 1
    assert line.started[0].command[-2:] == ["localhost:11435:localhost:11434", "me@example"]
    line.up = True
    line.look()
    assert line.online and line.message == ""
    line.up = False
    line.end("client_loop: send disconnect: Connection reset")
    line.look()
    assert not line.online and len(line.started) == 2
    line.look()
    assert len(line.started) == 2                       # one at a time
    line.end("ssh: connect to host example port 22: Connection timed out")
    line.look()
    assert "can't be reached" in line.message and len(line.started) == 3


def test_no_endless_attempts_when_a_password_is_needed(line):
    line.look()
    line.end("me@example: Permission denied (publickey,password).")
    for _ in range(3):
        line.look()
    assert len(line.started) == 1 and "password" in line.message
    assert "BatchMode=yes" in line.started[0].command


@pytest.mark.parametrize("address", ["", "-oProxyCommand=calc@x", "me@example -v", "me@-x"])
def test_a_wrong_address_opens_nothing(line, address):
    tunnel.ADDRESS.write_text(address)
    line.look()
    assert not line.started and "data/tunnel.txt" in line.message


def test_stop_closes_only_our_own_tunnel(line):
    line.close()                                        # nothing opened: nothing to close
    line.look()
    line.close()
    assert line.process.poll() is not None


def test_the_panel_counts_missed_rounds(session, api, monkeypatch):  # noqa: F811
    monkeypatch.setattr(web.tunnel, "online", False)
    monkeypatch.setattr(web.tunnel, "message", "gone")
    call = "INSERT INTO llm_calls (session_id, participant, cycle_at, role, model, started_at, ms, prompt, answer, error, tokens_in, tokens_out) VALUES (1,?,?,'x','m',?,1,?,'',?,0,0)"
    with session.conn:
        session.conn.executemany(call, [
            ("AI Solo", "10:00", "10:00", "ask", None), ("AI Team", "10:00", "10:01", "ask", "refused"),   # one answer: not missed
            ("AI Solo", "10:15", "10:15", "ask", "refused"), ("AI Team", "10:15", "10:16", "ask", "refused"),
            ("Agent 1", "10:15", "10:16", "", None),                            # calculated, the model was not asked
            (web.news.NAME, "10:20", "10:20", "ask", "refused")])              # reading news is not a trading round
    assert get(api, "live")["ai"] == {"online": False, "message": "gone", "rounds": 2, "missed": 1, "last_answer": "10:00"}
