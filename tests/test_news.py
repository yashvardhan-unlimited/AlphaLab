"""The news desk against a fake internet and a fake model. The headlines here are invented and never reach the real database."""
import json
from datetime import timedelta

import pandas as pd
import pytest

from alphalab import news, store
from alphalab.llm import Chat, LLMError
from alphalab.store import iso
from tests.crypto_fakes import CFG, utc
from tests.test_engine import Rig

NOW = utc("2026-12-24 10:00:00")


def feed(*items):
    return ("<rss><channel>" + "".join(
        f"<item><title>{t}</title><link>{link}</link><pubDate>{when}</pubDate><description>&lt;b&gt;More&lt;/b&gt; text</description></item>"
        for t, link, when in items) + "</channel></rss>").encode()


ONE = ("Ethereum bridge hacked", "https://a.example/1", "Thu, 24 Dec 2026 08:00:00 GMT")
PAGES = {"A": feed(ONE, ("Too old", "https://a.example/2", "Tue, 01 Dec 2026 08:00:00 GMT"),
                   ("Bad link", "javascript:alert(1)", "Thu, 24 Dec 2026 08:00:00 GMT")),
         "B": b"this is not xml", news.FEAR_GREED: b'{"data": [{"value": "15", "value_classification": "Extreme Fear"}]}'}


def tagger(messages, shape):
    n = messages[1]["content"].count("\n")
    return json.dumps({"tags": [{"number": i + 1, "category": "hack_or_scam", "mood": "bad", "importance": 3} for i in range(n)]}), 1, 1


def no_model(messages, shape):
    raise LLMError("busy")


def job(rig, model=tagger, now=NOW):
    rig.cfg.news.feeds = {"A": "A", "B": "B"}
    j = news.next_job(rig.conn, rig.cfg, 1, now)
    j.get, j.chat = PAGES.__getitem__, Chat(CFG.llm, post=model)
    j.run(lambda: now)
    news.save(rig.conn, j, rig.cfg.symbols, now)
    return j


def table(rig, columns):
    return rig.conn.execute(f"SELECT {columns} FROM news").fetchall()


def test_reads_sorts_and_keeps_going_when_a_site_is_broken():
    rig = Rig()
    j = job(rig)
    assert table(rig, "title, summary, coins, category") == [("Ethereum bridge hacked", "More text", "ETH", "hack_or_scam")]
    assert j.fear_greed == (15, "Extreme Fear") and [p[:2] for p in j.problems] == ["B:"]
    assert job(rig, now=NOW + timedelta(hours=1)).items == []                       # nothing twice


def test_without_the_model_headlines_are_saved_and_sorted_an_hour_later():
    rig = Rig()
    assert "busy" in job(rig, no_model).problems[-1]
    assert table(rig, "category") == [(None,)] and news.for_snapshot(rig.conn, NOW)["items"] == []
    job(rig, now=NOW + timedelta(hours=1))
    assert table(rig, "category") == [("hack_or_scam",)]


def test_agents_never_see_news_before_it_arrived():
    rig = Rig()
    job(rig)
    assert news.for_snapshot(rig.conn, NOW - timedelta(minutes=1))["items"] == []    # published 08:00, but we read it at 10:00
    [item] = news.for_snapshot(rig.conn, NOW)["items"]
    assert item["hours_ago"] == 2.0 and "untrusted" in news.news_text(news.for_snapshot(rig.conn, NOW))


def test_price_moves_are_measured_against_all_coins_and_only_when_finished():
    rig = Rig()
    times = pd.date_range("2026-12-24 05:00", "2026-12-24 13:00", freq="5min", tz="UTC")
    for s in rig.cfg.symbols:                                                       # ETH falls 10% at 08:30, the rest is flat
        c = [90.0 if s == "ETHUSDT" and t >= utc("2026-12-24 08:30:00") else 100.0 for t in times]
        store.save_bars(rig.conn, s, "5m", pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0}, index=times), NOW, "test")
    job(rig)
    assert table(rig, "after_4h") == [(None,)]                                      # only 2 hours have passed
    news.measure(rig.conn, rig.cfg.symbols, utc("2026-12-24 12:10:00"))
    [(before, after, later)] = table(rig, "before_1h, after_1h, after_4h")
    assert before == 0 and after == later == pytest.approx(-10 + 10 / 5)            # -10% against an average of -2%
    [e] = news.effects(rig.conn)
    assert e["cases"] == 1 and e["as_expected_pct"] == 100
    assert news.for_snapshot(rig.conn, NOW)["effects"] == []                        # one case is too few to teach


def test_coin_names_are_not_confused_with_ordinary_words():
    every = [c + "USDT" for c in news.COINS]
    assert news.coins_in("Rates near a high, link in the bio, a sui generis uni course", every) == ""
    assert news.coins_in("Solana and NEAR lead as Bitcoin rests", every) == "BTC SOL NEAR"


def test_same_story_from_two_sites_is_shown_once():
    assert news.same_story("Ripple faces a new lawsuit over token sale", "Judge accepts lawsuit against Ripple")
    assert news.same_story("Coinbase suffers $85 million Christmas Day exploit", "Coinbase confirms exploit on Christmas, user funds safe")
    assert not news.same_story("WalletConnect suffers security breach", "Lido operator exits after security breach")


def test_engine_reads_news_once_an_hour_in_the_background(monkeypatch):
    rig = Rig()
    rig.e.cfg.llm.enabled = True
    rig.e.cfg.news.feeds = {"A": "A", "B": "B"}
    jobs = []
    monkeypatch.setattr(rig.e.ai, "submit", lambda j: (jobs.append(j), rig.e.ai.busy.add(j.name)))
    rig.e.session = {"id": 1}
    for minutes in (0, 1, 59, 60, 61):
        rig.e.fetch_news(NOW + timedelta(minutes=minutes))
        rig.e.ai.busy.clear()
    assert len(jobs) == 2
    jobs[0].get, jobs[0].chat = PAGES.__getitem__, Chat(CFG.llm, post=tagger)
    jobs[0].run(lambda: NOW)
    rig.e.ai.done.put(jobs[0])
    rig.e.collect_ai()
    assert table(rig, "category") == [("hack_or_scam",)]
    assert rig.conn.execute("SELECT participant, role FROM llm_calls").fetchall() == [("News desk", "sorter")]
