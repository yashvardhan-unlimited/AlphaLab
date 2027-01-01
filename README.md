# AlphaLab

Paper-trading research lab. **Virtual money only: public market data, no exchange API keys,
no accounts, no real orders.** Active market: crypto (Binance public data). NSE: paused.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest                          # run tests
cd web; npm install; npm run build; cd ..               # build the interface (needs Node.js; again after changing web/src)

# crypto (active): one command. Or double-click start.bat (runs in the background; stop.bat ends it)
.venv\Scripts\python -m alphalab.web                    # opens http://127.0.0.1:8600 (this machine only) and starts trading
.venv\Scripts\python -m alphalab.engine --stop          # stop trading completely (closing the panel does not)
.venv\Scripts\python -m alphalab.engine --reset         # after changing rules in config.yaml: start with fresh money
.venv\Scripts\python -m alphalab.web --stop             # stop the panel and trading, same as stop.bat

# without the panel
.venv\Scripts\python -m alphalab.engine --new-session 1h   # start a session (Human + baselines + random agents)
.venv\Scripts\python -m alphalab.collect                # data collector only, runs until Ctrl+C
.venv\Scripts\python -m alphalab.collect --seconds 60   # short live check
.venv\Scripts\python -m alphalab.collect --report       # what is stored

# test the rule agents on past prices (same code, fees and risk rules as live)
.venv\Scripts\python scripts\get_history.py --days 180  # download public price history first
.venv\Scripts\python -m alphalab.backtest --days 60

# NSE (paused)
.venv\Scripts\python scripts\nse_update_data.py
```

Trading runs until you stop it. While the computer sleeps or is off nothing trades; it continues afterwards. **Reset
money** in the panel puts everyone back to the original amount; earlier results stay in History.

**Start with Windows:** press Win+R, type `shell:startup`, and put a shortcut there to `.venv\Scripts\pythonw.exe -m alphalab.web --no-browser`
that starts in this folder. Delete the shortcut to undo it.

**The AI connection** (`alphalab/tunnel.py`): if the model runs on another computer, write its address as one line, `name@computer`, into
`data/tunnel.txt` (not in git). AlphaLab then opens the SSH tunnel itself, looks every 15 seconds whether the AI answers, and connects
again when the line is lost. It never types a password, so your SSH key must be allowed on that computer. While the AI is offline every
page says so, and Overview counts the rounds it missed.

Settings live in `config.yaml`. After changing one: `--stop`, then `--reset`, because a round can't continue with
different rules. After changing code: `--stop`, then start the panel again. Data goes to `data/` (not in git). Times are stored in UTC and shown in IST.

To try things without touching the real database, set another one in the terminal first:
`$env:ALPHALAB_DB = "data/smoke.db"`.

## Agents

- **Yardsticks:** Hold BTC, Equal-weight hold, Mean reversion, 100 random agents (what luck alone gives).
- **Rule agents** (`alphalab/strategies.py`): Trend breakout, Dip buyer, Volume surge, Momentum rotation, Safe basket; plus two that
  work with the others: Committee (they vote) and Fund manager (learns which of them to trust and copies them).
- **AI agents** (`alphalab/ai_agents.py`, local model from `config.yaml`): Solo (numbers only), Scholar (+ `playbook.md`, lessons from
  trading books in our own words), Thinker (+ must argue for and against), Learner (+ its own past trades and a notebook), Team (analyst,
  optimist, sceptic, manager), Reviewer (approves or rejects what the rules propose).
- **AI with charts and news:** Chartist (+ chart patterns), Newsreader (+ news), Professor (+ both, and it looks things up in the library
  before it decides), Research Team (chart reader, news reader, library, optimist, sceptic, manager).
- **Agent 1, a team of three** (`alphalab/team.py`), every 4 hours: a *Scout* (AI) reads the news, judges its impact on each coin
  and looks twice at every alarm (`scripts/test_scout.py` checks it with invented headlines), a
  *Mathematician* (code) measures the charts and plans how much to hold, and a *Decider* (AI) writes down its reasoning and then follows the plan,
  goes beyond it, halves it or gets out. A step away from the plan only counts if the scout found news to support it, and a
  confirmed danger always means out. The Agents page shows
  all three at work, meeting by meeting. Its twin without AI is Quant.
- **Patient twins:** Patient rules (Trend breakout, only every 4 hours, in cash while Bitcoin is below its 200-hour average) and Patient
  Trader (the same rules, but the AI may block a buy because of serious bad news). The difference between them is what the AI adds.
- **Quant twins:** Quant (only mathematics, see below) and AI Quant (the same mathematics; the AI forecasts each coin, and its forecasts
  count only as much as they have proven to be worth).

AI agents decide every 15 minutes, one request at a time. If another model is loaded on the shared GPU, or there is no valid answer, they hold.

## The mathematics of the Quant twins

`alphalab/quant.py`, decided every 4 hours from 1-hour prices:

1. **Trend score:** fast average minus slow average of the log price, divided by what that difference would normally be if the price moved
   at random. Near 0 = no trend. The average of four speeds (1 to 24 days) is used.
2. **Size by risk:** wild coins get less money, and coins that move together count as one bet. No uptrend = cash.
3. **No-trade band:** a difference of up to about 2% of the portfolio is not worth the fee.
4. **Trust (AI Quant):** every forecast of the model is compared with the real price 24 hours later. Its influence starts at zero and grows
   only with its record. Expect months, not days, before that says much.

`scripts/test_quant.py` compared the ideas on six years of hourly prices, after costs. The three periods were fixed beforehand and the exam
was run once, with the finished rules:

| Sharpe ratio (worst drop) | design 2021-23 | check 2024-mid 2025 | exam mid 2025-2026 |
|---|---|---|---|
| Hold BTC | 0.44 (-77%) | 1.46 (-32%) | -0.93 (-67%) |
| Equal-weight hold | 0.90 (-87%) | 0.86 (-57%) | 0.97 (-63%) |
| Patient rules | 1.01 (-41%) | 1.30 (-26%) | 0.96 (-28%) |
| **Quant** | **1.36 (-17%)** | **1.20 (-16%)** | **1.14 (-15%)** |

Rejected because they did not help in both design and check: Markowitz optimiser, hidden Markov regimes, HAR volatility
(`scripts/quant_ideas.py`). Careful: the coins were chosen in 2026, which flatters all these results. Without the three best coins of the
period Quant made 14% (design) and 8% (exam) a year instead of 33% and 23%. The past is not a promise.

## Machine learning on charts: tested, not used

`scripts/ml_ideas.py` lets seven methods learn from 53 facts per coin and hour (trend, momentum, volatility, volume, chart patterns, funding, and the coins
as a network linked by correlation). They only ever learn from the past and then trade the next six months. Sharpe ratio after costs:

| | mid 2021-23 | 2024 to mid 2025 | exam: mid 2025 to Dec 2026 |
|---|---|---|---|
| **Quant (no machine learning)** | **1.00** | **1.20** | **1.14** |
| Linear regression | -0.40 | 0.81 | |
| Look-alike charts (nearest neighbours) | -1.53 | -1.66 | |
| Random forest | -0.05 | 1.63 | |
| Boosted trees | 0.06 | 1.17 | |
| Neural net | -0.32 | 1.06 | |
| CNN on the raw graph (`scripts/deep_ideas.py`) | -2.00 | -0.77 | |
| GRU on the raw graph | -0.36 | 0.60 | |
| Quant + all methods, 3 days ahead, influence earned by being right | 0.99 | 1.31 | 1.00 |

The last row was chosen before the exam and did not beat Quant there, so machine learning does not trade here. What did matter: changing one's mind
at random every hour turned Quant's +33% a year (2021-23) into -5%, only through costs. That is why Agent 1 meets every 4 hours and needs evidence.

## Tested and not built: collecting funding payments

Buy a coin, bet on its fall with a perpetual future of the same size, and collect the funding payments while price moves cancel out.
`scripts/test_funding.py` (data: `scripts/get_funding.py`) tested seven versions after costs. The simplest one, always BTC and ETH,
was chosen on the first two periods, before the exam was looked at once:

| always BTC and ETH | 2021-23 | 2024 to mid 2025 | exam: mid 2025 to Dec 2026 |
|---|---|---|---|
| per year | 6.7% | 5.0% | 1.7% |
| worst drop | -1.2% | -0.3% | -0.3% |

It was steady, but the payments have shrunk, and lately it earned less than a US Treasury bill (about 4.3%). So there is no agent for it.
The small drops also hide the real danger, which prices can't show: an exchange failing with the money on it.

## What the AI agents learn from

- **Charts** (`alphalab/charts.py`): code finds 16 well-known patterns on 1-hour candles. `scripts/learn_charts.py` measured on our own
  price history what really happened after each one; the agents get that result next to the textbook meaning. Run it again after
  `get_history.py` to refresh the lessons.
- **News** (`alphalab/news.py`): once an hour the engine reads the RSS feeds listed in `config.yaml` (title, link, short summary). The model
  sorts them, and four hours later the real price move is measured. The agents see the headlines and those measured averages. The News
  page in the panel shows everything.
- **Library** (`alphalab/library.py`, RAG): full-text search over `alphalab/knowledge/crypto_notes.md`, notes in our own words on the
  ideas of crypto and trading books. Your own books: put .txt, .md or .pdf files in `library/` (not in git) and run
  `.venv\Scripts\python scripts\add_books.py`, then start a new round.

The model itself is not trained or changed: this is knowledge added to its question.

The interface is a React app in `web/src`. `npm run dev` in `web` also starts the server and engine (page on port 5173). `alphalab/web.py` serves it, reads the database, and passes your clicks to the engine.
