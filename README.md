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

AI agents decide every 15 minutes, one request at a time. If another model is loaded on the shared GPU, or there is no valid answer, they hold.

The interface is a React app in `web/src`. `npm run dev` in `web` also starts the server and engine (page on port 5173). `alphalab/web.py` serves it, reads the database, and passes your clicks to the engine.
