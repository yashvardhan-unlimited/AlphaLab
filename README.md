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

# NSE (paused)
.venv\Scripts\python scripts\nse_update_data.py
```

Trading runs until you stop it. While the computer sleeps or is off nothing trades; it continues afterwards. **Reset
money** in the panel puts everyone back to the original amount; earlier results stay in History.

Settings live in `config.yaml`. After changing one: `--stop`, then `--reset`, because a round can't continue with
different rules. After changing code: `--stop`, then start the panel again. Data goes to `data/` (not in git). Times are stored in UTC and shown in IST.

To try things without touching the real database, set another one in the terminal first:
`$env:ALPHALAB_DB = "data/smoke.db"`.

The interface is a React app in `web/src`. `npm run dev` in `web` also starts the server and engine (page on port 5173). `alphalab/web.py` serves it, reads the database, and passes your clicks to the engine.
