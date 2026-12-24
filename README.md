# AlphaLab

Paper-trading research lab. **Virtual money only: public market data, no exchange API keys,
no accounts, no real orders.** Active market: crypto (Binance public data). NSE: paused.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest                          # run tests
cd web; npm install; npm run build; cd ..               # build the interface (needs Node.js; again after changing web/src)

# crypto (active): two terminals. Closing the browser or the panel never stops trading.
.venv\Scripts\python -m alphalab.engine                 # 1. trading engine (includes the data collector)
.venv\Scripts\python -m alphalab.web                    # 2. control panel: opens http://127.0.0.1:8600 (this machine only)

# without the panel
.venv\Scripts\python -m alphalab.engine --new-session 1h   # start a session (Human + baselines + random agents)
.venv\Scripts\python -m alphalab.collect                # data collector only, runs until Ctrl+C
.venv\Scripts\python -m alphalab.collect --seconds 60   # short live check
.venv\Scripts\python -m alphalab.collect --report       # what is stored

# NSE (paused)
.venv\Scripts\python scripts\nse_update_data.py
```

Settings live in `config.yaml` (don't edit it during a session: the engine refuses to continue one with changed
rules). Restart the engine and panel after changing code or settings. Data goes to `data/` (not in git). Times are stored in UTC and shown in IST.

To try things without touching the real database, set another one in both terminals first:
`$env:ALPHALAB_DB = "data/smoke.db"`.

The interface is a React app in `web/src`. `alphalab/web.py` serves it, reads the database, and passes your clicks to the engine.
