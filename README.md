# AlphaLab

Paper-trading research lab. **Virtual money only: public market data, no exchange API keys,
no accounts, no real orders.** Active market: crypto (Binance public data). NSE: paused.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest                          # run tests

# crypto (active)
.venv\Scripts\python -m alphalab.engine                 # trading engine (includes the data collector)
.venv\Scripts\python -m alphalab.engine --new-session 1h   # start a session (Human + baselines + random agents)
.venv\Scripts\python -m alphalab.collect                # data collector only, runs until Ctrl+C
.venv\Scripts\python -m alphalab.collect --seconds 60   # short live check
.venv\Scripts\python -m alphalab.collect --report       # what is stored

# NSE (paused)
.venv\Scripts\python scripts\nse_update_data.py
```

Settings live in `config.yaml`. Data goes to `data/` (not in git). Times are stored in UTC and shown in IST.
