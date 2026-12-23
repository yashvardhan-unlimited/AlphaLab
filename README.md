# AlphaLab

Paper-trading research lab for NSE stocks. **Virtual money only: no real orders, no broker trading credentials.**

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest                 # run tests
.venv\Scripts\python scripts\update_data.py     # download data + quality report (run daily)
```

Settings live in `config.yaml`. Data goes to `data/alphalab.db` (not in git).
