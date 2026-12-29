# Does Nothing Ever Happen? Longshots, Deadlines and Inertia on Kalshi

**Note**: Private Repo with Kalshi data and CSVs available upon request.

Python code for a study of 6,000 settled markets on Kalshi, a prediction market exchange.

"Nothing ever happens" is the idea that betting 'No' on prediction markets pays off because traders overestimate the chance that something will happen. 'No' does win most of the time, but that alone doesn't show 'Yes' is overpriced. This code tests three explanations:

- **Longshot bias:** do cheap 'Yes' contracts win less often than their prices imply, and does buying 'No' on them make money after the spread and fees?
- **A deadline premium:** are "will X happen by this date" markets more overpriced than other markets at the same price?
- **Inertia:** do 'Yes' prices fall too slowly while nothing happens, or do daily price moves carry on in the same direction?

This repository has the code only. It does not include Kalshi data, results or the paper. (Kalshi ToS)

## How it works

- **Sampling.** The code streams the full list of settled markets from disk, keeps the ones that were actually traded, caps each series at 25 markets and draws a random sample.
- **Avoiding look-ahead bias.** Markets that resolve 'Yes' can close early, so measuring prices back from the actual close would use information traders didn't have. The code estimates each market's original deadline, then checks it against related markets in the same event.
- **Standard errors.** Markets in the same event are related, so standard errors are clustered by event.
- **Robustness.** Separate scripts test other closing-time rules, bid-ask spreads, noise in the recorded prices and subsamples.

## Scripts

| Script | What it does |
| --- | --- |
| `01_pull_kalshi.py` | Downloads the market listings, samples 6,000 markets and downloads their price histories |
| `02_rescore_kalshi.py` | Measures prices before the estimated scheduled close (or the actual close, with `--anchor actual`) |
| `03_diagnose_kalshi.py` | Compares closing-time and spread rules, and shows which markets each one drops |
| `04_check_deadlines.py` | Checks the estimated deadlines against related markets and reruns the main results |
| `05_inertia.py` | Tests whether prices fall too slowly or keep moving in one direction |
| `06_robustness.py` | Checks price noise, inertia at similar prices and the longshot gap in subsamples |
| `07_spread_check.py` | Splits the main results by bid-ask spread |

The scripts also print results for a keyword-based "drama" flag. It had too many false matches to rely on.

## Running it

You need Python 3 and the packages in `requirements.txt`. The scripts use Kalshi's public market data endpoints without an API key. Check Kalshi's current API and data terms before downloading or sharing anything.

```
pip install -r requirements.txt

python scripts/01_pull_kalshi.py
python scripts/02_rescore_kalshi.py
python scripts/02_rescore_kalshi.py --anchor actual
python scripts/03_diagnose_kalshi.py
python scripts/04_check_deadlines.py
python scripts/05_inertia.py
python scripts/06_robustness.py
python scripts/07_spread_check.py
```

Run every command from the same folder, because the scripts read and write `data/kalshi/` inside it. Keep the scripts together with their names unchanged, since they load each other by file name.

The first full run of script 01 takes hours and about 8 GB of disk space. Downloads are cached, so a restart reuses the parts that finished. For a quick test, use `--max-pages 5 --sample 300` in a separate folder. A new download will not reproduce the original sample exactly, because Kalshi keeps adding settled markets.

This project is not affiliated with or endorsed by Kalshi.
