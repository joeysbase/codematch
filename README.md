# CodeMatch

The [Codeforces API](https://codeforces.com/apiHelp) provided 80,000 recent submissions sampled across contests 1985, 1999, 2000, 2037, 2044 and 2065. Filtering out teams, missing or pending verdicts, and unrated tasks left 79,630 submissions across 50 problems and 24 tags. A deterministic split by handle prevents overlap between 7,752 training and 2,056 test programmers. The API returns a moving window, so downloads on a different date will change the results. Snapshot fingerprints are in results/codematch.json. No handles or raw submissions are bundled.

A shared MLP has separate task-choice and acceptance heads. Only earlier submissions update tag success counts, attempt counts and solved flags. Evaluate a user's first observed attempt at an unseen task with at least one prior submission and at least five candidates. Treat ties in time conservatively by skipping the later query. The candidate set includes all 50 problems minus observed attempts. The data is a sample of public attempts rather than complete student histories.

Across 5,123 queries, mean user Hit@5 was 35.83% for popularity, 52.26% for next contest index backed by popularity, and 66.16% for the learned ranker. The CLI uses the last seed's parameters and reranks by subtracting three times the absolute distance from a target acceptance probability. At a target of 65%, mean practice-mode Hit@5 was 66.36%. Measuring skill gains would require a separate study.

## Run locally

Use Python 3.13, a CPU and curl. Run these commands from the repository root on macOS or Linux. The tests work offline.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python practice.py 2000A+ 2000B+ 2000C- --target 0.65
```

The CLI uses the bundled seed-91 model. Enter problems in chronological order with + for acceptance and - for failure. It returns five unseen problems. Change --target to adjust the desired difficulty.

## Retrain on the latest public sample

```sh
python fetch.py
python codematch.py
```

The API returns a moving window. Retraining replaces the saved metrics and CLI weights. The raw responses remain local under data/.
