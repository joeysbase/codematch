"""Download only public data. Run once, then reuse the local snapshot."""

import json, time, subprocess
from pathlib import Path

CONTESTS = [2000, 1985, 1999, 2037, 2044, 2065]
DATA = Path(__file__).resolve().parent / "data"


def download(dest, url):
    if dest.exists():
        return
    tmp = dest.with_suffix(".part")
    subprocess.run(
        [
            "curl",
            "--compressed",
            "--fail",
            "-sSL",
            "--retry",
            "2",
            "--max-time",
            "300",
            url,
            "-o",
            str(tmp),
        ],
        check=True,
    )
    if dest.suffix == ".json":
        assert json.loads(tmp.read_bytes())["status"] == "OK"
    tmp.replace(dest)
    time.sleep(3)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for c in CONTESTS:
        download(
            DATA / f"{c}.json",
            f"https://codeforces.com/api/contest.status?contestId={c}&from=1&count={30000 if c==2000 else 10000}",
        )
        print(c, flush=True)
