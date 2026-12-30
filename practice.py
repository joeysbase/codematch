"""Try a hypothetical learner profile. No handle or network required."""

import argparse, json
import torch
from codematch import Joint, examples
from storage import OUT

MODEL = OUT / "practice.json"


def export(net, keys, problems):
    obj = {
        "state": {k: v.tolist() for k, v in net.state_dict().items()},
        "catalog": [
            [c, i, problems[c, i]["rating"], problems[c, i]["tags"]] for c, i in keys
        ],
    }
    MODEL.write_text(json.dumps(obj, separators=(",", ":")) + "\n")


def suggest(attempts, target=0.65):
    obj = json.loads(MODEL.read_text())
    catalog = {(c, i): dict(rating=r, tags=t) for c, i, r, t in obj["catalog"]}
    lookup = {str(c) + i: (c, i) for c, i in catalog}
    events = []
    for i, item in enumerate(attempts):
        if item[-1:] not in ("+", "-") or item[:-1] not in lookup:
            raise ValueError(
                "Expected a problem like 2000A+ (accepted) or 2000B- (failed)"
            )
        events.append((i, i, lookup[item[:-1]], item.endswith("+")))
    remain = [key for key in catalog if key not in {e[2] for e in events}]
    if not events or len(remain) < 5:
        raise ValueError("Provide history and leave at least five unseen problems.")
    # Append a dummy outcome solely to request features before that event.
    events.append((len(events), 0, remain[0], False))
    splits, keys, _ = examples(catalog, {"demo": events})
    x, m, *_ = next(s for s in splits if len(s))
    net = Joint(len(keys))
    net.load_state_dict({k: torch.tensor(v) for k, v in obj["state"].items()})
    with torch.no_grad():
        score, logits = net(x[-1:], m[-1:])
        probability = logits[0].sigmoid()
        ids = (score[0] - 3 * (probability - target).abs()).topk(5).indices
        return [(keys[j], float(probability[j]), catalog[keys[j]]) for j in ids]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("attempts", nargs="+")
    p.add_argument("--target", type=float, default=0.65)
    args = p.parse_args()
    for (contest, letter), prob, meta in suggest(args.attempts, args.target):
        print(
            f"https://codeforces.com/problemset/problem/{contest}/{letter}   {prob:.0%} predicted acceptance   {meta['rating']}   {', '.join(meta['tags'])}"
        )
