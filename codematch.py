"""Programming practice recommendations from observed submission trajectories."""

from collections import defaultdict
import hashlib, json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from fetch import DATA, CONTESTS
from storage import save


def load():
    attempts = defaultdict(list)
    problems = {}
    manifest = {}
    for cid in CONTESTS:
        path = DATA / f"{cid}.json"
        raw = path.read_bytes()
        manifest[str(cid)] = hashlib.sha256(raw).hexdigest()
        for r in json.loads(raw)["result"]:
            members = r["author"]["members"]
            problem = r["problem"]
            if len(members) != 1 or not r.get("verdict") or r["verdict"] == "TESTING":
                continue
            k = (cid, problem["index"])
            if "rating" not in problem:
                continue
            problems[k] = problem
            attempts[members[0]["handle"]].append(
                (r["creationTimeSeconds"], r["id"], k, r["verdict"] == "OK")
            )
    return problems, attempts, manifest


def examples(problems, attempts):
    keys = sorted(problems)
    ix = {k: i for i, k in enumerate(keys)}
    tags = sorted(set(t for p in problems.values() for t in p["tags"]))
    skill = np.array(
        [[t in problems[k]["tags"] for t in tags] for k in keys], dtype=np.float32
    )
    unit = skill / skill.sum(1, keepdims=True).clip(min=1)
    difficulty = np.array([problems[k]["rating"] / 1000 for k in keys])
    contest = np.array([k[0] for k in keys])
    order = np.arange(len(keys))
    # Partition learners before feature generation. An entire account is held out.
    splits = [[], []]
    for uid, handle in enumerate(sorted(attempts)):
        split = int(hashlib.sha256(handle.encode()).digest()[0] < 51)
        seen = np.zeros(len(keys), dtype=bool)
        solved = seen.copy()
        prior = np.zeros(len(tags))
        success = prior.copy()
        last = None
        last_time = -1
        for stamp, _, k, ok in sorted(attempts[handle]):
            i = ix[k]
            if (
                last is not None
                and not seen[i]
                and stamp > last_time
                and (~seen).sum() >= 5
            ):
                gap = difficulty - difficulty[last]
                strength = (success + 1) / (prior + 2)
                profile = unit @ strength
                readiness = (solved.sum() + 1) / (seen.sum() + 2)
                same = contest == contest[last]
                x = np.column_stack(
                    [
                        difficulty,
                        gap,
                        np.abs(gap),
                        same,
                        same & (order == last + 1),
                        same & (order == last - 1),
                        unit @ skill[last],
                        profile,
                        unit @ np.log1p(prior),
                        np.full(len(keys), readiness),
                        readiness - difficulty,
                        np.full(len(keys), solved[last]),
                        np.full(len(keys), np.log1p(seen.sum())),
                    ]
                )
                splits[split].append((x.astype("f"), seen.copy(), i, ok, uid))
            seen[i] = True
            solved[i] |= ok
            prior += skill[i]
            success += skill[i] * ok
            last = i
            last_time = stamp
    return (
        [[torch.tensor(np.stack(col)) for col in zip(*s)] for s in splits],
        keys,
        tags,
    )


class Joint(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(13, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 2)
        )
        self.bias = nn.Parameter(torch.zeros(n, 2))

    def forward(self, x, mask):
        rank, solve = (self.network(x) + self.bias).unbind(-1)
        return rank.masked_fill(mask, -torch.inf), solve


def ranking(scores, y, uid):
    rank = (
        scores.argsort(dim=1, descending=True, stable=True) == y[:, None]
    ).int().argmax(1) + 1
    _, idx, counts = np.unique(uid, return_inverse=True, return_counts=True)

    def avg(z):
        return float((np.bincount(idx, weights=z.numpy()) / counts).mean())

    return {
        "Hit@5": avg((rank <= 5).float()),
        "MRR": avg(1 / rank),
        "NDCG@5": avg((rank <= 5) / torch.log2(rank + 1.0)),
    }


def main():
    p, a, manifest = load()
    (train, test), keys, tags = examples(p, a)
    x, m, y, ok, u = train
    tx, tm, ty, tok, tu = test
    n = len(keys)
    freq = y.bincount(minlength=n).float()
    rates = (y[ok].bincount(minlength=n) + 1) / (freq + 2)
    base = freq.log1p().expand(len(ty), -1)
    report = dict(
        snapshot=manifest,
        submissions=sum(map(len, a.values())),
        problems=n,
        tags=len(tags),
        train_queries=len(y),
        test_queries=len(ty),
        train_users=len(u.unique()),
        test_users=len(tu.unique()),
        mean_candidates=float((~tm).sum(1).float().mean()),
        popularity=ranking(base.masked_fill(tm, -torch.inf), ty, tu),
        next_index=ranking(
            (base + 20 * tx[:, :, 4]).masked_fill(tm, -torch.inf), ty, tu
        ),
        problem_brier=float(((rates[ty] - tok.float()) ** 2).mean()),
        runs=[],
    )
    for seed in [7, 42, 91]:
        torch.manual_seed(seed)
        net = Joint(n)
        opt = torch.optim.AdamW(net.parameters(), lr=0.008)
        for epoch in range(8):
            for ids in torch.randperm(len(y)).split(256):
                rank, logits = net(x[ids], m[ids])
                solve = logits.gather(1, y[ids, None]).flatten()
                loss = F.cross_entropy(
                    rank, y[ids]
                ) + F.binary_cross_entropy_with_logits(solve, ok[ids].float())
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            rank, logits = net(tx, tm)
            prob = logits.sigmoid()
            selected = prob.gather(1, ty[:, None]).flatten()
            # Discovery vs. practice mode: prefer tasks near 65% solve probability.
            practice = rank - 3 * (prob - 0.65).abs()
            report["runs"].append(
                dict(
                    seed=seed,
                    next=ranking(rank, ty, tu),
                    practice=ranking(practice, ty, tu),
                    brier=float(((selected - tok.float()) ** 2).mean()),
                )
            )
    from practice import export

    export(net, keys, p)
    save("codematch", report)


if __name__ == "__main__":
    main()
