import json
import torch
from fetch import DATA

torch.set_num_threads(1)
OUT = DATA.parent / "results"
OUT.mkdir(exist_ok=True)


def save(name, report):
    (OUT / (name + ".json")).write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)
