"""Reverse the perturbation to check whether a forward fall becomes more likely."""

from concurrent.futures import ProcessPoolExecutor
import importlib, json

ae = importlib.import_module("adaptive-eval")
a = ae.a


def init():
    ae.init("new")
    a.key = 87110


def compare(i):
    snapshot = a.snapshot(i)
    a.samples[i] = (*snapshot[:-2], -snapshot[-2], -snapshot[-1])
    return [ae.run((i, k, "balance")) for k in ["baseline", "fixed", "adaptive"]]


if __name__ == "__main__":
    with (
        ProcessPoolExecutor(6, initializer=init) as pool,
        (ae.REPORT / "forward.jsonl").open("x") as f,
    ):
        for rows in pool.map(compare, range(120)):
            for row in rows:
                print(json.dumps(row), file=f, flush=True)
