"""Replay Reader KD E1 scenario summaries with the Python standard library."""
import csv
from pathlib import Path
from collections import Counter
from random import Random

root = Path(__file__).resolve().parent / "results"


def rows(name):
    with (root / name).open(newline="") as stream:
        yield from csv.DictReader(stream)


def main():
    flags = {(r["case"], r["method"]): r for r in rows("fc100.csv")
             if r["arm"] == "Reader" and r["phase"] == "C"}
    data = list(rows("reader_transitions.csv"))
    methods = ("PLAN", "REENCODE")
    cases = sorted({r["case"] for r in data}, key=int)
    by = {(r["case"], r["method"]): r for r in data}
    assert len(cases) == 100 and len(by) == len(data) == 200
    for c in cases:
        a, b = [flags[c, m]["available"] for m in methods]
        matched = sum(x == y == "1" for x, y in zip(a, b))
        assert len({by[c, m]["subset"] for m in methods}) == 1
        assert all(int(by[c, m]["matched"]) == matched for m in methods)
    for subset in ("24", "76", "100"):
        ids = [c for c in cases if subset == "100" or by[c, "PLAN"]["subset"] == subset]
        assert len(ids) == int(subset)
        paired = []
        for m in methods:
            totals, correct = Counter(), Counter()
            scores = []
            for c in ids:
                r, f = by[c, m], flags[c, m]
                t, s = r["transition"], f["semantic"]
                assert set(t) <= set("PVR") and len(t) == len(s) == 10
                assert all((k == "R") == (prev == "0") for k, prev in zip(t[1:], s))
                totals.update(t)
                correct.update(k for k, v in zip(t, s) if v == "1")
                for k in ("matched", "input_sum", "peak_sum"):
                    totals[k] += int(r[k])
                scores.append([int(f["available"] == "1"*10), s.count("1") / 10,
                               r["gold_init"].count("1") / 10, r["gold_previous"].count("1") / 10,
                               int(r["gold_previous"][1])])
            paired.append(scores)
            print(subset, m, "TCR%, semantic%, gold init%, gold previous%, gold previous D2%",
                  [round(100*sum(x)/len(ids), 2) for x in zip(*scores)])
            print({k: (correct[k], totals[k]) for k in "PVR"}, "matched", totals["matched"],
                  "mean input/peak", [round(totals[k]/totals["matched"], 2) for k in ("input_sum", "peak_sum")],
                  "max peak", max(int(by[c, m]["peak_max"]) for c in ids))
        rng = Random(1226)
        diff = [[x-y for x, y in zip(a, b)] for a, b in zip(*paired)]
        draws = [tuple(100*sum(z)/len(ids) for z in zip(*rng.choices(diff, k=len(ids)))) for _ in range(10000)]
        print("KV minus Reencode, paired scenario bootstrap 95% intervals (pp)",
              [[round(sorted(col)[i], 2) for i in (249, 9749)] for col in zip(*draws)])


if __name__ == "__main__":
    main()
