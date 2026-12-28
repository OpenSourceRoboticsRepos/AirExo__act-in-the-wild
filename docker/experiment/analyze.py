"""Table of results from /scratch/runs."""

import json
import os
import itertools
import numpy as np

R = "/scratch/runs/"
B = json.load(open(R + "baselines.json"))
pre = json.load(open(R + "pre_s0.json"))


def signflip(d):
    d = np.array(d)
    m = abs(d.mean())
    return np.mean([abs((d * s).mean()) >= m - 1e-12 for s in itertools.product((1, -1), repeat=len(d))])


tot = pre["seconds"]
for N in (4, 1):
    J = {
        (h, a): json.load(open(f"{R}N{N}_h{h}_{a}_s0.json"))
        for h in range(1, 6)
        for a in ("pre", "scratch")
        if os.path.exists(f"{R}N{N}_h{h}_{a}_s0.json")
    }
    H = [h for h in range(1, 6) if (h, "pre") in J and (h, "scratch") in J]
    tot += sum(j["seconds"] for j in J.values())
    if not H:
        continue
    print(f"\n== N={N}, held-out demos {H}")
    A = {
        "scratch-T": [J[h, "scratch"]["T"] for h in H],
        "scratch-TP": [J[h, "scratch"]["TP"] for h in H],
        "wild": [J[h, "pre"]["T"] for h in H],
    }
    for m in ("chunk", "first", "last", "l1norm"):
        X = {a: [r["real"][m] for r in v] for a, v in A.items()}
        X["wild-only"] = [pre["heldout"][str(h)][m] for h in H]
        for b in B["N4_h1"]:
            X[b] = [B[f"N{N}_h{h}"][b][m] for h in H]
        print(m)
        [print(f"   {k:20s} mean {np.mean(v):.3f}  " + " ".join(f"{x:.3f}" for x in v)) for k, v in X.items()]
        for c in ("scratch-TP", "scratch-T"):
            d = np.array(X[c]) - np.array(X["wild"])
            print(
                f"   {c} minus wild: {d.mean():+.3f} better in {(d>0).sum()}/{len(d)} p={signflip(d):.3f}",
                d.round(3),
            )
    print("image test (chunk): real / shuffled / blank")
    for a, v in A.items():
        print(
            "  ",
            a,
            *[f"{np.mean([r[k]['chunk'] for r in v]):.3f}" for k in ("real", "shuffled", "blank")],
            "shuffled worse in",
            sum(r["shuffled"]["chunk"] > r["real"]["chunk"] for r in v),
            "train err",
            round(np.mean([r["train_err"]["chunk"] for r in v]), 2),
        )
    for a in ("scratch", "pre"):
        print("   curve", a, np.mean([J[h, a]["curve"] for h in H], 0).round(2))
    print(
        "   joints wild",
        np.mean([r["real"]["joints"] for r in A["wild"]], 0).round(2),
        "TP",
        np.mean([r["real"]["joints"] for r in A["scratch-TP"]], 0).round(2),
    )
print("sum of run seconds (wall, pauses included)", round(tot))
