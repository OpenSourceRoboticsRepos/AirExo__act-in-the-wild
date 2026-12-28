"""Post hoc check: joints, posture offset and motion."""

import numpy as np
from data import Scenes

ns = np.load("/opt/act/stats/gather_balls/norm_stats.npy", allow_pickle=True).item()
D = Scenes("task1", [1, 2, 3, 4, 5], ns, device="cpu")
R = "/scratch/runs/"
pre = np.load(R + "pre_s0.npz")
np.set_printoptions(precision=2, suppress=True, linewidth=160)
no4 = [0, 1, 2, 4, 5, 6]
for N in (4, 1):
    T = {}
    for a in ("scratch_s0_TP", "scratch_s0_T", "pre_s0_T", "wild-only", "hold"):
        rows = []
        for h in range(1, 6):
            i = np.where(D.scene == h)[0]
            A = np.degrees(D.araw[i])
            m = ~D.p.numpy()[i]
            P = np.degrees(
                pre[f"h{h}"]
                if a == "wild-only"
                else (
                    np.repeat(D.qraw[i][:, None], 20, 1)
                    if a == "hold"
                    else np.load(f"{R}N{N}_h{h}_{a}.npz")["real"]
                )
            )
            E = P - A
            w = (m / m.sum(1, keepdims=True) / len(i))[..., None]  # same weights as the metric

            def av(x):
                return (np.abs(x) * w).sum((0, 1))

            off = (E * w).sum((0, 1))
            j = av(E)
            r = [
                j.mean(),
                j[no4].mean(),
                j[[3, 7]].mean(),
                np.abs(off).mean(),
                av(E - off).mean(),
                av((P - P[:, :1]) - (A - A[:, :1])).mean(),
            ]
            rows.append(r + list(j))
        T[a] = np.array(rows)
        print(
            N,
            f"{a:14s}",
            "all %.2f | no joint4 %.2f | joint4 %.2f | |offset| %.2f | offset removed %.2f | motion %.2f"
            % tuple(T[a].mean(0)[:6]),
            "joints",
            T[a].mean(0)[6:],
        )
    d = T["scratch_s0_TP"] - T["pre_s0_T"]
    print(
        "TP-wild per fold: all",
        d[:, 0],
        "no4",
        d[:, 1],
        "j4",
        d[:, 2],
        "offset removed",
        d[:, 4],
        "motion",
        d[:, 5],
    )
