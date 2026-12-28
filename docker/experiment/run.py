"""Leave-one-demonstration-out comparison. Resumable: one json + npz per finished run."""

from data import Scenes
from policy import ACTPolicy
import argparse
import sys
import time
import json
import os
import torch
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--T", type=int)
ap.add_argument("--P", type=int)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--N", default="4,1,2")
ap.add_argument("--folds", default="1,2,3,4,5")
ap.add_argument("--arms", default="pre,scratch")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="/scratch/runs")
ap.add_argument("--max_hours", type=float, default=3.0)
g = ap.parse_args()
sys.argv = [
    "x"
] + "--ckpt_dir /tmp --policy_class ACT --task_name gather_balls --seed 0 --num_epochs 1".split()
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
ns = np.load("/opt/act/stats/gather_balls/norm_stats.npy", allow_pickle=True).item()
DEG = 57.29578


def policy(lr, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    p = ACTPolicy(
        dict(
            lr=lr,
            num_queries=20,
            kl_weight=10,
            hidden_dim=1024,
            dim_feedforward=6400,
            lr_backbone=1e-5,
            backbone="resnet18",
            enc_layers=4,
            dec_layers=7,
            nheads=8,
            camera_names=["top"],
            state_dim=8,
        )
    )
    d = p.model.transformer.decoder
    d.layers = d.layers[:1]
    d.num_layers = 1  # layers 2-7 do not affect the output (hs[0])
    keep = {id(x) for x in p.parameters()}
    gr = [
        {**{k: v for k, v in q.items() if k in ("lr",)}, "params": [x for x in q["params"] if id(x) in keep]}
        for q in p.optimizer.param_groups
    ]
    return p, torch.optim.AdamW(gr, lr=lr, weight_decay=1e-4, fused=True)


def train(p, opt, D, pool, steps, hist, seed):
    G = torch.Generator().manual_seed(seed)
    order = []
    p.train()
    for k in range(steps):
        if len(order) < g.bs:
            order = order + pool[torch.randperm(len(pool), generator=G)].tolist()
        b, order = order[: g.bs], order[g.bs :]
        im, q, a, pad = D.get(torch.tensor(b))
        with torch.autocast("cuda", torch.bfloat16):
            l = p(q, im, a, pad)
        l["loss"].backward()
        opt.step()
        opt.zero_grad()
        if k % 50 == 49:
            hist.append([k + 1] + [round(l[x].item(), 5) for x in ("loss", "l1", "kl")])


def predict(p, D, idx, mode="real"):
    p.eval()
    o = []
    G = torch.Generator().manual_seed(0)
    per = idx[torch.randperm(len(idx), generator=G)]
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for c in torch.arange(len(idx)).split(32):
            im, q, a, pad = D.get(idx[c])
            if mode == "shuffled":
                im = D.get(per[c])[0]
            if mode == "blank":
                im = torch.zeros_like(im)
            o.append(p(q, im).float() * D.as_ + D.am)
    p.train()
    return torch.cat(o).cpu().numpy()


def score(P, D, idx):
    i = idx.numpy()
    A = D.araw[i]
    m = ~D.p.cpu().numpy()[i]
    e = np.abs(P - A) * DEG
    ej = e.mean(2)
    return dict(
        chunk=float(np.mean([x[y].mean() for x, y in zip(ej, m)])),
        first=float(ej[:, 0].mean()),
        last=float(ej[m[:, -1], -1].mean()),
        l1norm=float(((np.abs(P - A) / D.as_.cpu().numpy()).mean(2) * m).mean()),
        joints=[float(np.mean([x[y][:, j].mean() for x, y in zip(e, m)])) for j in range(8)],
    )


D = Scenes("task1", [1, 2, 3, 4, 5], ns)
idx = {s: torch.from_numpy(np.where(D.scene == s)[0]) for s in range(1, 6)}
start = time.time()
W = None


def pretrained():
    f = f"{g.out}/pre_s{g.seed}.pt"
    if not os.path.exists(f):
        W = Scenes("task1-in-the-wild", [1, 2, 3, 4, 5], ns)
        p, o = policy(2e-5, g.seed)
        h = []
        t = time.time()
        train(p, o, W, torch.arange(len(W)), g.P, h, g.seed)
        r = {"hist": h, "seconds": time.time() - t, "heldout": {}}
        arr = {}
        for s in idx:
            P = predict(p, D, idx[s])
            r["heldout"][s] = score(P, D, idx[s])
            arr[f"h{s}"] = P
        np.savez_compressed(f"{g.out}/pre_s{g.seed}.npz", **arr)
        json.dump(r, open(f"{g.out}/pre_s{g.seed}.json", "w"))
        torch.save(p.state_dict(), f + ".tmp")
        os.rename(f + ".tmp", f)
        print(
            "PRE done %.0fs" % r["seconds"],
            {s: round(v["chunk"], 2) for s, v in r["heldout"].items()},
            flush=True,
        )
        del p, o, W
        torch.cuda.empty_cache()
    return f


def fin(p, name, rec, h, N, arm, at):
    P = predict(p, D, idx[h])
    r = dict(rec, at=at, real=score(P, D, idx[h]))
    a = {"real": P}
    for m in ("shuffled", "blank"):
        Q = predict(p, D, idx[h], m)
        r[m] = score(Q, D, idx[h])
        a[m] = Q
    tr = torch.cat([idx[s] for s in rec["train"]])[::4]
    r["train_err"] = score(predict(p, D, tr), D, tr)
    np.savez_compressed(f"{g.out}/{name}_{at}.npz", **a)
    return r


for N in map(int, g.N.split(",")):
    for h in map(int, g.folds.split(",")):
        for arm in g.arms.split(","):
            name = f"N{N}_h{h}_{arm}_s{g.seed}"
            f = f"{g.out}/{name}.json"
            if os.path.exists(f):
                continue
            if time.time() - start > g.max_hours * 3600:
                print("TIME LIMIT before", name)
                sys.exit(3)
            tr = [(h - 1 + k) % 5 + 1 for k in range(1, N + 1)]
            pool = torch.cat([idx[s] for s in tr])
            seed = 1000 * g.seed + 10 * h + N
            ck = pretrained() if arm == "pre" else None
            p, o = policy(1e-5, seed)
            if ck:
                p.load_state_dict(torch.load(ck, map_location="cuda"))
            hist = []
            t = time.time()
            rec = dict(N=N, h=h, arm=arm, train=tr, T=g.T, P=g.P, bs=g.bs, seed=seed)
            out = {}
            curve = []
            for c in range(4):
                train(p, o, D, pool, g.T // 4, hist, seed + 7 * c)
                curve.append(score(predict(p, D, idx[h]), D, idx[h])["chunk"])
            out["T"] = fin(p, name, rec, h, N, arm, "T")
            if arm == "scratch":
                train(p, o, D, pool, g.P, hist, seed + 99)
                out["TP"] = fin(p, name, rec, h, N, arm, "TP")
            out["hist"] = hist
            out["curve"] = curve
            out["seconds"] = time.time() - t
            out["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
            json.dump(out, open(f + ".tmp", "w"))
            os.rename(f + ".tmp", f)
            del p, o
            torch.cuda.empty_cache()
            print(
                time.strftime("%T"),
                name,
                "%.0fs" % out["seconds"],
                "chunk",
                [round(x, 2) for x in curve],
                "TP",
                round(out["TP"]["real"]["chunk"], 2) if arm == "scratch" else "-",
                "train",
                round(out["T"]["train_err"]["chunk"], 2),
                flush=True,
            )
print("ALL RUNS DONE")
