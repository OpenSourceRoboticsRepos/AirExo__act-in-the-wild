"""Baselines without training, scored like the networks."""

from data import Scenes
import json
import torch
import numpy as np
import torchvision

ns = np.load("/opt/act/stats/gather_balls/norm_stats.npy", allow_pickle=True).item()
DEG = 57.29578
D = Scenes("task1", [1, 2, 3, 4, 5], ns)
W = Scenes("task1-in-the-wild", [1, 2, 3, 4, 5], ns)
net = torchvision.models.resnet18(weights="IMAGENET1K_V1").cuda().eval()
net.fc = torch.nn.Identity()


def feats(D):
    with torch.no_grad():
        return torch.cat([net(D.get(i)[0][:, 0]) for i in torch.arange(len(D)).split(64)])


FD = feats(D)
sd = D.as_.cpu().numpy()
mD = ~D.p.cpu().numpy()


def score(P, i):
    e = np.abs(P - D.araw[i]) * DEG
    m = mD[i]
    ej = e.mean(2)
    return dict(
        chunk=float(np.mean([x[y].mean() for x, y in zip(ej, m)])),
        first=float(ej[:, 0].mean()),
        last=float(ej[m[:, -1], -1].mean()),
        l1norm=float(((e / DEG / sd).mean(2) * m).mean()),
    )


def nn(q, bank):
    return np.array([np.argmin((((bank - x) / sd) ** 2).sum(1)) for x in q])


R = {}
for N in (1, 2, 4):
    for h in range(1, 6):
        tr = [(h - 1 + k) % 5 + 1 for k in range(1, N + 1)]
        i = np.where(D.scene == h)[0]
        j = np.where(np.isin(D.scene, tr))[0]
        q = D.qraw[i]
        r = {}
        r["hold"] = score(np.repeat(q[:, None], 20, 1), i)
        # mean training trajectory by elapsed time; the last value is held after the end
        step = 0.1478
        T = D.t[i][:, None] + step * np.arange(1, 21)[None]
        P = np.zeros_like(D.araw[i])
        for s in tr:
            z = np.where(D.scene == s)[0]
            for k in range(8):
                P[..., k] += np.interp(T, D.t[z], D.qraw[z, k]) / N
        r["time_mean"] = score(P, i)
        k = nn(q, D.qraw[j])
        r["nn_joint"] = score(D.araw[j][k], i)
        r["nn_joint_delta"] = score(q[:, None] + D.araw[j][k] - D.qraw[j][k][:, None], i)
        bq = np.concatenate([D.qraw[j], W.qraw])
        ba = np.concatenate([D.araw[j], W.araw])
        k = nn(q, bq)
        r["nn_joint_plus_wild"] = score(ba[k], i)
        d = torch.cdist(FD[i], FD[j])
        v, k = d.topk(20, largest=False)
        w = torch.softmax(-v, 1).cpu().numpy()
        r["vinn_image_k20"] = score((D.araw[j][k.cpu().numpy()] * w[:, :, None, None]).sum(1), i)
        R[f"N{N}_h{h}"] = r
json.dump(R, open("/scratch/runs/baselines.json", "w"))
for N in (1, 2, 4):
    print(
        "N",
        N,
        {
            b: [
                round(np.mean([R[f"N{N}_h{h}"][b][m] for h in range(1, 6)]), 2)
                for m in ("chunk", "first", "last")
            ]
            for b in r
        },
    )
