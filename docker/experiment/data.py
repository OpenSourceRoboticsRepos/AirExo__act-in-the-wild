"""In-memory version of the authors' loaders (checked against them in convert.py). Reads /scratch/conv."""

import numpy as np
import torch

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


def follow(ts, i, h, tps):
    r = []
    last = ts[i]
    i += 1
    while i < len(ts) and h > 0:
        if ts[i] - last >= tps * 1000:
            r.append(i)
            last = ts[i]
            h -= 1
        i += 1
    return r


class Scenes:
    def __init__(s, name, scenes, ns, freq=10, horizon=20, device="cuda"):
        assert name.startswith("task1") or name.startswith("task2")
        s.itw = "wild" in name
        two = name.startswith("task2")
        s.dev = device
        imgs = []
        P = []
        s.scene = []
        s.t = []
        s.fut = []
        s.raw = []
        s.qraw = []
        s.araw = []
        s.frame = []
        base = 0
        om, os = [torch.as_tensor(ns["obs/robot_state_reduced"][k]).double() for k in ("mean", "std")]
        am, as_ = [torch.as_tensor(ns["action/robot_reduced"][k]).double() for k in ("mean", "std")]
        s.am, s.as_ = am.float().to(device), as_.float().to(device)
        for sc in scenes:
            z = np.load(f"/scratch/conv/{name}_scene{sc}.npz")
            ts = z["ts"].tolist()
            l, r = z["left"], z["right"]
            if two:
                g = (255 - (l[:, 7] if s.itw else z["grip"])) / 255.0 * 0.85
                st = np.concatenate([l[:, :7], g[:, None], r[:, :4]], 1)
                th = 0.1 if s.itw else 0.03
            else:
                st = np.concatenate([l[:, :4], r[:, :4]], 1)
            im = [z["image"]] + ([z["image_up"]] if two else [])
            imgs.append(torch.from_numpy(np.stack(im, 1)))
            for i in range(len(ts)):
                if ts[-1] - ts[i] < 1000 / freq:
                    break
                f = follow(ts, i, horizon, 1 / freq)
                a = st[f].copy()
                if two:
                    w = np.r_[st[i, 7], st[f, 7]]
                    dw = np.diff(w)
                    a[:, 7] = np.where(np.abs(dw) < th, 0, np.sign(dw))
                n = len(f)
                pad = np.repeat(a[-1:], horizon - n, 0)
                if two:
                    pad[:, 7] = 0
                a = np.concatenate([a, pad])
                s.qraw.append(st[i])
                s.araw.append(a)
                P.append(np.arange(horizon) >= n)
                s.scene.append(sc)
                s.t.append((ts[i] - ts[0]) / 1e3)
                s.frame.append(base + i)
            base += len(ts)
        s.img = torch.cat(imgs).to(device)
        s.qraw = np.array(s.qraw)
        s.araw = np.array(s.araw)
        s.q = ((torch.from_numpy(s.qraw).float() - om) / os).float().to(device)
        s.a = ((torch.from_numpy(s.araw).float() - am) / as_).float().to(device)
        s.p = torch.from_numpy(np.array(P)).to(device)
        s.frame = torch.tensor(s.frame).to(device)
        s.scene = np.array(s.scene)
        s.t = np.array(s.t)
        s.flip = s.itw and not two

    def __len__(s):
        return len(s.q)

    def get(s, i):
        i = i.to(s.dev)
        x = s.img[s.frame[i]].float() / 255
        if s.flip:
            x = x.flip(-1, -2)
        return (x - MEAN.to(s.dev)) / STD.to(s.dev), s.q[i], s.a[i], s.p[i]
