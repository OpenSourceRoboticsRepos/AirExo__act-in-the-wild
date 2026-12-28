"""Unpacked frames -> small arrays; compares 31 samples with the authors loader."""

from data import Scenes
from wholearm import WholeArmDataset, WholeArmITWDataset, sample_timestamps
import sys
import os
import json
import glob
import random
import numpy as np
import torch
import torchvision.transforms as T

name = sys.argv[1]
itw = "wild" in name
task2 = name.startswith("task2")
src = f"/scratch/raw/{name}"
rs = T.Compose([T.ToTensor(), T.Resize((480, 640))])
out = {}
for sc in sorted(os.listdir(src)):
    meta = json.load(open(f"{src}/{sc}/meta.json"))
    files = len(glob.glob(f"{src}/{sc}/*.npy"))
    ts = sample_timestamps(meta["timestamps"], meta["start_time"], meta["stop_time"])
    L = []
    R = []
    I = []
    U = []
    G = []
    EL = []
    ER = []
    for t in ts:
        d = np.load(f"{src}/{sc}/{t}.npy", allow_pickle=True).item()
        L.append(d["robot_left"][:8])
        R.append(d["robot_right"][:8])
        if "gripper_left" in d:
            G.append(d["gripper_left"][0])
        if "encoder_left" in d:
            EL.append(d["encoder_left"])
            ER.append(d["encoder_right"])

        def q(x):
            return (rs(x) * 255).round().clamp(0, 255).byte().numpy()

        I.append(q(d["image"]))
        if task2:
            U.append(q(d["image_up"]))
    a = dict(ts=np.array(ts), left=np.array(L), right=np.array(R), image=np.stack(I))
    if U:
        a["image_up"] = np.stack(U)
    if G:
        a["grip"] = np.array(G)
    if EL:
        a["encl"] = np.array(EL)
        a["encr"] = np.array(ER)
    np.savez(f"/scratch/conv/{name}_{sc}.npz", **a)
    dt = np.diff(ts)
    print(
        name,
        sc,
        "files",
        files,
        "meta ts",
        len(meta["timestamps"]),
        "used",
        len(ts),
        "dur %.1fs" % ((ts[-1] - ts[0]) / 1e3),
        "dt med",
        np.median(dt),
        "max",
        dt.max(),
        "keys",
        sorted(d.keys()) if sc == "scene1" else "",
        flush=True,
    )
    for s, x in (("L", a["left"]), ("R", a["right"])):
        print(
            "   ",
            s,
            "min",
            x[:, :8].min(0).round(2),
            "max",
            x[:, :8].max(0).round(2),
            "start",
            x[0, :4].round(2),
        )
# equality with the authors' loader on random samples

tn = "grasp_from_the_curtained_shelf" if task2 else "gather_balls"
ns = np.load(f"/opt/act/stats/{tn}/norm_stats.npy", allow_pickle=True).item()
cls = WholeArmITWDataset if itw else WholeArmDataset
f = 5 if task2 else 10
ds = cls(
    src,
    tn,
    split="train",
    freq=f,
    action_horizon=20,
    obs_image_size=(480, 640),
    norm_stats=ns,
    scene_filter=lambda s: True,
    train_val_filter=lambda s: True,
    **({"action_gripper_cls_threshold": 0.1} if itw else {}),
)
my = Scenes(name, [1, 2, 3, 4, 5], ns, freq=f, device="cpu")
assert len(ds) == len(my), (len(ds), len(my))
random.seed(0)
mi = ms = 0
for i in random.sample(range(len(ds)), 30) + [len(ds) - 1]:
    d = ds[i]
    im, q, a, p = my.get(torch.tensor([i]))
    mi = max(mi, (d["obs/image"] - im[0]).abs().max().item())
    ms = max(
        ms,
        (d["obs/robot_state_reduced"][0] - q[0]).abs().max().item(),
        (d["action/robot_reduced"] - a[0]).abs().max().item(),
    )
    assert (d["action/is_pad"] == p[0]).all()
print(
    "EQUALITY", name, "samples", len(ds), "31 checked, max abs diff image(normalised)", mi, "state/action", ms
)
