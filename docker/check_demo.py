"""Read the two training logs and test the fine-tuned policy on the held-out frames."""
import math
import pathlib
import re
import sys

import numpy as np
import torch

sys.path.insert(0, "/opt/act")
from policy import ACTPolicy  # noqa: E402
from utils import WholeArmDatasetWrapper  # noqa: E402

work, hidden, feedforward, chunk = pathlib.Path(sys.argv[1]), *map(int, sys.argv[2:5])
sys.argv = sys.argv[:1] + ["--ckpt_dir", str(work), "--policy_class", "ACT", "--task_name",
                           "gather_balls", "--seed", "0", "--num_epochs", "1"]
passed = True
for stage in ("pretrain", "finetune"):
    text = (work / f"{stage}.log").read_text()
    losses = [float(x) for x in re.findall(r"Train loss: ([0-9.]+)", text)]
    good = len(losses) > 1 and losses[-1] < losses[0] and all(map(math.isfinite, losses))
    print(f"[demo] {stage}: training loss {losses[0]:.3f} -> {losses[-1]:.3f}")
    passed = passed and good

stats = np.load("/opt/act/stats/gather_balls/norm_stats.npy", allow_pickle=True).item()
data = WholeArmDatasetWrapper(f"{work}/data/task1", "gather_balls", "val", 10, ["top"], chunk, stats)
config = {"lr": 1e-5, "num_queries": chunk, "kl_weight": 10, "hidden_dim": hidden,
          "dim_feedforward": feedforward, "lr_backbone": 1e-5, "backbone": "resnet18",
          "enc_layers": 4, "dec_layers": 7, "nheads": 8, "camera_names": ["top"], "state_dim": 8}
device = "cuda" if torch.cuda.is_available() else "cpu"
policy = ACTPolicy(config)
std = stats["action/robot_reduced"]["std"].numpy()


def error():
    policy.eval()
    errors = []
    with torch.inference_mode():
        for i in range(0, len(data), 4):
            image, state, action, pad = data[i]
            guess = policy(state[None].to(device), image[None].to(device))[0].cpu()
            errors.append((np.abs((guess - action).numpy()) * std)[~pad.numpy()].mean())
    return float(np.degrees(np.mean(errors)))


before = error()
policy.load_state_dict(torch.load(work / "finetune" / "policy_last.ckpt", map_location=device,
                                  weights_only=True))
after = error()
print(f"[demo] joint error on held-out frames: untrained {before:.1f} deg, trained {after:.1f} deg")
passed = passed and after < before
print("[demo] RESULT:", "PASS" if passed else "FAIL")
sys.exit(0 if passed else 1)
