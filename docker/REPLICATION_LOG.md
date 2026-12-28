---
venue: ICRA
year: 2024
repo: AirExo__act-in-the-wild
url: https://github.com/AirExo/act-in-the-wild
commit: a11e8e6
paper: "AirExo: Low-Cost Exoskeletons for Learning Whole-Arm Manipulation in the Wild"
languages: Python (PyTorch)
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/ (README.md, configure.py, run_demo.sh, fetch_sample.py, check_demo.py, experiment/)
base_image: "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime"
gpu_required: "optional"
data: "downloaded: the authors' sample demonstrations of the gather balls task (5 teleoperated, 5 in the wild, 3.4 GB); the demo streams only the first 40 frames of each archive"
demo: "runs both training stages of train.py (wild, then teleoperated) with a small network on 80 real frames and tests the policy on frames not used for training"
run_command: "docker build -t osrr/airexo__act-in-the-wild:demo . && docker run --rm osrr/airexo__act-in-the-wild:demo"
result: partial
result_detail: "Robot results (all tables of the paper) are untestable: they need two Flexiv arms, and no weights are released. Both training stages run. Offline, on held-out demonstrations (n = 5), pre-training on wild data lowered the joint error from 8.87 to 8.29 deg with 1 training demonstration (5 of 5) and from 5.35 to 4.61 deg with 4 (3 of 5, inconclusive). All networks were worse than holding still (2.97 deg)"
fixes: "detr/ added to the Python path; einops and matplotlib installed; data path, scene filters and number of workers set in a copy of the code; batch 16 or 32 instead of 64"
image_size: 6.4 GB
build_minutes: 3
work_minutes: 330
date: "2026-12-28"
---

## Summary

The paper records demonstrations with a wearable exoskeleton, without a robot ("in the wild"). An ACT policy is pre-trained on them and then fine-tuned on
a few demonstrations teleoperated on two robot arms. The main claim: 10 teleoperated demonstrations plus wild ones work about as well as 50 teleoperated ones
(gather balls, completion rate: 64.3 % with 10, 75.2 % with 10 and 100 wild, 75.6 % with 50).

- **The paper's results cannot be tested here.** They are trials on two real arms, and no trained weights are released.
- **The training code works after small fixes.** As shipped, it stops on the public sample data.
- **Offline, our short training was worse than doing nothing.** Predicting that the arms stay still gives an error of 2.97 degrees. The best network has 4.61.
- **Pre-training on wild data lowered the error a little.** With one training demonstration it was better in 5 of 5 cases (8.87 to 8.29 degrees). With four
  it was better in 3 of 5 (5.35 to 4.61), which is inconclusive by our rule.
- **Two findings in the code and data:** the policy uses only one of its seven decoder layers, and joint 4 of both arms is almost constant in the wild data.

The networks are far from the paper's training, with 1 or 4 demonstrations instead of 10 and 600 updates instead of tens of thousands. The comparison
therefore says little about the method, and nothing about the robot success rates.

## Repository

- `train.py`: both stages (`--in_the_wild`, then `--resume_ckpt`). `eval.py`: real robot only.
- `wholearm.py`, `utils.py`: loaders. For gather balls, state and action are the first 4 joints of each arm, and one camera is used.
- `policy.py`, `detr/`: ACT, modified from the original repository. MIT licence.
- Sample data on Google Drive: 5 demonstrations for each of 2 tasks, teleoperated and wild. The paper used 50 and 100.

## Steps

1. **README commands.** `train.py` stopped three times before training:
   - `ModuleNotFoundError: No module named 'util'`. `detr/` must be on the Python path. The README does not say so. `einops` and `matplotlib` are also missing from its list.
   - `Dataset not found`: the path in `constants.py` must be set, as the README says.
   - `num_samples should be a positive integer value, but got num_samples=0`. The filters in `utils.py` (lines 30-31) keep only scene 2 of the teleoperated sample data for
     training and nothing for validation. The wild set also has no validation scene (lines 67-68). The README does say that they must be adapted.
   - The README command for stage 1 also lacks a `\` after `--in_the_wild`.
2. **Memory.** With the paper's network (301 M parameters), batch 64 and 48 do not fit in 16 GB. Batch 32 needs 13.8 GB. The 100 loader workers did start (with 8 GB of shared memory).
3. **Data check.** The gather balls data were converted to small arrays. On 31 samples of each set, states and actions are identical to the authors' loader. Images differ only by 8-bit rounding.
4. **Criterion**, written before anything was scored on a teleoperated demonstration. A short pilot had used wild data only.
5. **Training and scoring.** 21 trainings, 19,000 updates, none failed. 1.3 GPU-hours, or 3.6 hours with the pauses to keep the laptop cool.
6. **Demo** on CPU with real frames.

Problems on our side: a formatting tool broke the import order in our experiment scripts. It was found when testing the commands below, and fixed.

## Result

### Offline comparison (gather balls)

One teleoperated demonstration is held out, and the network trains on 4 or 1 of the others. Error: mean absolute joint error in degrees, over 8 joints and the 20 predicted
steps (about 3 seconds). The unit is the held-out demonstration, so n = 5. With n = 5, no sign-flip test can go below p = 0.0625, so no significance is claimed.

- **scratch:** 600 updates. **scratch, longer:** the same run continued to 1264 updates, to match the total of the pre-trained arm.
- **wild:** 664 updates (10 epochs, as in the paper) on the 5 wild demonstrations, then 600 on the teleoperated ones.
- Learning rates, network and chunk size as in the paper. Batch 16 (paper 64), 16-bit floats, last checkpoint, one seed.

| Held-out demonstration | 1 | 2 | 3 | 4 | 5 | Mean |
|---|---|---|---|---|---|---|
| **4 training demonstrations** | | | | | | |
| scratch | 7.82 | 5.01 | 3.68 | 4.31 | 5.49 | 5.26 |
| scratch, longer | 7.86 | 5.07 | 3.49 | 4.45 | 5.86 | 5.35 |
| wild | 6.21 | 4.35 | 3.54 | 4.46 | 4.49 | 4.61 |
| **1 training demonstration** | | | | | | |
| scratch | 11.04 | 7.72 | 9.13 | 6.86 | 9.42 | 8.83 |
| scratch, longer | 11.67 | 7.64 | 8.96 | 6.85 | 9.24 | 8.87 |
| wild | 11.58 | 6.85 | 7.75 | 6.68 | 8.57 | 8.29 |
| **No training on robot data** | | | | | | |
| wild only, no fine-tuning | 13.69 | 10.09 | 13.44 | 9.67 | 12.09 | 11.79 |
| hold still | 2.19 | 2.64 | 3.49 | 3.05 | 3.50 | **2.97** |

| Check | Outcome |
|---|---|
| C1, 1 demonstration: wild better than "scratch, longer" in 5 of 5 | in favour: 5 of 5, mean 0.58 degrees (p = 0.0625). One of the five is only 0.08 |
| C1, 4 demonstrations | inconclusive: 3 of 5, mean 0.74 degrees (p = 0.25). The other two are ties (0.04 and 0.004) |
| C2, best network better than all baselines | failed: worse than holding still and than one nearest-neighbour baseline |
| C3, the image is used | passed: with shuffled images the error rises in 5 of 5 (wild 4.61 to 7.65, scratch longer 5.35 to 10.58) |

Against the shorter scratch run, wild is better in 4 of 5 for both sizes (0.65 and 0.54 degrees).

Baselines with 4 training demonstrations: nearest neighbour in joint space, copying its motion, 3.25; copying its position, 5.82 (the same with wild frames added);
20 nearest images, similar to the paper's VINN, 5.92; average trajectory by time, 8.89.

**What the comparison can show.** The networks reach 1.0 to 1.5 degrees on their training data but 4.6 to 8.9 on a new demonstration, so they do not generalise. Even the first
predicted step, 0.15 s ahead, is 3.1 degrees off at best (hold still: 0.36). The differences between arms are differences between poor policies. Holding still is also a strong
baseline for this metric, because the arms often move one after the other. It would of course never do the task.

### Where the gain comes from (post hoc)

Pre-training may help only because it shows more arm postures. The error was split with the saved predictions (means over the 5 demonstrations, degrees):

| | Joint 4 | Other joints | Constant offset | After removing the offset | Motion within the chunk |
|---|---|---|---|---|---|
| 4 demonstrations: scratch, longer | 5.12 | 5.42 | 3.35 | 4.22 | 2.74 |
| 4 demonstrations: wild | 4.02 | 4.81 | 2.91 | 3.76 | 2.56 |
| 1 demonstration: scratch, longer | 8.93 | 8.85 | 6.79 | 6.09 | 3.08 |
| 1 demonstration: wild | 8.17 | 8.33 | 6.53 | 5.44 | 3.07 |
| hold still | 2.13 | 3.26 | 0.78 | 3.19 | 2.69 |

- "Offset" is the mean error of each joint over a demonstration. "Motion" compares only the change since the first predicted step.
- **Motion hardly improves** (0.18 and 0.01 degrees), and it is about as wrong as predicting no motion. What improves is the predicted posture.
- With 4 demonstrations, joint 4 improves most, in 5 of 5, although it is almost constant in the wild data. The other joints improve in only 3 of 5.
- So we saw no sign that a strategy was learned from the wild data. With 5 short demonstrations and this little training, that is not evidence against the method.

### What we found in the code and data

- **Only the first of 7 decoder layers is used.** `detr/models/detr_vae.py:134` takes `[0]` of the stacked layer outputs. Layers 2 to 7 get zero gradient, and
  the output is identical without them. This comes from the original ACT code, which has the same line (`detr_vae.py:131` in tonyzhaozh/act). We removed these layers to save time.
- **Joint 4 is almost constant in the wild data:** 45 degrees (left) and 40 (right) in 97 to 98 % of the frames. It varies by 32 and 40 degrees in the
  teleoperated data. The left encoder of that joint does move, so its reading seems to be limited when converted to a robot angle. Order, sign and scale of the joints do agree between the two sets.
- **"10 Hz" is about 6.8 Hz.** The loader takes the next frame at least 100 ms later (`wholearm.py:36-49`), and frames come about every 80 ms. The paper gives 10 Hz for training.
- **The validation loss is optimistic:** it gives the network the true actions through the encoder (`policy.py:19-31`), as in the original ACT. `train.py` uses it to choose the best checkpoint.

### Demo

```
[demo] pretrain: training loss 59.778 -> 12.284
[demo] finetune: training loss 44.372 -> 16.853
[demo] joint error on held-out frames: untrained 7.3 deg, trained 2.4 deg
[demo] RESULT: PASS
```

It takes 2.5 minutes on 3 CPU cores. The frames for training and test come from the same few seconds of one demonstration, so this error only shows that the pipeline works. The untrained value changes from run to run.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/AirExo__act-in-the-wild.git
cd AirExo__act-in-the-wild
docker build -t osrr/airexo__act-in-the-wild:demo .
docker run --rm osrr/airexo__act-in-the-wild:demo
```

The demo needs the network. For the offline comparison, put `task1.tar.gz` and `task1-in-the-wild.tar.gz` from the Drive folder in the upstream README
in `<work>/data` (`<work>` is an absolute path, writable by user id 1000, with 20 GB free; GPU with 10 GB):

```
docker run --rm --gpus all -v <work>:/scratch osrr/airexo__act-in-the-wild:demo \
  bash /opt/upstream/docker/experiment/run_all.sh --T 600 --P 664 --N 4,1
```

`docker/README.md` has the commands for the authors' `train.py` with the paper's network.

These commands were tested here with a local copy instead of the clone, and in a shortened form for the trainings (a few updates, one epoch). The full comparison ran
with the same scripts before they were reformatted.

## Limitations / notes

- One seed, one task, 5 demonstrations. Not done for lack of time: 2 training demonstrations, more seeds, the curtained shelf task (its data were only listed).
- The paper fine-tunes for 1000 epochs. Ours is about 8 epochs with 4 demonstrations. Between 150 and 600 updates the mean held-out error fell by 0.6 degrees at most, but we do not know what a much longer training would give.
- The shipped normalisation statistics were used. They come from the authors' full data set, which may include the held-out demonstrations.
- The error in joint angles is not the paper's metric, and a policy with a larger error may still do the task.
- Demo on CPU is enough; training the paper's network needs a GPU.
