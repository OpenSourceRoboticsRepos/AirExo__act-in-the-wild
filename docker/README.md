# Docker files

- `../Dockerfile`: PyTorch 2.5.1 (CUDA 12.4) with the packages the code needs. `einops` and `matplotlib` are not in the README list.
- `configure.py`: makes a copy of the code in `/opt/act` where the data path, the validation scenes and the number of
  data loader workers come from environment variables (`AIREXO_DATA`, `AIREXO_VAL_SCENES`, `AIREXO_WORKERS`). The original files stay as they are.
- `run_demo.sh`, `fetch_sample.py`, `check_demo.py`: the default command. It downloads the first 40 frames of two of the authors'
  sample archives, runs both stages of `train.py` with a small network, and tests the result on frames not used for training.

Full training: unpack the sample archives in `<data>` (about 10 MB per frame, 15 GB for `task1`), then

```bash
docker run --rm --gpus all --shm-size=8g -v <data>:/data -v <out>:/out osrr/airexo__act-in-the-wild:demo \
  python train.py --ckpt_dir /out/pretrain --policy_class ACT --task_name gather_balls --batch_size 32 --seed 0 \
  --num_epochs 10 --save_epoch 5 --lr 2e-5 --freq 10 --in_the_wild \
  --kl_weight 10 --chunk_size 20 --hidden_dim 1024 --dim_feedforward 6400
```

and the same without `--in_the_wild`, with `--lr 1e-5` and `--resume_ckpt /out/pretrain/policy_last.ckpt`. Batch 32 needs 14 GB of GPU
memory. The paper uses 64, which does not fit in 16 GB. `<out>` must be writable by user id 1000.

## Offline comparison

`experiment/` holds the comparison of training from scratch with pre-training on wild demonstrations (leave one demonstration out).
Put `task1.tar.gz` and `task1-in-the-wild.tar.gz` in `<work>/data` (`<work>` writable by user id 1000), then

```bash
docker run --rm --gpus all -v <work>:/scratch osrr/airexo__act-in-the-wild:demo \
  bash /opt/upstream/docker/experiment/run_all.sh --T 600 --P 664 --N 4,1
```

It takes about 1.4 hours on an RTX 3080 Laptop without pauses. It can be stopped and started again.
