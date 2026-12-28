# act-in-the-wild (AirExo, ICRA 2024)

Trains ACT (action chunking transformer) for two Flexiv arms: first on "in-the-wild" demonstrations recorded with an exoskeleton, then on teleoperated ones.

## Layout
- `train.py`: both stages (`--in_the_wild`, then `--resume_ckpt`). `eval.py`: real robot only (needs `easyrobot` and the hardware).
- `utils.py`: data loaders, scene filters (hard-coded), normalisation statistics. `wholearm.py`: datasets for teleoperated and wild frames.
- `policy.py`, `detr/`: the ACT network. `detr/` must be on `PYTHONPATH` (or `pip install -e detr`).
- `constants.py`: tasks and data path. `stats/`: normalisation statistics. `configs/`: robot settings.

## Data
Folders `task1`, `task1-in-the-wild`, `task2`, `task2-in-the-wild`, each with `scene<N>/<timestamp ms>.npy` (pickled dictionaries) and `meta.json`.
State and action of `gather_balls`: first 4 joints of the left arm, then of the right arm (rad).

## Things to know
- The filters in `utils.py` leave no validation scene in the public sample data, so `train.py` stops as shipped.
- The policy uses only the first of its 7 decoder layers (`detr/models/detr_vae.py:134`, index `[0]`), as in the original ACT.
- `--freq 10` takes the next frame at least 100 ms later. With frames every 80 ms this gives about 6.8 Hz.

## Docker
See `Dockerfile` and `docker/README.md`. `docker build -t osrr/airexo__act-in-the-wild:demo . && docker run --rm osrr/airexo__act-in-the-wild:demo`
