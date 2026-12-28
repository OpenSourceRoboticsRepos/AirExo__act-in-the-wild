#!/bin/bash
# Leave-one-demonstration-out comparison on the gather balls sample data.
# Mount a folder at /scratch with data/task1.tar.gz and data/task1-in-the-wild.tar.gz.
# Needs a GPU with 10 GB and 20 GB of free disk. Arguments go to run.py.
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p /scratch/raw /scratch/conv /scratch/runs
for name in task1 task1-in-the-wild; do
    [ -f "/scratch/conv/${name}_scene5.npz" ] && continue
    tar xzf "/scratch/data/$name.tar.gz" -C /scratch/raw --no-same-owner --no-same-permissions
    python -W ignore "$HERE/convert.py" "$name"
    rm -rf "/scratch/raw/$name"
done
[ -f /scratch/runs/baselines.json ] || python -W ignore "$HERE/baselines.py"
python -W ignore "$HERE/run.py" "$@"
python "$HERE/analyze.py"
