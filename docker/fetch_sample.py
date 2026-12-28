"""Fetch the first frames of the authors' sample archives (gather balls) from their Google Drive.

Only the first part of each archive is downloaded. It holds the start of one demonstration,
which is cut into scene1 (training) and scene2 (validation) with their meta.json files.
"""
import json
import pathlib
import sys
import tarfile
import urllib.request

FILES = {
    "task1": "1wA2G_mMSWaZ38aTC9eYpGiG2M8vW_22k",
    "task1-in-the-wild": "1w-6Mar0KYwLfoUKGI4anmziEzCIR3Z7R",
}
URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
FRAMES = 40


def frames(file_id):
    """Yield (timestamp, bytes) while the archive is being downloaded."""
    with urllib.request.urlopen(URL.format(file_id), timeout=60) as stream:
        with tarfile.open(fileobj=stream, mode="r|gz") as tar:
            for member in tar:
                name = pathlib.PurePosixPath(member.name)
                if member.isfile() and name.suffix == ".npy" and name.stem.isdigit():
                    yield int(name.stem), tar.extractfile(member).read()


root = pathlib.Path(sys.argv[1])
for task, file_id in FILES.items():
    stamps = {"scene1": [], "scene2": []}
    for number, (stamp, data) in enumerate(frames(file_id)):
        scene = "scene1" if number < FRAMES // 2 else "scene2"
        folder = root / task / scene
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{stamp}.npy").write_bytes(data)
        stamps[scene].append(stamp)
        if number + 1 == FRAMES:
            break
    if not stamps["scene2"]:
        raise SystemExit(f"{task}: download failed")
    for scene, values in stamps.items():
        meta = {"timestamps": values, "start_time": min(values), "stop_time": max(values)}
        (root / task / scene / "meta.json").write_text(json.dumps(meta))
    print(f"[demo] {task}: {FRAMES} frames")
