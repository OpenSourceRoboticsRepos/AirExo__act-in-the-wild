"""Make a configured copy of the authors' code; the original files are not changed.

The README asks the user to edit constants.py (data path) and the scene filters in
utils.py. In the copy these settings are read from environment variables:
  AIREXO_DATA          folder with task1/, task1-in-the-wild/, ...
  AIREXO_STATS         folder with the normalisation statistics
  AIREXO_VAL_SCENES    comma-separated scene numbers used for validation
  AIREXO_WORKERS       data loader workers (100 in the original)
"""
import pathlib
import shutil
import sys


def replace(path, old, new, count):
    text = path.read_text()
    if text.count(old) != count:
        raise SystemExit(f"{path}: expected {count} x {old!r}, found {text.count(old)}")
    path.write_text(text.replace(old, new))


src, dst = map(pathlib.Path, sys.argv[1:3])
shutil.copytree(src, dst, dirs_exist_ok=True)

replace(dst / "constants.py", "DATA_DIR = '/path/to/data/'",
        "DATA_DIR = os.environ.get('AIREXO_DATA', '/data')", 1)
replace(dst / "constants.py", "BASE_DIR = '.'",
        "BASE_DIR = os.environ.get('AIREXO_STATS', '.')", 1)

utils = dst / "utils.py"
replace(utils, "\n\nclass WholeArmDatasetWrapper(",
        "\nVAL_SCENES = [int(s) for s in os.environ.get('AIREXO_VAL_SCENES', '5').split(',')]\n"
        "WORKERS = int(os.environ.get('AIREXO_WORKERS', '2'))\n\n\nclass WholeArmDatasetWrapper(", 1)
replace(utils, "(lambda sid: sid % 5 == 2 or sid % 10 == 0)", "(lambda sid: True)", 1)
replace(utils, "(lambda sid: sid % 10 != 0)", "(lambda sid: sid not in VAL_SCENES)", 2)
replace(utils, "num_workers = 100", "num_workers = WORKERS", 2)
print("configured copy in", dst)
