"""Run a small grid of pilot trainings one after another.

    python run_pilot_grid.py          # print the commands and a time estimate
    python run_pilot_grid.py --run    # actually run them

Replaces run_qr_in_chesapeake_north.py: same idea (itertools.product over hyperparameters,
one call of the train script per combination), adapted to one NAIP/prior pair and one GPU.
A run whose output folder already holds last.ckpt is skipped, so after a session ends you
can start the script again and it carries on with the runs that are missing.
Save it next to train_new.py.
"""

import argparse
import itertools
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN = HERE / "train_new.py"
CONFIG = HERE.parent / "conf" / "naip_lcmap_learnonprior.yaml"

DATA_DIR = "/tmp/ip_data"
# Runs are saved where the config says (program.archive_dir -> program.output_dir): one place to change
_cfg = OmegaConf.merge(OmegaConf.load(HERE.parent / "conf" / "defaults.yaml"), OmegaConf.load(CONFIG))
RUNS_DIR = Path(_cfg.program.output_dir)
LOGGER = "csv"  # csv | wandb | tensorboard | none
GPU = 0
MAX_EPOCHS = 20
SECONDS_PER_EPOCH = 75  # measured on the pilot tile with 2000 patches per epoch

# Hyperparameter options (the grid is their product)
loss_options = ["qr_forward"]#, "qr_reverse"]
lr_options = [1e-4]#, 1e-5]
patch_options = [128]#, 256]
output_smooth_options = [1e-4]
prior_smooth_options = [1e-4]

# Keep pixels per epoch and memory per step roughly constant across patch sizes
PATCH_SETTINGS = {
    128: {"batch_size": 32, "patches_per_tile": 2000},
    256: {"batch_size": 16, "patches_per_tile": 500},
}


def build_runs() -> list[tuple[str, list[str]]]:
    runs = []
    for loss, lr, ps, out_s, pri_s in itertools.product(
        loss_options, lr_options, patch_options, output_smooth_options, prior_smooth_options
    ):
        parts = [loss, f"lr{lr:.0e}", f"ps{ps}"]
        if len(output_smooth_options) > 1:
            parts.append(f"osm{out_s:.0e}")
        if len(prior_smooth_options) > 1:
            parts.append(f"psm{pri_s:.0e}")
        name = "_".join(parts)
        s = PATCH_SETTINGS[ps]
        cmd = [
            sys.executable, str(TRAIN),
            f"config_file={CONFIG}",
            "program.overwrite=True",
            f"program.data_dir={DATA_DIR}",
            f"program.output_dir={OUTPUT_DIR}",
            f"program.log_dir={LOG_DIR}",
            f"program.logger={LOGGER}",
            f"experiment.name={name}",
            f"experiment.module.loss={loss}",
            f"experiment.module.learning_rate={lr}",
            f"experiment.module.output_smooth={out_s}",
            f"experiment.datamodule.prior_smoothing_constant={pri_s}",
            f"experiment.datamodule.patch_size={ps}",
            f"experiment.datamodule.batch_size={s['batch_size']}",
            f"experiment.datamodule.patches_per_tile={s['patches_per_tile']}",
            "experiment.datamodule.num_workers=0",
            f"trainer.max_epochs={MAX_EPOCHS}",
            f"trainer.devices=[{GPU}]",
        ]
        runs.append((name, cmd))
    return runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="run the commands (default: only print them)")
    args = ap.parse_args()

    runs = build_runs()
    hours = len(runs) * MAX_EPOCHS * SECONDS_PER_EPOCH / 3600
    print(f"{len(runs)} runs, {MAX_EPOCHS} epochs each, about {hours:.1f} hours in total\n")
    for name, cmd in runs:
        print(name, "\n   ", " ".join(cmd[1:]), "\n")
    if not args.run:
        print("Dry run only. Add --run to start.")
        return

    # One run at a time: the container allows 4 CPUs, so parallel runs would just compete.
    for i, (name, cmd) in enumerate(runs, 1):
        if (OUTPUT_DIR / name / "last.ckpt").exists():
            print(f"[{i}/{len(runs)}] {name}: already finished, skipping")
            continue
        print(f"[{i}/{len(runs)}] {name}: starting")
        t = time.time()
        code = subprocess.run(cmd).returncode
        print(f"[{i}/{len(runs)}] {name}: exit code {code} after {(time.time() - t) / 60:.1f} min")


if __name__ == "__main__":
    main()

