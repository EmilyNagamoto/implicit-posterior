#!/usr/bin/env python3

# Adapted from the Microsoft / torchgeo train.py (MIT License) for current Lightning.
"""Training script: config in, trainer out.

Run from this file's directory (the launcher does), e.g.
    python train.py config_file=../conf/pilot_one_pair.yml

Assumes the repo layout   <repo>/{conf, datamodules, trainers, scripts}   with this file
in ``scripts/``. Adjust the two imports below to your class and file names.
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict, Tuple, Type, cast
import torch
import lightning.pytorch as pl
from lightning.pytorch import loggers as pl_loggers
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from omegaconf import DictConfig, OmegaConf

REPO = Path(__file__).resolve().parent.parent
conf_dir = str(REPO / "conf")
sys.path.insert(0, str(REPO / "trainers"))
sys.path.insert(0, str(REPO / "datamodules"))
from naip_lcmap_datamodule import PriorDataModule  # noqa: E402
from naip_lcmap_learnonprior import PriorSegmentationTask  # noqa: E402

TASK_TO_MODULES_MAPPING: Dict[
    str, Tuple[Type[pl.LightningModule], Type[pl.LightningDataModule]]
] = {
    "naip_lcmap_learn_on_prior": (PriorSegmentationTask, PriorDataModule),
}


def set_up_omegaconf() -> DictConfig:
    """Load program arguments from YAML files and the command line.

    The final configuration is merge(task_defaults, defaults_new.yaml, config_file,
    command line); later layers override earlier ones. ``experiment.task`` must be set
    (in the config file or on the command line) and selects the task defaults file.

    Raises:
        FileNotFoundError: when ``config_file`` does not exist
        ValueError: when ``experiment.task`` is not a valid task
    """
    conf = OmegaConf.load(os.path.join(conf_dir, "defaults_new.yaml"))
    command_line_conf = OmegaConf.from_cli()

    if "config_file" in command_line_conf:
        config_fn = command_line_conf.config_file
        if os.path.isfile(config_fn):
            conf = OmegaConf.merge(conf, OmegaConf.load(config_fn))
        else:
            raise FileNotFoundError(f"config_file={config_fn} is not a valid file")

    conf = OmegaConf.merge(conf, command_line_conf)

    task_name = conf.experiment.task
    task_config_fn = os.path.join(conf_dir, "task_defaults", f"{task_name}.yaml")
    print(task_config_fn)
    if os.path.exists(task_config_fn):
        task_conf = cast(DictConfig, OmegaConf.load(task_config_fn))
    else:
        raise ValueError(f"experiment.task={task_name} is not recognized as a valid task")

    return cast(DictConfig, OmegaConf.merge(task_conf, conf))


def make_logger(conf: DictConfig, experiment_name: str, log_dir: str) -> Any:
    """Build the logger named by ``program.logger`` (wandb | tensorboard | none)."""
    kind = conf.program.logger
    if kind == "none":
        return False
    os.makedirs(log_dir, exist_ok=True)
    if kind == "wandb":
        return pl_loggers.WandbLogger(
            project=conf.program.wandb_project,
            name="",
            save_dir=log_dir,
            offline=conf.program.wandb_offline,
        )
    if kind == "tensorboard":
        return pl_loggers.TensorBoardLogger(log_dir, name="")

    if kind == "csv":
        return pl_loggers.CSVLogger(log_dir, name="")
    raise ValueError(f"program.logger={kind} must be wandb, tensorboard or none")


def main(conf: DictConfig) -> None:
    """Main training loop."""
    ######################################
    # Setup output directory
    ######################################
    experiment_name = conf.experiment.name
    task_name = conf.experiment.task
    if os.path.isfile(conf.program.output_dir):
        raise NotADirectoryError("`program.output_dir` must be a directory")
    os.makedirs(conf.program.output_dir, exist_ok=True)

    if conf.program.get("log_dir") is not None:
        print("NOTE: program.log_dir is ignored; logs go to <output_dir>/<name>/logs")
    run_dir = os.path.join(conf.program.output_dir, experiment_name)
    experiment_dir = os.path.join(run_dir, "output")  # checkpoints, config, figures
    log_dir = os.path.join(run_dir, "logs")  # metrics.csv / W&B files
    os.makedirs(experiment_dir, exist_ok=True)
    print(f"run folder: {run_dir}")

    if len(os.listdir(experiment_dir)) > 0:
        if conf.program.overwrite:
            print(f"WARNING! The experiment directory, {experiment_dir}, already exists, "
                  "we might overwrite data in it!")
        else:
            raise FileExistsError(
                f"The experiment directory, {experiment_dir}, already exists and isn't "
                "empty. We don't want to overwrite any existing results, exiting..."
            )

    with open(os.path.join(experiment_dir, "experiment_config.yaml"), "w") as f:
        OmegaConf.save(config=conf, f=f, resolve=True)

    ######################################
    # Build datamodule and task
    ######################################
    if task_name not in TASK_TO_MODULES_MAPPING:
        raise ValueError(f"experiment.task={task_name} is not recognized as a valid task")
    task_class, datamodule_class = TASK_TO_MODULES_MAPPING[task_name]

    task_args = cast(Dict[str, Any], OmegaConf.to_object(conf.experiment.module))
    datamodule_args = cast(Dict[str, Any], OmegaConf.to_object(conf.experiment.datamodule))
    datamodule = datamodule_class(**datamodule_args)

    # The split lists decide what runs: an empty val list means train-only
    has_val = len(datamodule.val_splits) > 0
    has_test = len(datamodule.test_splits) > 0
    monitor = "val_loss" if has_val else "train_loss_epoch"
    print(f"splits: train={datamodule.train_splits} val={datamodule.val_splits} "
          f"test={datamodule.test_splits}; monitoring {monitor}")

    # the prior's band count (read from the file) decides the number of classes
    n_classes = task_args.setdefault("n_classes", datamodule.n_classes)
    if n_classes != datamodule.n_classes:
        raise ValueError(f"module n_classes={n_classes} but the prior has {datamodule.n_classes} bands")
    task_args["monitor"] = monitor
    task_args["figure_dir"] = os.path.join(experiment_dir, "figures")
    task = task_class(**task_args)

    ######################################
    # Setup trainer
    ######################################
    logger = make_logger(conf, experiment_name,log_dir)
    callbacks: list[Any] = [
        ModelCheckpoint(monitor=monitor, dirpath=experiment_dir, save_top_k=1, save_last=True)
    ]
    if logger is not False:
        callbacks.append(LearningRateMonitor(logging_interval="step"))
    patience = conf.program.early_stopping_patience
    if has_val and patience:
        callbacks.append(EarlyStopping(monitor=monitor, min_delta=0.0, patience=patience))

    trainer_args = cast(Dict[str, Any], OmegaConf.to_object(conf.trainer))
    if not has_val:
        trainer_args["limit_val_batches"] = 0
        trainer_args["num_sanity_val_steps"] = 0
    trainer_args["callbacks"] = callbacks
    trainer_args["logger"] = logger
    trainer = pl.Trainer(**trainer_args)

    if isinstance(logger, pl_loggers.WandbLogger):
        logger.log_hyperparams(OmegaConf.to_container(conf, resolve=True))
        logger.watch(task, log="all", log_freq=conf.program.wandb_watch_freq)

    ######################################
    # Run experiment
    ######################################
    trainer.fit(model=task, datamodule=datamodule)
    if has_test:
        trainer.test(model=task, datamodule=datamodule)


if __name__ == "__main__":
    # Taken from https://github.com/pangeo-data/cog-best-practices
    _rasterio_best_practices = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "AWS_NO_SIGN_REQUEST": "YES",
        "GDAL_MAX_RAW_BLOCK_CACHE_SIZE": "200000000",
        "GDAL_SWATH_SIZE": "200000000",
        "VSI_CURL_CACHE_SIZE": "200000000",
    }
    os.environ.update(_rasterio_best_practices)

    conf = set_up_omegaconf()
    if conf.program.num_threads:
        torch.set_num_threads(conf.program.num_threads)
    print(f"torch threads: {torch.get_num_threads()}")
    pl.seed_everything(conf.program.seed, workers=True)
    main(conf)
