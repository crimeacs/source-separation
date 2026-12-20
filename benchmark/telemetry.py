"""Append-only training telemetry.

Each run writes four things to its folder on the Modal Volume:

* ``config.json``    the run's settings
* ``metrics.jsonl``  training and validation scalars against the optimizer step
* ``system.jsonl``   GPU, CPU, throughput and cost samples against wall-clock time
* ``media.jsonl``    figures of fixed validation examples (PNG files in ``media/``)

Every line is one JSON object with a UTC timestamp and finite numbers. These
files are the record of the run; ``trackio_mirror.py`` replays them into a
local Trackio dashboard. A logging failure prints a warning and never stops
or alters training.
"""

from __future__ import annotations

import json
import math
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from lightning.pytorch.callbacks import Callback

USD_PER_GPU_HOUR = {"L40S": 1.95}


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _append(path: Path, row: dict) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(row, allow_nan=False) + "\n")


class Telemetry(Callback):
    def __init__(
        self,
        folder: Path,
        config: dict,
        commit,
        examples: torch.Tensor,
        every: int = 50,
        gpu: str = "L40S",
        system_interval: float = 15.0,
        figure_interval: float = 600.0,
    ):
        self.folder = Path(folder)
        self.commit = commit
        self.examples = examples  # [n, sources, T] fixed validation examples for the figures
        self.every = every
        self.rate = USD_PER_GPU_HOUR[gpu]
        self.system_interval = system_interval
        self.figure_interval = figure_interval
        self.sampling_rate = float(config.get("sampling_rate", 1.0))
        self.losses: list[float] = []
        self.grad_norm = float("nan")
        self.start = self.last_commit = time.time()
        self.last_figure = 0.0
        self.last_step = 0
        self.it_per_sec = float("nan")
        self.last_time = self.start
        self.stop = threading.Event()
        (self.folder / "media").mkdir(parents=True, exist_ok=True)
        (self.folder / "config.json").write_text(json.dumps(config, indent=2, allow_nan=False))

    # ------------------------------------------------------------------ writers
    def _guard(self, what: str, fn) -> None:
        try:
            fn()
        except Exception as error:  # telemetry must never change the training trajectory
            print(f"WARNING telemetry ({what}) failed: {type(error).__name__}: {error}", flush=True)

    def _scalars(self, step: int, metrics: dict, force_commit: bool = False) -> None:
        clean = {k: float(v) for k, v in metrics.items() if math.isfinite(float(v))}
        dropped = sorted(set(metrics) - set(clean))
        if dropped:
            print(f"telemetry: non-finite values omitted at step {step}: {dropped}", flush=True)
        if clean:
            _append(self.folder / "metrics.jsonl", dict(timestamp=_utc(), step=int(step), metrics=clean))
        if force_commit or time.time() - self.last_commit > 120:
            self.commit()
            self.last_commit = time.time()

    def _system_loop(self) -> None:
        import psutil

        handle = None
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception as error:
            print(f"WARNING telemetry: no GPU sampling ({type(error).__name__}: {error})", flush=True)
        psutil.cpu_percent()
        while not self.stop.wait(self.system_interval):

            def sample():
                hours = (time.time() - self.start) / 3600
                row = {
                    "cpu/utilization_pct": psutil.cpu_percent(),
                    "cpu/memory_gib": psutil.Process().memory_info().rss / 2**30,
                    "run/hours": hours,
                    "run/usd_estimate": hours * self.rate,
                }
                if math.isfinite(self.it_per_sec):
                    row["run/steps_per_sec"] = self.it_per_sec
                if handle is not None:
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    row["gpu/utilization_pct"] = float(util.gpu)
                    row["gpu/memory_gib"] = pynvml.nvmlDeviceGetMemoryInfo(handle).used / 2**30
                    row["gpu/power_w"] = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000
                    row["gpu/temperature_c"] = float(pynvml.nvmlDeviceGetTemperature(handle, 0))
                _append(self.folder / "system.jsonl", dict(timestamp=_utc(), metrics=row))

            self._guard("system sample", sample)

    def _figure(self, module, step: int) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from sedenoss.loss import pairwise_si_sdr, pit, reorder, si_sdr

        sources = self.examples.to(module.device)
        was_training = module.training
        module.eval()
        with torch.no_grad():
            estimates = module(sources.sum(1)).float()
        module.train(was_training)
        fixed = module.hparams.get("fixed_last_sources", 0)
        if sources.dim() == 4:  # several components: one order for the station, the first component drawn
            order = pit(pairwise_si_sdr(estimates.flatten(2), sources.flatten(2)), fixed)[1]
            order = order if module.hparams.permutation_invariant else None
            sources, estimates = sources[:, :, 0], estimates[:, :, 0]
            if order is not None:
                estimates = reorder(estimates, order)
        elif module.hparams.permutation_invariant:
            estimates = reorder(estimates, pit(pairwise_si_sdr(estimates, sources), fixed)[1])
        scores = si_sdr(estimates, sources).cpu()
        sources, estimates = sources.cpu().numpy(), estimates.cpu().numpy()
        n, k, t = sources.shape
        seconds = [i / self.sampling_rate for i in range(t)]
        fig, axes = plt.subplots(
            k + 1, n, figsize=(5.2 * n, 1.9 * (k + 1)), sharex=True, squeeze=False, constrained_layout=True
        )
        for col in range(n):
            axes[0, col].plot(seconds, sources[col].sum(0), color="0.15", lw=0.5)
            axes[0, col].set_title(f"example {col + 1}: mixture (input)", fontsize=9, loc="left")
            for row in range(k):
                ax = axes[row + 1, col]
                ax.plot(seconds, sources[col, row], color="0.6", lw=1.0, label="true")
                ax.plot(seconds, estimates[col, row], color="#d1495b", lw=0.5, label="estimate")
                ax.set_title(f"source {row + 1}: SI-SDR {scores[col, row]:.1f} dB", fontsize=9, loc="left")
            axes[1, col].legend(loc="upper right", fontsize=7, frameon=False, ncols=2)
            axes[-1, col].set_xlabel("time (s)", fontsize=8)
        for ax in axes.flat:
            ax.tick_params(labelsize=7)
            ax.spines[["top", "right"]].set_visible(False)
        name = f"step_{step:07d}.png"
        fig.savefig(self.folder / "media" / name, dpi=110)
        plt.close(fig)
        _append(
            self.folder / "media.jsonl",
            dict(
                timestamp=_utc(),
                step=int(step),
                key="val/examples",
                file=f"media/{name}",
                caption=f"Fixed validation examples at step {step}; mean SI-SDR {float(scores.mean()):.2f} dB",
            ),
        )

    # ------------------------------------------------------------------ hooks
    def on_fit_start(self, trainer, module):
        threading.Thread(target=self._system_loop, daemon=True).start()

    def on_fit_end(self, trainer, module):
        self.stop.set()
        self._guard("final commit", self.commit)

    def on_before_optimizer_step(self, trainer, module, optimizer):
        if (trainer.global_step + 1) % self.every == 0:
            norms = [p.grad.detach().float().norm() for p in module.parameters() if p.grad is not None]
            self.grad_norm = float(torch.stack(norms).norm()) if norms else float("nan")

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        self.losses.append(float(outputs["loss"]))
        step = trainer.global_step
        if step % self.every or step == self.last_step:
            return
        now = time.time()
        self.it_per_sec = (step - self.last_step) / (now - self.last_time)
        metrics = {
            "train/loss": sum(self.losses) / len(self.losses),
            "optim/learning_rate": trainer.optimizers[0].param_groups[0]["lr"],
            "optim/grad_norm": self.grad_norm,
            "time/hours": (now - self.start) / 3600,
        }
        self.losses, self.last_step, self.last_time = [], step, now
        self._guard("scalars", lambda: self._scalars(step, metrics))

    def on_validation_epoch_end(self, trainer, module):
        if trainer.sanity_checking:
            return
        logged = trainer.callback_metrics
        metrics = {
            "val/si_sdr_improvement_db": float(logged["val/si_sdr_improvement"]),
            "val/si_sdr_db": float(logged["val/si_sdr"]),
            "val/loss": float(logged["val/loss"]),
            "time/hours": (time.time() - self.start) / 3600,
        }
        step = trainer.global_step
        if time.time() - self.last_figure > self.figure_interval:
            self.last_figure = time.time()
            self._guard("figure", lambda: self._figure(module, step))
        self._guard("scalars", lambda: self._scalars(step, metrics, force_commit=True))
