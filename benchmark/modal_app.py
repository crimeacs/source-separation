"""Reproducible benchmark on Modal: data preparation, training and evaluation.

    modal run --detach benchmark/modal_app.py::prepare
    modal run --detach benchmark/modal_app.py::train --name dprnn-paper --task denoise
    modal run benchmark/modal_app.py::evaluate --task denoise

Data: the STEAD subset published with CDiffSD (Trappolini et al., 2024),
https://doi.org/10.5281/zenodo.10972601 (CC BY 4.0), which fixes the train and
test events and the train and test noise.
"""

from pathlib import Path

import modal

ROOT = Path(__file__).parent.parent
app = modal.App("sedenoss-benchmark")
volume = modal.Volume.from_name("sedenoss-benchmark", create_if_missing=True)
control = modal.Dict.from_name("sedenoss-control", create_if_missing=True)

base = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.5.1",
    "lightning==2.5.0",
    "jsonargparse[signatures]",
    "numpy<2.3",
    "scipy",
    "pandas<3",
    "xarray",
    "netCDF4",
    "matplotlib",
    "tensorboard",
    "pyyaml",
    "psutil",
    "nvidia-ml-py",
)
core = (
    base.add_local_dir(ROOT / "src", "/repo/src", copy=True)
    .add_local_file(ROOT / "pyproject.toml", "/repo/pyproject.toml", copy=True)
    .add_local_file(ROOT / "README.md", "/repo/README.md", copy=True)
    .add_local_file(ROOT / "LICENSE", "/repo/LICENSE", copy=True)
    .run_commands("pip install --no-deps -e /repo")
)
image = core.add_local_dir(ROOT / "benchmark", "/repo/benchmark")
seisbench_image = core.pip_install("seisbench", "setuptools<81").add_local_dir(ROOT / "benchmark", "/repo/benchmark")
association_image = core.pip_install("seisbench", "setuptools<81", "pyocto", "pandas").add_local_dir(
    ROOT / "benchmark", "/repo/benchmark"
)

ZENODO = "https://zenodo.org/api/records/10972601/files/{}/content"
FILES = {
    "eq_train": "df_train.csv",
    "noise_train": "df_noise_train.csv",
    "eq_test": "df_test.csv",
    "noise_test": "df_noise_test.csv",
}


def _download(url: str, target: Path, connections: int = 12) -> None:
    """Ranged, multi-connection download with progress (Zenodo throttles each connection)."""
    import threading
    import time
    import urllib.request

    size = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD")).headers["Content-Length"])
    with open(target, "wb") as handle:
        handle.truncate(size)
    done = [0] * connections
    step = -(-size // connections)

    def fetch(k: int) -> None:
        start, end = k * step, min((k + 1) * step, size) - 1
        for attempt in range(8):
            try:
                request = urllib.request.Request(url, headers={"Range": f"bytes={start + done[k]}-{end}"})
                with urllib.request.urlopen(request, timeout=120) as response, open(target, "r+b") as handle:
                    if response.status != 206:
                        raise OSError(f"server ignored the range request (status {response.status})")
                    handle.seek(start + done[k])
                    while chunk := response.read(4 * 1024 * 1024):
                        handle.write(chunk)
                        done[k] += len(chunk)
                if start + done[k] > end:
                    return
            except OSError as error:
                print(f"{target.name} part {k} attempt {attempt}: {error}", flush=True)
                time.sleep(5)
        raise RuntimeError(f"{target.name}: part {k} failed")

    threads = [threading.Thread(target=fetch, args=(k,), daemon=True) for k in range(connections)]
    for thread in threads:
        thread.start()
    began = time.time()
    while any(thread.is_alive() for thread in threads):
        time.sleep(30)
        got = sum(done)
        print(
            f"{target.name}: {got / 1e9:.2f}/{size / 1e9:.2f} GB, {got / 1e6 / (time.time() - began):.1f} MB/s",
            flush=True,
        )
    if sum(done) != size:
        raise RuntimeError(f"{target.name}: incomplete download ({sum(done)} of {size} bytes)")


@app.function(image=base, volumes={"/data": volume}, timeout=3 * 3600, cpu=4, memory=32768)
def prepare_one(name: str):
    """Download one Zenodo file and convert it to a [n, 3, samples] float32 array (Z, N, E)."""
    import numpy as np
    import pandas as pd

    remote = FILES[name]
    out = Path("/data/stead_cdiffsd")
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{name}.npy"
    if target.exists():
        return f"{name} already prepared {np.load(target, mmap_mode='r').shape}"
    raw = Path("/tmp") / remote
    _download(ZENODO.format(remote), raw)
    # The files are pandas pickles despite the .csv name. Unpickling is only
    # done here, inside a throwaway container with no credentials.
    frame = pd.read_pickle(raw)
    print(name, "rows", len(frame), "columns", list(frame.columns)[:40], flush=True)
    traces = np.stack(
        [
            np.stack([np.asarray(r, dtype=np.float32) for r in frame[c]])
            for c in ("Z_channel", "N_channel", "E_channel")
        ],
        axis=1,
    )
    keep = np.isfinite(traces).all(axis=(1, 2)) & (np.abs(traces).max(axis=2) > 0).all(axis=1)
    np.save(target, traces[keep])
    meta_cols = [c for c in frame.columns if not c.endswith("_channel")]
    frame.loc[keep, meta_cols].to_csv(out / f"{name}_meta.csv", index=False)
    volume.commit()
    return f"{name} shape {traces.shape} kept {int(keep.sum())}"


@app.local_entrypoint()
def prepare():
    for line in prepare_one.map(list(FILES)):
        print(line)


DATA = Path("/data/stead_cdiffsd")
RUNS = Path("/data/runs")


@app.function(image=image, volumes={"/data": volume}, gpu="L40S", timeout=6 * 3600, cpu=12, memory=32768)
def train(name: str, task: str, hours: float = 2.5, batch_size: int = 32, max_steps: int = -1, seed: int = 42):
    """Train one model for a fixed wall-clock budget and keep the best validation checkpoint.

    A seed other than the default trains into its own folder (``name-s<seed>``), to measure run-to-run spread.
    """
    import json
    import sys
    import time

    import lightning as L
    import torch
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger

    sys.path.insert(0, "/repo/benchmark")
    from presets import SAMPLING_RATE, TASKS, model_kwargs
    from telemetry import Telemetry

    from sedenoss import SeismicDataModule, Separator

    torch.set_float32_matmul_precision("high")
    L.seed_everything(seed)
    run_dir = RUNS / task / (name if seed == 42 else f"{name}-s{seed}")
    run_dir.mkdir(parents=True, exist_ok=True)

    data = SeismicDataModule(
        str(DATA / "eq_train.npy"),
        str(DATA / "noise_train.npy"),
        sampling_rate=SAMPLING_RATE,
        channel=None if model_kwargs(name, task).get("n_channels", 1) > 1 else 0,
        batch_size=batch_size,
        num_workers=10,
        val_fraction=0.05,
        test_fraction=0.001,
        **TASKS[task]["data"],
    )
    model = Separator(**model_kwargs(name, task), plot_every_n_epochs=0)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{task}/{name}: {n_params / 1e6:.2f} M parameters, budget {hours} h", flush=True)

    class Report(Callback):
        def __init__(self):
            self.start = time.time()

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            if trainer.global_step % 200 == 0:
                rate = trainer.global_step / (time.time() - self.start)
                print(
                    f"step {trainer.global_step} epoch {trainer.current_epoch} loss {float(outputs['loss']):.2f} "
                    f"{rate:.2f} it/s",
                    flush=True,
                )

        def on_validation_epoch_end(self, trainer, module):
            metrics = {k: round(float(v), 3) for k, v in trainer.callback_metrics.items() if k.startswith("val/")}
            print(f"epoch {trainer.current_epoch} {(time.time() - self.start) / 60:.0f} min {metrics}", flush=True)
            volume.commit()

    class StopSwitch(Callback):
        """Ends this run cleanly when asked to: ``modal run benchmark/modal_app.py::stop --name X --task Y``.

        Signalling or stopping the container instead takes the whole app down or restarts the run.
        """

        def __init__(self):
            self.checked = time.time()

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            if time.time() - self.checked < 60:
                return
            self.checked = time.time()
            try:
                if control.get(f"stop/{task}/{name}", False):
                    print("stop requested: finishing after this step", flush=True)
                    trainer.should_stop = True
            except Exception as error:
                print(f"WARNING stop switch unavailable: {type(error).__name__}: {error}", flush=True)

    config = dict(
        task=task,
        model=name,
        parameters=n_params,
        hours=hours,
        batch_size=batch_size,
        seed=seed,
        data="stead_cdiffsd (zenodo.10972601), Z component, 100 Hz",
        gpu="L40S",
        sampling_rate=SAMPLING_RATE,
        **{f"model.{k}": v for k, v in model_kwargs(name, task).items()},
        **{f"data.{k}": v for k, v in TASKS[task]["data"].items()},
    )
    # A restarted run gets its own telemetry folder, so step numbers never repeat within one.
    attempt = len(list((Path("/data/telemetry") / task).glob(f"{name}*"))) + 1
    run_name = name if attempt == 1 else f"{name}-attempt{attempt}"
    data.setup()
    examples = torch.stack([data.datasets["val"][i] for i in range(3)])  # same three mixtures for every model
    telemetry = Telemetry(Path("/data/telemetry") / task / run_name, config, volume.commit, examples)
    checkpoint = ModelCheckpoint(
        dirpath=run_dir, filename="best", monitor="val/si_sdr", mode="max", save_last=True, enable_version_counter=False
    )
    trainer = L.Trainer(
        accelerator="gpu",
        devices=1,
        precision="16-mixed",
        max_epochs=1000,
        max_steps=max_steps,
        max_time={"hours": hours},
        gradient_clip_val=5.0,
        callbacks=[checkpoint, Report(), StopSwitch(), telemetry],
        logger=CSVLogger(run_dir, name="", version=""),
        enable_progress_bar=False,
        log_every_n_steps=50,
    )
    start = time.time()
    control[f"stop/{task}/{name}"] = False
    trainer.fit(model, data)
    summary = dict(
        name=name,
        task=task,
        parameters=n_params,
        epochs=trainer.current_epoch,
        steps=trainer.global_step,
        train_hours=(time.time() - start) / 3600,
        best_val_si_sdr=float(checkpoint.best_model_score),
        gpu="L40S",
        batch_size=batch_size,
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    print("SUMMARY", json.dumps(summary), flush=True)
    return summary


@app.function(image=base, timeout=120)
def stop(name: str, task: str):
    """Ask one training run to stop after its current step (it keeps its checkpoints and writes its summary)."""
    control[f"stop/{task}/{name}"] = True
    print(f"stop requested for {task}/{name}; it is honoured within about a minute", flush=True)


@app.local_entrypoint()
def train_all(
    hours: float = 2.5, tasks: str = "denoise,separate", models: str = "dprnn-paper,dprnn-deep,tf,tf-demix,tf-demix-mc"
):
    """Train every model on every task in parallel, one GPU each."""
    jobs = [(m, t, hours) for t in tasks.split(",") for m in models.split(",")]
    for summary in train.starmap(jobs, return_exceptions=True):
        print(summary)


@app.function(image=seisbench_image, volumes={"/data": volume}, gpu="L40S", timeout=3 * 3600, cpu=8, memory=32768)
def evaluate(task: str, limit: int = 0, deepdenoiser: bool = True):
    """Score every trained model and the reference methods on one fixed set of test mixtures."""
    import json
    import sys

    import numpy as np
    import torch
    from scipy.signal import butter, sosfiltfilt

    sys.path.insert(0, "/repo/benchmark")
    from presets import SAMPLING_RATE, TASKS

    from sedenoss import Separator
    from sedenoss.data import MixtureDataset, load_traces
    from sedenoss.loss import pairwise_si_sdr, pit, reorder, si_sdr, snr

    settings = TASKS[task]["data"]
    dataset = MixtureDataset(
        load_traces(DATA / "eq_test.npy", 0),
        load_traces(DATA / "noise_test.npy", 0),
        mode=settings["mode"],
        sampling_rate=SAMPLING_RATE,
        snr_db=(settings["snr_db_min"], settings["snr_db_max"]),
        noise_fraction=settings.get("noise_fraction", 0.5),
        n_sources=settings.get("n_sources", 2),
        noise_snr_db=(settings.get("noise_snr_db_min", 0.0), settings.get("noise_snr_db_max", 20.0)),
        max_delay=settings["max_delay"],
        augment=False,
        seed=2026,
    )
    n_items = min(limit, len(dataset)) if limit else len(dataset)
    sources = torch.stack([dataset[i] for i in range(n_items)])  # [n, 2, T]
    mixtures = sources.sum(1)
    print(f"{task}: {n_items} test mixtures of {sources.shape[-1]} samples", flush=True)

    def correlation(a, b):
        a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
        return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-12)

    def score(estimates, align):
        """Per-item metrics. For denoising only the earthquake channel is scored."""
        if align:
            estimates = reorder(estimates, pit(pairwise_si_sdr(estimates, sources))[1])
        keep = slice(0, 1) if task == "denoise" else slice(None)
        est, ref = estimates[:, keep], sources[:, keep]
        return dict(
            si_sdr=si_sdr(est, ref).mean(1), snr=snr(est, ref).mean(1), cc=correlation(est, ref).mean(1)
        ), estimates

    def run(fn, batch=64):
        return torch.cat([fn(mixtures[i : i + batch]) for i in range(0, n_items, batch)])

    both = mixtures.unsqueeze(1).expand_as(sources)
    results, examples = {}, {"sources": sources[:8].numpy(), "mixtures": mixtures[:8].numpy()}
    results["mixture (no processing)"], _ = score(both, align=False)

    if task == "denoise":
        sos = butter(4, [1.0, 20.0], btype="bandpass", fs=SAMPLING_RATE, output="sos")
        filtered = torch.from_numpy(sosfiltfilt(sos, mixtures.numpy(), axis=-1).copy()).float()
        estimate = torch.stack([filtered, mixtures - filtered], 1)
        results["bandpass 1-20 Hz"], _ = score(estimate, align=False)
        examples["bandpass 1-20 Hz"] = estimate[:8].numpy()

        if deepdenoiser:
            try:
                import obspy
                import seisbench.models as sbm

                model = sbm.DeepDenoiser.from_pretrained("original").cuda().eval()
                outputs = []
                for start in range(0, n_items, 100):
                    stream = obspy.Stream(
                        [
                            obspy.Trace(
                                mixtures[i].numpy().astype(np.float64),
                                header=dict(
                                    network="XX",
                                    station=f"S{i - start:03d}",
                                    channel="HHZ",
                                    sampling_rate=SAMPLING_RATE,
                                ),
                            )
                            for i in range(start, min(start + 100, n_items))
                        ]
                    )
                    denoised = {tr.stats.station: tr.data for tr in model.annotate(stream)}
                    for i in range(start, min(start + 100, n_items)):
                        out = np.zeros(sources.shape[-1], dtype=np.float32)
                        data = denoised[f"S{i - start:03d}"][: len(out)]
                        out[: len(data)] = data
                        outputs.append(torch.from_numpy(out))
                    if start % 1000 == 0:
                        print(f"DeepDenoiser {start}/{n_items}", flush=True)
                denoised = torch.stack(outputs)
                estimate = torch.stack([denoised, mixtures - denoised], 1)
                results["DeepDenoiser (SeisBench, pretrained)"], _ = score(estimate, align=False)
                examples["DeepDenoiser (SeisBench, pretrained)"] = estimate[:8].numpy()
            except Exception as error:  # reported, never silently dropped
                print(f"DeepDenoiser FAILED: {type(error).__name__}: {error}", flush=True)

    info = {}
    for run_dir in sorted((RUNS / task).glob("*")):
        if not (run_dir / "best.ckpt").exists():
            continue
        module = Separator.load_from_checkpoint(run_dir / "best.ckpt", map_location="cuda").eval()
        if module.hparams.n_channels != 1:
            print(f"{run_dir.name}: several components, scored by evaluate_components", flush=True)
            continue
        with torch.no_grad():
            estimate = run(lambda x, m=module: m(x.cuda()).float().cpu())
        # Models trained with permutation-invariant loss have no fixed output order.
        results[run_dir.name], aligned = score(estimate, align=bool(module.hparams.permutation_invariant))
        examples[run_dir.name] = aligned[:8].numpy()
        if (run_dir / "summary.json").exists():
            info[run_dir.name] = json.loads((run_dir / "summary.json").read_text())
        print("scored", run_dir.name, flush=True)

    reference = results["mixture (no processing)"]
    level = reference["snr"] if task == "denoise" else None  # input SNR of the earthquake
    bins = [(-5, 0), (0, 5), (5, 10), (10, 15)]
    table = {}
    for name, metrics in results.items():
        row = {k: float(v.mean()) for k, v in metrics.items()}
        row["si_sdr_improvement"] = float((metrics["si_sdr"] - reference["si_sdr"]).mean())
        row["snr_improvement"] = float((metrics["snr"] - reference["snr"]).mean())
        # 95 % bootstrap interval of the mean SI-SDR improvement over test items
        gain = (metrics["si_sdr"] - reference["si_sdr"]).numpy()
        rng = np.random.default_rng(0)
        boot = [gain[rng.integers(0, len(gain), len(gain))].mean() for _ in range(1000)]
        row["si_sdr_improvement_ci95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
        if level is not None:
            row["by_input_snr"] = {
                f"{lo} to {hi} dB": dict(
                    n=int(((level >= lo) & (level < hi)).sum()),
                    si_sdr_improvement=float(
                        (metrics["si_sdr"] - reference["si_sdr"])[(level >= lo) & (level < hi)].mean()
                    ),
                    cc=float(metrics["cc"][(level >= lo) & (level < hi)].mean()),
                )
                for lo, hi in bins
            }
        row.update(info.get(name, {}))
        table[name] = row
        print(
            f"{name:40s} SI-SDR {row['si_sdr']:6.2f}  SI-SDRi {row['si_sdr_improvement']:6.2f}  "
            f"SNRi {row['snr_improvement']:6.2f}  CC {row['cc']:.3f}",
            flush=True,
        )

    out = Path("/data/results")
    out.mkdir(exist_ok=True)
    (out / f"{task}.json").write_text(json.dumps(dict(task=task, n_test=n_items, results=table), indent=2))
    np.savez_compressed(out / f"{task}_examples.npz", **examples)
    volume.commit()
    return table


@app.function(image=seisbench_image, volumes={"/data": volume}, timeout=4 * 3600, cpu=16, memory=32768)
def overlap(
    task: str = "separate",
    pairs: int = 50,
    picker: str = "stead",
    threshold: float = 0.3,
    tolerance_s: float = 0.5,
    models: str = "",
):
    """Picker recall on overlapping events: raw mixture against separated outputs.

    Runs on CPU, so it does not wait for a GPU. Checkpoints of runs that are
    still training are scored as they are and marked as unfinished.
    """
    import csv
    import json
    import sys
    import time

    import numpy as np
    import obspy
    import seisbench.models as sbm
    import torch

    sys.path.insert(0, "/repo/benchmark")
    from overlap import PHASES, build_mixtures, score, separate_windows

    from sedenoss import Separator

    torch.set_num_threads(16)
    rate = 100.0
    events = np.load(DATA / "eq_test.npy", mmap_mode="r")
    csv.field_size_limit(10**9)
    with open(DATA / "eq_test_meta.csv") as handle:
        meta = list(csv.DictReader(handle))
    assert len(meta) == len(events), (len(meta), len(events))
    p = np.array([float(r["p_arrival_sample"]) for r in meta])
    s = np.array([float(r["s_arrival_sample"] or "nan") for r in meta])
    mixtures = build_mixtures(np.asarray(events), p, s, n_pairs=pairs, sampling_rate=rate)
    print(f"{len(mixtures)} mixtures from {pairs} pairs", flush=True)

    net = sbm.PhaseNet.from_pretrained(picker).eval()
    start = obspy.UTCDateTime(2020, 1, 1)

    def pick(data: np.ndarray) -> list[tuple[str, float]]:
        stream = obspy.Stream(
            [
                obspy.Trace(
                    np.ascontiguousarray(data[i], dtype=np.float32),
                    dict(network="XX", station="SYN", channel=f"HH{c}", sampling_rate=rate, starttime=start),
                )
                for i, c in enumerate("ZNE")
            ]
        )
        out = net.classify(stream, P_threshold=threshold, S_threshold=threshold)
        return [(k.phase, (k.peak_time - start) * rate) for k in out.picks if k.phase in PHASES]

    tolerance = tolerance_s * rate
    # Containers on Modal can be preempted, so every finished arm is stored and reused after a restart.
    store = Path("/data/results/overlap_parts") / f"{task}_{pairs}_{picker}_{threshold}_{tolerance_s}"
    store.mkdir(parents=True, exist_ok=True)

    def load(name: str, stamp: float = 0.0):
        path = store / f"{name}.json"
        if not path.exists():
            return None
        saved = json.loads(path.read_text())
        if saved["stamp"] != stamp:
            return None
        return [(np.array(found, dtype=bool), n, false) for found, n, false in saved["rows"]]

    def save(name: str, rows: list, stamp: float = 0.0) -> None:
        (store / f"{name}.json").write_text(
            json.dumps(dict(stamp=stamp, rows=[(found.tolist(), int(n), int(false)) for found, n, false in rows]))
        )
        volume.commit()

    arms: dict[str, list] = {"alone": load("alone") or [], "mixture": load("mixture") or []}
    began = time.time()
    for i, m in enumerate(mixtures if not arms["alone"] else []):
        alone = np.zeros(m.arrivals.shape, dtype=bool)
        n_picks = n_false = 0
        for k in range(2):  # each event on its own: which arrivals can the picker find at all?
            own = np.full(m.arrivals.shape, np.nan)
            own[k] = m.arrivals[k]
            found, n, false = score(pick(m.events[k]), own, tolerance)
            alone |= found
            n_picks, n_false = n_picks + n, n_false + false
        arms["alone"].append((alone, n_picks, n_false))
        arms["mixture"].append(score(pick(m.data), m.arrivals, tolerance))
        if i % 100 == 0:
            print(f"reference picks {i}/{len(mixtures)}  {time.time() - began:.0f} s", flush=True)
    save("alone", arms["alone"])
    save("mixture", arms["mixture"])

    data = torch.from_numpy(np.stack([m.data for m in mixtures]))  # [n, 3, T]
    info = {}
    for run_dir in sorted((RUNS / task).glob("*")):
        if models and run_dir.name not in models.split(","):
            continue
        if not (run_dir / "best.ckpt").exists():
            continue
        stamp = (run_dir / "best.ckpt").stat().st_mtime
        info[run_dir.name] = dict(finished=(run_dir / "summary.json").exists())
        cached = load(run_dir.name, stamp)
        if cached:
            arms[run_dir.name] = cached
            print(f"{run_dir.name}: reused stored result", flush=True)
            continue
        module = Separator.load_from_checkpoint(run_dir / "best.ckpt", map_location="cpu").eval()
        rows, began = [], time.time()
        for i in range(len(mixtures)):
            estimate = separate_windows(module, np.asarray(data[i])[None], rate)[0]  # [3, sources, T]
            picks = [pk for k in range(estimate.shape[1]) for pk in pick(estimate[:, k])]
            rows.append(score(picks, mixtures[i].arrivals, tolerance))
            if i % 100 == 0:
                print(f"{run_dir.name} {i}/{len(mixtures)}  {time.time() - began:.0f} s", flush=True)
        arms[run_dir.name] = rows
        save(run_dir.name, rows, stamp)

    def table(select) -> dict:
        index = [i for i, m in enumerate(mixtures) if select(m)]
        pickable = np.stack([arms["alone"][i][0] for i in index])  # [n, event, phase]
        out = dict(n_mixtures=len(index))
        for name, rows in arms.items():
            found = np.stack([rows[i][0] for i in index])
            n_picks = sum(rows[i][1] for i in index)
            entry = dict(
                false_picks_per_mixture=sum(rows[i][2] for i in index) / len(index),
                precision=1 - sum(rows[i][2] for i in index) / max(n_picks, 1),
            )
            for e, event in enumerate(("first event", "second event")):
                for c, phase in enumerate(PHASES):
                    base = pickable[:, e, c]
                    entry[f"{event} {phase}"] = dict(
                        pickable=int(base.sum()), recall=float(found[:, e, c][base].mean()) if base.any() else None
                    )
            out[name] = entry
        return out

    spacings = sorted({m.spacing_s for m in mixtures})
    ratios = sorted({m.ratio_db for m in mixtures}, reverse=True)
    result = dict(
        task=task,
        picker=f"PhaseNet ({picker}, SeisBench)",
        threshold=threshold,
        tolerance_s=tolerance_s,
        pairs=pairs,
        models=info,
        note="recall is over arrivals the picker finds when each event is alone",
        overall=table(lambda m: True),
        by_spacing={f"{x:g} s": table(lambda m, x=x: m.spacing_s == x) for x in spacings},
        by_ratio={f"{x:g} dB": table(lambda m, x=x: m.ratio_db == x) for x in ratios},
        by_condition={
            f"{x:g} s, {r:g} dB": table(lambda m, x=x, r=r: m.spacing_s == x and m.ratio_db == r)
            for x in spacings
            for r in ratios
        },
    )
    out = Path("/data/results")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"overlap_{task}.json").write_text(json.dumps(result, indent=1))
    volume.commit()
    for name, entry in result["overall"].items():
        if isinstance(entry, dict):
            print(
                name,
                {
                    k: (round(v["recall"], 3) if isinstance(v, dict) and v["recall"] is not None else v)
                    for k, v in entry.items()
                },
                flush=True,
            )
    return result["overall"]


RIDGECREST_STATIONS = "CLC,WRC2,LRL,WBM,SRT,JRC2,WCS2,WBS,CCC,MPM,WOR,SLA,DTP,TOW2"


@app.function(image=seisbench_image, volumes={"/data": volume}, timeout=4 * 3600, cpu=16, memory=32768)
def ridgecrest(
    task: str = "separate",
    start: str = "2019-07-04T17:33:00",
    minutes: int = 61,
    stations: str = RIDGECREST_STATIONS,
    picker: str = "stead",
    threshold: float = 0.3,
    tolerance_s: float = 0.5,
    models: str = "dprnn-paper,dprnn-deep,tf,tf-demix",
):
    """Real data: analyst picks recovered in the first hour after the 2019 M6.4 Ridgecrest earthquake.

    Continuous 100 Hz broadband records (SCEDC open data on AWS) are picked as
    recorded and after separation. The reference is the SCSN phase picks for the
    same hour. Picks that match no analyst pick are counted but not judged: the
    catalogue is known to be incomplete in exactly this hour.
    """
    import json
    import sys
    import time
    import urllib.request

    import numpy as np
    import obspy
    import seisbench.models as sbm
    import torch

    sys.path.insert(0, "/repo/benchmark")
    from overlap import PHASES, merge_picks, separate_windows

    from sedenoss import Separator

    torch.set_num_threads(16)
    rate, window, hop = 100.0, 6000, 3000
    t0 = obspy.UTCDateTime(start)
    t1 = t0 + 60 * minutes
    cache = Path("/data/ridgecrest")
    cache.mkdir(parents=True, exist_ok=True)

    def fetch(url: str, target: Path) -> Path:
        if not target.exists():
            request = urllib.request.Request(url, headers={"User-Agent": "seismology-benchmark/1.0"})
            with urllib.request.urlopen(request, timeout=300) as response:
                target.write_bytes(response.read())
        return target

    query = (
        "https://service.scedc.caltech.edu/fdsnws/event/1/query?"
        f"starttime={t0.strftime('%Y-%m-%dT%H:%M:%S')}&endtime={t1.strftime('%Y-%m-%dT%H:%M:%S')}"
        "&minlatitude=35.2&maxlatitude=36.3&minlongitude=-118.2&maxlongitude=-117.0&includearrivals=true&format=xml"
    )
    catalogue = obspy.read_events(str(fetch(query, cache / f"picks_{t0.strftime('%Y%m%dT%H%M')}_{minutes}.xml")))
    reference: dict[str, list[tuple[str, float, float]]] = {}
    for event in catalogue:
        magnitude = event.preferred_magnitude() or (event.magnitudes[0] if event.magnitudes else None)
        for pk in event.picks:
            phase = (pk.phase_hint or "")[:1].upper()
            if phase in PHASES and t0 <= pk.time < t1 and pk.waveform_id.channel_code[:2] == "HH":
                reference.setdefault(pk.waveform_id.station_code, []).append(
                    (phase, (pk.time - t0) * rate, magnitude.mag if magnitude else float("nan"))
                )
    print(f"{len(catalogue)} catalogued events, {sum(map(len, reference.values()))} analyst picks on HH", flush=True)

    net = sbm.PhaseNet.from_pretrained(picker).eval()
    modules = {
        d.name: Separator.load_from_checkpoint(d / "best.ckpt", map_location="cpu").eval()
        for d in sorted((RUNS / task).glob("*"))
        if (d / "best.ckpt").exists() and d.name in models.split(",")
    }
    finished = {name: (RUNS / task / name / "summary.json").exists() for name in modules}

    def pick(data: np.ndarray) -> list[tuple[str, float]]:
        stream = obspy.Stream(
            [
                obspy.Trace(
                    np.ascontiguousarray(data[i], dtype=np.float32),
                    dict(network="CI", station="X", channel=f"HH{c}", sampling_rate=rate, starttime=t0),
                )
                for i, c in enumerate("ZNE")
            ]
        )
        out = net.classify(stream, P_threshold=threshold, S_threshold=threshold)
        return [(k.phase, (k.peak_time - t0) * rate) for k in out.picks if k.phase in PHASES]

    day = f"{t0.year}_{t0.julday:03d}"
    tolerance = tolerance_s * rate
    per_station, began = {}, time.time()
    all_picks: dict[str, dict[str, list]] = {}  # arm -> station -> [(phase, seconds after the window start)]
    for station in stations.split(","):
        try:
            stream = obspy.Stream()
            for c in "ZNE":
                name = f"CI{station:_<5}HH{c}___{t0.year}{t0.julday:03d}.ms"
                url = f"https://scedc-pds.s3.us-west-2.amazonaws.com/continuous_waveforms/{t0.year}/{day}/{name}"
                stream += obspy.read(str(fetch(url, cache / name)))
            stream.merge(fill_value=0)
            stream.detrend("demean")
            stream.filter("bandpass", freqmin=1.0, freqmax=45.0, zerophase=True)
            stream.trim(t0, t1, pad=True, fill_value=0)
            data = np.stack([stream.select(channel=f"HH{c}")[0].data[: int((t1 - t0) * rate)] for c in "ZNE"])
        except Exception as error:
            print(f"{station}: skipped ({type(error).__name__}: {error})", flush=True)
            continue
        truth = reference.get(station, [])
        arms = {"as recorded": pick(data)}
        for name, module in modules.items():
            picks = []
            for begin in range(0, data.shape[1] - window + 1, hop):
                segment = torch.from_numpy(data[:, begin : begin + window].astype(np.float32))
                estimate = separate_windows(module, segment.numpy()[None], rate)[0]
                low = 0 if begin == 0 else window // 4  # keep the middle of every window
                high = window if begin + window + hop > data.shape[1] else 3 * window // 4
                for k in range(estimate.shape[1]):
                    scale = np.abs(segment.numpy()).max() / max(np.abs(estimate[:, k]).max(), 1e-12)
                    inner = pick(estimate[:, k] * min(scale, 1e6))
                    picks += [(phase, x + begin) for phase, x in inner if low <= x < high]
            arms[name] = picks
        row = {}
        for name, picks in arms.items():
            picks = merge_picks(picks, tolerance)
            hit = [any(ph == phase and abs(x - sample) <= tolerance for ph, x in picks) for phase, sample, _ in truth]
            matched = sum(
                any(ph == phase and abs(x - sample) <= tolerance for phase, sample, _ in truth) for ph, x in picks
            )
            row[name] = dict(picks=len(picks), matched_picks=matched, hits=hit)
            all_picks.setdefault(name, {})[station] = [(ph, round(float(x) / rate, 3)) for ph, x in picks]
        per_station[station] = dict(truth=truth, arms=row)
        print(
            station,
            len(truth),
            "analyst picks;",
            {k: (sum(v["hits"]), v["picks"]) for k, v in row.items()},
            f"{time.time() - began:.0f} s",
            flush=True,
        )

    def summarise(select) -> dict:
        out = {}
        for name in ["as recorded", *modules]:
            hits = [
                h
                for st in per_station.values()
                for h, t in zip(st["arms"][name]["hits"], st["truth"], strict=True)
                if select(t)
            ]
            out[name] = dict(
                analyst_picks=len(hits), recovered=int(sum(hits)), recall=float(np.mean(hits)) if hits else None
            )
        return out

    both = [("as recorded", name) for name in modules]
    gained = {}
    for _, name in both:
        raw = [h for st in per_station.values() for h in st["arms"]["as recorded"]["hits"]]
        sep = [h for st in per_station.values() for h in st["arms"][name]["hits"]]
        gained[name] = dict(
            only_after_separation=int(sum(b and not a for a, b in zip(raw, sep, strict=True))),
            only_as_recorded=int(sum(a and not b for a, b in zip(raw, sep, strict=True))),
            either=int(sum(a or b for a, b in zip(raw, sep, strict=True))),
        )
    result = dict(
        task=task,
        window=f"{t0} + {minutes} min",
        stations=list(per_station),
        models_finished=finished,
        picker=f"PhaseNet ({picker}, SeisBench)",
        threshold=threshold,
        tolerance_s=tolerance_s,
        events=len(catalogue),
        overall=summarise(lambda t: True),
        by_phase={ph: summarise(lambda t, ph=ph: t[0] == ph) for ph in PHASES},
        by_minutes={
            f"{a}-{b} min": summarise(lambda t, a=a, b=b: a * 6000 <= t[1] < b * 6000)
            for a, b in ((0, 5), (5, 15), (15, 30), (30, 61))
        },
        by_magnitude={f"M {a}-{b}": summarise(lambda t, a=a, b=b: a <= t[2] < b) for a, b in ((0, 2), (2, 3), (3, 10))},
        paired=gained,
        total_picks={
            name: dict(
                picks=sum(st["arms"][name]["picks"] for st in per_station.values()),
                matching_an_analyst_pick=sum(st["arms"][name]["matched_picks"] for st in per_station.values()),
            )
            for name in ["as recorded", *modules]
        },
    )
    out = Path("/data/results")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"ridgecrest_{task}.json").write_text(json.dumps(result, indent=1))
    (out / f"ridgecrest_{task}_picks.json").write_text(
        json.dumps(
            dict(
                start=str(t0),
                minutes=minutes,
                picks=all_picks,
                analyst={
                    st: [(ph, round(x / rate, 3), mag) for ph, x, mag in v["truth"]] for st, v in per_station.items()
                },
            )
        )
    )
    volume.commit()
    print(json.dumps(dict(overall=result["overall"], paired=gained, total_picks=result["total_picks"]), indent=1))
    return result["overall"]


@app.function(image=seisbench_image, volumes={"/data": volume}, gpu="L40S", timeout=8 * 3600, cpu=8, memory=32768)
def sequence_station(
    station: str,
    start: str = "2019-07-04T17:00:00",
    hours: int = 55,
    task: str = "aftershock",
    model: str = "dprnn-3",
    levels_db: str = "30,40,50,60,70,80,90",
    spacing_s: float = 45.0,
    picker: str = "stead",
    threshold: float = 0.3,
    tolerance_s: float = 0.5,
    tag: str = "ridgecrest",
):
    """One station through a whole aftershock sequence: picks, amplitudes and measured detection.

    For every hour: picks on the record as it is and after separation, each with the peak amplitude
    that follows it (for magnitudes), then one pass of added known earthquakes, picked the same two
    ways (for the detection probability at that hour). Finished hours are stored and reused.
    """
    import csv
    import json
    import sys
    import time
    import zlib

    import numpy as np
    import obspy
    import seisbench.models as sbm
    import torch
    from scipy.signal import butter, sosfiltfilt

    sys.path.insert(0, "/repo/benchmark")
    from overlap import PHASES, merge_picks, separate_windows

    from sedenoss import Separator

    rate, window, hop = 100.0, 6000, 3000
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = obspy.UTCDateTime(start)
    cache = Path("/data/ridgecrest")
    tolerance = tolerance_s * rate
    levels = [float(x) for x in levels_db.split(",")]
    rng = np.random.default_rng(zlib.crc32(station.encode()))

    events = np.load(DATA / "eq_test.npy", mmap_mode="r")
    csv.field_size_limit(10**9)
    with open(DATA / "eq_test_meta.csv") as handle:
        meta = list(csv.DictReader(handle))
    sos = butter(4, [1.0, 45.0], btype="bandpass", fs=rate, output="sos")
    before, length = 300, 3000
    templates = []
    for index in np.random.default_rng(2026).permutation(len(meta)):
        row = meta[index]
        if not row["s_arrival_sample"]:
            continue
        p_at, s_at = int(float(row["p_arrival_sample"])), int(float(row["s_arrival_sample"]))
        if not (before + 200 <= p_at and 100 <= s_at - p_at <= 1200 and p_at - before + length <= events.shape[-1]):
            continue
        trace = sosfiltfilt(sos, np.asarray(events[index], dtype=np.float64) - events[index].mean(-1, keepdims=True))
        quiet, peak = trace[:, : p_at - 100].std(), np.abs(trace[:, p_at:]).max()
        if quiet <= 0 or peak / quiet < 100:
            continue
        cut = trace[:, p_at - before : p_at - before + length] / peak
        taper = np.ones(length)
        taper[:100] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 100))
        taper[-300:] = 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, 300))
        templates.append((cut * taper, s_at - p_at))
        if len(templates) == 300:
            break

    net = sbm.PhaseNet.from_pretrained(picker).eval()
    module = Separator.load_from_checkpoint(RUNS / task / model / "best.ckpt", map_location="cpu").eval().to(device)

    def pick(data: np.ndarray) -> list[tuple[str, float]]:
        stream = obspy.Stream(
            [
                obspy.Trace(
                    np.ascontiguousarray(data[i], dtype=np.float32),
                    dict(network="CI", station="X", channel=f"HH{c}", sampling_rate=rate, starttime=t0),
                )
                for i, c in enumerate("ZNE")
            ]
        )
        out = net.classify(stream, P_threshold=threshold, S_threshold=threshold)
        return [(k.phase, (k.peak_time - t0) * rate) for k in out.picks if k.phase in PHASES]

    def pick_both(data: np.ndarray) -> dict[str, list[tuple[str, float]]]:
        arms = {"as recorded": merge_picks(pick(data), tolerance)}
        begins = list(range(0, data.shape[1] - window + 1, hop))
        segments = np.stack([data[:, b : b + window] for b in begins]).astype(np.float32)
        out = separate_windows(module, segments, rate, device)
        picks = []
        for w, begin in enumerate(begins):
            estimate = out[w]
            low = 0 if begin == 0 else window // 4
            high = window if begin + window + hop > data.shape[1] else 3 * window // 4
            for k in range(estimate.shape[1]):
                scale = np.abs(segments[w]).max() / max(np.abs(estimate[:, k]).max(), 1e-12)
                picks += [(ph, x + begin) for ph, x in pick(estimate[:, k] * min(scale, 1e6)) if low <= x < high]
        arms["separated"] = merge_picks(picks, tolerance)
        return arms

    def near(picks, phase: str, sample: float) -> bool:
        return any(ph == phase and abs(x - sample) <= tolerance for ph, x in picks)

    # The whole span, filtered once, so hour boundaries have no filter edges.
    stream = obspy.Stream()
    for day in sorted({(t0 + 3600 * h).strftime("%Y%j") for h in range(hours + 1)}):
        for c in "ZNE":
            source = cache / f"CI{station:_<5}HH{c}___{day}.ms"
            if source.exists():
                stream += obspy.read(str(source))
    stream.merge(fill_value=0)
    raw_peak = {tr.stats.channel: float(np.abs(tr.data).max()) for tr in stream}
    stream.detrend("demean")
    stream.filter("bandpass", freqmin=1.0, freqmax=45.0, zerophase=True)
    stream.trim(t0, t0 + 3600 * hours, pad=True, fill_value=0)
    n_samples = int(3600 * hours * rate)
    whole = np.stack([stream.select(channel=f"HH{c}")[0].data[:n_samples] for c in "ZNE"]).astype(np.float64)
    sigma0 = float(
        np.median([whole[:, i : i + 6000].std() for i in range(0, 180000, 6000)])
    )  # quiet level, first 30 min
    print(f"{station}: {hours} h, quiet level {sigma0:.1f} counts, raw peaks {raw_peak}", flush=True)

    store = Path("/data/results/sequence_parts") / f"{tag}_{task}_{model}_{start.replace(':', '')}_{hours}" / station
    store.mkdir(parents=True, exist_ok=True)
    per_hour, began = int(3600 * rate), time.time()
    for hour in range(hours):
        part = store / f"{hour:03d}.json"
        if part.exists():
            continue
        offset = hour * per_hour
        data = whole[:, offset : offset + per_hour]
        found = pick_both(data)
        picks = {
            arm: [
                (ph, round((x + offset) / rate, 3), float(np.abs(data[:, int(x) : int(x) + 300]).max()))
                for ph, x in items
                if 0 <= int(x) < per_hour
            ]
            for arm, items in found.items()
        }
        record, added = data.copy(), []
        for centre in np.arange(40.0 + rng.uniform(0, spacing_s), 3600 - 35.0, spacing_s):
            p_sample = int((centre + rng.uniform(-2, 2)) * rate)
            wave, s_minus_p = templates[rng.integers(len(templates))]
            level = levels[rng.integers(len(levels))]
            amplitude = sigma0 * 10 ** (level / 20)
            record[:, p_sample - before : p_sample - before + length] += amplitude * wave
            added.append(
                dict(
                    t=round((p_sample + offset) / rate, 2),
                    s_minus_p=s_minus_p / rate,
                    level_db=level,
                    amplitude=amplitude,
                    local_rms=float(data[:, p_sample - 500 : p_sample].std()),
                    p_sample=p_sample,
                )
            )
        again = pick_both(record)
        for item in added:
            p_sample = item.pop("p_sample")
            s_sample = p_sample + item["s_minus_p"] * rate
            item["found"] = {
                arm: [
                    near(again[arm], "P", p_sample) and not near(found[arm], "P", p_sample),
                    near(again[arm], "S", s_sample) and not near(found[arm], "S", s_sample),
                ]
                for arm in again
            }
            item["occupied"] = near(found["as recorded"], "P", p_sample) or near(found["as recorded"], "S", s_sample)
        part.write_text(
            json.dumps(
                dict(
                    hour=hour,
                    picks=picks,
                    added=added,
                    sigma0=sigma0,
                    clipped=float(np.mean(np.abs(data) > 0.9 * np.abs(whole).max())),
                )
            )
        )
        if hour % 4 == 0:
            volume.commit()
            rate_found = {arm: round(float(np.mean([any(a["found"][arm]) for a in added])), 2) for arm in again}
            print(
                f"{station} hour {hour}: picks { {k: len(v) for k, v in picks.items()} } added found {rate_found} "
                f"{time.time() - began:.0f} s",
                flush=True,
            )
    volume.commit()
    return station


MAINSHOCKS = {"m64": "2019-07-04T17:33:49", "m71": "2019-07-06T03:19:53", "em72": "2010-04-04T22:40:42"}
# Catalogued picks used for the amplitude-magnitude line of every station: file, search box, hours.
REFERENCES = {
    "m64": ("picks_20190704T1733_61.xml", None, 0),
    "em72": ("picks_elmayor_12h.xml", (31.4, 33.9, -117.2, -114.3), 12),
}
ELMAYOR_STATIONS = "DRE,WES,BTC,SWS,GLA,ERR,RXH,SAL,BOM,BOR,JEM,NSS2,BAR,SLB"


@app.function(image=seisbench_image, volumes={"/data": volume}, gpu="L40S", timeout=6 * 3600, cpu=8, memory=32768)
def early_station(
    station: str,
    shock: str = "m64",
    task: str = "aftershock",
    model: str = "dprnn-3",
    hours_after: float = 12.0,
    levels_db: str = "30,40,50,60,70,80,90",
    spacing_s: float = 45.0,
    picker: str = "stead",
    threshold: float = 0.3,
    tolerance_s: float = 0.5,
    tag: str = "v2",
):
    """One station around one mainshock, measured in two frequency bands.

    From 30 minutes before the mainshock to ``hours_after`` hours after it: picks on the record as it is
    and after separation; the background level every 5 s; and added known earthquakes (eight passes in the
    first half hour, three up to two hours, one later). Every pick and every added event carries the peak
    amplitude of the 3 s that follow it, in the broad band (1-45 Hz) and the high band (10-45 Hz), measured
    the same way for both, so real and added events are compared on one scale.
    """
    import csv
    import json
    import sys
    import zlib

    import numpy as np
    import obspy
    import seisbench.models as sbm
    import torch
    from scipy.signal import butter, sosfiltfilt

    sys.path.insert(0, "/repo/benchmark")
    from overlap import PHASES, merge_picks, separate_windows

    from sedenoss import Separator

    rate, window, hop, chunk, grid = 100.0, 6000, 3000, 60000, 500
    device = "cuda" if torch.cuda.is_available() else "cpu"
    origin = obspy.UTCDateTime(MAINSHOCKS[shock])
    t0 = origin - 1800
    n_chunks = int(round((1800 + hours_after * 3600) * rate / chunk))
    n_samples = n_chunks * chunk
    cache = Path("/data/ridgecrest")
    tolerance = tolerance_s * rate
    levels = [float(x) for x in levels_db.split(",")]
    rng = np.random.default_rng(zlib.crc32(f"{station}{shock}".encode()))
    high = butter(4, [10.0, 45.0], btype="bandpass", fs=rate, output="sos")

    events = np.load(DATA / "eq_test.npy", mmap_mode="r")
    csv.field_size_limit(10**9)
    with open(DATA / "eq_test_meta.csv") as handle:
        meta = list(csv.DictReader(handle))
    sos = butter(4, [1.0, 45.0], btype="bandpass", fs=rate, output="sos")
    before, length = 300, 3000
    templates = []
    for index in np.random.default_rng(2026).permutation(len(meta)):
        row = meta[index]
        if not row["s_arrival_sample"]:
            continue
        p_at, s_at = int(float(row["p_arrival_sample"])), int(float(row["s_arrival_sample"]))
        if not (before + 200 <= p_at and 100 <= s_at - p_at <= 1200 and p_at - before + length <= events.shape[-1]):
            continue
        trace = sosfiltfilt(sos, np.asarray(events[index], dtype=np.float64) - events[index].mean(-1, keepdims=True))
        quiet, peak = trace[:, : p_at - 100].std(), np.abs(trace[:, p_at:]).max()
        if quiet <= 0 or peak / quiet < 100:
            continue
        cut = trace[:, p_at - before : p_at - before + length] / peak
        taper = np.ones(length)
        taper[:100] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 100))
        taper[-300:] = 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, 300))
        cut = cut * taper
        templates.append((cut, sosfiltfilt(high, cut), s_at - p_at))
        if len(templates) == 300:
            break

    net = sbm.PhaseNet.from_pretrained(picker).eval()
    module = Separator.load_from_checkpoint(RUNS / task / model / "best.ckpt", map_location="cpu").eval().to(device)

    def pick(data: np.ndarray) -> list[tuple[str, float]]:
        stream = obspy.Stream(
            [
                obspy.Trace(
                    np.ascontiguousarray(data[i], dtype=np.float32),
                    dict(network="CI", station="X", channel=f"HH{c}", sampling_rate=rate, starttime=t0),
                )
                for i, c in enumerate("ZNE")
            ]
        )
        out = net.classify(stream, P_threshold=threshold, S_threshold=threshold)
        return [(k.phase, (k.peak_time - t0) * rate) for k in out.picks if k.phase in PHASES]

    def pick_both(data: np.ndarray) -> dict[str, list[tuple[str, float]]]:
        arms = {"as recorded": merge_picks(pick(data), tolerance)}
        begins = list(range(0, data.shape[1] - window + 1, hop))
        segments = np.stack([data[:, b : b + window] for b in begins]).astype(np.float32)
        out = separate_windows(module, segments, rate, device)
        picks = []
        for w, begin in enumerate(begins):
            estimate = out[w]
            low = 0 if begin == 0 else window // 4
            high_edge = window if begin + window + hop > data.shape[1] else 3 * window // 4
            for k in range(estimate.shape[1]):
                scale = np.abs(segments[w]).max() / max(np.abs(estimate[:, k]).max(), 1e-12)
                picks += [(ph, x + begin) for ph, x in pick(estimate[:, k] * min(scale, 1e6)) if low <= x < high_edge]
        arms["separated"] = merge_picks(picks, tolerance)
        return arms

    def near(picks, phase: str, sample: float) -> bool:
        return any(ph == phase and abs(x - sample) <= tolerance for ph, x in picks)

    def peak(data: np.ndarray, sample: float) -> float:
        i = max(int(sample), 0)
        return float(np.abs(data[:, i : i + 300]).max()) if i < data.shape[1] else 0.0

    stream = obspy.Stream()
    for day in sorted({(t0 + 3600 * h).strftime("%Y%j") for h in range(int(hours_after) + 2)}):
        for c in "ZNE":
            source = cache / f"CI{station:_<5}HH{c}___{day}.ms"
            if source.exists():
                stream += obspy.read(str(source))
    stream.merge(fill_value=0)
    stream.detrend("demean")
    stream.filter("bandpass", freqmin=1.0, freqmax=45.0, zerophase=True)
    stream.trim(t0, t0 + n_samples / rate, pad=True, fill_value=0)
    broad = np.stack([stream.select(channel=f"HH{c}")[0].data[:n_samples] for c in "ZNE"]).astype(np.float64)
    bands = {"broad": broad, "high": sosfiltfilt(high, broad)}
    background = {name: data.reshape(3, -1, grid).std(axis=(0, 2)).tolist() for name, data in bands.items()}
    sigma0 = float(np.median([broad[:, i : i + 6000].std() for i in range(0, 120000, 6000)]))

    calibration = []
    name, box, span = REFERENCES.get(shock, ("", None, 0))
    reference = cache / name
    if name and box and not reference.exists():
        import urllib.request

        url = (
            "https://service.scedc.caltech.edu/fdsnws/event/1/query?"
            f"starttime={origin.strftime('%Y-%m-%dT%H:%M:%S')}"
            f"&endtime={(origin + 3600 * span).strftime('%Y-%m-%dT%H:%M:%S')}"
            f"&minlatitude={box[0]}&maxlatitude={box[1]}&minlongitude={box[2]}&maxlongitude={box[3]}"
            "&minmagnitude=2.0&includearrivals=true&format=xml"
        )
        request = urllib.request.Request(url, headers={"User-Agent": "seismology-benchmark/1.0"})
        with urllib.request.urlopen(request, timeout=900) as response:
            body = response.read()
        partial = cache / f"{name}.{station}.part"
        partial.write_bytes(body)
        partial.replace(reference)
    if name and reference.exists():
        for event in obspy.read_events(str(reference)):
            magnitude = event.preferred_magnitude() or (event.magnitudes[0] if event.magnitudes else None)
            for pk in event.picks:
                if pk.waveform_id.station_code == station and (pk.phase_hint or "")[:1].upper() == "P" and magnitude:
                    sample = (pk.time - t0) * rate
                    if 0 <= sample < n_samples - 300:
                        calibration.append(
                            [magnitude.mag, peak(bands["broad"], sample), peak(bands["high"], sample), sample / rate]
                        )

    picks = {"as recorded": [], "separated": []}
    added = []
    for number in range(n_chunks):
        offset = number * chunk
        data = broad[:, offset : offset + chunk]
        found = pick_both(data)
        for arm, items in found.items():
            picks[arm] += [
                (ph, round((x + offset) / rate, 3), peak(bands["broad"], x + offset), peak(bands["high"], x + offset))
                for ph, x in items
                if 0 <= x < chunk
            ]
        minutes = (offset + chunk) / rate / 60 - 30  # end of the chunk, minutes after the mainshock
        passes = 1 if minutes <= 0 or minutes > 120 else (8 if minutes <= 30 else 3)
        for each in range(passes):
            record, record_high, items = data.copy(), bands["high"][:, offset : offset + chunk].copy(), []
            for centre in np.arange(35.0 + rng.uniform(0, spacing_s), chunk / rate - 35.0, spacing_s):
                p_sample = int((centre + rng.uniform(-2, 2)) * rate)
                wave, wave_high, s_minus_p = templates[rng.integers(len(templates))]
                amplitude = sigma0 * 10 ** (levels[rng.integers(len(levels))] / 20)
                span = slice(p_sample - before, p_sample - before + length)
                record[:, span] += amplitude * wave
                record_high[:, span] += amplitude * wave_high
                items.append((p_sample, s_minus_p, amplitude))
            again = pick_both(record)
            for p_sample, s_minus_p, amplitude in items:
                s_sample = p_sample + s_minus_p
                added.append(
                    dict(
                        t=round((p_sample + offset) / rate, 2),
                        number=each,
                        true=amplitude,
                        broad=peak(record, p_sample),
                        high=peak(record_high, p_sample),
                        found={
                            arm: [
                                near(again[arm], "P", p_sample) and not near(found[arm], "P", p_sample),
                                near(again[arm], "S", s_sample) and not near(found[arm], "S", s_sample),
                            ]
                            for arm in again
                        },
                        occupied=near(found["as recorded"], "P", p_sample) or near(found["as recorded"], "S", s_sample),
                    )
                )
        if number % 12 == 0:
            print(f"{station} {shock}: {number}/{n_chunks} chunks, {len(added)} added", flush=True)

    target = Path("/data/results/early") / tag / shock
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{station}.json").write_text(
        json.dumps(
            dict(
                station=station,
                shock=shock,
                origin_s=1800.0,
                grid_s=grid / rate,
                background=background,
                picks=picks,
                added=added,
                calibration=calibration,
                sigma0=sigma0,
            )
        )
    )
    volume.commit()
    return f"{station} {shock}"


@app.local_entrypoint()
def early(stations: str = RIDGECREST_STATIONS, shocks: str = "m64,m71", model: str = "dprnn-3", tag: str = "v2"):
    """Both mainshocks at every station: ``modal run --detach benchmark/modal_app.py::early``."""
    jobs = [(station, shock, "aftershock", model) for shock in shocks.split(",") for station in stations.split(",")]
    for outcome in early_station.starmap(jobs, kwargs=dict(tag=tag), return_exceptions=True):
        print("done:", outcome, flush=True)


@app.local_entrypoint()
def sequence(stations: str = RIDGECREST_STATIONS, hours: int = 55, model: str = "dprnn-3"):
    """Run every station of the sequence in parallel: ``modal run --detach benchmark/modal_app.py::sequence``."""
    jobs = [(station, "2019-07-04T17:00:00", hours, "aftershock", model) for station in stations.split(",")]
    for outcome in sequence_station.starmap(jobs, return_exceptions=True):
        print("done:", outcome, flush=True)


@app.function(image=image, volumes={"/data": volume}, gpu="L40S", timeout=3600, cpu=8, memory=32768)
def evaluate_components(task: str = "aftershock", three: str = "dprnn-3c", one: str = "dprnn-3", limit: int = 2000):
    """Compare a three-component model with a one-component model on the same three-component mixtures.

    The one-component model separates each component on its own. Both are scored per component, each
    with its best output order, so the comparison does not depend on how outputs are ordered.
    """
    import json
    import sys

    import numpy as np
    import torch

    sys.path.insert(0, "/repo/benchmark")
    from presets import SAMPLING_RATE, TASKS

    from sedenoss import Separator
    from sedenoss.data import MixtureDataset, load_traces
    from sedenoss.loss import PITLoss, si_sdr

    settings = TASKS[task]["data"]
    dataset = MixtureDataset(
        load_traces(DATA / "eq_test.npy", None),
        load_traces(DATA / "noise_test.npy", None),
        mode=settings["mode"],
        sampling_rate=SAMPLING_RATE,
        snr_db=(settings["snr_db_min"], settings["snr_db_max"]),
        noise_fraction=settings.get("noise_fraction", 0.5),
        n_sources=settings.get("n_sources", 2),
        noise_snr_db=(settings.get("noise_snr_db_min", 0.0), settings.get("noise_snr_db_max", 20.0)),
        max_delay=settings["max_delay"],
        augment=False,
        seed=2026,
    )
    n_items = min(limit, len(dataset))
    sources = torch.stack([dataset[i] for i in range(n_items)])  # [n, sources, 3, T]
    mixtures = sources.sum(1)  # [n, 3, T]
    metric = PITLoss("si_sdr", permutation_invariant=True)

    def improvement(estimates: torch.Tensor) -> torch.Tensor:
        """Gain per item and component, each component with its best output order: [n, 3]."""
        out = []
        for c in range(3):
            truth, mixture = sources[:, :, c], mixtures[:, c]
            _, _, score = metric(estimates[:, :, c], truth)
            out.append(score - si_sdr(mixture.unsqueeze(1).expand_as(truth), truth).mean(-1))
        return torch.stack(out, 1)

    def run(module, data: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.cat([module(data[i : i + 64].cuda()).float().cpu() for i in range(0, len(data), 64)])

    result = dict(task=task, n_mixtures=n_items, models={})
    together = Separator.load_from_checkpoint(RUNS / task / three / "best.ckpt", map_location="cuda").eval()
    alone = Separator.load_from_checkpoint(RUNS / task / one / "best.ckpt", map_location="cuda").eval()
    estimates = {
        three: run(together, mixtures),
        one: run(alone, mixtures.reshape(-1, mixtures.shape[-1]))
        .reshape(n_items, 3, -1, mixtures.shape[-1])
        .transpose(1, 2),
    }
    for name, estimate in estimates.items():
        gain = improvement(estimate)
        row = {f"component {c}": float(gain[:, i].mean()) for i, c in enumerate("ZNE")}
        row["all components"] = float(gain.mean())
        boot = np.random.default_rng(0).integers(n_items, size=(1000, n_items))
        row["all components ci95"] = np.percentile(gain.mean(1).numpy()[boot].mean(1), [2.5, 97.5]).tolist()
        result["models"][name] = row
        print(name, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    # One order for the whole station, which is what the three-component model is trained for.
    _, _, joint = metric(estimates[three].flatten(2), sources.flatten(2))
    baseline = si_sdr(mixtures.flatten(1).unsqueeze(1).expand(-1, sources.shape[1], -1), sources.flatten(2)).mean(-1)
    result["models"][three]["one order for the station"] = float((joint - baseline).mean())
    print("one order for the station:", round(result["models"][three]["one order for the station"], 2), flush=True)
    Path(f"/data/results/components_{task}.json").write_text(json.dumps(result, indent=1))
    volume.commit()
    return result


@app.function(image=seisbench_image, volumes={"/data": volume}, gpu="L40S", timeout=4 * 3600, cpu=8, memory=32768)
def cdiffsd_table(
    models: str = "dprnn-deep,tf", task: str = "denoise", seed: int = 0, start: int = 700, length: int = 3000
):
    """Score denoising models the way Table 1 of Trappolini et al. (2024, CDiffSD) is built.

    What follows the paper: the test earthquakes and noise of its Zenodo record, each trace divided by
    its peak over the three components, noisy = earthquake + NRF * noise with NRF drawn from
    0.40, 0.41 ... 0.65, 30 s windows, median output SNR as 10 log10(std after P / std before P),
    median zero-lag correlation with the clean earthquake, and PhaseNet recall within 50 samples of
    the STEAD arrival labels.

    What the paper and its code leave open, and is chosen here: the window starts at sample 700 (the
    only value in the authors' configuration), earthquake i is paired with noise i (modulo the number
    of usable noise traces), the NRF draw is seeded, the SNR windows are everything before and after
    the labelled P, and the PhaseNet weights and threshold are those that best reproduce the paper's
    own recall for the clean and the noisy records (0.98 and 0.55 for P, 0.93 and 0.87 for S). That
    choice uses no denoised output. Every model denoises one component at a time.
    """
    import json
    import sys

    import numpy as np
    import pandas as pd
    import torch

    sys.path.insert(0, "/repo/benchmark")
    import obspy
    import seisbench.models as sbm

    from sedenoss import Separator

    earthquakes = np.load(DATA / "eq_test.npy")  # [n, 3, 6000], Z N E
    noise = np.load(DATA / "noise_test.npy")
    meta = pd.read_csv(DATA / "eq_test_meta.csv")
    n = len(earthquakes)
    assert len(meta) == n
    p_label = meta["p_arrival_sample"].to_numpy().astype(int) - start
    s_label = meta["s_arrival_sample"].to_numpy().astype(int) - start
    rng = np.random.default_rng(seed)
    nrf = rng.integers(40, 66, size=n) / 100.0
    noise = noise[np.arange(n) % len(noise)]
    earthquakes = earthquakes / np.abs(earthquakes).max(axis=(1, 2), keepdims=True)
    noise = noise / np.abs(noise).max(axis=(1, 2), keepdims=True) * nrf[:, None, None]
    window = slice(start, start + length)
    clean = earthquakes[:, :, window].astype(np.float32)
    noise = noise[:, :, window].astype(np.float32)
    noisy = clean + noise
    print(
        f"{n} test records, {len(np.unique(np.arange(n) % len(noise)))} noise traces, window {length} samples",
        flush=True,
    )

    def per_component(fn, data):
        """Apply a one-component denoiser to every component: [n, 3, T] -> [n, 3, T]."""
        flat = torch.from_numpy(data.reshape(-1, data.shape[-1]))
        return fn(flat).numpy().reshape(data.shape)

    def with_model(module):
        def fn(flat):
            with torch.no_grad():
                return torch.cat([module(flat[i : i + 96].cuda())[:, 0].float().cpu() for i in range(0, len(flat), 96)])

        return fn

    def deepdenoiser(flat):
        model = sbm.DeepDenoiser.from_pretrained("original").cuda().eval()
        out = np.zeros(flat.shape, dtype=np.float32)
        for begin in range(0, len(flat), 100):
            stream = obspy.Stream(
                [
                    obspy.Trace(
                        flat[i].numpy().astype(np.float64),
                        header=dict(network="XX", station=f"S{i - begin:03d}", channel="HHZ", sampling_rate=100.0),
                    )
                    for i in range(begin, min(begin + 100, len(flat)))
                ]
            )
            for tr in model.annotate(stream):
                data = tr.data[: flat.shape[-1]]
                out[begin + int(tr.stats.station[1:]), : len(data)] = data
            if begin % 3000 == 0:
                print(f"DeepDenoiser {begin}/{len(flat)}", flush=True)
        return torch.from_numpy(out)

    records = {"earthquake (clean)": clean, "earthquake + noise (input)": noisy}
    records["DeepDenoiser (SeisBench, pretrained)"] = per_component(deepdenoiser, noisy)
    quiet = {}
    for name in models.split(","):
        run_task, _, run_name = name.rpartition("/")  # "dprnn-deep" or "denoise-full/dprnn-deep"
        checkpoint = RUNS / (run_task or task) / run_name / "best.ckpt"
        module = Separator.load_from_checkpoint(checkpoint, map_location="cuda").eval()
        if module.hparams.permutation_invariant:
            raise ValueError(f"{name} has no fixed output order, so its earthquake output is not known")
        records[name] = per_component(with_model(module), noisy)
        # Noise alone in, as in the paper's section 5: the output should stay within 0.02 of zero
        # when the input noise has peak 1.
        alone = noise / np.abs(noise).max(axis=(1, 2), keepdims=True)
        out = per_component(with_model(module), alone.astype(np.float32))
        quiet[name] = float((np.abs(out).max(axis=2) <= 0.02).mean())
        print("denoised with", name, "noise-only outputs within 0.02:", round(quiet[name], 3), flush=True)

    def probabilities(weights, data):
        picker = sbm.PhaseNet.from_pretrained(weights).cuda().eval()
        order = [picker.labels.index(c) for c in "PS"]
        x = torch.from_numpy(data)
        x = torch.nn.functional.pad(x, (0, picker.in_samples - x.shape[-1]))
        x = x - x.mean(-1, keepdim=True)
        x = x / (x.std(-1, keepdim=True) + 1e-10)
        with torch.no_grad():
            out = torch.cat([picker(x[i : i + 256].cuda()).cpu() for i in range(0, len(x), 256)])
        return out[:, order, : data.shape[-1]].numpy()  # [n, 2, T], P then S

    def picks(prob, threshold):
        """Recall and residuals of picks within 50 samples of the label."""
        out = {}
        for k, (phase, label) in enumerate((("P", p_label), ("S", s_label))):
            valid = (label >= 50) & (label < length - 50)
            hit, residual = [], []
            for i in np.where(valid)[0]:
                near = prob[i, k, label[i] - 50 : label[i] + 51]
                found = near.max() >= threshold
                hit.append(found)
                if found:
                    residual.append(int(near.argmax()) - 50)
            hit = np.array(hit)
            boot = np.random.default_rng(0).integers(len(hit), size=(500, len(hit)))
            out[phase] = dict(
                recall=float(hit.mean()),
                recall_ci95=np.percentile(hit[boot].mean(1), [2.5, 97.5]).tolist(),
                residual_mean=float(np.mean(residual)) if residual else None,
                residual_std=float(np.std(residual)) if residual else None,
                n=int(valid.sum()),
            )
        return out

    anchors = {"earthquake (clean)": (0.98, 0.93), "earthquake + noise (input)": (0.55, 0.87)}
    grid, best = {}, None
    for weights in ("original", "stead"):
        probs = {name: probabilities(weights, records[name]) for name in anchors}
        for threshold in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            got = {name: picks(probs[name], threshold) for name in anchors}
            miss = sum(
                abs(got[name]["P"]["recall"] - a[0]) + abs(got[name]["S"]["recall"] - a[1])
                for name, a in anchors.items()
            )
            grid[f"{weights} {threshold}"] = dict(
                miss=miss, **{name: [got[name]["P"]["recall"], got[name]["S"]["recall"]] for name in anchors}
            )
            if best is None or miss < best[0]:
                best = (miss, weights, threshold)
    for key, row in grid.items():
        print(
            "picker",
            key,
            {k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3)) for k, v in row.items()},
            flush=True,
        )
    _, weights, threshold = best
    print(f"picker chosen from the paper's clean and noisy recall: {weights}, threshold {threshold}", flush=True)

    def waveform_scores(estimate):
        out = {}
        for c, component in enumerate("ZNE"):
            ratio, cc = [], []
            for i in range(n):
                p = p_label[i]
                if p < 20 or p > length - 20:
                    continue
                x = estimate[i, c]
                ratio.append(10 * np.log10((x[p:].std() + 1e-20) / (x[:p].std() + 1e-20)))
                a, b = x - x.mean(), clean[i, c] - clean[i, c].mean()
                cc.append(float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-20)))
            out[component] = dict(snr_median_db=float(np.median(ratio)), cc_median=float(np.median(cc)))
        out["all"] = dict(
            snr_median_db=float(np.mean([out[c]["snr_median_db"] for c in "ZNE"])),
            cc_median=float(np.mean([out[c]["cc_median"] for c in "ZNE"])),
        )
        return out

    rows = {}
    for name, estimate in records.items():
        rows[name] = dict(waveform=waveform_scores(estimate), picks=picks(probabilities(weights, estimate), threshold))
        if name in quiet:
            rows[name]["noise_only_within_0.02"] = quiet[name]
        w, k = rows[name]["waveform"], rows[name]["picks"]
        print(
            f"{name}: SNR {w['all']['snr_median_db']:.2f} dB (E {w['E']['snr_median_db']:.2f}), "
            f"CC {w['all']['cc_median']:.3f} (E {w['E']['cc_median']:.3f}), "
            f"P recall {k['P']['recall']:.3f} ({k['P']['residual_mean']:.2f} +- "
            f"{k['P']['residual_std']:.2f}), S recall {k['S']['recall']:.3f}",
            flush=True,
        )
    published = {
        "earthquake (clean)": dict(P=0.98, S=0.93),
        "earthquake + noise (input)": dict(P=0.55, S=0.87),
        "DeepDenoiser (retrained by the authors)": dict(
            snr=11.796, cc=0.891, P=0.60, S=0.89, P_mean=-1.22, P_std=17.18
        ),
        "CDiffSD direct, 300 steps": dict(snr=13.900, cc=0.948, P=0.84, S=0.91, P_mean=-5.97, P_std=18.24),
        "CDiffSD sampling, 300 steps": dict(snr=13.928, cc=0.943, P=0.90, S=0.92, P_mean=-0.41, P_std=13.90),
        "CDiffSD noise-only within 0.02": dict(direct=0.603, sampling=0.886),
    }
    result = dict(
        n=n,
        seed=seed,
        start=start,
        length=length,
        picker=dict(weights=weights, threshold=threshold, grid=grid),
        rows=rows,
        published=published,
    )
    Path(f"/data/results/cdiffsd_table{'' if task == 'denoise' else '_' + task}.json").write_text(
        json.dumps(result, indent=1)
    )
    volume.commit()
    return result


@app.function(image=seisbench_image, volumes={"/data": volume}, timeout=12 * 3600, cpu=4, memory=32768)
def fetch_seisbench(name: str = "GEOFON"):
    """Download one SeisBench benchmark dataset to the volume and print what it holds."""
    import os

    os.environ["SEISBENCH_CACHE_ROOT"] = "/data/seisbench"
    import seisbench.data as sbd

    dataset = getattr(sbd, name)()
    meta = dataset.metadata
    print(f"{name}: {len(dataset)} traces, columns {list(meta.columns)}", flush=True)
    for column in (
        "trace_sampling_rate_hz",
        "source_magnitude",
        "path_ep_distance_deg",
        "path_ep_distance_km",
        "split",
    ):
        if column in meta:
            values = meta[column]
            print(column, values.describe().to_dict() if values.dtype != object else values.value_counts().to_dict())
    volume.commit()
    return len(dataset)


@app.function(image=association_image, volumes={"/data": volume}, timeout=3 * 3600, cpu=16, memory=32768)
def associate(
    task: str = "aftershock",
    models: str = "dprnn-3,tf",
    scrambles: int = 3,
    catalogue: str = "picks_20190704T1733_61.xml",
    stations: str = RIDGECREST_STATIONS,
):
    """Associate the saved Ridgecrest picks into earthquakes, with chance controls (see benchmark/associate.py)."""
    import json
    import sys
    import urllib.request

    sys.path.insert(0, "/repo/benchmark")
    import associate as association

    table = Path("/data/ridgecrest/stations.txt")
    if not table.exists():
        url = (
            "https://service.scedc.caltech.edu/fdsnws/station/1/query?network=CI&channel=HHZ&level=station"
            f"&format=text&station={stations}&starttime=2019-07-04T00:00:00&endtime=2019-07-05T00:00:00"
        )
        request = urllib.request.Request(url, headers={"User-Agent": "seismology-benchmark/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response:
            table.write_bytes(response.read())
    result = association.run(
        f"/data/results/ridgecrest_{task}_picks.json",
        f"/data/ridgecrest/{catalogue}",
        str(table),
        models=models,
        scrambles=scrambles,
    )
    Path(f"/data/results/associate_{task}.json").write_text(json.dumps(result, indent=1))
    volume.commit()
    return {
        level: {
            arm: (row["events"], row["catalogue_found"], row["new"], row["by_chance"]["mean"])
            for arm, row in rows.items()
        }
        for level, rows in result["levels"].items()
    }


@app.function(image=base, volumes={"/data": volume}, timeout=2 * 3600, cpu=8, memory=8192)
def fetch_ridgecrest(days: str = "2019-185,2019-186,2019-187", stations: str = RIDGECREST_STATIONS):
    """Cache continuous broadband records (SCEDC open data on AWS) for whole days on the Volume."""
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    cache = Path("/data/ridgecrest")
    cache.mkdir(parents=True, exist_ok=True)
    jobs = []
    for day in days.split(","):
        year, julian = day.split("-")
        for station in stations.split(","):
            for c in "ZNE":
                name = f"CI{station:_<5}HH{c}___{year}{julian}.ms"
                url = f"https://scedc-pds.s3.us-west-2.amazonaws.com/continuous_waveforms/{year}/{year}_{julian}/{name}"
                jobs.append((url, cache / name))

    def get(job) -> str:
        url, target = job
        if target.exists():
            return "cached"
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "seismology-benchmark/1.0"})
            with urllib.request.urlopen(request, timeout=300) as response:
                target.write_bytes(response.read())
            return "fetched"
        except Exception as error:
            return f"FAILED {target.name}: {type(error).__name__}"

    with ThreadPoolExecutor(8) as pool:
        outcome = list(pool.map(get, jobs))
    volume.commit()
    summary = {k: outcome.count(k) for k in ("cached", "fetched")}
    summary["failed"] = [o for o in outcome if o.startswith("FAILED")]
    print(summary, flush=True)
    return summary


@app.function(image=seisbench_image, volumes={"/data": volume}, gpu="L40S", timeout=5 * 3600, cpu=8, memory=32768)
def injection(
    task: str = "separate",
    models: str = "tf,dprnn-deep",
    start: str = "2019-07-04T17:33:00",
    minutes: int = 61,
    stations: str = RIDGECREST_STATIONS,
    passes: int = 6,
    levels_db: str = "10,20,30,40,50,60",
    spacing_s: float = 30.0,
    picker: str = "stead",
    threshold: float = 0.3,
    tolerance_s: float = 0.5,
    seed: int = 2026,
    tag: str = "m64",
):
    """Measured blindness: how often is a known small earthquake found in a real aftershock record?

    Real earthquakes from the held-out set are added to the continuous records of
    the hour after a large earthquake, at known times and sizes, one every
    ``spacing_s``. Each is counted as found when the picker reports its P (or S)
    within the tolerance and reported nothing there before the event was added.
    Sizes are peak amplitudes relative to the station's noise before the large
    earthquake. One row is stored per added event, so detection probability can be
    tabulated against size, time since the large earthquake, and the local
    background at that moment.
    """
    import csv
    import json
    import sys
    import time

    import numpy as np
    import obspy
    import seisbench.models as sbm
    import torch
    from scipy.signal import butter, sosfiltfilt

    sys.path.insert(0, "/repo/benchmark")
    from overlap import PHASES, merge_picks, separate_windows

    from sedenoss import Separator

    rate, window, hop = 100.0, 6000, 3000
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = obspy.UTCDateTime(start)
    t1 = t0 + 60 * minutes
    n_samples = int((t1 - t0) * rate)
    cache = Path("/data/ridgecrest")
    tolerance = tolerance_s * rate
    levels = [float(x) for x in levels_db.split(",")]
    rng = np.random.default_rng(seed)

    # Templates: clean held-out events at local distances, cut 3 s before P to 27 s after, unit peak.
    events = np.load(DATA / "eq_test.npy", mmap_mode="r")
    csv.field_size_limit(10**9)
    with open(DATA / "eq_test_meta.csv") as handle:
        meta = list(csv.DictReader(handle))
    sos = butter(4, [1.0, 45.0], btype="bandpass", fs=rate, output="sos")
    before, length = 300, 3000
    templates = []
    for index in rng.permutation(len(meta)):
        row = meta[index]
        if not row["s_arrival_sample"]:
            continue
        p_at, s_at = int(float(row["p_arrival_sample"])), int(float(row["s_arrival_sample"]))
        if not (before + 200 <= p_at and 100 <= s_at - p_at <= 1200 and p_at - before + length <= events.shape[-1]):
            continue
        trace = sosfiltfilt(sos, np.asarray(events[index], dtype=np.float64) - events[index].mean(-1, keepdims=True))
        quiet = trace[:, : p_at - 100].std()
        peak = np.abs(trace[:, p_at:]).max()
        if quiet <= 0 or peak / quiet < 100:  # the template's own noise must stay far below what it is added to
            continue
        cut = trace[:, p_at - before : p_at - before + length] / peak
        taper = np.ones(length)
        taper[:100] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 100))
        taper[-300:] = 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, 300))
        templates.append((cut * taper, s_at - p_at))
        if len(templates) == 300:
            break
    print(f"{len(templates)} templates", flush=True)

    reference_file = cache / f"picks_{t0.strftime('%Y%m%dT%H%M')}_{minutes}.xml"
    analyst: dict[str, list[tuple[float, float]]] = {}  # station -> [(P sample, magnitude)]
    if reference_file.exists():
        for event in obspy.read_events(str(reference_file)):
            magnitude = event.preferred_magnitude() or (event.magnitudes[0] if event.magnitudes else None)
            for pk in event.picks:
                if (pk.phase_hint or "")[:1].upper() == "P" and t0 <= pk.time < t1 and magnitude:
                    analyst.setdefault(pk.waveform_id.station_code, []).append(((pk.time - t0) * rate, magnitude.mag))

    net = sbm.PhaseNet.from_pretrained(picker).eval()
    modules = {
        name: Separator.load_from_checkpoint(RUNS / task / name / "best.ckpt", map_location="cpu").eval().to(device)
        for name in models.split(",")
    }

    def pick(data: np.ndarray) -> list[tuple[str, float]]:
        stream = obspy.Stream(
            [
                obspy.Trace(
                    np.ascontiguousarray(data[i], dtype=np.float32),
                    dict(network="CI", station="X", channel=f"HH{c}", sampling_rate=rate, starttime=t0),
                )
                for i, c in enumerate("ZNE")
            ]
        )
        out = net.classify(stream, P_threshold=threshold, S_threshold=threshold)
        return [(k.phase, (k.peak_time - t0) * rate) for k in out.picks if k.phase in PHASES]

    def pick_all(data: np.ndarray) -> dict[str, list[tuple[str, float]]]:
        """Picks on the record as it is and on each model's separated outputs."""
        arms = {"as recorded": merge_picks(pick(data), tolerance)}
        begins = list(range(0, data.shape[1] - window + 1, hop))
        segments = np.stack([data[:, b : b + window] for b in begins]).astype(np.float32)  # [windows, 3, T]
        for name, module in modules.items():
            out = separate_windows(module, segments, rate, device)
            picks = []
            for w, begin in enumerate(begins):
                estimate = out[w]
                low = 0 if begin == 0 else window // 4
                high = window if begin + window + hop > data.shape[1] else 3 * window // 4
                for k in range(estimate.shape[1]):
                    scale = np.abs(segments[w]).max() / max(np.abs(estimate[:, k]).max(), 1e-12)
                    picks += [(ph, x + begin) for ph, x in pick(estimate[:, k] * min(scale, 1e6)) if low <= x < high]
            arms[name] = merge_picks(picks, tolerance)
        return arms

    def near(picks, phase: str, sample: float) -> bool:
        return any(ph == phase and abs(x - sample) <= tolerance for ph, x in picks)

    store = Path("/data/results/injection_parts") / f"{tag}_{task}_{models.replace(',', '+')}_{passes}_{levels_db}"
    store.mkdir(parents=True, exist_ok=True)
    rows, calibration, began = [], {}, time.time()
    for station in stations.split(","):
        part = store / f"{station}.json"
        if part.exists():
            saved = json.loads(part.read_text())
            rows += saved["rows"]
            calibration[station] = saved["calibration"]
            continue
        try:
            stream = obspy.Stream()
            for c in "ZNE":
                stream += obspy.read(str(cache / f"CI{station:_<5}HH{c}___{t0.year}{t0.julday:03d}.ms"))
            stream.merge(fill_value=0)
            stream.detrend("demean")
            stream.filter("bandpass", freqmin=1.0, freqmax=45.0, zerophase=True)
            stream.trim(t0, t1, pad=True, fill_value=0)
            data = np.stack([stream.select(channel=f"HH{c}")[0].data[:n_samples] for c in "ZNE"]).astype(np.float64)
        except Exception as error:
            print(f"{station}: skipped ({type(error).__name__}: {error})", flush=True)
            continue
        sigma0 = float(data[:, :4000].std())  # the 40 s before the large earthquake
        baseline = pick_all(data)
        peaks = [
            (mag, float(np.abs(data[:, int(x) : int(x) + 1500]).max()))
            for x, mag in analyst.get(station, [])
            if 0 <= x < n_samples - 1500
        ]
        station_rows = []
        for number in range(passes):
            record = data.copy()
            added = []
            offset = 60.0 + spacing_s * number / passes
            for centre in np.arange(offset, 60 * minutes - 35.0, spacing_s):
                p_sample = int((centre + rng.uniform(-2, 2)) * rate)
                wave, s_minus_p = templates[rng.integers(len(templates))]
                level = levels[rng.integers(len(levels))]
                amplitude = sigma0 * 10 ** (level / 20)
                begin = p_sample - before
                record[:, begin : begin + length] += amplitude * wave
                added.append(
                    dict(
                        station=station,
                        number=number,
                        p_s=p_sample / rate,
                        s_minus_p_s=s_minus_p / rate,
                        level_db=level,
                        amplitude=amplitude,
                        sigma0=sigma0,
                        local_rms=float(data[:, p_sample - 500 : p_sample].std()),
                        local_peak=float(np.abs(data[:, p_sample - 500 : p_sample + 1000]).max()),
                    )
                )
            found = pick_all(record)
            for item in added:
                p_sample, s_sample = item["p_s"] * rate, (item["p_s"] + item["s_minus_p_s"]) * rate
                item["found"] = {
                    name: [
                        near(picks, "P", p_sample) and not near(baseline[name], "P", p_sample),
                        near(picks, "S", s_sample) and not near(baseline[name], "S", s_sample),
                    ]
                    for name, picks in found.items()
                }
                item["occupied"] = [
                    near(baseline["as recorded"], "P", p_sample),
                    near(baseline["as recorded"], "S", s_sample),
                ]
            station_rows += added
            print(
                station,
                "pass",
                number,
                len(added),
                "added;",
                {
                    name: round(float(np.mean([a["found"][name][0] or a["found"][name][1] for a in added])), 3)
                    for name in found
                },
                f"{time.time() - began:.0f} s",
                flush=True,
            )
        part.write_text(json.dumps(dict(rows=station_rows, calibration=peaks)))
        volume.commit()
        rows += station_rows
        calibration[station] = peaks

    out = Path("/data/results")
    (out / f"injection_{tag}_{task}.json").write_text(
        json.dumps(
            dict(
                task=task,
                models=models.split(","),
                window=f"{t0} + {minutes} min",
                levels_db=levels,
                spacing_s=spacing_s,
                picker=f"PhaseNet ({picker}, SeisBench)",
                threshold=threshold,
                tolerance_s=tolerance_s,
                rows=rows,
                magnitude_calibration=calibration,
            )
        )
    )
    volume.commit()
    summary = {}
    for level in levels:
        chosen = [r for r in rows if r["level_db"] == level]
        summary[f"{level:.0f} dB"] = {
            name: round(float(np.mean([r["found"][name][0] or r["found"][name][1] for r in chosen])), 3)
            for name in ["as recorded", *modules]
        } | {"n": len(chosen)}
    print(json.dumps(summary, indent=1))
    return summary


@app.function(image=image, volumes={"/data": volume}, timeout=1800, cpu=4, memory=32768)
def inspect():
    """Print basic facts about the prepared arrays and return a figure of example traces."""
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    names = {}
    for name in FILES:
        array = np.load(DATA / f"{name}.npy", mmap_mode="r")
        peak = np.abs(array[:2000, 0]).max(axis=1)
        print(name, array.shape, array.dtype, "peak |Z| quantiles", np.quantile(peak, [0.01, 0.5, 0.99]), flush=True)
        if not (DATA / f"{name}_meta.csv").exists():
            print(name, "has no metadata file yet", flush=True)
            continue
        meta = pd.read_csv(
            DATA / f"{name}_meta.csv",
            usecols=lambda c: (
                c
                in (
                    "trace_name",
                    "trace_category",
                    "p_arrival_sample",
                    "s_arrival_sample",
                    "snr_db",
                    "source_magnitude",
                )
            ),
        )
        names[name] = set(meta.get("trace_name", []))
        print(meta.describe(include="all").T.to_string(), flush=True)
    for a in names:
        for b in names:
            if a < b:
                print(f"shared trace names {a} & {b}: {len(names[a] & names[b])}", flush=True)
    fig, axes = plt.subplots(6, 2, figsize=(14, 10), sharex=True)
    for col, name in enumerate(("eq_test", "noise_test")):
        array = np.load(DATA / f"{name}.npy", mmap_mode="r")
        for row in range(6):
            axes[row, col].plot(array[row * 7, 0], lw=0.5, color="k")
        axes[0, col].set_title(name + " (Z component)")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=80)
    return buffer.getvalue()


@app.local_entrypoint()
def inspect_local(out: str = "inspect.png"):
    Path(out).write_bytes(inspect.remote())
