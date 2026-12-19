"""Mirror benchmark telemetry from the Modal Volume into a local Trackio dashboard.

    uv run --no-project --with trackio==0.47.0 --with modal python benchmark/trackio_mirror.py --watch
    benchmark/dashboard.sh

One Trackio project per task (``sedenoss-denoise``, ``sedenoss-separate``), one
run per model. Scalars go to Metrics, hardware samples to System Metrics (with
the time they were measured on the GPU machine), and figures to Media. A run
called ``leaderboard`` holds the comparison: a table under Media & Tables and a
status report under Alerts & Reports, both replaced on every pass. Finished and
stalled runs raise alerts.

The JSONL files on the Volume are the record; the local Trackio database is
only a viewer and can be rebuilt from them at any time. Everything stays on
this machine: no Space, no dataset upload, no telemetry.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

VOLUME = "sedenoss-benchmark"
BOARD = "leaderboard"
QUALITY = "val/si_sdr_improvement_db"
STALLED_AFTER = 480  # seconds without a hardware sample (they arrive every 15 s, commits every 120 s)


def fetch(target: Path) -> Path:
    """Download the telemetry folder from the Volume (bounded by a hard timeout)."""
    subprocess.run(
        ["modal", "volume", "get", "--force", VOLUME, "/telemetry", str(target)],
        check=True,
        timeout=600,
        capture_output=True,
    )
    return target / "telemetry"


def complete_lines(path: Path) -> list[dict]:
    """Parsed rows of a JSONL file, ignoring a last line that is still being written."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]


def expected_models() -> list[str]:
    try:
        from presets import MODELS
    except ImportError:
        return []
    return list(MODELS)


def finite(metrics: dict) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in metrics.values())


def age_seconds(timestamp: str) -> float:
    return (datetime.now(timezone.utc) - datetime.fromisoformat(timestamp)).total_seconds()


def standing(config: dict, rows: list[dict], system: list[dict]) -> dict:
    """Where one run stands, from its own telemetry only."""
    validations = [r for r in rows if QUALITY in r["metrics"]]
    best = max(validations, key=lambda r: r["metrics"][QUALITY], default=None)
    last = system[-1]["metrics"] if system else {}
    hours = max([r["metrics"].get("time/hours", 0.0) for r in rows[-1:]] + [last.get("run/hours", 0.0)])
    stamps = [r["timestamp"] for r in rows[-1:] + system[-1:]]
    idle = min(map(age_seconds, stamps)) if stamps else float("inf")
    budget = float(config.get("hours", 0.0))
    status = (
        "finished"
        if budget and hours >= 0.985 * budget
        else "stopped"
        if idle > 4 * STALLED_AFTER
        else "stalled"
        if idle > STALLED_AFTER
        else "training"
    )
    recent = [r["metrics"]["gpu/utilization_pct"] for r in system[-20:] if "gpu/utilization_pct" in r["metrics"]]
    return dict(
        status=status,
        hours=hours,
        budget=budget,
        idle=idle,
        parameters=config.get("parameters", 0) / 1e6,
        best=best["metrics"][QUALITY] if best else None,
        best_hours=best["metrics"].get("time/hours") if best else None,
        latest=validations[-1]["metrics"][QUALITY] if validations else None,
        validations=len(validations),
        step=rows[-1]["step"] if rows else 0,
        steps_per_sec=last.get("run/steps_per_sec"),
        gpu=sum(recent) / len(recent) if recent else None,
        usd=last.get("run/usd_estimate", 0.0),
        last_seen=max(stamps) if stamps else None,
    )


def _num(value, digits=2, suffix=""):
    return "-" if value is None else f"{value:.{digits}f}{suffix}"


def publish_board(project: str, task: str, standings: dict[str, dict], expected: list[str], fresh: bool) -> None:
    """Replace the comparison table and status report of one project.

    ``fresh`` recreates the comparison run, which keeps it last in the run list
    (and the model colours fixed) when a model joins late.
    """
    import sqlite3

    import trackio
    from trackio.sqlite_storage import SQLiteStorage

    ranked = sorted(standings.items(), key=lambda kv: -(kv[1]["best"] if kv[1]["best"] is not None else -1e9))
    reference = standings.get("dprnn-paper", {}).get("best")
    columns = [
        "rank",
        "model",
        "status",
        "best val SI-SDRi (dB)",
        "vs dprnn-paper (dB)",
        "reached at (h)",
        "latest (dB)",
        "hours used",
        "steps",
        "steps/s",
        "GPU %",
        "params (M)",
        "cost so far ($)",
    ]
    data = []
    for rank, (name, s) in enumerate(ranked, 1):
        gain = None if s["best"] is None or reference is None else s["best"] - reference
        data.append(
            [
                rank,
                name,
                s["status"],
                _num(s["best"]),
                "-" if gain is None else f"{gain:+.2f}",
                _num(s["best_hours"]),
                _num(s["latest"]),
                f"{s['hours']:.2f} / {s['budget']:g}",
                s["step"],
                _num(s["steps_per_sec"], 1),
                _num(s["gpu"], 0),
                _num(s["parameters"]),
                _num(s["usd"]),
            ]
        )
    queued = [name for name in expected if name not in standings]
    data += [["-", name, "queued", "-", "-", "-", "-", "-", 0, "-", "-", "-", "-"] for name in queued]

    total = sum(s["usd"] for s in standings.values())
    intro = [
        f"# {task}: benchmark status",
        f"Updated {time.strftime('%H:%M:%S %Z')}. Every model gets the same GPU time, so compare validation "
        "SI-SDR improvement against **time** (X-axis: time), not against step. Validation mixtures are seeded: "
        "every model is scored on the same examples.",
        f"Compute so far in this project: **${total:.2f}** (Modal L40S list price, estimate). Loss charts are "
        "not comparable across models: the paper model trains on SI-SDR, the others on SNR. The same numbers "
        "as a table are under Media & Tables; hardware and cost curves under System Metrics.",
    ]
    scored = [(n, s) for n, s in ranked if s["best"] is not None]
    if scored:
        name, s = scored[0]
        lead = f"## Leader: {name} at {s['best']:.2f} dB"
        if reference is not None and name != "dprnn-paper":
            lead += f" ({s['best'] - reference:+.2f} dB vs the paper model)"
        intro.append(lead)
    runs = []
    for name, s in ranked:
        runs.append(
            f"- **{name}** ({s['status']}): best {_num(s['best'], 2, ' dB')} after "
            f"{_num(s['best_hours'], 2, ' h')}, {s['hours']:.2f} of {s['budget']:g} h used, "
            f"{s['validations']} validations, {_num(s['steps_per_sec'], 1)} steps/s, "
            f"GPU {_num(s['gpu'], 0, ' %')}, ${s['usd']:.2f}"
        )
    runs += [f"- **{name}** (queued): waiting for a free GPU" for name in queued]
    report = "\n\n".join(intro) + "\n\n" + "\n".join(runs)

    ids = [f"{project}:board:table", f"{project}:board:report"]
    database = SQLiteStorage.get_project_db_path(project)
    if fresh:
        SQLiteStorage.delete_run(project, BOARD)
    elif Path(database).exists():
        with sqlite3.connect(database, timeout=30) as connection:
            connection.execute("DELETE FROM metrics WHERE log_id IN (?, ?)", ids)
    table = trackio.Table(columns=columns, data=data)
    SQLiteStorage.bulk_log(
        project=project,
        run=BOARD,
        run_id=BOARD,
        config=dict(task=task, kind="comparison, not a training run"),
        metrics_list=[
            {"leaderboard": table._to_dict(project, BOARD, 0)},
            {"status": trackio.Markdown(report)._to_dict()},
        ],
        steps=[0, 0],
        log_ids=ids,
    )

    titles, texts, levels, alert_ids = [], [], [], []
    for name, s in standings.items():
        if s["status"] == "finished":
            titles.append(f"{name} finished its {s['budget']:g} h budget")
            texts.append(f"Best validation SI-SDR improvement {_num(s['best'], 2, ' dB')}.")
            levels.append("info")
            alert_ids.append(f"{project}:{name}:finished")
        elif s["status"] == "stalled":
            titles.append(f"{name} has sent nothing for {s['idle'] / 60:.0f} min")
            texts.append(f"Last telemetry at {s['last_seen']}, {s['hours']:.2f} of {s['budget']:g} h used.")
            levels.append("warn")
            alert_ids.append(f"{project}:{name}:stalled:{s['last_seen']}")
    for index, name in enumerate(titles):
        run = alert_ids[index].split(":")[1]
        SQLiteStorage.bulk_alert(
            project=project,
            run=run,
            run_id=run,
            titles=[name],
            texts=[texts[index]],
            levels=[levels[index]],
            steps=[standings[run]["step"]],
            alert_ids=[alert_ids[index]],
        )


def sync(root: Path) -> dict[str, str]:
    """Replay rows that are not in Trackio yet. Returns a short summary per run."""
    import trackio
    from trackio.sqlite_storage import SQLiteStorage

    state_path = root / "mirror_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    summary = {}
    boards: dict[str, dict[str, dict]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        source = fetch(Path(tmp))
        for folder in sorted(p for p in source.glob("*/*") if (p / "config.json").exists()):
            task, run = folder.parent.name, folder.name
            project, key = f"sedenoss-{task}", f"{task}/{run}"
            done = state.setdefault(key, {"metrics": 0, "system": 0, "media": 0})
            config = json.loads((folder / "config.json").read_text())
            common = dict(project=project, run=run, run_id=run)

            rows = [r for r in complete_lines(folder / "metrics.jsonl") if finite(r["metrics"])]
            new = rows[done["metrics"] :]
            if new:
                SQLiteStorage.bulk_log(
                    **common,
                    config=config,
                    metrics_list=[r["metrics"] for r in new],
                    steps=[r["step"] for r in new],
                    timestamps=[r["timestamp"] for r in new],
                    log_ids=[f"{key}:m{done['metrics'] + i}" for i in range(len(new))],
                )
                done["metrics"] = len(rows)

            system = [r for r in complete_lines(folder / "system.jsonl") if finite(r["metrics"])]
            new_system = system[done["system"] :]
            if new_system and done["metrics"]:
                SQLiteStorage.bulk_log_system(
                    **common,
                    metrics_list=[r["metrics"] for r in new_system],
                    timestamps=[r["timestamp"] for r in new_system],
                    log_ids=[f"{key}:s{done['system'] + i}" for i in range(len(new_system))],
                )
                done["system"] = len(system)

            media = complete_lines(folder / "media.jsonl")
            new_media = [m for m in media[done["media"] :] if (folder / m["file"]).exists()] if done["metrics"] else []
            for i, item in enumerate(new_media):
                image = trackio.Image(str(folder / item["file"]), caption=item["caption"])
                image._save(project, run, item["step"])
                SQLiteStorage.bulk_log(
                    **common,
                    metrics_list=[{item["key"]: image._to_dict()}],
                    steps=[item["step"]],
                    timestamps=[item["timestamp"]],
                    log_ids=[f"{key}:i{done['media'] + i}"],
                )
            done["media"] += len(new_media)

            if new or new_system or new_media:
                summary[key] = f"+{len(new)} scalar rows, +{len(new_system)} system samples, +{len(new_media)} figures"
            state_path.write_text(json.dumps(state, indent=2))
            if done["metrics"]:
                boards.setdefault(task, {})[run] = standing(config, rows, system)
        for task, standings in boards.items():
            known = state.setdefault("boards", {})
            publish_board(
                f"sedenoss-{task}", task, standings, expected_models(), fresh=known.get(task) != sorted(standings)
            )
            known[task] = sorted(standings)
            state_path.write_text(json.dumps(state, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.home() / ".cache" / "sedenoss" / "trackio")
    parser.add_argument("--watch", action="store_true", help="keep mirroring every --interval seconds")
    parser.add_argument("--interval", type=int, default=120)
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    for name in [n for n in os.environ if n.startswith("TRACKIO_")]:
        del os.environ[name]
    os.environ.update(
        TRACKIO_DIR=str(root),
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        GRADIO_ANALYTICS_ENABLED="False",
        DO_NOT_TRACK="1",
    )
    with (root / ".mirror.writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # one writer per database
        while True:
            try:
                summary = sync(root)
                print(time.strftime("%H:%M:%S"), summary or "no new rows", flush=True)
            except (subprocess.SubprocessError, OSError) as error:
                print(time.strftime("%H:%M:%S"), f"mirror pass failed: {error}", flush=True)
                if not args.watch:
                    raise
            if not args.watch:
                break
            time.sleep(args.interval)
    print("view with: benchmark/dashboard.sh")


if __name__ == "__main__":
    main()
