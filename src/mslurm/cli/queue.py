"""mslurm mq: your jobs on every cluster, live from squeue plus recent history from sacct."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict

from mslurm import MslurmError
from mslurm.cli.common import each_cluster, load_config
from mslurm.config import CACHE_DIR, Config
from mslurm.ids import JobRef
from mslurm.slurm import SACCT_FIELDS, SQUEUE_FORMAT, Job, merge_jobs, parse_sacct, parse_squeue, sacct_since, state_rank
from mslurm.ssh import Remote
from mslurm.table import format_table

SEPARATOR = "__MSLURM_SACCT__"
CACHE_PATH = os.path.join(CACHE_DIR, "queue.json")  # last `mq` result per cluster, so pickers open at once
HEADERS = ["ID", "NAME", "STATE", "PARTITION", "QOS", "GPUS", "ELAPSED", "NODE/REASON"]
# squeue's short state codes, so `mq -t R,PD` works as `squeue -t R,PD` does.
STATE_CODES = {
    "PD": "PENDING", "R": "RUNNING", "CG": "COMPLETING", "CD": "COMPLETED", "CA": "CANCELLED", "F": "FAILED",
    "TO": "TIMEOUT", "NF": "NODE_FAIL", "PR": "PREEMPTED", "S": "SUSPENDED", "OOM": "OUT_OF_MEMORY",
    "CF": "CONFIGURING", "BF": "BOOT_FAIL", "DL": "DEADLINE", "RQ": "REQUEUED", "RS": "RESIZING", "SO": "STAGE_OUT",
}


def add_parser(sub):
    p = sub.add_parser("mq", help="list your running and pending jobs on all clusters (--complete: finished too)")
    p.add_argument("-M", "--cluster", action="append", help="only this cluster (repeatable)")
    p.add_argument("-c", "--complete", action="store_true", help="also completed, failed and cancelled jobs")
    p.add_argument("--since", help="with --complete: how far back to show finished jobs (default 1d; implies --complete)")
    p.add_argument("--all", action="store_true", help="finished jobs from the last 30 days (implies --complete)")
    p.add_argument("-t", "--states", help="only these states, comma separated (e.g. R,PD or failed,timeout)")
    p.add_argument("-p", "--partition", help="only these partitions, comma separated")
    p.add_argument("-n", "--name", help="only these job names, comma separated")
    p.add_argument("-j", "--jobs", help="only these job ids, comma separated (an array id covers its tasks)")
    p.set_defaults(run=run)
    # What the fzf pickers reload from in the background; no help, so it stays out of `mslurm -h`.
    p = sub.add_parser("_mq-table")
    p.add_argument("-M", "--cluster", action="append")
    p.add_argument("--active", action="store_true")
    p.set_defaults(run=run_table)


def fetch(cluster, since: str) -> list[Job]:
    script = (
        f"squeue --me -h -o {SQUEUE_FORMAT!r}; echo {SEPARATOR}; "
        f"sacct -X -n -P --starttime {sacct_since(since)} -o {SACCT_FIELDS} 2>/dev/null || true"
    )
    out = Remote(cluster).run(script).stdout
    live, _, history = out.partition(SEPARATOR + "\n")
    return merge_jobs(parse_squeue(live), parse_sacct(history))


def collect(cfg: Config, names: list[str] | None, since: str = "1d", active: bool = False, on_done=None) -> list[tuple[str, Job]]:
    """(cluster, job) over all clusters: running, then pending, then finished; newest first within each."""
    results = each_cluster(cfg.select(names), lambda c: fetch(c, since), on_done)
    if since == "1d":
        _write_cache(results)
    return _select(results, cfg, names, active)


def cached(cfg: Config, names: list[str] | None, active: bool = False) -> list[tuple[str, Job]]:
    """What the last `collect` saw, in the same order; [] without a cache."""
    return _select(_read_cache(), cfg, names, active)


def _select(by_cluster: dict[str, list[Job]], cfg: Config, names, active: bool) -> list[tuple[str, Job]]:
    jobs = [(c.name, j) for c in cfg.select(names) for j in by_cluster.get(c.name, []) if j.active or not active]
    jobs.sort(key=lambda cj: cj[1].submit, reverse=True)  # stable: ties keep each cluster's id order
    jobs.sort(key=lambda cj: state_rank(cj[1].state))
    return jobs


def _read_cache() -> dict[str, list[Job]]:
    try:
        with open(CACHE_PATH) as f:
            return {name: [Job(**j) for j in jobs] for name, jobs in json.load(f).items()}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def _write_cache(results: dict[str, list[Job]]) -> None:
    """Replace the clusters that answered; a cluster that failed keeps its last rows."""
    data = {name: [asdict(j) for j in jobs] for name, jobs in {**_read_cache(), **results}.items()}
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    tmp = f"{CACHE_PATH}.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, CACHE_PATH)


def table(jobs: list[tuple[str, Job]]) -> str:
    rows = [
        [f"{name}:{j.id}", j.name, j.state, j.partition, j.qos, j.gpus, j.elapsed, j.where]
        for name, j in jobs
    ]
    return format_table(HEADERS, rows)


def _split(value: str | None) -> set[str]:
    return {v.strip() for v in (value or "").split(",") if v.strip()}


def matches(job: Job, args) -> bool:
    """The squeue-style filters (-t, -p, -n, -j) of `mq`; an empty filter lets everything through."""
    states = {STATE_CODES.get(s.upper(), s.upper()) for s in _split(args.states)} - {"ALL"}
    parts, names, ids = _split(args.partition), _split(args.name), _split(args.jobs)
    return (
        (not states or job.state in states)
        and (not parts or job.partition in parts)
        and (not names or job.name in names)
        and (not ids or job.id in ids or job.id.split("_")[0] in ids)
    )


def pick(cfg: Config, names: list[str] | None, *, active: bool, multi: bool = False) -> list[tuple[JobRef, Job]]:
    """Choose jobs with fzf from the mq listing; [] when nothing is chosen.

    With a cache, fzf opens on it at once and swaps in fresh results when they arrive.
    """
    if not shutil.which("fzf"):
        raise MslurmError("fzf is not installed; pass a job id (cluster:jobid) instead")
    args = ["fzf", "--layout=reverse", "--header-lines=1", "--no-sort", *(["--multi"] if multi else [])]
    jobs = cached(cfg, names, active)
    if jobs:
        refresh = [sys.executable, "-m", "mslurm", "_mq-table", *(["--active"] if active else [])]
        for name in names or []:
            refresh += ["-M", name]
        # On `load` (the cached rows are in), not `start`, which would drop them; once, or every reload re-fires it.
        args += ["--bind", f"load:unbind(load)+reload-sync({shlex.join(refresh)} 2>/dev/null)"]
    else:
        jobs = collect(cfg, names, active=active)
    if not jobs:
        raise MslurmError("no running or pending jobs" if active else "no jobs")
    proc = subprocess.run(args, input=table(jobs), stdout=subprocess.PIPE, text=True)
    by_ref = {f"{name}:{j.id}": (JobRef(name, j.id), j) for name, j in jobs + cached(cfg, names)}
    chosen = [line.split()[0] for line in proc.stdout.splitlines() if line.strip()]
    return [by_ref[c] for c in chosen if c in by_ref]


def run(args) -> int:
    cfg = load_config()
    since = "30d" if args.all else args.since or "1d"
    # A state filter (-t failed) must see finished jobs too; it narrows the list itself.
    active = not (args.complete or args.all or args.since or args.states)
    live = sys.stdout.isatty() and len(cfg.select(args.cluster)) > 1

    def show(name, found, running):
        """Terminal only: one table per cluster, as soon as it answers. Pipes get the single sorted table."""
        rows = [cj for cj in _select({name: found or []}, cfg, [name], active) if matches(cj[1], args)]
        sys.stdout.write("\r\033[K")
        if rows:
            print(table(rows) + "\n")
        if running:
            sys.stdout.write(f"waiting for {', '.join(running)} ...")
        sys.stdout.flush()

    jobs = [(n, j) for n, j in collect(cfg, args.cluster, since, active, show if live else None) if matches(j, args)]
    if not jobs:
        print("no jobs" if not active else "no running or pending jobs")
    elif not live:
        print(table(jobs))
    return 0


def run_table(args) -> int:
    cfg = load_config()
    collect(cfg, args.cluster)
    print(table(cached(cfg, args.cluster, args.active)))  # cached: keeps the rows of a cluster that did not answer
    return 0
