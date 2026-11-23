"""mslurm mq: your jobs on every cluster, live from squeue plus recent history from sacct."""

from __future__ import annotations

import shutil
import subprocess

from mslurm import MslurmError
from mslurm.cli.common import each_cluster, load_config
from mslurm.config import Config
from mslurm.ids import JobRef
from mslurm.slurm import SACCT_FIELDS, SQUEUE_FORMAT, Job, merge_jobs, parse_sacct, parse_squeue, sacct_since, state_rank
from mslurm.ssh import Remote
from mslurm.table import format_table

SEPARATOR = "__MSLURM_SACCT__"
HEADERS = ["ID", "NAME", "STATE", "PARTITION", "GPUS", "ELAPSED", "LIMIT", "NODE/REASON"]


def add_parser(sub):
    p = sub.add_parser("mq", help="list your jobs on all clusters: running, pending, then finished")
    p.add_argument("-M", "--cluster", action="append", help="only this cluster (repeatable)")
    p.add_argument("--since", default="1d", help="how far back to show finished jobs (default 1d)")
    p.add_argument("--all", action="store_true", help="finished jobs from the last 30 days")
    p.add_argument("--active", action="store_true", help="only running and pending jobs")
    p.set_defaults(run=run)


def fetch(cluster, since: str) -> list[Job]:
    script = (
        f"squeue --me -h -o {SQUEUE_FORMAT!r}; echo {SEPARATOR}; "
        f"sacct -X -n -P --starttime {sacct_since(since)} -o {SACCT_FIELDS} 2>/dev/null || true"
    )
    out = Remote(cluster).run(script).stdout
    live, _, history = out.partition(SEPARATOR + "\n")
    return merge_jobs(parse_squeue(live), parse_sacct(history))


def collect(cfg: Config, names: list[str] | None, since: str = "1d", active: bool = False) -> list[tuple[str, Job]]:
    """(cluster, job) over all clusters: running, then pending, then finished; newest first within each."""
    clusters = cfg.select(names)
    results = each_cluster(clusters, lambda c: fetch(c, since))
    jobs = [(c.name, j) for c in clusters for j in results.get(c.name, []) if j.active or not active]
    jobs.sort(key=lambda cj: cj[1].submit, reverse=True)  # stable: ties keep each cluster's id order
    jobs.sort(key=lambda cj: state_rank(cj[1].state))
    return jobs


def table(jobs: list[tuple[str, Job]]) -> str:
    rows = [
        [f"{name}:{j.id}", j.name, j.state, j.partition, j.gpus, j.elapsed, j.limit, j.where]
        for name, j in jobs
    ]
    return format_table(HEADERS, rows)


def pick(cfg: Config, names: list[str] | None, *, active: bool, multi: bool = False) -> list[tuple[JobRef, Job]]:
    """Choose jobs with fzf from the mq listing; [] when nothing is chosen."""
    if not shutil.which("fzf"):
        raise MslurmError("fzf is not installed; pass a job id (cluster:jobid) instead")
    jobs = collect(cfg, names, active=active)
    if not jobs:
        raise MslurmError("no running or pending jobs" if active else "no jobs")
    by_ref = {f"{name}:{j.id}": (JobRef(name, j.id), j) for name, j in jobs}
    args = ["fzf", "--layout=reverse", "--header-lines=1", "--no-sort", *(["--multi"] if multi else [])]
    proc = subprocess.run(args, input=table(jobs), stdout=subprocess.PIPE, text=True)
    chosen = [line.split()[0] for line in proc.stdout.splitlines() if line.strip()]
    return [by_ref[c] for c in chosen if c in by_ref]


def run(args) -> int:
    cfg = load_config()
    since = "30d" if args.all else args.since
    jobs = collect(cfg, args.cluster, since, args.active)
    if not jobs:
        print("no jobs" if not args.active else "no running or pending jobs")
        return 0
    print(table(jobs))
    return 0
