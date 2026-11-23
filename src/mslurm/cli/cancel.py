"""mslurm mc: scancel jobs given as cluster:jobid, or picked with fzf."""

from __future__ import annotations

import shlex

from mslurm.cli import queue
from mslurm.cli.common import group_by_cluster, load_config, resolve_refs
from mslurm.ssh import Remote


def add_parser(sub):
    p = sub.add_parser("mc", help="cancel jobs (no JOB: pick running/pending ones with fzf, TAB for several)")
    p.add_argument("jobs", nargs="*", metavar="JOB", help="cluster:jobid ...; omitted, pick with fzf")
    p.add_argument("-M", "--cluster", action="append", help="cluster for bare job ids / only these clusters in the picker")
    p.set_defaults(run=run)


def run(args) -> int:
    cfg = load_config()
    if args.jobs:
        refs = resolve_refs(cfg, args.jobs, args.cluster[-1] if args.cluster else None)
    else:
        refs = [ref for ref, _ in queue.pick(cfg, args.cluster, active=True, multi=True)]
        if not refs:
            return 1
    status = 0
    for name, group in group_by_cluster(refs).items():
        ids = [r.job_id for r in group]
        proc = Remote(cfg.get(name)).run("scancel -v " + " ".join(map(shlex.quote, ids)), check=False)
        if proc.returncode != 0:
            print(f"mslurm: {name}: {proc.stderr.strip()}")
            status = 1
        else:
            print("cancelled " + " ".join(str(r) for r in group))
    return status
