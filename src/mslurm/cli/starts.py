"""mslurm ms: when your running jobs started and when Slurm expects the pending ones to start, on every cluster."""

from __future__ import annotations

from datetime import datetime

from mslurm.cli.common import each_cluster, load_config
from mslurm.slurm import state_rank
from mslurm.ssh import Remote
from mslurm.table import print_table

# id, name, state, partition, start (actual, or Slurm's estimate while pending), time limit, node or reason
FORMAT = "%i|%j|%T|%P|%S|%l|%R"
HEADERS = ["ID", "NAME", "STATE", "PARTITION", "START", "IN", "LIMIT", "NODE/REASON"]


def add_parser(sub):
    p = sub.add_parser("ms", help="start times of your running and pending jobs on all clusters")
    p.add_argument("-M", "--cluster", action="append", help="only this cluster (repeatable)")
    p.set_defaults(run=run)


def parse(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        cols = line.split("|")
        if len(cols) == 7:
            rows.append(dict(zip(("id", "name", "state", "partition", "start", "limit", "where"), cols)))
    return rows


def start_time(value: str) -> datetime | None:
    """squeue %S: an ISO time, or N/A / Unknown when Slurm has no estimate yet."""
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def relative(start: datetime | None, now: datetime) -> str:
    """`in 2h 5m` / `3d 4h ago`; empty without an estimate."""
    if start is None:
        return ""
    seconds = int((start - now).total_seconds())
    days, rest = divmod(abs(seconds), 86400)
    hours, rest = divmod(rest, 3600)
    minutes = rest // 60
    text = f"{days}d {hours}h" if days else f"{hours}h {minutes}m" if hours else f"{minutes}m"
    return f"in {text}" if seconds > 0 else f"{text} ago"


def ordered(by_cluster: dict[str, list[dict]]) -> list[tuple[str, dict]]:
    """Running first, then pending; earliest start first within each, jobs without an estimate last."""
    jobs = [(name, j) for name, rows in by_cluster.items() for j in rows]
    jobs.sort(key=lambda cj: (state_rank(cj[1]["state"]), start_time(cj[1]["start"]) is None, cj[1]["start"]))
    return jobs


def run(args) -> int:
    cfg = load_config()
    results = each_cluster(cfg.select(args.cluster), lambda c: parse(Remote(c).run(f"squeue --me -h -o {FORMAT!r}").stdout))
    jobs = ordered(results)
    if not jobs:
        print("no running or pending jobs")
        return 0
    now = datetime.now()
    rows = [
        [f"{name}:{j['id']}", j["name"], j["state"], j["partition"], j["start"].replace("T", " "),
         relative(start_time(j["start"]), now), j["limit"], j["where"]]
        for name, j in jobs
    ]
    print_table(HEADERS, rows)
    return 0
