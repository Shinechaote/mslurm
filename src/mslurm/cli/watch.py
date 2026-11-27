"""mslurm watch: poll jobs and sweeps on any clusters and report when their states change.

One ssh call per cluster and poll. States come from squeue, then sacct, then the `mslurm.exit.<task>` file the batch
script writes, so clusters without Slurm accounting (local) still tell finished from failed. The last states are kept
in a state file; by default the command exits on the first change, printing what changed and, for failed tasks, the
end of their log without progress-bar lines.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from mslurm import MslurmError, index
from mslurm.cli.common import find_workdir, load_config, resolve_refs
from mslurm.config import CACHE_DIR
from mslurm.ids import JobRef, output_name
from mslurm.slurm import ACTIVE_STATES
from mslurm.ssh import Remote, RemoteError, sh_path

SEP = "__MSLURM_WATCH__"
FAILED_STATES = {"FAILED", "OUT_OF_MEMORY", "NODE_FAIL", "TIMEOUT", "BOOT_FAIL", "DEADLINE"}
PROGRESS = r"it/s|s/it"


def add_parser(sub):
    p = sub.add_parser("watch", help="report when jobs or sweeps change state (exits on the first change)")
    p.add_argument("jobs", nargs="*", metavar="JOB", help="cluster:jobid (an array id covers all its tasks)")
    p.add_argument("--sweep", action="append", default=[], help="entity/project/id or id: every job of that sweep")
    p.add_argument("-M", "--cluster", help="cluster for bare job ids")
    p.add_argument("--until", choices=["change", "done"], default="change",
                   help="exit on the first change (default) or once no job is pending or running")
    p.add_argument("--interval", type=int, default=60, help="seconds between polls (default 60)")
    p.add_argument("--state", help="state file (default: one per set of jobs under ~/.cache/mslurm/watch)")
    p.add_argument("--progress", action="store_true",
                   help="print the last [status] and progress-bar line of each running task, then exit")
    p.add_argument("-n", "--lines", type=int, default=30, help="log lines shown for a failed task")
    p.set_defaults(run=run)


@dataclass(frozen=True)
class Target:
    cluster: str
    job_id: str  # plain id, array id or one array task
    workdir: str

    def covers(self, task: str) -> bool:
        return task == self.job_id or task.startswith(self.job_id + "_")


def targets_from(cfg, args) -> list[Target]:
    found: dict[tuple[str, str], Target] = {}
    for sweep in args.sweep:
        records = index.for_sweep(sweep)
        if not records:
            raise MslurmError(f"no jobs of sweep {sweep} in the local index")
        for rec in records:
            found[rec.cluster, rec.job_id] = Target(rec.cluster, rec.job_id, rec.workdir)
    for ref in resolve_refs(cfg, args.jobs, args.cluster):
        rec = index.get(ref.cluster, ref.job_id)
        workdir = rec.workdir if rec else _workdir_or_empty(cfg, ref)
        found[ref.cluster, ref.job_id] = Target(ref.cluster, ref.job_id, workdir)
    if not found:
        raise MslurmError("nothing to watch: give jobs (cluster:jobid) or --sweep")
    return list(found.values())


def _workdir_or_empty(cfg, ref: JobRef) -> str:
    try:
        return find_workdir(Remote(cfg.get(ref.cluster)), ref)
    except MslurmError:
        return ""


def poll_script(targets: list[Target]) -> str:
    bases = sorted({JobRef(t.cluster, t.job_id).base for t in targets})
    dirs = " ".join(sh_path(d) for d in sorted({t.workdir for t in targets if t.workdir}))
    return (
        "squeue --me -h -r -o '%i|%j|%T' 2>/dev/null; "
        f"echo {SEP}; sacct -X -n -P -j {','.join(bases)} -o JobID,JobName,State 2>/dev/null; "
        f"echo {SEP}; for d in {dirs}; do for f in \"$d\"/mslurm.exit.*; do "
        '[ -e "$f" ] && echo "${f##*/mslurm.exit.}|$(cat "$f")"; done; done; true'
    )


def parse_poll(text: str, targets: list[Target], cluster: str) -> dict[str, dict]:
    """{task id: {name, state}} for the tasks of `targets` on this cluster."""
    mine = [t for t in targets if t.cluster == cluster]
    live, _, rest = text.partition(SEP + "\n")
    history, _, exits = rest.partition(SEP + "\n")
    states: dict[str, dict] = {}

    def rows(block: str, width: int):
        for line in block.splitlines():
            cols = line.split("|")
            if len(cols) == width and "[" not in cols[0] and any(t.covers(cols[0]) for t in mine):
                yield cols

    for task, code in rows(exits, 2):
        state = "COMPLETED" if code == "0" else "INTERRUPTED" if code == "TERM" else "FAILED"
        states[task] = {"name": "", "state": state}
    for task, name, state in rows(history, 3):
        states[task] = {"name": name, "state": state.split()[0]}  # "CANCELLED by 1000" -> CANCELLED
    for task, name, state in rows(live, 3):
        states[task] = {"name": name, "state": state}
    return states


def poll(cfg, targets: list[Target], previous: dict[str, dict]) -> dict[str, dict]:
    """Current states keyed `cluster:task`. A cluster that does not answer keeps its previous states; a task that
    vanished from squeue without sacct or exit file becomes ENDED."""
    clusters = sorted({t.cluster for t in targets})

    def one(name: str) -> dict[str, dict] | None:
        mine = [t for t in targets if t.cluster == name]
        try:
            out = Remote(cfg.get(name)).run(poll_script(mine), check=False, timeout=120).stdout
        except (RemoteError, subprocess.TimeoutExpired):
            return None
        if out.count(SEP) < 2:  # ssh itself failed
            return None
        return {f"{name}:{task}": s for task, s in parse_poll(out, mine, name).items()}

    with ThreadPoolExecutor(max_workers=len(clusters)) as pool:
        answers = dict(zip(clusters, pool.map(one, clusters)))
    current: dict[str, dict] = {}
    for key, old in previous.items():
        name = key.split(":", 1)[0]
        if answers.get(name) is None:
            current[key] = old
        elif old["state"] in ACTIVE_STATES:
            current[key] = {**old, "state": "ENDED"}
        else:
            current[key] = old
    for found in answers.values():
        for key, state in (found or {}).items():
            current[key] = {"name": state["name"] or previous.get(key, {}).get("name", ""), "state": state["state"]}
    return current


def changes(previous: dict[str, dict], current: dict[str, dict]) -> list[tuple[str, str, str, str]]:
    """(key, name, old state, new state) for every task whose state changed or that is new."""
    out = []
    for key in sorted(current, key=_task_order):
        old = previous.get(key, {}).get("state", "")
        new = current[key]["state"]
        if old != new:
            out.append((key, current[key]["name"], old or "-", new))
    return out


def _task_order(key: str):
    cluster, task = key.split(":", 1)
    base, _, sub = task.partition("_")
    return cluster, int(base) if base.isdigit() else 0, int(sub) if sub.isdigit() else -1


def counts(states: dict[str, dict]) -> str:
    c = Counter(s["state"] for s in states.values())
    return ", ".join(f"{n} {state}" for state, n in sorted(c.items(), key=lambda kv: -kv[1]))


def failure_tail(cfg, targets: list[Target], key: str, lines: int) -> str:
    cluster, task = key.split(":", 1)
    target = next((t for t in targets if t.cluster == cluster and t.covers(task)), None)
    if target is None or not target.workdir:
        return ""
    path = f"{sh_path(target.workdir)}/{output_name(task)}"
    script = f"tr '\\r' '\\n' < {path} 2>/dev/null | grep -avE {shlex.quote(PROGRESS)} | grep -av '^\\s*$' | tail -n {int(lines)}"
    try:
        return Remote(cfg.get(cluster)).run(script, check=False, timeout=60).stdout.rstrip()
    except (RemoteError, subprocess.TimeoutExpired):
        return ""


def progress(cfg, targets: list[Target], states: dict[str, dict]) -> None:
    for key in sorted(states, key=_task_order):
        if states[key]["state"] != "RUNNING":
            continue
        cluster, task = key.split(":", 1)
        target = next((t for t in targets if t.cluster == cluster and t.covers(task)), None)
        if target is None or not target.workdir:
            continue
        path = f"{sh_path(target.workdir)}/{output_name(task)}"
        script = (
            f"tr '\\r' '\\n' < {path} 2>/dev/null > /tmp/mslurm_watch_$$; "
            f"grep -a '^\\[status\\]' /tmp/mslurm_watch_$$ | tail -1; "
            f"grep -aE {shlex.quote(PROGRESS)} /tmp/mslurm_watch_$$ | tail -1 | cut -c1-160; rm -f /tmp/mslurm_watch_$$"
        )
        try:
            out = Remote(cfg.get(cluster)).run(script, check=False, timeout=60).stdout.strip()
        except (RemoteError, subprocess.TimeoutExpired):
            out = "(no answer)"
        print(f"{key}  {states[key]['name']}")
        for line in out.splitlines():
            print(f"    {line.strip()}")


def default_state_path(targets: list[Target]) -> str:
    key = ",".join(sorted(f"{t.cluster}:{t.job_id}" for t in targets))
    return os.path.join(CACHE_DIR, "watch", hashlib.sha1(key.encode()).hexdigest()[:12] + ".json")


def _load(path: str) -> dict[str, dict]:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save(path: str, states: dict[str, dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(states, f)
    os.replace(tmp, path)


def run(args) -> int:
    cfg = load_config()
    targets = targets_from(cfg, args)
    path = args.state or default_state_path(targets)
    states = _load(path)
    if args.progress:
        progress(cfg, targets, poll(cfg, targets, states))
        return 0
    if not states:
        states = poll(cfg, targets, {})
        _save(path, states)
        print(f"watching {len(states)} task(s): {counts(states)}", flush=True)
    while True:
        if args.until == "done" and states and not any(s["state"] in ACTIVE_STATES for s in states.values()):
            return 0
        time.sleep(args.interval)
        current = poll(cfg, targets, states)
        changed = changes(states, current)
        _save(path, current)
        states = current
        if not changed:
            continue
        for key, name, old, new in changed:
            print(f"{key}  {name}  {old} -> {new}")
        print(f"counts: {counts(states)}")
        for key, _, _, new in changed:
            if new in FAILED_STATES or new in ("INTERRUPTED", "ENDED"):
                tail = failure_tail(cfg, targets, key, args.lines)
                if tail:
                    print(f"--- {key} log (last {args.lines} lines, no progress bars):\n{tail}")
        sys.stdout.flush()
        if args.until == "change":
            return 0
