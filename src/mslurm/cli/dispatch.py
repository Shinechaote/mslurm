"""mslurm dispatch: feed the runs of wandb grid sweeps to the pools of some clusters, keeping them full.

`init` expands the sweep YAMLs into an ordered run list (seed outermost by default), creates one wandb sweep for all of
them and pins the code snapshot. `run` starts a background loop that, once a minute and with one ssh per cluster, marks finished
runs, runs the `--on-done` hook for them, promotes pending preemptible jobs to free guaranteed slots and submits
queued runs where they finish soonest (see mslurm.dispatch). Everything lives in ~/.cache/mslurm/dispatch/NAME/.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import yaml

from mslurm import MslurmError, ship
from mslurm.cli import launch
from mslurm.cli.common import load_config
from mslurm.config import CACHE_DIR
from mslurm.dispatch import (
    SEP, Pool, cool_down, decide, durations, expand, merge_specs, parse_poll, parse_pools, poll_script, settle,
)
from mslurm.slurm import parse_duration
from mslurm.ssh import Remote, RemoteError
from mslurm.table import format_table

ROOT = os.path.join(CACHE_DIR, "dispatch")
GONE_POLLS = 10  # a job missing from squeue, sacct and exit files this many polls in a row counts as failed
RESOURCES = ("time", "gpus", "partition", "cpus", "mem", "nodes", "ntasks", "account", "env", "sbatch", "job")
STATUSES = ("queued", "submitted", "done", "failed")


def add_parser(sub):
    p = sub.add_parser("dispatch", help="feed the runs of grid sweeps to cluster pools (normal, then scavenger)")
    dsub = p.add_subparsers(dest="action", metavar="ACTION", required=True)

    q = dsub.add_parser("init", help="expand sweep YAMLs into a queue, create the wandb sweeps, pin the code",
                        usage="mslurm dispatch init -M CLUSTER... --runtime T [options] SWEEP.yaml...")
    q.add_argument("yamls", nargs="+", metavar="SWEEP.yaml", help="wandb grid sweep files; their runs form one queue")
    q.add_argument("-M", "--cluster", dest="clusters", action="append", required=True,
                   help="cluster whose `pools:` (clusters.yaml) the queue uses, repeatable, in order of preference")
    q.add_argument("--runtime", required=True, help="expected time of one run in a guaranteed pool, e.g. 6.5h, "
                   "until runs have finished there")
    q.add_argument("--order", help="keys changing slowest first, comma separated; `yaml` is the sweep file "
                   "(default: seed keys, then the other keys in YAML order, then the file)")
    q.add_argument("--sweep", help="join every run to this existing sweep (entity/project/id) instead of creating one "
                   "sweep for the queue")
    q.add_argument("--on-done", default="", help="shell command run on the job's cluster once a run is done or "
                   "failed; {job} {name} {cluster} are filled in")
    q.add_argument("--name", help="queue name (default: the first YAML's name)")
    q.add_argument("--dry-run", action="store_true", help="print the runs in order and stop")
    _add_resources(q)
    q.set_defaults(run=run_init)

    q = dsub.add_parser("run", help="start the dispatcher in the background (--fg: in this terminal)")
    q.add_argument("name")
    q.add_argument("--fg", action="store_true", help="stay in the foreground")
    q.add_argument("--interval", type=int, default=60, help="seconds between passes (default 60)")
    q.set_defaults(run=run_loop)

    q = dsub.add_parser("status", help="queues, or one queue's runs")
    q.add_argument("name", nargs="?")
    q.add_argument("-a", "--all", action="store_true", help="also queued and done runs")
    q.set_defaults(run=run_status)

    q = dsub.add_parser("dry", help="one pass that prints what it would do, without doing it")
    q.add_argument("name")
    q.set_defaults(run=run_dry)

    q = dsub.add_parser("stop", help="stop the dispatcher after its current pass (jobs keep running)")
    q.add_argument("name")
    q.set_defaults(run=run_stop)

    q = dsub.add_parser("terminate", help="stop the dispatcher, cancel the queue's jobs and delete the queue "
                        "(wandb runs stay)")
    q.add_argument("name")
    q.add_argument("-y", "--yes", action="store_true", help="do not ask first")
    q.set_defaults(run=run_terminate)

    q = dsub.add_parser("retry", help="put runs back in the queue (dispatcher stopped), optionally with new code")
    q.add_argument("name")
    q.add_argument("-r", "--runs", nargs="+", default=[], metavar="RUN", help="runs to retry; a submitted one is "
                   "cancelled first")
    q.add_argument("--failed", action="store_true", help="every failed run")
    q.add_argument("--code", action="store_true", help="pin the current git tree for every run submitted from now on")
    q.add_argument("--delete-wandb", action="store_true", help="delete the wandb runs of the retried jobs (asks first)")
    q.add_argument("-y", "--yes", action="store_true", help="do not ask before deleting wandb runs")
    q.set_defaults(run=run_retry)

    q = dsub.add_parser("restart", help="stop and start the dispatcher (picks up a new mslurm)")
    q.add_argument("name")
    q.add_argument("--interval", type=int, default=60)
    q.set_defaults(run=run_restart, fg=False)


def _add_resources(p):
    g = p.add_argument_group("resources for every run (like `mslurm join`; the pool sets the QOS)")
    g.add_argument("-t", "--time")
    g.add_argument("-G", "--gpus")
    g.add_argument("-p", "--partition")
    g.add_argument("-c", "--cpus", "--cpus-per-task", dest="cpus")
    g.add_argument("--mem")
    g.add_argument("-N", "--nodes")
    g.add_argument("-n", "--ntasks")
    g.add_argument("-A", "--account")
    g.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    g.add_argument("--sbatch", action="append", default=[], metavar="FLAG")
    g.add_argument("--job", help=f"project job file (default: {launch.JOB_FILE})")


# --- files -----------------------------------------------------------------------------------------------------


def qdir(name: str) -> str:
    return os.path.join(ROOT, name)


def _load(name: str) -> tuple[dict, dict]:
    d = qdir(name)
    if not os.path.isdir(d):
        raise MslurmError(f"no queue '{name}' (mslurm dispatch status lists them)")
    with open(os.path.join(d, "queue.yaml")) as f:
        settings = yaml.safe_load(f)
    with open(os.path.join(d, "state.json")) as f:
        state = json.load(f)
    return settings, state


def _save(name: str, state: dict) -> None:
    path = os.path.join(qdir(name), "state.json")
    tmp = f"{path}.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, path)


def log(event: str, **kv) -> None:
    fields = " ".join(f"{k}={str(v).replace(' ', '_')}" for k, v in kv.items() if v not in (None, ""))
    print(f"[status] Dispatch: {event} {fields} at={time.strftime('%Y-%m-%dT%H:%M:%S')}".replace("  ", " "), flush=True)


def _pools(settings: dict) -> list[Pool]:
    cfg = load_config()
    pools = []
    for name in settings["clusters"]:
        found = parse_pools(name, cfg.get(name).pools)
        if not found:
            raise MslurmError(f"cluster '{name}' has no `pools:` in clusters.yaml")
        pools += found
    return pools


# --- init ------------------------------------------------------------------------------------------------------


def run_init(args) -> int:
    sweeps = []
    for path in args.yamls:
        with open(path) as f:
            sweeps.append((os.path.splitext(os.path.basename(path))[0], yaml.safe_load(f)))
    order = [k.strip() for k in args.order.split(",") if k.strip()] if args.order else None
    runs = expand(sweeps, order)
    name = args.name or sweeps[0][0]
    settings = {
        "clusters": args.clusters,
        "runtime": args.runtime,
        "on_done": args.on_done,
        "resources": {k: getattr(args, k) for k in RESOURCES if getattr(args, k)},
    }
    parse_duration(args.runtime)
    _pools(settings)  # validates the clusters and their pools

    if args.dry_run:
        for r in runs:
            print(f"{r['name']}  {shlex.join(r['args'])}")
        print(f"# {len(runs)} runs from {len(sweeps)} sweep file(s)")
        return 0
    if os.path.exists(qdir(name)):
        raise MslurmError(f"queue '{name}' exists ({qdir(name)}); pick another --name")

    snap = ship.snapshot()
    cfg = load_config()
    for cluster in settings["clusters"]:
        ship.ensure_uploaded(Remote(cfg.get(cluster)), snap, log=lambda m: print(m, flush=True))
    if args.sweep:
        sweep = args.sweep
    elif len(sweeps) == 1:
        sweep = launch.create_sweep(args.yamls[0])
    else:
        with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
            yaml.safe_dump(merge_specs([spec for _, spec in sweeps], name), f, sort_keys=False)
            f.flush()
            sweep = launch.create_sweep(f.name)
    if not args.sweep:
        print(f"created sweep {sweep} for {len(sweeps)} sweep file(s)")
    ids = [sweep] * len(sweeps)
    settings["sweeps"] = [{"yaml": os.path.abspath(p), "sweep": s} for p, s in zip(args.yamls, ids)]
    state = {
        "snapshot": asdict(snap),
        "runs": [{"name": r["name"], "args": r["args"], "sweep": ids[r["yaml"]], "status": "queued"} for r in runs],
    }
    os.makedirs(qdir(name))
    with open(os.path.join(qdir(name), "queue.yaml"), "w") as f:
        f.write("# Re-read every pass: clusters, runtime, on_done and resources may be edited while it runs.\n")
        yaml.safe_dump(settings, f, sort_keys=False)
    _save(name, state)
    print(f"queue {name}: {len(runs)} runs, code {snap.short}; start it with `mslurm dispatch run {name}`")
    return 0


# --- one pass --------------------------------------------------------------------------------------------------


def _poll(cfg, runs: list[dict], clusters: list[str]) -> dict:
    """{cluster: (live jobs, final states)} for every cluster that answered."""

    def one(name):
        mine = [(r["job"], r.get("workdir", "")) for r in runs if r["status"] == "submitted" and r["cluster"] == name]
        try:
            out = Remote(cfg.get(name)).run(poll_script(mine), check=False, timeout=120).stdout
        except (RemoteError, subprocess.TimeoutExpired):
            return None
        return parse_poll(out) if out.count(SEP) >= 2 else None

    with ThreadPoolExecutor(max_workers=len(clusters)) as pool:
        answers = dict(zip(clusters, pool.map(one, clusters)))
    return {c: a for c, a in answers.items() if a is not None}


def _update(runs: list[dict], pools: list[Pool], answers: dict, now: float, say) -> None:
    for r in runs:
        if r["status"] != "submitted" or r["cluster"] not in answers:
            continue
        live, final = answers[r["cluster"]]
        job = next((j for j in live if j.id == r["job"]), None)
        if job is not None:
            r.update(misses=0, last_seen=now)
            if job.start:
                r["start"] = job.start
            pool = next((p for p in pools if p.holds(r["cluster"], job)), None)
            if pool:
                r["pool"] = pool.label
            continue
        state, elapsed = final.get(r["job"], (None, 0))
        status = settle(state)
        if status is None and state is None:
            r["misses"] = r.get("misses", 0) + 1
            if r["misses"] >= GONE_POLLS:
                status, state = "failed", "ENDED"
        if status:
            if not elapsed and r.get("start") and r.get("last_seen"):
                elapsed = int(r["last_seen"] - r["start"])
            r.update(status=status, final_state=state, elapsed=elapsed)
            say(status, run=r["name"], job=f"{r['cluster']}:{r['job']}", pool=r.get("pool"), state=state,
                hours=f"{elapsed / 3600:.1f}")


def _hooks(settings: dict, runs: list[dict], answers: dict, dry: bool, say) -> None:
    cmd = settings.get("on_done") or ""
    todo = [r for r in runs if r["status"] in ("done", "failed") and r.get("job") and not r.get("hooked")]
    if not cmd:
        for r in todo:
            r["hooked"] = True
        return
    cfg = load_config()
    for cluster in sorted({r["cluster"] for r in todo} & set(answers)):
        mine = [r for r in todo if r["cluster"] == cluster]
        lines = [cmd.replace("{job}", r["job"]).replace("{name}", r["name"]).replace("{cluster}", cluster) for r in mine]
        if dry:
            for line in lines:
                print(f"would run on {cluster}: {line}")
            continue
        script = "; ".join(f"( {line} ) || echo 'hook failed: '{shlex.quote(line)}" for line in lines)
        try:
            out = Remote(cfg.get(cluster)).run(script, check=False, timeout=300).stdout.strip()
        except (RemoteError, subprocess.TimeoutExpired):
            continue
        for r in mine:
            r["hooked"] = True
        say("hooks", cluster=cluster, jobs=",".join(r["job"] for r in mine))
        for line in out.splitlines():
            print(line, flush=True)


def _requeue(run: dict) -> None:
    """Put a run back in the queue, keeping where it ran before in its history."""
    old = {k: run.get(k) for k in ("cluster", "job", "pool", "final_state") if run.get(k)}
    for key in list(run):
        if key not in ("name", "args", "sweep", "history"):
            del run[key]
    run["status"] = "queued"
    run.setdefault("history", []).append(old)


def _release(cfg, run: dict, say) -> None:
    """Release a held job so it is requeued; if Slurm refuses, cancel it and queue the run again."""
    remote = Remote(cfg.get(run["cluster"]))
    job = f"{run['cluster']}:{run['job']}"
    if remote.run(f"scontrol release {run['job']}", check=False, timeout=60).returncode == 0:
        say("released", run=run["name"], job=job)
        return
    remote.run(f"scancel {run['job']}", check=False, timeout=60)
    _requeue(run)
    say("requeued", run=run["name"], job=job, note="release_failed_cancelled")


def _submit(settings: dict, state: dict, run: dict, pool: Pool) -> tuple[str, str]:
    parser = argparse.ArgumentParser()
    launch.add_parser(parser.add_subparsers())
    argv = ["join", run["sweep"], "-M", pool.cluster, "-J", run["name"], *(["-q", pool.qos] if pool.qos else [])]
    args = parser.parse_args(argv)
    for key, value in settings.get("resources", {}).items():
        setattr(args, key, value)
    args.rest = list(run["args"])
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            ref, workdir = launch.single(args, ship.Snapshot(**state["snapshot"]))
    except MslurmError as exc:
        raise MslurmError(f"submit {run['name']} to {pool.label} failed: {exc}\n{out.getvalue()[-1000:]}")
    return ref.job_id, workdir


def step(name: str, dry: bool = False) -> dict:
    """One pass; returns the counts per status."""
    settings, state = _load(name)
    runs = state["runs"]
    pools = _pools(settings)
    cfg = load_config()
    now = time.time()
    events = []

    def say(event, **kv):
        events.append(event)
        if dry:
            print(f"would mark {event}: " + " ".join(f"{k}={v}" for k, v in kv.items() if v))
        else:
            log(event, **kv)

    answers = _poll(cfg, runs, list(settings["clusters"]))
    for cluster in settings["clusters"]:
        if cluster not in answers:
            say("unreachable", cluster=cluster)
    _update(runs, pools, answers, now, say)
    if not dry:
        _save(name, state)
    _hooks(settings, runs, answers, dry, say)
    if not dry:
        _save(name, state)

    by_name = {r["name"]: r for r in runs}
    live = {c: a[0] for c, a in answers.items()}
    old = state.get("cooldowns", {})
    cooldowns, release = cool_down(pools, live, runs, old, now)
    for label in cooldowns.keys() - old.keys():
        say("cooldown", pool=label, until=time.strftime("%H:%M", time.localtime(cooldowns[label])))
    for run_name in release:
        if dry:
            print(f"would release {run_name}")
            continue
        try:
            _release(cfg, by_name[run_name], say)
        except (RemoteError, subprocess.TimeoutExpired) as exc:
            log("error", run=run_name, action="release")
            print(str(exc), flush=True)
    if not dry:
        state["cooldowns"] = cooldowns
        _save(name, state)

    dur = durations(pools, runs, parse_duration(str(settings["runtime"])))
    by_label = {p.label: p for p in pools}
    for action in decide(pools, live, runs, dur, now, frozenset(cooldowns)):
        r, pool = by_name[action.run], by_label[action.pool]
        if dry:
            print(f"would {action.kind} {action.run} -> {action.pool} {action.note}".rstrip())
            continue
        try:
            if action.kind == "promote":
                Remote(cfg.get(pool.cluster)).run(f"scontrol update jobid={r['job']} qos={pool.qos}", timeout=60)
                r.update(pool=pool.label, promoted=True)
            else:
                job, workdir = _submit(settings, state, r, pool)
                r.update(status="submitted", cluster=pool.cluster, job=job, workdir=workdir, pool=pool.label,
                         submitted=now, start=None, last_seen=now, misses=0)
        except (MslurmError, subprocess.TimeoutExpired) as exc:
            log("error", run=action.run, action=action.kind)
            print(str(exc), flush=True)
            continue
        _save(name, state)
        log(action.kind + "d" if action.kind == "promote" else "submitted", run=action.run,
            job=f"{r['cluster']}:{r['job']}", pool=pool.label, note=action.note)
        events.append(action.kind)

    counts = {k: sum(r["status"] == k for r in runs) for k in STATUSES}
    T = " ".join(f"{label}={v / 3600:.1f}h" for label, v in dur.items())
    if dry:
        print(" ".join(f"{k}={v}" for k, v in counts.items()) + f"  T: {T}")
    elif events:
        log("counts", **counts, T=T.replace(" ", ","))
    return counts


# --- process ---------------------------------------------------------------------------------------------------


def _pid(name: str) -> int | None:
    """The pid of this queue's running dispatcher, or None."""
    try:
        with open(os.path.join(qdir(name), "pid")) as f:
            pid = int(f.read().strip())
    except (OSError, ValueError):
        return None
    proc = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True)
    command = proc.stdout.strip()
    return pid if "dispatch" in command and name in command.split() else None


def run_loop(args) -> int:
    _load(args.name)
    running = _pid(args.name)
    if running and running != os.getpid():
        raise MslurmError(f"dispatcher for '{args.name}' already runs (pid {running})")
    logfile = os.path.join(qdir(args.name), "log")
    if not args.fg:
        cmd = [sys.executable, "-m", "mslurm", "dispatch", "run", "--fg", "--interval", str(args.interval), args.name]
        with open(logfile, "a") as out:
            proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    start_new_session=True)
        time.sleep(2)
        if proc.poll() is not None:
            raise MslurmError(f"dispatcher exited at once; see {logfile}")
        print(f"dispatcher for '{args.name}' runs as pid {proc.pid}; log: {logfile}")
        return 0

    pidfile = os.path.join(qdir(args.name), "pid")
    with open(pidfile, "w") as f:
        f.write(str(os.getpid()))
    stopping = []
    signal.signal(signal.SIGTERM, lambda *_: stopping.append(1))
    log("started", queue=args.name, pid=os.getpid())
    _sweep_state(_load(args.name)[1], "--resume")
    try:
        while not stopping:
            try:
                counts = step(args.name)
                if not counts["queued"] and not counts["submitted"]:
                    log("finished", **counts)
                    _sweep_state(_load(args.name)[1], "--stop")
                    break
            except Exception as exc:  # ssh hiccups, a broken clusters.yaml edit: report and try again next pass
                log("error", kind=type(exc).__name__)
                print(str(exc), flush=True)
            for _ in range(args.interval):
                if stopping:
                    break
                time.sleep(1)
        else:
            log("stopped", queue=args.name)
    finally:
        with contextlib.suppress(OSError):
            if _read(pidfile) == str(os.getpid()):
                os.remove(pidfile)
    return 0


def _read(path: str) -> str:
    with open(path) as f:
        return f.read().strip()


def run_stop(args) -> int:
    pid = _pid(args.name)
    if pid is None:
        print(f"dispatcher for '{args.name}' is not running")
        return 0
    os.kill(pid, signal.SIGTERM)
    print(f"stopping pid {pid} after its current pass ...", flush=True)
    for _ in range(600):
        if _pid(args.name) != pid:
            print("stopped")
            return 0
        time.sleep(1)
    raise MslurmError(f"pid {pid} still runs after 10 minutes")


def run_terminate(args) -> int:
    _, state = _load(args.name)
    live = [r for r in state["runs"] if r["status"] == "submitted"]
    print(f"queue {args.name}: {len(live)} submitted job(s) to cancel, then the queue is deleted")
    if not args.yes and input("terminate it? [y/N] ").strip().lower() != "y":
        return 1
    run_stop(args)
    cfg = load_config()
    for cluster in sorted({r["cluster"] for r in live}):
        ids = " ".join(r["job"] for r in live if r["cluster"] == cluster)
        Remote(cfg.get(cluster)).run(f"scancel {ids}", check=False)
        print(f"cancelled {cluster}: {ids}")
    _sweep_state(state, "--cancel")
    shutil.rmtree(qdir(args.name))
    print(f"deleted queue {args.name}")
    return 0


def run_restart(args) -> int:
    run_stop(args)
    return run_loop(args)


def run_retry(args) -> int:
    settings, state = _load(args.name)
    if _pid(args.name):
        raise MslurmError(f"stop the dispatcher first: mslurm dispatch stop {args.name}")
    by_name = {r["name"]: r for r in state["runs"]}
    unknown = [n for n in args.runs if n not in by_name]
    if unknown:
        raise MslurmError(f"no run {', '.join(unknown)} in queue '{args.name}'")
    chosen = [by_name[n] for n in args.runs] + [r for r in state["runs"] if args.failed and r["status"] == "failed"]
    chosen = [r for r in dict((r["name"], r) for r in chosen).values() if r["status"] != "queued"]
    if not chosen and not args.code:
        raise MslurmError("nothing to retry: pass --runs RUN... or --failed (or --code alone to change the code)")
    cfg = load_config()

    if args.code:
        snap = ship.snapshot()
        for cluster in settings["clusters"]:
            ship.ensure_uploaded(Remote(cfg.get(cluster)), snap, log=lambda m: print(m, flush=True))
        old = state["snapshot"]["tree"][:10]
        state["snapshot"] = asdict(snap)
        print(f"code {old} -> {snap.short} for every run submitted from now on")

    live = [r for r in chosen if r["status"] == "submitted"]
    for cluster in sorted({r["cluster"] for r in live}):
        ids = " ".join(r["job"] for r in live if r["cluster"] == cluster)
        Remote(cfg.get(cluster)).run(f"scancel {ids}")
        print(f"cancelled {cluster}: {ids}")

    if args.delete_wandb:
        paths = _wandb_runs(cfg, [r for r in chosen if r.get("job")])
        if paths:
            print("wandb runs to delete:\n  " + "\n  ".join(paths))
            if args.yes or input("delete them? [y/N] ").strip().lower() == "y":
                _delete_wandb(state["snapshot"]["root"], paths)
                print(f"deleted {len(paths)} wandb run(s)")
        else:
            print("no wandb run links in the jobs' output")

    for r in chosen:
        _requeue(r)
    _save(args.name, state)
    print(f"{len(chosen)} run(s) queued again; start the dispatcher with `mslurm dispatch run {args.name}`")
    return 0


def _wandb_runs(cfg, runs: list[dict]) -> list[str]:
    """entity/project/run_id of every wandb run linked in these jobs' output."""
    from mslurm.cli.wandb_link import URL_RE
    from mslurm.ids import output_name
    from mslurm.ssh import sh_path

    paths = []
    for cluster in sorted({r["cluster"] for r in runs}):
        files = " ".join(f"{sh_path(r['workdir'])}/{output_name(r['job'])}" for r in runs
                         if r["cluster"] == cluster and r.get("workdir"))
        script = f"cat {files} 2>/dev/null | grep -a wandb | grep -aoE {shlex.quote(URL_RE)} | sort -u"
        for url in Remote(cfg.get(cluster)).run(script, check=False).stdout.split():
            ent, proj, _, run_id = url.split("/")[-4:]
            paths.append(f"{ent}/{proj}/{run_id}")
    return sorted(set(paths))


def _delete_wandb(root: str, paths: list[str]) -> None:
    code = "import sys, wandb; api = wandb.Api(); [api.run(p).delete() for p in sys.argv[1:]]"
    proc = subprocess.run(["uv", "run", "--no-sync", "python", "-c", code, *paths], cwd=root)
    if proc.returncode != 0:
        raise MslurmError("deleting the wandb runs failed (see above); the runs were not queued again")


def _sweep_state(state: dict, flag: str) -> None:
    """Set every sweep of the queue to a wandb state (--resume: running, --stop: finished, --cancel: cancelled)."""
    for sweep in sorted({r["sweep"] for r in state["runs"]}):
        proc = subprocess.run(["uv", "run", "--no-sync", "wandb", "sweep", flag, sweep], cwd=state["snapshot"]["root"],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"wandb sweep {flag} {sweep} failed:\n{proc.stdout}{proc.stderr}", flush=True)


def run_dry(args) -> int:
    step(args.name, dry=True)
    return 0


def run_status(args) -> int:
    if not args.name:
        names = sorted(os.listdir(ROOT)) if os.path.isdir(ROOT) else []
        rows = []
        for name in names:
            try:
                _, state = _load(name)
            except (MslurmError, OSError, ValueError):
                continue
            c = {k: sum(r["status"] == k for r in state["runs"]) for k in STATUSES}
            rows.append([name, "running" if _pid(name) else "stopped", *map(str, c.values())])
        print(format_table(["QUEUE", "DISPATCHER", *(s.upper() for s in STATUSES)], rows) if rows else "no queues")
        return 0
    settings, state = _load(args.name)
    runs = state["runs"]
    pid = _pid(args.name)
    print(f"queue {args.name}: dispatcher {'pid ' + str(pid) if pid else 'stopped'}, code {state['snapshot']['tree'][:10]}"
          f", clusters {','.join(settings['clusters'])}")
    print("  ".join(f"{k}={sum(r['status'] == k for r in runs)}" for k in STATUSES))
    for label, until in state.get("cooldowns", {}).items():
        print(f"cooldown {label} until {time.strftime('%H:%M', time.localtime(until))}")
    with contextlib.suppress(MslurmError):
        dur = durations(_pools(settings), runs, parse_duration(str(settings["runtime"])))
        print("T: " + "  ".join(f"{label}={v / 3600:.1f}h" for label, v in dur.items()))
    shown = [r for r in runs if args.all or r["status"] in ("submitted", "failed")]
    rows = [[r["name"], r["status"], f"{r['cluster']}:{r['job']}" if r.get("job") else "", r.get("pool", ""),
             r.get("final_state", "") or ("promoted" if r.get("promoted") else "")] for r in shown]
    if rows:
        print(format_table(["RUN", "STATUS", "JOB", "POOL", "NOTE"], rows, max_width=60))
    return 0
