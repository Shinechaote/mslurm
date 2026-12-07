"""mslurm run / sweep / join: submit a project's job file for one run, a wandb sweep, or a run added to a sweep.

The project keeps one bash file (default `mslurm_job.bash` at the repository root) with what is specific to
it: which venv to use (`mslurm_venv UV-SYNC-ARGS`), how to resume a requeued task, and the command
(`mslurm_exec python -m pkg.main "$@"`). Resources come from clusters.yaml `defaults:` and the flags.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess

import yaml

from mslurm import MslurmError, ship
from mslurm.cli import submit
from mslurm.cli.common import load_config, warn
from mslurm.config import EXAMPLE_PATH

JOB_FILE = "mslurm_job.bash"
LIB_PATH = os.path.join(os.path.dirname(EXAMPLE_PATH), "launch.sh")


def add_parser(sub):
    common = argparse.ArgumentParser(add_help=False)
    submit.add_resource_args(common)
    common.add_argument("--job", default=JOB_FILE, help=f"project job file, relative to the repository root (default: {JOB_FILE})")
    common.add_argument("--dry-run", action="store_true", help="print the generated scripts and stop")

    p = sub.add_parser("run", parents=[common], help="one run of the project's job file",
                       usage="mslurm run [options] -- ARG...")
    p.add_argument("-M", "--cluster", help="cluster profile from clusters.yaml")
    p.set_defaults(run=run_single, sweep=None)

    p = sub.add_parser("join", parents=[common], help="one run added to an existing wandb sweep",
                       usage="mslurm join [options] ENTITY/PROJECT/SWEEP -- ARG...")
    p.add_argument("-M", "--cluster", help="cluster profile from clusters.yaml")
    p.add_argument("sweep", help="entity/project/sweep_id")
    p.set_defaults(run=run_single)

    p = sub.add_parser("sweep", parents=[common], help="wandb agents for a sweep, split over clusters",
                       usage="mslurm sweep [options] -M CLUSTER:N... (YAML | --sweep ENTITY/PROJECT/ID [YAML])")
    p.add_argument("-M", "--cluster", dest="clusters", action="append", required=True, metavar="CLUSTER:N",
                   help="cluster and its number of agents, repeatable to split a sweep over clusters")
    p.add_argument("--sweep", help="add agents to this existing sweep instead of creating one from YAML")
    p.add_argument("yaml", nargs="?", help="sweep config: created with `wandb sweep`, picks the venv")
    p.set_defaults(run=run_sweep)


def split(items: list[str]) -> list[tuple[str, int]]:
    """`ias:10 local:5` -> [("ias", 10), ("local", 5)]."""
    parsed = []
    for item in items:
        name, _, count = item.partition(":")
        if not count.isdigit() or int(count) == 0:
            raise MslurmError(f"bad -M value '{item}' (use CLUSTER:N with N agents)")
        parsed.append((name, int(count)))
    return parsed


def _submit(args, cluster_name: str, env: dict[str, str], name: str, array: str | None = None, snap=None):
    cfg = load_config()
    cluster = cfg.pick(cluster_name)
    snap = snap or ship.snapshot()
    snap_root = snap.root
    job = os.path.join(snap_root, args.job)
    if not os.path.isfile(job):
        raise MslurmError(f"no job file {job} (see `mslurm run -h`)")

    qos = args.qos
    if qos and cluster.qos_choices is not None and qos not in cluster.qos_choices:
        warn(f"{cluster.name} has no QOS '{qos}', using its default")
        qos = None
    env = {
        **env,
        "MSLURM_PROJECT": os.path.basename(snap_root),
        "MSLURM_QOS": qos or cluster.qos or "",
    }
    for item in args.env:
        key, sep, value = item.partition("=")
        if not sep:
            raise MslurmError(f"--env expects KEY=VALUE, got '{item}'")
        env[key] = value

    with open(LIB_PATH) as f:
        prelude = f.read()
    sub = argparse.Namespace(**vars(args))
    sub.cluster = cluster.name
    sub.script = None
    sub.qos = qos
    sub.array = array or args.array
    sub.name = name
    sub.env = [f"{k}={v}" for k, v in env.items()]
    sub.sbatch = ["--requeue", "--open-mode=append", *args.sbatch]
    sub.follow = False
    sub.prelude = prelude
    sub.snap = snap
    sub.rest = ["source", os.path.relpath(job, os.path.join(snap.root, snap.subdir)), *args.rest]
    return submit.submit(sub)


def run_single(args) -> int:
    single(args)
    return 0


def single(args, snap=None):
    """One run (`args.sweep` set: joined to that sweep); (job, workdir), or None for --dry-run."""
    env = {"MSLURM_MODE": "run", "MSLURM_ARGS": shlex.join(args.rest)}
    if args.sweep:
        parts = args.sweep.split("/")
        if len(parts) != 3:
            raise MslurmError(f"sweep must be entity/project/sweep_id, got '{args.sweep}'")
        env.update(WANDB_ENTITY=parts[0], WANDB_PROJECT=parts[1], WANDB_SWEEP_ID=parts[2])
    if not args.rest:
        raise MslurmError("nothing to run: put the job file's arguments after `--`")
    name = args.name or _guess(args.rest)
    return _submit(args, args.cluster, env, name, snap=snap)


def run_sweep(args) -> int:
    if not args.yaml and not args.sweep:
        raise MslurmError("sweep needs a YAML or --sweep ENTITY/PROJECT/ID")
    described = ""
    if args.yaml:
        with open(args.yaml) as f:
            spec = yaml.safe_load(f)
        described = shlex.join([args.yaml, *map(str, spec.get("command") or [])])
    clusters = split(args.clusters)

    if args.sweep:
        sweep = args.sweep
    elif args.dry_run:
        sweep = "ENTITY/PROJECT/SWEEP"
    else:
        sweep = create_sweep(args.yaml)
        print(f"created sweep {sweep}")

    name = args.name or (os.path.splitext(os.path.basename(args.yaml))[0] if args.yaml else sweep.split("/")[-1])
    for cluster_name, count in clusters:
        limit = load_config().get(cluster_name).array_limit
        array = f"0-{count - 1}" + (f"%{limit}" if limit else "")
        env = {"MSLURM_MODE": "agent", "MSLURM_SWEEP": sweep, "MSLURM_ARGS": described}
        _submit(args, cluster_name, env, name, array=array)
    return 0


def create_sweep(path: str) -> str:
    proc = subprocess.run(["uv", "run", "--no-sync", "wandb", "sweep", path], capture_output=True, text=True)
    match = re.search(r"wandb agent (\S+)", proc.stdout + proc.stderr)
    if proc.returncode != 0 or match is None:
        raise MslurmError(f"wandb sweep failed:\n{proc.stdout}{proc.stderr}")
    return match.group(1)


def _guess(rest: list[str]) -> str:
    for i, tok in enumerate(rest):
        if tok.endswith(".yaml"):
            return os.path.splitext(os.path.basename(tok.split("=")[-1]))[0]
        if tok in ("--config_file", "--config") and i + 1 < len(rest):
            return os.path.splitext(os.path.basename(rest[i + 1]))[0]
    return "run"
