"""Tab completion (argcomplete): values read from local files only, never over ssh."""

from __future__ import annotations

import json
import os

from mslurm import config, index
from mslurm.config import CACHE_DIR

DISPATCH_ROOT = os.path.join(CACHE_DIR, "dispatch")
QUEUE_CACHE = os.path.join(CACHE_DIR, "queue.json")


def clusters(**_):
    try:
        return list(config.load().clusters)
    except Exception:
        return []


def queues(**_):
    try:
        return sorted(d for d in os.listdir(DISPATCH_ROOT) if os.path.isdir(os.path.join(DISPATCH_ROOT, d)))
    except OSError:
        return []


def runs(parsed_args, **_):
    try:
        with open(os.path.join(DISPATCH_ROOT, parsed_args.name, "state.json")) as f:
            return {r["name"]: r["status"] for r in json.load(f)["runs"]}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def sweeps(**_):
    try:
        with index.connect() as conn:
            rows = conn.execute("SELECT sweep, MAX(submitted) AS t FROM jobs WHERE sweep != '' GROUP BY sweep "
                                "ORDER BY t DESC").fetchall()
        return [r["sweep"] for r in rows]
    except Exception:
        return []


def jobs(**_):
    """Jobs from the last `mq` (with their names), then recently submitted ones from the index."""
    out = {}
    try:
        with open(QUEUE_CACHE) as f:
            for cluster, js in json.load(f).items():
                for j in js:
                    out[f"{cluster}:{j['id']}"] = f"{j['state']} {j['name']}"
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    try:
        for r in index.recent(200):
            out.setdefault(f"{r.cluster}:{r.job_id}", r.name)
    except Exception:
        pass
    return out


def attach(parser) -> None:
    """Set the completer of every argument that takes a cluster, job, sweep, queue or run, in all subcommands."""
    for action in parser._actions:
        if action.choices and isinstance(action.choices, dict):
            for sub in action.choices.values():
                attach(sub)
            continue
        opts, positional = action.option_strings, not action.option_strings
        if "-M" in opts or (positional and action.dest == "cluster"):
            action.completer = clusters
        elif "--sweep" in opts or (positional and action.dest == "sweep"):
            action.completer = sweeps
        elif positional and action.dest in ("job", "jobs"):
            action.completer = jobs
        elif positional and action.dest == "name":
            action.completer = queues
        elif "--runs" in opts:
            action.completer = runs
