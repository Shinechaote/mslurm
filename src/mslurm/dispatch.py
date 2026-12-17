"""Scheduling for `mslurm dispatch`: expanding sweep YAMLs into runs, job states and what to submit or promote where.

Nothing here touches the network, so every decision is unit-testable.

A pool is a place runs go, set per cluster in clusters.yaml: a guaranteed pool (`slots`, e.g. a normal QOS) or a
preemptible one (`slowdown`, e.g. scavenger). Walking the queue in order, each run takes the option that finishes it
soonest: a guaranteed slot (the time it frees up plus the pool's runtime T) or a preemptible pool now (slowdown x T of
the cluster's guaranteed pool). It is submitted when that option is free now; otherwise it reserves the slot and the
walk goes on.
"""

from __future__ import annotations

import itertools
import json
import os
import statistics
import time
from dataclasses import dataclass

from mslurm import MslurmError
from mslurm.slurm import ACTIVE_STATES, parse_duration
from mslurm.ssh import sh_path

SEP = "__MSLURM_DISPATCH__"
WAIT_STATES = ACTIVE_STATES | {"PREEMPTED"}  # a job in one of these may still come back
MIN_LEFT = 0.05  # a running job past its expected runtime still holds its slot for this share of T
HELD_STATES = {"REQUEUE_HOLD"}  # Slurm holds a job that was requeued too often (e.g. preempted again and again)
COOLDOWN = 3600.0  # seconds a pool gets no new runs after one of the queue's jobs in it was held


@dataclass
class Pool:
    cluster: str
    qos: str | None = None
    slots: int | None = None  # guaranteed pool
    runtime: float | None = None  # seconds per run until a run has finished here (default: the queue's runtime)
    slowdown: float | None = None  # preemptible pool
    max_pending: int = 0  # preemptible: submit only while at most this many of my jobs in it are pending

    @property
    def label(self) -> str:
        return f"{self.cluster}/{self.qos}" if self.qos else self.cluster

    @property
    def preemptible(self) -> bool:
        return self.slowdown is not None

    def holds(self, cluster: str, job: Live) -> bool:
        return cluster == self.cluster and (self.qos is None or job.qos == self.qos)


@dataclass(frozen=True)
class Live:
    """One of my jobs in squeue."""

    id: str
    qos: str
    state: str
    start: float | None = None  # epoch, while running


@dataclass(frozen=True)
class Action:
    kind: str  # submit | promote
    run: str
    pool: str
    note: str = ""


def parse_pools(cluster: str, raw) -> list[Pool]:
    """The `pools:` list of one cluster in clusters.yaml."""
    pools = []
    for item in raw or []:
        if not isinstance(item, dict):
            raise MslurmError(f"cluster '{cluster}': each pool must be a mapping")
        unknown = set(item) - {"qos", "slots", "runtime", "slowdown", "max_pending"}
        if unknown:
            raise MslurmError(f"cluster '{cluster}' pool: unknown keys {', '.join(sorted(unknown))}")
        pool = Pool(
            cluster=cluster,
            qos=str(item["qos"]) if item.get("qos") else None,
            slots=int(item["slots"]) if item.get("slots") is not None else None,
            runtime=parse_duration(str(item["runtime"])) if item.get("runtime") else None,
            slowdown=float(item["slowdown"]) if item.get("slowdown") is not None else None,
            max_pending=int(item.get("max_pending") or 0),
        )
        if (pool.slots is None) == (pool.slowdown is None):
            raise MslurmError(f"pool {pool.label}: give either `slots:` (guaranteed) or `slowdown:` (preemptible)")
        pools.append(pool)
    if pools and not any(not p.preemptible for p in pools):
        raise MslurmError(f"cluster '{cluster}': a preemptible pool needs a pool with `slots:` beside it")
    return pools


# --- sweep YAMLs -> runs ---------------------------------------------------------------------------------------


def grid(spec: dict) -> list[tuple[str, list]]:
    """[(dotted key, values)] of a wandb sweep's `parameters:`, nested blocks flattened, in YAML order."""
    if spec.get("method", "grid") != "grid":
        raise MslurmError(f"only grid sweeps can be dispatched, not method: {spec['method']}")
    out = []

    def walk(params: dict, prefix: str):
        for key, p in (params or {}).items():
            name = f"{prefix}{key}"
            if not isinstance(p, dict):
                raise MslurmError(f"parameter {name}: expected a mapping with value/values/parameters")
            if "parameters" in p:
                walk(p["parameters"], name + ".")
            elif "values" in p:
                out.append((name, list(p["values"])))
            elif "value" in p:
                out.append((name, [p["value"]]))
            else:
                raise MslurmError(f"parameter {name}: grid sweeps need value or values")

    walk(spec.get("parameters"), "")
    return out


def merge_specs(specs: list[dict], name: str) -> dict:
    """One grid sweep spec whose parameters are the union of the specs' values, so all their runs fit one sweep."""
    projects = {s.get("project") for s in specs}
    if len(projects) > 1:
        raise MslurmError(f"the sweep files name different projects ({', '.join(map(str, projects))}); "
                          "one wandb sweep cannot span them")
    flat: dict[str, list] = {}
    for spec in specs:
        for key, values in grid(spec):
            seen = flat.setdefault(key, [])
            seen += [v for v in values if v not in seen]
    params: dict = {}
    for key, values in flat.items():
        node = params
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {"parameters": {}})["parameters"]
        node[leaf] = {"value": values[0]} if len(values) == 1 else {"values": values}
    return {**specs[0], "name": name, "parameters": params}


def arg(key: str, value) -> str:
    if isinstance(value, bool):
        text = "true" if value else "false"
    elif value is None:
        text = "null"
    elif isinstance(value, float):
        text = repr(value)
        if "e" in text and "." not in text.split("e")[0]:
            text = text.replace("e", ".0e", 1)  # 1e-06 is a string to YAML 1.1 loaders, 1.0e-06 a float
    elif isinstance(value, (list, dict)):
        text = json.dumps(value)
    else:
        text = str(value)
    return f"{key}={text}"


def labels(key: str, values: list) -> list[str]:
    """Short name parts for a varying key: s1 for seeds; paths and strings bare, minus the prefix they all share
    (configs/x/csil_pp_coffee.yaml -> coffee); numbers and bools with their key (pu_eta0.5)."""
    if is_seed(key):
        return [f"s{v}" for v in values]
    if all(isinstance(v, str) for v in values):
        texts = [os.path.splitext(os.path.basename(v))[0] if "/" in v else v for v in values]
        common = os.path.commonprefix(texts)
        common = common[: common.rfind("_") + 1]
        return [t[len(common):] or t for t in texts]
    return [arg(key.split(".")[-1], v).replace("=", "", 1) for v in values]


def is_seed(key: str) -> bool:
    return key == "seed" or key.endswith(".seed")


def expand(sweeps: list[tuple[str, dict]], order: list[str] | None = None) -> list[dict]:
    """Every grid point of every sweep [(stem, spec)] as {name, args, yaml}, in queue order.

    Order (slowest-changing first): the keys in `order` (`yaml` means which sweep file), else every seed key; then the
    other keys in YAML order; then the sweep file. So by default all configs of seed 1 come before seed 2.
    """
    points = []
    keys_seen: list[str] = []
    for i, (stem, spec) in enumerate(sweeps):
        params = grid(spec)
        for key, _ in params:
            if key not in keys_seen:
                keys_seen.append(key)
        varying = [k for k, vs in params if len(vs) > 1]
        varying = [k for k in varying if not is_seed(k)] + [k for k in varying if is_seed(k)]  # seed last
        parts = {k: labels(k, vs) for k, vs in params if k in varying}
        for combo in itertools.product(*[range(len(vs)) for _, vs in params]):
            index = {k: j for (k, _), j in zip(params, combo)}
            values = {k: vs[j] for (k, vs), j in zip(params, combo)}
            name = "_".join([stem, *(parts[k][index[k]] for k in varying)])
            points.append({"name": name, "args": [arg(k, v) for k, v in values.items()], "yaml": i, "_index": index})
    order = list(order) if order else [k for k in keys_seen if is_seed(k)]
    unknown = [k for k in order if k != "yaml" and k not in keys_seen]
    if unknown:
        raise MslurmError(f"--order: no parameter {', '.join(unknown)} in the sweep(s)")
    rest = [k for k in keys_seen if k not in order] + ([] if "yaml" in order else ["yaml"])
    keys = order + rest

    def sort_key(p):
        return tuple(p["yaml"] if k == "yaml" else p["_index"].get(k, 0) for k in keys)

    points.sort(key=sort_key)
    names = [p["name"] for p in points]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise MslurmError(f"two runs would be named {dupes[0]}; give the sweep files different names")
    for p in points:
        del p["_index"]
    return points


# --- job states ------------------------------------------------------------------------------------------------


def settle(state: str | None) -> str | None:
    """The status of a run whose job left squeue, from its final state; None while it may still come back."""
    if state is None or state in WAIT_STATES:
        return None
    return "done" if state == "COMPLETED" else "failed"


def poll_script(jobs: list[tuple[str, str]]) -> str:
    """One ssh per cluster: all my live jobs, then sacct and exit files of this queue's jobs [(job id, workdir)]."""
    ids = ",".join(j for j, _ in jobs)
    dirs = " ".join(sorted({sh_path(d) for _, d in jobs if d}))
    return (
        "squeue --me -h -r -o '%i|%q|%T|%S'; "
        f"echo {SEP}; " + (f"sacct -X -n -P -j {ids} -o JobID,State,ElapsedRaw 2>/dev/null; " if ids else "")
        + f"echo {SEP}; for d in {dirs}; do for f in \"$d\"/mslurm.exit.*; do "
        '[ -e "$f" ] && echo "${f##*/mslurm.exit.}|$(cat "$f")"; done; done; true'
    )


def parse_poll(text: str) -> tuple[list[Live], dict[str, tuple[str, int]]]:
    """(my live jobs, {job id: (final state, elapsed seconds)}). sacct wins over the exit file, as in `watch`."""
    live_text, _, rest = text.partition(SEP + "\n")
    history, _, exits = rest.partition(SEP + "\n")
    live = []
    for line in live_text.splitlines():
        cols = line.split("|")
        if len(cols) == 4:
            jid, qos, state, start = cols
            live.append(Live(jid, qos.replace("(null)", ""), state, _epoch(start) if state == "RUNNING" else None))
    final: dict[str, tuple[str, int]] = {}
    for line in exits.splitlines():
        cols = line.split("|")
        if len(cols) == 2:
            final[cols[0]] = ("COMPLETED" if cols[1] == "0" else "INTERRUPTED" if cols[1] == "TERM" else "FAILED", 0)
    for line in history.splitlines():
        cols = line.split("|")
        if len(cols) == 3 and "." not in cols[0] and cols[1]:
            final[cols[0]] = (cols[1].split()[0], int(cols[2] or 0))
    return live, final


def _epoch(text: str) -> float | None:
    try:
        return time.mktime(time.strptime(text, "%Y-%m-%dT%H:%M:%S"))
    except ValueError:
        return None


# --- decisions -------------------------------------------------------------------------------------------------


def _guaranteed_on(pools: list[Pool], cluster: str) -> Pool | None:
    return next((p for p in pools if p.cluster == cluster and not p.preemptible), None)


def durations(pools: list[Pool], runs: list[dict], runtime: float) -> dict[str, float]:
    """Expected seconds per run in each pool: the median elapsed time of finished, never-promoted runs of a guaranteed
    pool (its own `runtime`, else the queue's, until one finishes); a preemptible pool's slowdown x that of its
    cluster's guaranteed pool."""
    out = {}
    for p in pools:
        if not p.preemptible:
            done = [r["elapsed"] for r in runs if r["status"] == "done" and r.get("pool") == p.label
                    and not r.get("promoted") and r.get("elapsed")]
            out[p.label] = statistics.median(done) if done else (p.runtime or runtime)
    for p in pools:
        if p.preemptible:
            out[p.label] = p.slowdown * out[_guaranteed_on(pools, p.cluster).label]
    return out


def cool_down(pools: list[Pool], jobs: dict[str, list[Live]], runs: list[dict], cooldowns: dict[str, float],
              now: float) -> tuple[dict[str, float], list[str]]:
    """(cooldowns {pool label: until}, runs to release). A held job of the queue starts a COOLDOWN on its pool; when
    it is over, the runs held in that pool are released and the cooldown ends."""
    cooldowns = dict(cooldowns)
    release = []
    for r in runs:
        if r["status"] != "submitted" or r.get("cluster") not in jobs:
            continue
        job = next((j for j in jobs[r["cluster"]] if j.id == r["job"]), None)
        if job is None or job.state not in HELD_STATES:
            continue
        pool = next((p for p in pools if p.holds(r["cluster"], job)), None)
        if pool is None:
            continue
        if pool.label not in cooldowns:
            cooldowns[pool.label] = now + COOLDOWN
        elif cooldowns[pool.label] <= now:
            release.append(r["name"])
    return {k: v for k, v in cooldowns.items() if v > now}, release


def decide(pools: list[Pool], jobs: dict[str, list[Live]], runs: list[dict], dur: dict[str, float],
           now: float, cooled: frozenset[str] = frozenset()) -> list[Action]:
    """What to do this pass. `jobs` holds my live jobs of every cluster that answered; pools on other clusters get
    nothing. Runs are dicts with name, status (queued | submitted | done | failed) and, once submitted, cluster and
    job. Only queued runs are ever submitted, so failed runs are not retried. Preemptible pools in `cooled` get no
    new runs."""
    slots: dict[str, list[float]] = {}
    pending: dict[str, int] = {}
    for p in pools:
        if p.cluster not in jobs:
            continue
        held = [j for j in jobs[p.cluster] if p.holds(p.cluster, j)]
        if p.preemptible:
            pending[p.label] = sum(j.state == "PENDING" for j in held)
            continue
        T = dur[p.label]
        busy = [now + max(T - (now - j.start), MIN_LEFT * T) if j.state == "RUNNING" and j.start else now + T
                for j in held]
        slots[p.label] = sorted([now] * max(0, p.slots - len(held)) + busy)[: p.slots]

    actions = []
    # A pending job of ours in a preemptible pool (new, or requeued after preemption) moves to a free guaranteed slot
    # on its cluster. It keeps its job id, so a preempted run resumes from its saved state.
    for r in runs:
        if r["status"] != "submitted" or r.get("cluster") not in jobs:
            continue
        job = next((j for j in jobs[r["cluster"]] if j.id == r["job"]), None)
        if job is None or job.state != "PENDING":
            continue
        src = next((p for p in pools if p.preemptible and p.holds(r["cluster"], job)), None)
        if src is None:
            continue
        dst = next((p for p in pools if not p.preemptible and p.qos and p.cluster == src.cluster
                    and slots.get(p.label) and slots[p.label][0] <= now), None)
        if dst:
            actions.append(Action("promote", r["name"], dst.label, f"from={src.label}"))
            slots[dst.label][0] = now + dur[dst.label]
            slots[dst.label].sort()
            pending[src.label] -= 1

    for r in runs:
        if r["status"] != "queued":
            continue
        best = None  # (finish, pool, slot start or None)
        guaranteed = None
        for p in pools:
            if p.preemptible:
                if p.label not in pending or pending[p.label] > p.max_pending or p.label in cooled:
                    continue
                cand = (now + dur[p.label], p, None)
            elif slots.get(p.label):
                cand = (slots[p.label][0] + dur[p.label], p, slots[p.label][0])
                guaranteed = cand[0] if guaranteed is None else min(guaranteed, cand[0])
            else:
                continue
            if best is None or cand[0] < best[0]:
                best = cand
        if best is None:
            break
        finish, p, start = best
        if p.preemptible:
            note = f"finish={_h(finish - now)}" + (f" guaranteed={_h(guaranteed - now)}" if guaranteed else "")
            actions.append(Action("submit", r["name"], p.label, note))
            pending[p.label] += 1
        else:
            if start <= now:
                actions.append(Action("submit", r["name"], p.label, f"finish={_h(finish - now)}"))
            slots[p.label][0] = finish
            slots[p.label].sort()
    return actions


def _h(seconds: float) -> str:
    return f"{seconds / 3600:.1f}h"
