import pytest

from mslurm import MslurmError
from mslurm.dispatch import (
    SEP, Action, Live, decide, durations, expand, labels, merge_specs, parse_poll, parse_pools, poll_script, settle,
)

H = 3600.0
NOW = 1_000_000.0
T = 6.5 * H
POOLS = parse_pools("ias", [{"qos": "normal", "slots": 10}, {"qos": "scavenger", "slowdown": 1.25}])
DUR = {"ias/normal": T, "ias/scavenger": 1.25 * T}


def queued(n, start=0):
    return [{"name": f"r{i}", "status": "queued"} for i in range(start, start + n)]


def running(n, qos="normal", elapsed=0.0, prefix="x"):
    return [Live(f"{prefix}{i}", qos, "RUNNING", NOW - elapsed) for i in range(n)]


def kinds(actions):
    return [(a.kind, a.run, a.pool) for a in actions]


def test_fills_free_normal_slots_in_queue_order():
    jobs = {"ias": running(7, elapsed=T / 2)}  # 3 free slots, the others free in T/2
    got = decide(POOLS, jobs, queued(5), DUR, NOW)
    # r3 would wait T/2 for a normal slot (finish 1.5 T), so it goes to scavenger (1.25 T); r4 waits.
    assert kinds(got) == [*(("submit", f"r{i}", "ias/normal") for i in range(3)), ("submit", "r3", "ias/scavenger")]


def test_scavenger_when_the_normal_slot_a_run_would_get_is_too_late():
    jobs = {"ias": running(10, elapsed=0)}  # all normal slots busy for a full T
    got = decide(POOLS, jobs, queued(3), DUR, NOW)
    assert kinds(got) == [("submit", "r0", "ias/scavenger")]  # one per pass: then a scavenger job is pending
    assert got[0].note == "finish=8.1h guaranteed=13.0h"


def test_no_scavenger_while_normal_slots_free_up_soon_enough():
    jobs = {"ias": running(10, elapsed=T - 0.1 * T)}
    assert decide(POOLS, jobs, queued(10), DUR, NOW) == []


def test_each_run_is_compared_with_the_slot_it_would_actually_get():
    # 10 slots free soon: the first 10 runs wait for them, the 11th would only get a slot after 1.1 T + T.
    jobs = {"ias": running(10, elapsed=T - 0.1 * T)}
    got = decide(POOLS, jobs, queued(12), DUR, NOW)
    assert kinds(got) == [("submit", "r10", "ias/scavenger")]


def test_a_pending_scavenger_job_blocks_more_scavenger_submits():
    jobs = {"ias": running(10) + [Live("other", "scavenger", "PENDING")]}
    assert decide(POOLS, jobs, queued(3), DUR, NOW) == []


def test_max_pending_allows_more_pending_scavenger_jobs():
    pools = parse_pools("ias", [{"qos": "normal", "slots": 10}, {"qos": "scavenger", "slowdown": 1.25, "max_pending": 1}])
    jobs = {"ias": running(10) + [Live("other", "scavenger", "PENDING")]}
    assert kinds(decide(pools, jobs, queued(3), DUR, NOW)) == [("submit", "r0", "ias/scavenger")]


def test_slots_count_jobs_of_every_project_pending_ones_included():
    jobs = {"ias": running(8, elapsed=T / 2) + [Live("p", "normal", "PENDING")]}
    assert kinds(decide(POOLS, jobs, queued(1), DUR, NOW)) == [("submit", "r0", "ias/normal")]


def test_failed_and_done_runs_are_never_submitted_again():
    runs = [{"name": "a", "status": "failed"}, {"name": "b", "status": "done"}, *queued(1)]
    got = decide(POOLS, {"ias": []}, runs, DUR, NOW)
    assert kinds(got) == [("submit", "r0", "ias/normal")]


def test_settle():
    assert settle("COMPLETED") == "done"
    for state in ("FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL", "INTERRUPTED"):
        assert settle(state) == "failed"
    for state in (None, "PENDING", "RUNNING", "REQUEUED", "PREEMPTED"):
        assert settle(state) is None


def test_pending_scavenger_job_of_the_queue_moves_to_a_free_normal_slot():
    runs = [{"name": "s", "status": "submitted", "cluster": "ias", "job": "42"}, *queued(1)]
    jobs = {"ias": running(9, elapsed=T / 2) + [Live("42", "scavenger", "PENDING")]}
    got = decide(POOLS, jobs, runs, DUR, NOW)
    assert got[0] == Action("promote", "s", "ias/normal", "from=ias/scavenger")
    assert ("submit", "r0", "ias/normal") not in kinds(got)  # the one free slot went to the promoted job


def test_running_scavenger_jobs_and_other_projects_are_not_promoted():
    runs = [{"name": "s", "status": "submitted", "cluster": "ias", "job": "42"}]
    jobs = {"ias": [Live("42", "scavenger", "RUNNING", NOW), Live("7", "scavenger", "PENDING")]}
    assert decide(POOLS, jobs, runs, DUR, NOW) == []


def test_a_cluster_that_did_not_answer_gets_nothing():
    assert decide(POOLS, {}, queued(3), DUR, NOW) == []


def test_slow_pool_only_when_it_finishes_sooner():
    pools = parse_pools("ias", [{"qos": "normal", "slots": 1}]) + parse_pools("local", [{"slots": 1}])
    dur = {"ias/normal": T, "local": 12 * H}
    jobs = {"ias": running(1, elapsed=T - H), "local": []}
    # r0: ias in 1 h + T = 7.5 h beats local 12 h, so it waits; r1: ias after r0 (14 h) loses to local (12 h).
    assert kinds(decide(pools, jobs, queued(2), dur, NOW)) == [("submit", "r1", "local")]


def test_durations_learn_from_finished_never_promoted_normal_runs():
    runs = [
        {"status": "done", "pool": "ias/normal", "elapsed": 5 * H},
        {"status": "done", "pool": "ias/normal", "elapsed": 7 * H},
        {"status": "done", "pool": "ias/normal", "elapsed": 1 * H, "promoted": True},
        {"status": "done", "pool": "ias/scavenger", "elapsed": 20 * H},
    ]
    assert durations(POOLS, runs, T) == {"ias/normal": 6 * H, "ias/scavenger": 7.5 * H}
    assert durations(POOLS, [], T)["ias/normal"] == T


def test_parse_pools_checks_kinds():
    with pytest.raises(MslurmError):
        parse_pools("ias", [{"qos": "normal", "slots": 10, "slowdown": 1.2}])
    with pytest.raises(MslurmError):
        parse_pools("ias", [{"qos": "scavenger", "slowdown": 1.2}])


def test_parse_poll_prefers_sacct_over_exit_files():
    text = (
        "1|normal|RUNNING|2026-12-05T10:00:00\n2|scavenger|PENDING|N/A\n"
        f"{SEP}\n5|COMPLETED|23400\n5.batch|COMPLETED|23400\n6|CANCELLED by 1000|10\n"
        f"{SEP}\n6|0\n7|1\n8|TERM\n"
    )
    live, final = parse_poll(text)
    assert [(j.id, j.qos, j.state, j.start is not None) for j in live] == [
        ("1", "normal", "RUNNING", True), ("2", "scavenger", "PENDING", False)]
    assert final == {"5": ("COMPLETED", 23400), "6": ("CANCELLED", 10), "7": ("FAILED", 0), "8": ("INTERRUPTED", 0)}
    assert "sacct" not in poll_script([])


SWEEP = {
    "method": "grid",
    "parameters": {
        "algorithm": {"parameters": {"step_cost": {"values": [0, 2]}, "refine": {"value": True}}},
        "config_file": {"values": ["configs/a.yaml", "configs/b.yaml"]},
        "general": {"parameters": {"seed": {"values": [1, 2]}}},
    },
}


def test_expand_puts_seed_outermost_then_yaml_order():
    runs = expand([("arm", SWEEP)])
    assert [r["name"] for r in runs[:4]] == [
        "arm_step_cost0_a_s1", "arm_step_cost0_b_s1", "arm_step_cost2_a_s1", "arm_step_cost2_b_s1",
    ]
    assert runs[0]["args"] == ["algorithm.step_cost=0", "algorithm.refine=true", "config_file=configs/a.yaml",
                               "general.seed=1"]
    assert len(runs) == 8 and all(r["args"][-1] == "general.seed=2" for r in runs[4:])


def test_expand_several_files_round_robin_and_explicit_order():
    runs = expand([("x", SWEEP), ("y", SWEEP)], order=["general.seed", "config_file", "yaml"])
    # keys left out of --order change fastest: step_cost within each file
    assert [r["name"].split("_step")[0] for r in runs[:4]] == ["x", "x", "y", "y"]
    assert [r["args"][2] for r in runs[:8]] == ["config_file=configs/a.yaml"] * 4 + ["config_file=configs/b.yaml"] * 4
    with pytest.raises(MslurmError):
        expand([("x", SWEEP)], order=["nope"])
    with pytest.raises(MslurmError):
        expand([("x", SWEEP), ("x", SWEEP)])
    with pytest.raises(MslurmError):
        expand([("x", {"method": "random", "parameters": {}})])


def test_merge_specs_unions_values_into_one_sweep():
    other = {"method": "grid", "parameters": {
        "algorithm": {"parameters": {"step_cost": {"value": 2}, "refine": {"value": False},
                                     "modality": {"value": "residual"}}},
        "general": {"parameters": {"seed": {"values": [1, 2]}}},
    }}
    merged = merge_specs([{**SWEEP, "project": "p"}, {**other, "project": "p"}], "queue")
    assert merged["name"] == "queue" and merged["project"] == "p"
    assert merged["parameters"] == {
        "algorithm": {"parameters": {"step_cost": {"values": [0, 2]}, "refine": {"values": [True, False]},
                                     "modality": {"value": "residual"}}},
        "config_file": {"values": ["configs/a.yaml", "configs/b.yaml"]},
        "general": {"parameters": {"seed": {"values": [1, 2]}}},
    }
    with pytest.raises(MslurmError):
        merge_specs([{**SWEEP, "project": "p"}, {**other, "project": "q"}], "queue")


def test_retry_queues_failed_runs_again_and_keeps_their_history(monkeypatch, tmp_path):
    import argparse
    import json

    import yaml

    from mslurm.cli import dispatch as cli

    monkeypatch.setattr(cli, "ROOT", str(tmp_path))
    monkeypatch.setattr(cli, "load_config", lambda: None)
    (tmp_path / "q").mkdir()
    (tmp_path / "q" / "queue.yaml").write_text(yaml.safe_dump({"clusters": ["ias"], "runtime": "1h"}))
    runs = [
        {"name": "a", "args": ["x=1"], "sweep": "e/p/s", "status": "failed", "cluster": "ias", "job": "1",
         "pool": "ias/normal", "final_state": "FAILED", "hooked": True},
        {"name": "b", "args": ["x=2"], "sweep": "e/p/s", "status": "done", "cluster": "ias", "job": "2"},
        {"name": "c", "args": ["x=3"], "sweep": "e/p/s", "status": "queued"},
    ]
    (tmp_path / "q" / "state.json").write_text(json.dumps({"snapshot": {}, "runs": runs}))
    args = argparse.Namespace(name="q", runs=[], failed=True, code=False, delete_wandb=False, yes=False)
    cli.run_retry(args)
    got = json.loads((tmp_path / "q" / "state.json").read_text())["runs"]
    assert got[0] == {"name": "a", "args": ["x=1"], "sweep": "e/p/s", "status": "queued",
                      "history": [{"cluster": "ias", "job": "1", "pool": "ias/normal", "final_state": "FAILED"}]}
    assert got[1]["status"] == "done" and got[2]["status"] == "queued"


def test_labels_are_compact():
    paths = ["configs/dex/csil_pp_coffee.yaml", "configs/dex/csil_pp_box_cleanup.yaml"]
    assert labels("config_file", paths) == ["coffee", "box_cleanup"]
    assert labels("general.seed", [1, 2]) == ["s1", "s2"]
    assert labels("algorithm.pu_eta", [0.5, 1e-06]) == ["pu_eta0.5", "pu_eta1.0e-06"]
    assert labels("algorithm.mode", ["fast", "slow"]) == ["fast", "slow"]


def test_held_job_cools_its_pool_down_then_is_released():
    from mslurm.dispatch import COOLDOWN, cool_down

    runs = [{"name": "h", "status": "submitted", "cluster": "ias", "job": "7"}, *queued(2)]
    jobs = {"ias": running(10) + [Live("7", "scavenger", "REQUEUE_HOLD")]}
    cooldowns, release = cool_down(POOLS, jobs, runs, {}, NOW)
    assert cooldowns == {"ias/scavenger": NOW + COOLDOWN} and release == []
    assert decide(POOLS, jobs, runs, DUR, NOW, frozenset(cooldowns)) == []
    assert cool_down(POOLS, jobs, runs, cooldowns, NOW + COOLDOWN / 2) == (cooldowns, [])
    assert cool_down(POOLS, jobs, runs, cooldowns, NOW + COOLDOWN) == ({}, ["h"])


def test_cooldown_outlives_the_held_job_and_ignores_other_projects():
    from mslurm.dispatch import cool_down

    jobs = {"ias": [Live("9", "scavenger", "REQUEUE_HOLD")]}
    assert cool_down(POOLS, jobs, queued(1), {}, NOW) == ({}, [])
    assert cool_down(POOLS, jobs, queued(1), {"ias/scavenger": NOW + 1}, NOW) == ({"ias/scavenger": NOW + 1}, [])
