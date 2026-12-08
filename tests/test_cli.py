from mslurm.__main__ import build_parser
from mslurm.cli.clean import _script

COMMANDS = ("submit", "run", "sweep", "join", "mq", "ms", "mf", "ml", "mwb", "show", "mc", "pull", "info", "clean", "ssh", "init")


def test_every_command_is_registered():
    subparsers = next(a for a in build_parser()._actions if a.dest == "command")
    assert set(COMMANDS) <= set(subparsers.choices)


def test_clean_script_only_deletes_when_asked():
    class Cluster:
        def path(self, *parts):
            return "~/mslurm/" + "/".join(parts)

    dry = _script(Cluster(), 14, delete=False)
    wet = _script(Cluster(), 14, delete=True)
    assert "rm -rf" not in dry
    assert 'rm -rf -- "$d"' in wet
    assert "-name '.tmp-*'" in wet


def test_mq_lists_running_then_pending_then_finished_across_clusters(monkeypatch, tmp_path):
    from mslurm.cli import queue
    from mslurm.slurm import Job

    jobs = {
        "a": [Job("1", "x", "COMPLETED", "p", submit="2026-01-03"), Job("2", "x", "PENDING", "p", submit="2026-01-01")],
        "b": [Job("9", "x", "RUNNING", "p", submit="2026-01-02"), Job("8", "x", "PENDING", "p", submit="2026-01-04")],
    }

    class Cfg:
        def select(self, names):
            return [type("C", (), {"name": n})() for n in ("a", "b")]

    monkeypatch.setattr(queue, "fetch", lambda c, since: jobs[c.name])
    monkeypatch.setattr(queue, "CACHE_PATH", str(tmp_path / "queue.json"))
    got = [(n, j.id) for n, j in queue.collect(Cfg(), None)]
    assert got == [("b", "9"), ("b", "8"), ("a", "2"), ("a", "1")]
    assert [(n, j.id) for n, j in queue.collect(Cfg(), None, active=True)] == got[:3]
    assert [(n, j.id) for n, j in queue.cached(Cfg(), None)] == got  # written by collect, same order


def test_wandb_url_pattern_skips_colour_codes():
    import re

    from mslurm.cli.wandb_link import URL_RE

    line = "wandb: 🚀 View run fancy-42 at: \x1b[34m\x1b[4mhttps://wandb.ai/ent/proj/runs/abc123\x1b[0m"
    assert re.findall(URL_RE, line) == ["https://wandb.ai/ent/proj/runs/abc123"]


def test_mq_filters_like_squeue():
    from mslurm.cli.queue import matches
    from mslurm.slurm import Job

    args = build_parser().parse_args(["mq", "-t", "r,FAILED", "-p", "gpu"])
    assert matches(Job("1", "x", "RUNNING", "gpu"), args)
    assert matches(Job("2", "x", "FAILED", "gpu"), args)
    assert not matches(Job("3", "x", "PENDING", "gpu"), args)
    assert not matches(Job("4", "x", "RUNNING", "cpu"), args)
    args = build_parser().parse_args(["mq", "-j", "7", "-n", "train"])
    assert matches(Job("7_3", "train", "RUNNING", "p"), args)
    assert not matches(Job("17", "train", "RUNNING", "p"), args)
    assert matches(Job("1", "x", "RUNNING", "p"), build_parser().parse_args(["mq", "-t", "all"]))


def test_completion_offers_queues_and_their_runs(monkeypatch, tmp_path):
    import json

    from mslurm import complete

    (tmp_path / "q1").mkdir()
    (tmp_path / "q1" / "state.json").write_text(json.dumps({"runs": [{"name": "q1_a_s1", "status": "done"}]}))
    monkeypatch.setattr(complete, "DISPATCH_ROOT", str(tmp_path))
    parser = build_parser()
    dispatch = next(a for a in parser._actions if a.dest == "command").choices["dispatch"]
    retry = next(a for a in dispatch._actions if a.dest == "action").choices["retry"]
    by_dest = {a.dest: a for a in retry._actions}
    assert by_dest["name"].completer() == ["q1"]
    assert by_dest["runs"].completer(parsed_args=type("A", (), {"name": "q1"})()) == {"q1_a_s1": "done"}


def test_ms_orders_running_then_pending_by_start_and_says_how_far_off():
    from datetime import datetime

    from mslurm.cli.starts import ordered, parse, relative, start_time

    a = parse("7|x|PENDING|p|N/A|1:00:00|(Priority)\n5|x|RUNNING|p|2026-01-01T08:00:00|4:00:00|node1\n")
    b = parse("9|y|PENDING|p|2026-01-01T12:30:00|1:00:00|(Resources)\n")
    assert [(n, j["id"]) for n, j in ordered({"a": a, "b": b})] == [("a", "5"), ("b", "9"), ("a", "7")]
    now = datetime(2026, 1, 1, 10, 0)
    assert relative(start_time("2026-01-01T12:30:00"), now) == "in 2h 30m"
    assert relative(start_time("2025-12-29T08:00:00"), now) == "3d 2h ago"
    assert relative(start_time("N/A"), now) == ""
