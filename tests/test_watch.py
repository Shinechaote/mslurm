from mslurm.cli.watch import SEP, Target, changes, counts, parse_poll

TARGETS = [Target("alpha", "100", "/w/a"), Target("alpha", "200_3", "/w/b"), Target("beta", "300", "/w/c")]


def test_parse_poll_prefers_squeue_then_sacct_then_exit_file():
    text = (
        "100_0|train|RUNNING\n100_1|train|PENDING\n999|other|RUNNING\n"
        f"{SEP}\n100_0|train|RUNNING\n100_2|train|CANCELLED by 1000\n100_[3-4]|train|PENDING\n200_3|eval|COMPLETED\n"
        f"{SEP}\n100_2|TERM\n100_5|0\n100_6|1\n200_4|0\n"
    )
    states = parse_poll(text, TARGETS, "alpha")
    assert states == {
        "100_0": {"name": "train", "state": "RUNNING"},
        "100_1": {"name": "train", "state": "PENDING"},
        "100_2": {"name": "train", "state": "CANCELLED"},
        "100_5": {"name": "", "state": "COMPLETED"},
        "100_6": {"name": "", "state": "FAILED"},
        "200_3": {"name": "eval", "state": "COMPLETED"},
    }


def test_parse_poll_without_accounting_uses_exit_files():
    text = f"{SEP}\n{SEP}\n100|TERM\n"
    assert parse_poll(text, TARGETS, "alpha") == {"100": {"name": "", "state": "INTERRUPTED"}}


def test_changes_and_counts():
    old = {"alpha:100_1": {"name": "t", "state": "PENDING"}, "alpha:100_0": {"name": "t", "state": "RUNNING"}}
    new = {
        "alpha:100_0": {"name": "t", "state": "RUNNING"},
        "alpha:100_1": {"name": "t", "state": "RUNNING"},
        "alpha:100_10": {"name": "t", "state": "PENDING"},
    }
    assert changes(old, new) == [("alpha:100_1", "t", "PENDING", "RUNNING"), ("alpha:100_10", "t", "-", "PENDING")]
    assert counts(new) == "2 RUNNING, 1 PENDING"
