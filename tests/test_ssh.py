import os

from mslurm.config import parse
from mslurm.ssh import Remote, RemoteError


def _local():
    return parse({"clusters": {"here": {"host": "local"}}}).get("here")


def test_local_runs_without_ssh():
    remote = Remote(_local())
    assert remote._command("echo hi")[0] == "bash"
    assert remote.run('echo "$HOME"').stdout.strip() == os.path.expanduser("~")
    assert remote.run("cat", input="piped").stdout == "piped"


def test_local_error_does_not_mention_ssh():
    try:
        Remote(_local()).run("exit 3")
    except RemoteError as exc:
        assert exc.returncode == 3
        assert "ssh" not in str(exc)
    else:
        raise AssertionError("expected RemoteError")


def test_local_rsync_copies_directory(tmp_path):
    src, dest = tmp_path / "job", tmp_path / "out"
    (src / "sub").mkdir(parents=True)
    (src / "sub" / "f.txt").write_text("x")
    Remote(_local()).rsync_from(str(src), str(dest))
    assert (dest / "sub" / "f.txt").read_text() == "x"


def test_remote_still_uses_ssh():
    cluster = parse({"clusters": {"a": {"host": "a", "user": "u"}}}).get("a")
    cmd = Remote(cluster)._command("true")
    assert cmd[0] == "ssh" and "u@a" in cmd
