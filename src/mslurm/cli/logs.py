"""mslurm mf / ml: follow (mf) or print whole (ml) a job's output file over ssh, picking the job with fzf when none is given."""

from __future__ import annotations

import shlex

from mslurm.cli import queue
from mslurm.cli.common import find_workdir, load_config, resolve_refs
from mslurm.ids import JobRef, output_name
from mslurm.ssh import Remote, sh_path


def add_parser(sub):
    p = sub.add_parser("mf", help="follow a job's output (no JOB: pick one with fzf)")
    p.add_argument("job", nargs="?", metavar="JOB", help="cluster:jobid; omitted, pick from mq with fzf")
    p.add_argument("-M", "--cluster", action="append", help="cluster for a bare job id / only these clusters in the picker")
    p.add_argument("--no-follow", action="store_true", help="print the last lines and exit")
    p.add_argument("-n", "--lines", type=int, default=15)
    p.add_argument("--err", action="store_true", help="the stderr file instead of stdout")
    p.set_defaults(run=run)

    p = sub.add_parser("ml", help="print a job's whole output (no JOB: pick one with fzf)")
    p.add_argument("job", nargs="?", metavar="JOB", help="cluster:jobid; omitted, pick from mq with fzf")
    p.add_argument("-M", "--cluster", action="append", help="cluster for a bare job id / only these clusters in the picker")
    p.add_argument("--err", action="store_true", help="the stderr file instead of stdout")
    p.set_defaults(run=run, no_follow=True, lines=None)


def tail(remote: Remote, ref: JobRef, workdir: str, *, follow: bool = False, lines: int | None = 100, stderr: bool = False) -> int:
    """Print the last `lines` lines (all of them when None), then keep following if `follow`."""
    key = "StdErr" if stderr else "StdOut"
    fallback = f"{sh_path(workdir)}/{output_name(ref.job_id, stderr)}"
    jid = shlex.quote(ref.job_id)
    script = f"""
f=$(scontrol show job {jid} 2>/dev/null | sed -n 's/^ *{key}=//p' | head -1)
[ -n "$f" ] || f={fallback}
if [ ! -e "$f" ]; then
  if {'true' if follow else 'false'}; then
    echo "waiting for $f" >&2
    while [ ! -e "$f" ]; do sleep 3; done
  else
    echo "no output file yet: $f" >&2; exit 3
  fi
fi
exec {'cat' if lines is None else f"tail -n {int(lines)}"} {'-F' if follow else ''} -- "$f"
"""
    return remote.stream(script)


def run(args) -> int:
    cfg = load_config()
    if args.job:
        (ref,) = resolve_refs(cfg, [args.job], args.cluster[-1] if args.cluster else None)
        follow = not args.no_follow
    else:
        chosen = queue.pick(cfg, args.cluster, active=False)
        if not chosen:
            return 1
        ((ref, job),) = chosen
        follow = job.active and not args.no_follow  # a finished job's file will not grow
        print(f"{ref} -> {job.state}")
    remote = Remote(cfg.get(ref.cluster))
    workdir = find_workdir(remote, ref)
    return tail(remote, ref, workdir, follow=follow, lines=args.lines, stderr=args.err)
