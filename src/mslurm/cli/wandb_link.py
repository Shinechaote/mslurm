"""mslurm mwb: print the wandb run link found in a job's output, picking the job with fzf when none is given."""

from __future__ import annotations

import shlex

from mslurm.cli import queue
from mslurm.cli.common import find_workdir, load_config, resolve_refs, warn
from mslurm.ids import output_name
from mslurm.ssh import Remote, sh_path

# wandb prints e.g. "wandb: 🚀 View run fancy-42 at: https://wandb.ai/ent/proj/runs/abc123", URL wrapped in colour codes.
URL_RE = r"https?://[A-Za-z0-9._:-]+/[A-Za-z0-9._/-]*/runs/[A-Za-z0-9]+"


def add_parser(sub):
    p = sub.add_parser("mwb", help="print the wandb run link of a job (no JOB: pick one with fzf)")
    p.add_argument("job", nargs="?", metavar="JOB", help="cluster:jobid; omitted, pick from mq with fzf")
    p.add_argument("-M", "--cluster", action="append", help="cluster for a bare job id / only these clusters in the picker")
    p.set_defaults(run=run)


def run(args) -> int:
    cfg = load_config()
    if args.job:
        (ref,) = resolve_refs(cfg, [args.job], args.cluster[-1] if args.cluster else None)
    else:
        chosen = queue.pick(cfg, args.cluster, active=False)
        if not chosen:
            return 1
        ((ref, _),) = chosen
    remote = Remote(cfg.get(ref.cluster))
    workdir = find_workdir(remote, ref)
    jid = shlex.quote(ref.job_id)
    # stdout and stderr (wandb logs to stderr; they are one file unless -e was given). The last
    # link wins, so a requeued run that appended to the file reports its latest run.
    script = f"""
out=$(scontrol show job {jid} 2>/dev/null | sed -n 's/^ *StdOut=//p' | head -1)
err=$(scontrol show job {jid} 2>/dev/null | sed -n 's/^ *StdErr=//p' | head -1)
[ -n "$out" ] || out={sh_path(workdir)}/{output_name(ref.job_id)}
for f in "$out" "$err"; do [ -n "$f" ] && [ -f "$f" ] && cat -- "$f"; done \\
  | grep -a wandb | grep -aoE {shlex.quote(URL_RE)} | tail -1
"""
    link = remote.run(script, check=False).stdout.strip()
    if not link:
        warn(f"{ref}: no wandb run link in the job output (yet)")
        return 1
    print(link)
    return 0
