# mslurm

One command to submit to and inspect several Slurm clusters from a laptop or
workstation. Everything happens over ssh with a reused connection; there is no
daemon and nothing to install on the clusters.

## Install

```sh
uv tool install git+https://github.com/huterguier/mslurm
mslurm init               # writes ~/.config/mslurm/clusters.yaml, then edit it
mslurm info               # should list partitions and GPUs
```

Needs `ssh`, `rsync` and `git` locally, and key-based ssh access to each
cluster. The remote login shell must be bash, zsh or fish; csh and tcsh are
not supported. Works on Linux and macOS.

## Configure

One entry per cluster in `~/.config/mslurm/clusters.yaml`. Only `host` is
required; `mslurm init` writes a commented example with every key.

```yaml
default: alpha
clusters:
  alpha:
    host: alpha               # ssh host or ~/.ssh/config alias; `local` for this machine
    scratch: ~/mslurm         # where code snapshots and job dirs go on the cluster
    account: my-account       # put into every #SBATCH header
    partition: main
    defaults:                 # used when the flag is not given
      time: "4:00:00"
      cpus-per-task: 4
    gpus:                     # short names for -G
      "3090": rtx3090
    setup: |                  # runs in the job dir before your command
      uv sync
      export PATH="$(dirname "$(uv python find)"):$PATH"
```

## Use

```sh
mslurm submit -G 3090 -t 2h -- python train.py --lr 1e-3     # from inside a git repo
mslurm submit -M alpha -a 0-9 -- python sweep.py               # array job on a named cluster
mslurm submit job.sh -- arg1                                  # your own sbatch script
mq                              # running, then pending jobs on all clusters
mq --complete                   # also recently finished (completed, failed, cancelled) jobs; --since 3d, --all = 30d
mq -t R,PD -p gpu                # squeue-style filters: -t states, -p partitions, -n names, -j job ids
mf                                # pick a job with fzf and follow its output (or: mf alpha:154980)
mwb                            # pick a job with fzf and print its wandb run link (or: mwb alpha:154980)
mslurm show alpha:154980
mslurm pull alpha:154980          # outputs -> ./runs/alpha/154980/, never into the source tree
mslurm pull alpha:154980 .        # outputs only, merged into the cwd (no logs or batch script)
mslurm watch alpha:154980 beta:77 --sweep ent/proj/id   # exits when a job changes state; --until done, --progress
mc                                # pick running/pending jobs with fzf (TAB for several) and cancel them (or: mc alpha:154980)
mslurm clean                    # old job dirs and unused code snapshots (asks first)
mslurm ssh alpha                  # a shell, useful once for hosts that need 2FA
```

Jobs are named `cluster:jobid`. A bare id works when it is in the local index or
only one cluster is configured.

Short flags mean what they mean for `sbatch`: `-M` cluster, `-J` job name,
`-t` time, `-p` partition, `-G` GPUs, `-c` CPUs per task, `-n` tasks, `-N` nodes,
`-a` array, `-A` account, `-q` QOS. Two accept shorthands sbatch does not:
`-t 2h` and `-G 3090:2` (an alias from `clusters.yaml`, expanded to a gres type).
Anything else goes through `--sbatch`, repeatable, e.g. `--sbatch=--exclusive`,
or through a script's own `#SBATCH` lines.

## Runs, sweeps and joins

For projects with a uv venv, `mslurm run`, `mslurm sweep` and `mslurm join` submit the project's
`mslurm_job.bash` (repository root) instead of a raw command. The file holds only what is project specific:

```sh
case "$MSLURM_ARGS" in                       # run args, or the sweep yaml and its command
    *dexmimicgen*) mslurm_venv --no-default-groups --group dexmimicgen ;;
    *) mslurm_venv --no-default-groups --group mimicgen ;;
esac
mslurm_exec python -m csil.main "$@"         # agent in a sweep, the command otherwise
```

```sh
mslurm run -M ias -q scavenger -- configs/x.yaml seed=1       # one run
mslurm sweep -M ias:10 -M local:5 sweeps/grid.yaml            # create a wandb sweep, 10 agents on ias, 5 locally
mslurm sweep -M ias:4 --sweep ent/proj/id sweeps/grid.yaml    # more agents for an existing sweep
mslurm join ent/proj/id -M ias -- configs/x.yaml seed=7       # one run added to a sweep
```

`mslurm_venv UV-SYNC-ARGS` uses `<scratch>/venvs/<project>-<hash of uv.lock and args>`, built by the first job
and never synced again, with the project imported from the job dir (`PYTHONPATH`). The job also gets
`MSLURM_TASK` (`<arrayjob>_<task>` or the job id, stable across requeues) and `MSLURM_QOS` for resuming
preempted runs, and `--requeue --open-mode=append`. `-q` is dropped on clusters whose `qos_choices` lack it;
`array_limit` caps how many agents of one sweep run at once.

## How a submit works

1. The git working tree (including uncommitted changes, excluding ignored files)
   is snapshotted as a git tree object. Its hash names the snapshot.
2. The snapshot is uploaded to `<scratch>/code/<hash>` unless it is already there.
3. A fresh job directory `<scratch>/jobs/<stamp>` gets a copy of the snapshot,
   the generated `mslurm.sh` and a `mslurm.json` with the metadata.
4. `sbatch` runs in the directory matching where you ran `mslurm submit`, so
   relative paths behave as they do locally. Output goes to `slurm-<jobid>.out`.

5. The command runs in a subshell; afterwards the script prints
   `[status] Run: finished|failed exit=N` (or `interrupted signal=TERM` when Slurm
   stops it, `resumed restart=N` first after a requeue) and writes the exit code
   (or `TERM`) to `mslurm.exit.<task>`. `mslurm watch` reads that file on clusters
   without Slurm accounting.

Options fill the `#SBATCH` header on top of the cluster's `defaults:`.
`mslurm submit --dry-run` prints the script without submitting.

## Develop

```sh
uv sync
uv run pytest
```

## License

MIT
