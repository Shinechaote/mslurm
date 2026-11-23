# mslurm launch helpers, put into the batch script of `mslurm run/sweep/join` before the project's job file.

if [ -n "${VIRTUAL_ENV:-}" ]; then
    PATH=":$PATH:"
    PATH=${PATH//:$VIRTUAL_ENV\/bin:/:}
    PATH=${PATH#:}
    PATH=${PATH%:}
fi
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH UV_RUN_RECURSION_DEPTH UV_PROJECT_ENVIRONMENT UV_NO_SYNC
export PATH="$HOME/.local/bin:$PATH"
MSLURM_TASK=${SLURM_ARRAY_JOB_ID:+${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}}
export MSLURM_TASK=${MSLURM_TASK:-$SLURM_JOB_ID}

# mslurm_venv [UV SYNC ARGS...]: use the venv shared by all jobs of this project with the same uv.lock and args.
# The first job builds it; later jobs never sync it again, so running jobs are never touched.
mslurm_venv() {
    local venvs hash lock
    venvs=$(dirname "$(dirname "$MSLURM_CODE")")/venvs
    hash=$( { cat uv.lock; printf '%s\n' "$@"; } | sha256sum | cut -c1-12)
    export UV_PROJECT_ENVIRONMENT=$venvs/$MSLURM_PROJECT-$hash
    if [ ! -f "$UV_PROJECT_ENVIRONMENT/.ready" ]; then
        mkdir -p "$venvs"
        lock=$UV_PROJECT_ENVIRONMENT.lock
        until mkdir "$lock" 2>/dev/null; do
            if [ -n "$(find "$lock" -maxdepth 0 -mmin +60 2>/dev/null)" ]; then rmdir "$lock" || true; fi
            sleep 15
        done
        if [ ! -f "$UV_PROJECT_ENVIRONMENT/.ready" ]; then
            echo "mslurm: building $UV_PROJECT_ENVIRONMENT"
            if uv sync --frozen --no-install-project "$@"; then touch "$UV_PROJECT_ENVIRONMENT/.ready"; fi
        fi
        rmdir "$lock"
        [ -f "$UV_PROJECT_ENVIRONMENT/.ready" ] || { echo "mslurm: venv build failed"; exit 1; }
    fi
    export UV_NO_SYNC=1
    export PYTHONPATH=$PWD
    echo "mslurm: task $MSLURM_TASK on $(hostname), venv $UV_PROJECT_ENVIRONMENT"
}

# mslurm_exec COMMAND...: run COMMAND (run/join) or one wandb agent run (sweep).
mslurm_exec() {
    case "$MSLURM_MODE" in
        agent)
            sleep $((${SLURM_ARRAY_TASK_ID:-0} * 10))
            exec uv run wandb agent --count 1 "$MSLURM_SWEEP"
            ;;
        *)
            exec uv run "$@"
            ;;
    esac
}
