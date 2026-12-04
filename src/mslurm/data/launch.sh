# mslurm launch helpers, put into the batch script of `mslurm run/sweep/join` before the project's job file.

if [ -n "${VIRTUAL_ENV:-}" ]; then
    PATH=":$PATH:"
    PATH=${PATH//:$VIRTUAL_ENV\/bin:/:}
    PATH=${PATH#:}
    PATH=${PATH%:}
fi
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH UV_RUN_RECURSION_DEPTH UV_PROJECT_ENVIRONMENT UV_NO_SYNC
export PATH="$HOME/.local/bin:$PATH"

# mslurm_venv [UV SYNC ARGS...]: use the venv shared by all jobs of this project with the same uv.lock and args.
# The first job builds it; later jobs never sync it again, so running jobs are never touched.
# The builder touches a heartbeat in the lock every 30s; waiters break a lock whose heartbeat is 5 minutes old
# (killed builder) and the next builder deletes the half-built venv before building.
mslurm_venv() {
    local venvs hash lock beat rc
    venvs=$(dirname "$(dirname "$MSLURM_CODE")")/venvs
    hash=$( { cat uv.lock; printf '%s\n' "$@"; } | sha256sum | cut -c1-12)
    export UV_PROJECT_ENVIRONMENT=$venvs/$MSLURM_PROJECT-$hash
    lock=$UV_PROJECT_ENVIRONMENT.lock
    mkdir -p "$venvs"
    while [ ! -f "$UV_PROJECT_ENVIRONMENT/.ready" ]; do
        if mkdir "$lock" 2>/dev/null; then
            touch "$lock/heartbeat"
            ( while sleep 30 && touch "$lock/heartbeat" 2>/dev/null; do :; done ) &
            beat=$!
            rc=0
            if [ ! -f "$UV_PROJECT_ENVIRONMENT/.ready" ]; then
                echo "mslurm: building $UV_PROJECT_ENVIRONMENT"
                rm -rf "$UV_PROJECT_ENVIRONMENT"
                uv sync --frozen --no-install-project --compile-bytecode "$@" && touch "$UV_PROJECT_ENVIRONMENT/.ready" || rc=$?
            fi
            kill "$beat" 2>/dev/null || true
            wait "$beat" 2>/dev/null || true
            rm -rf "$lock"
            [ "$rc" = 0 ] || { echo "mslurm: venv build failed"; exit 1; }
        elif [ -n "$(find "$lock" -maxdepth 1 -mmin -5 2>/dev/null)" ]; then
            sleep 15
        elif mkdir "$lock.break" 2>/dev/null; then
            if [ -d "$lock" ] && [ -z "$(find "$lock" -maxdepth 1 -mmin -5 2>/dev/null)" ]; then
                echo "mslurm: breaking stale lock $lock"
                rm -rf "$lock"
            fi
            rmdir "$lock.break"
        else
            if [ -n "$(find "$lock.break" -maxdepth 0 -mmin +10 2>/dev/null)" ]; then rmdir "$lock.break" || true; fi
            sleep 5
        fi
    done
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
