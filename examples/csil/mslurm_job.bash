case "$MSLURM_ARGS" in
    *dexmimicgen*) mslurm_venv --no-default-groups --group dexmimicgen ;;
    *) mslurm_venv --no-default-groups --group mimicgen ;;
esac

STATE=${CSIL_DATA_DIR:-$HOME/csil_data}/training_states/$MSLURM_TASK
if [ -f "$STATE/args.txt" ]; then
    echo "Resuming from $STATE"
    mapfile -t ARGS < "$STATE/args.txt"
    exec uv run python -m csil.main "${ARGS[@]}"
fi

if [ "$MSLURM_QOS" = scavenger ] && [[ "$*" != *training_state_minutes* ]]; then
    set -- "$@" checkpoints.training_state_minutes=30
fi
mslurm_exec python -m csil.main "$@"
