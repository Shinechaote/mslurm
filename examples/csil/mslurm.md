# mslurm in csil

- Args after `--`: `CONFIG.yaml key=value ...` (OmegaConf dotlist; `--base_config configs/vla_base_config.yaml` if needed), e.g. `mslurm run -M ias -- configs/dexmimicgen/csil_pp_can_sort.yaml algorithm.seed=1`.
- Venv: `dexmimicgen` group if the args or the sweep command mention `dexmimicgen`, else `mimicgen`.
- Sweeps: yaml `command` like `uv run [--no-group mimicgen --group dexmimicgen] ${program} --base_config=... ${args_no_hyphens}`, `program: csil/main.py`; yaml `project:` decides the wandb project (final sweeps: `image_based_csil`).
- Data: `CSIL_DATA_DIR` (default `~/csil_data`; fortythree `/mnt/vast/home/cs83xiza/workspace/csil`, set in clusters.yaml). Datasets, `pretrained_checkpoints/` (sweep runs fall back to the config's pretrained policy), `sweep_checkpoints/`, `training_states/` all live there per cluster, so datasets and pretrained checkpoints must exist on every cluster a sweep is split over.
- Preemption: requeued tasks replay `$CSIL_DATA_DIR/training_states/$MSLURM_TASK/args.txt` (same wandb run and sweep params). With `-q scavenger`, run/join get `checkpoints.training_state_minutes=30`; sweeps must set it in the yaml or preempted runs restart from scratch.
- Resources: cluster defaults are fine; locally the 16 GB GPU can't fit the dex can-sort config.
- Status lines (`mslurm watch --progress`): `[status] Eval: params=bc|best|final round=I/5 left=N success=X` after each final-eval round; the closing `[status] Run: ...` line comes from mslurm.
- Dispatch queues: `dex1k/` holds the dex 1k sweep as one grid YAML per arm (7 arms x 6 tasks x 3 seeds = 126 runs),
  `mslurm dispatch init -M ias --runtime 6.5h -c 5 --on-done 'rm -rf ~/csil_data/training_states/{job}' examples/csil/dex1k/dex1k_{csil_base,csil_sc2,csil_pbrs3_sc2,csil_pbrs6.1,xqcfd_base,xqcfd_pbrs3,xqcfd_pbrs6.1}.yaml`
  (file order = arm order). `-c 5` sizes memory (ias: 12G per cpu); never pass `--mem` there.
