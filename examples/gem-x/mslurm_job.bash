# GEM-X video -> SOMA motion -> BVH -> robot CSV (soma-retargeter).
# Args: VIDEO START_S DURATION_S [ROBOT]          one segment (<= 60 s), with render
#   or: VIDEO TAGFILE SHARD NSHARDS [ROBOT]        clips from a cut_videos.py tag file ('m:ss length' lines),
#                                                  split into <= 60 s segments, every NSHARDS-th one from SHARD
# Outputs land in ./outputs/<video stem>/ inside the job dir (fetch with `mslurm pull`).
VIDEO=$1
if [ -f "$2" ]; then TAGS=$2 SHARD=$3 NSHARDS=$4 ROBOT=${5:-unitree_g1}; else START=$2 DURATION=$3 ROBOT=${4:-unitree_g1}; fi
DATA=${GEMX_DATA_DIR:-$HOME/gemx_data}
mkdir -p "$DATA"

# Shared build steps guarded by an mkdir lock, like mslurm_venv (several jobs may start at once).
locked() {  # locked MARKER CMD...: run CMD once ever, marked done by MARKER
    local marker=$1; shift
    [ -f "$marker" ] && return 0
    until mkdir "$marker.lock" 2>/dev/null; do  # a lock older than 60 min is from a preempted/cancelled job
        if [ -n "$(find "$marker.lock" -maxdepth 0 -mmin +60 2>/dev/null)" ]; then rmdir "$marker.lock" || true; fi
        sleep 15
    done
    if [ ! -f "$marker" ]; then "$@" && touch "$marker"; fi
    rmdir "$marker.lock"
    [ -f "$marker" ] || { echo "setup step failed: $marker"; exit 1; }
}

# GEM-X has no uv.lock (deps live in setup.cfg), so mslurm_venv can't be used; key the venv on setup.cfg and
# this recipe (bump the tag when build_venv changes).
VENV=$(dirname "$(dirname "$MSLURM_CODE")")/venvs/gemx-$( { cat setup.cfg; echo ort-gpu-v1; } | sha256sum | cut -c1-12)
build_venv() {
    rm -rf "$VENV" && uv venv "$VENV" --python 3.12 &&
    VIRTUAL_ENV=$VENV uv pip install torch torchvision &&
    VIRTUAL_ENV=$VENV uv pip install '.[video,render]' huggingface_hub &&
    # GPU person detector: swap the CPU onnxruntime from the video extra for the CUDA build (same module name).
    VIRTUAL_ENV=$VENV uv pip uninstall onnxruntime &&
    VIRTUAL_ENV=$VENV uv pip install 'onnxruntime-gpu[cuda,cudnn]'
}
locked "$VENV.ready" build_venv
export PATH=$VENV/bin:$PATH PYTHONPATH=$PWD TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
# onnxruntime-gpu dlopens CUDA libs (e.g. libcurand) that torch does not preload; nodes have no system CUDA toolkit.
LD_LIBRARY_PATH=$(printf "%s:" "$VENV"/lib/python3.12/site-packages/nvidia/*/lib)${LD_LIBRARY_PATH:-}
export LD_LIBRARY_PATH

fetch_weights() {
    hf download nvidia/GEM-X body_s240000.ckpt body_config.json vitpose.pth motion_native77_e774_s292175.ckpt \
        motion_stats_raw.npz --local-dir "$DATA/weights" &&
    hf download nvidia/SOMA-X SOMA_neutral.npz SOMA_template_rig.usda SOMA_procedural_transforms.json \
        correctives_model.pt --revision v0.3.3 --local-dir "$DATA/soma" &&
    curl -sS --fail -L -o "$DATA/yolox.zip" \
        https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_x_8xb8-300e_humanart-a39d44ed.zip &&
    python -I -c "import zipfile,sys; z=zipfile.ZipFile(sys.argv[1]); m=next(n for n in z.namelist() if n.endswith('/end2end.onnx')); open(sys.argv[2],'wb').write(z.read(m))" \
        "$DATA/yolox.zip" "$DATA/weights/yolox_humanart.onnx"
}
locked "$DATA/.weights_ready" fetch_weights

RT=$DATA/soma-retargeter
fetch_retargeter() {
    rm -rf "$RT" && git clone -q https://github.com/NVIDIA/soma-retargeter.git "$RT" &&
    (cd "$RT" && git lfs pull && env -u UV_PROJECT_ENVIRONMENT -u UV_NO_SYNC uv sync)
}
locked "$DATA/.retargeter_ready" fetch_retargeter

# Release config pointing at the shared weights.
OUT=outputs/$(basename "${VIDEO%.*}")
mkdir -p "$OUT"
sed -e "s#\.\./\.\./weights/#$DATA/weights/#" -e "s#^  device: cpu#  device: cuda#" \
    docs/configs/body_video_native77.yaml > "$OUT/config.yaml"

motion() {  # motion START DURATION DIR: video segment -> DIR/motion.pt
    gem-infer motion-video --task body --input "$VIDEO" --start "$1" --duration "$2" \
        --config "$OUT/config.yaml" --device cuda --camera-mode static \
        --postprocess --soma-assets "$DATA/soma" --output "$3/motion.pt"
}
to_bvh() {  # to_bvh MOTION.pt OUT.bvh
    python scripts/gem_to_bvh.py "$1" "$2" \
        --template "$RT/soma_retargeter/assets/soma/soma_zero_frame0.bvh" --soma-assets "$DATA/soma"
}

if [ -z "${TAGS:-}" ]; then
    echo "[status] Motion: started video=$VIDEO start=$START duration=$DURATION"
    motion "$START" "$DURATION" "$OUT"
    echo "[status] Motion: done"
    gem-render --task body --input "$OUT/motion.pt" --soma-assets "$DATA/soma" --device cuda \
        --output-dir "$OUT/render" && echo "[status] Render: done" || echo "[status] Render: failed (continuing)"
    mkdir -p "$OUT/bvh"
    to_bvh "$OUT/motion.pt" "$OUT/bvh/motion.bvh"
    echo "[status] Bvh: done"
else
    # Clips longer than 60 s (gem-infer limit) become ceil(L/60) near-equal segments, named <start s>_<length s>.
    SEGS=$(awk '!/^#/ && NF >= 2 { split($1, t, ":"); s = t[1] * 60 + t[2]; L = $2; n = int((L + 59) / 60)
                for (k = 0; k < n; k++) { a = s + int(k * L / n); b = s + int((k + 1) * L / n); printf "%05d_%03d\n", a, b - a } }' "$TAGS" |
           awk -v i="$SHARD" -v n="$NSHARDS" '(NR - 1) % n == i')
    echo "[status] Clips: started shard=$SHARD/$NSHARDS segments=$(echo "$SEGS" | wc -l)"
    mkdir -p "$OUT/bvh"
    for seg in $SEGS; do
        dir=$OUT/clips/$seg
        if [ ! -f "$OUT/bvh/$seg.bvh" ]; then  # done segments are skipped after a scavenger requeue
            mkdir -p "$dir"
            motion "$((10#${seg%_*}))" "$((10#${seg#*_}))" "$dir" && to_bvh "$dir/motion.pt" "$OUT/bvh/$seg.bvh" ||
                { echo "[status] Clips: failed seg=$seg"; continue; }
        fi
        echo "[status] Clips: done seg=$seg"
    done
fi

ABS_OUT=$(realpath "$OUT")
cat > "$OUT/retarget.json" <<EOF
{"import_folder": "$ABS_OUT/bvh", "export_folder": "$ABS_OUT/$ROBOT", "batch_size": 1, "retargeter": "Newton",
 "retarget_source": "soma", "retarget_target": "$ROBOT", "retarget_source_facing_direction": "Mujoco",
 "extra_robot_paths": []}
EOF
cd "$RT" && env -u UV_PROJECT_ENVIRONMENT -u UV_NO_SYNC -u PYTHONPATH \
    uv run --no-sync python app/bvh_to_csv_converter.py --config "$ABS_OUT/retarget.json"
echo "[status] Retarget: done robot=$ROBOT"
