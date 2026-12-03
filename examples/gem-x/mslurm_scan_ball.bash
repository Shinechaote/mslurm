# COCO person + ball boxes for a whole video (feeds the feet/legs/shoulder juggling classification).
# Submit: mslurm run -M ias -q scavenger --job mslurm_scan_ball.bash -- VIDEO [scan_ball.py args...]
# Output: ./outputs/scan/<video stem>.csv in the job dir (fetch with `mslurm pull`).
VIDEO=$1; shift

locked() {  # locked MARKER CMD...: run CMD once ever, marked done by MARKER (same as mslurm_job.bash)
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

VENV=$(dirname "$(dirname "$MSLURM_CODE")")/venvs/gemx-yolo-v1
build_venv() { rm -rf "$VENV" && uv venv "$VENV" --python 3.12 && VIRTUAL_ENV=$VENV uv pip install ultralytics tqdm; }
locked "$VENV.ready" build_venv

DATA=${GEMX_DATA_DIR:-$HOME/gemx_data}
mkdir -p "$DATA/yolo" outputs/scan
fetch_model() { (cd "$DATA/yolo" && "$VENV/bin/python" -c "from ultralytics import YOLO; YOLO('yolo11m.pt')"); }
locked "$DATA/yolo/.ready" fetch_model

OUT=outputs/scan/$(basename "${VIDEO%.*}").csv
echo "[status] Scan: started video=$VIDEO"
"$VENV/bin/python" scripts/scan_ball.py "$VIDEO" "$OUT" --model "$DATA/yolo/yolo11m.pt" --device cuda "$@"
echo "[status] Scan: done out=$OUT"
