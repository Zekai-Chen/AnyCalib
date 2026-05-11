#!/usr/bin/env bash
# Pipeline:
#   1. wait for blind2 to finish
#   2. benchmark 3 IO backends on one teaser_filtered video
#   3. parallel-process all 27 teaser_filtered videos with the best backend
set -e

source /home/deepreach/miniconda3/etc/profile.d/conda.sh
conda activate anycalib
cd /home/deepreach/Zekai_code/AnyCalib

# --- 1) wait ---
echo "=== [1/3] waiting for blind2 to finish ==="
while pgrep -f "undistort_video.*blind2" >/dev/null; do
    sleep 10
done
echo "blind2 finished"

# --- 2) IO backend benchmark (single mid-size video, sequential) ---
BENCH_VIDEO="/mnt/nas/teaser_filtered/r4c6_a831_02a1.mp4"
echo
echo "=== [2/3] IO benchmark on $(basename $BENCH_VIDEO) ==="
mkdir -p /tmp/io_bench
python scripts/bench_io.py "$BENCH_VIDEO" \
  --out_dir /tmp/io_bench --n_samples 30 --batch 16 \
  --backends opencv ffmpeg hwaccel 2>&1 | tee /tmp/io_bench_result.log

# Pick the backend with the smallest wall_s. The bench summary lines look like:
#   opencv     12.3s   speedup x1.00   out 18 MB
BEST_BACKEND=$(awk '/^  (opencv|ffmpeg|hwaccel)/ {gsub(/s/,"",$2); print $2, $1}' /tmp/io_bench_result.log \
    | sort -n | head -1 | awk '{print $2}')
echo
echo "=== Winning backend: $BEST_BACKEND ==="

# --- 3) parallel processing of all teaser_filtered videos ---
OUT_ROOT="/home/deepreach/distort_sample/teaser_filtered_undist"
mkdir -p "$OUT_ROOT"
echo
echo "=== [3/3] parallel processing teaser_filtered (workers=4, --io $BEST_BACKEND) ==="
python scripts/parallel_undistort.py /mnt/nas/teaser_filtered \
    --out_dir "$OUT_ROOT" \
    --workers 4 \
    --io "$BEST_BACKEND" \
    --auto_skip \
    --n_samples 80 --batch_size 16

echo
echo "=== ALL DONE ==="
ls -la "$OUT_ROOT"
