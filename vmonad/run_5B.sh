#!/bin/bash
# Run from the vmonad/ directory
# Usage: cd vmonad && bash run_5B.sh

export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Set paths relative to parent StoryMem directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

OUTPUT_PATH="$REPO_ROOT/results"
mkdir -p "$OUTPUT_PATH"

# Run the 5B pipeline with cat story
cd "$REPO_ROOT"
python "$SCRIPT_DIR/pipeline_5B.py" \
    --story_script_path ./story/cat.json \
    --model_path ./models/Wan2.2-TI2V-5B \
    --size "832*480" \
    --output_dir "$OUTPUT_PATH" \
    --frame_num 41 \
    --sampling_steps 30 \
    --seed 42 \
    --t5_cpu \
    --offload_model
