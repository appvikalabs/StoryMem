# vmonad: StoryMem 5B Pipeline for Single-GPU (24GB)

This folder contains a modified StoryMem pipeline adapted for the **Wan2.2-TI2V-5B** model, enabling multi-shot long video storytelling on a single 24GB GPU (e.g., RTX 4090, RTX 5090).

## Why 5B?

The original StoryMem paper uses **14B parameter models** (Wan2.2-T2V-A14B + Wan2.2-I2V-A14B) which require:
- **Single GPU**: 80GB+ VRAM (A100-80GB, H100)
- **Multi-GPU**: 8x GPUs with FSDP (as shown in `run_example.sh`)

The 5B model (Wan2.2-TI2V-5B) is a hybrid Text+Image-to-Video model that supports both T2V and I2V modes in a single model, making it feasible to run on consumer hardware.

## Adaptations for 24GB VRAM

| Optimization | Description |
|--------------|-------------|
| **T5 on CPU** | Text encoder kept on CPU (`--t5_cpu`) to save ~10GB VRAM |
| **Model Offloading** | DiT model offloaded between forward passes (`--offload_model`) |
| **Reduced Frames** | 41 frames per shot (vs 81+ in original) to fit memory |
| **Resolution** | 832×480 (480p) instead of 1280×720 |
| **Memory Config** | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |

## Pipeline Architecture

The pipeline follows the StoryMem multi-shot approach:

```
Story Script (JSON)
       │
       ▼
┌──────────────────┐
│  Shot 1 (T2V)    │  ← Text-to-Video for scene cuts
│  Generate video  │
│  Extract last    │
│  frame           │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Shot 2 (I2V)    │  ← Image-to-Video for continuous shots
│  Use last frame  │     (maintains visual continuity)
│  as conditioning │
└────────┬─────────┘
         │
         ▼
       ... repeat for all shots ...
         │
         ▼
┌──────────────────┐
│  FFmpeg Concat   │  ← All shots merged into final video
└──────────────────┘
```

**Key difference from original StoryMem**: We don't use the Memory-conditioned LoRA (which requires 14B I2V model). Instead, we use simple I2V conditioning with the last frame for shot continuity.

## Usage

```bash
cd vmonad
bash run_5B.sh
```

Or run directly:

```bash
python vmonad/pipeline_5B.py \
    --story_script_path ./story/cat.json \
    --model_path ./models/Wan2.2-TI2V-5B \
    --size "832*480" \
    --output_dir ./results \
    --frame_num 41 \
    --sampling_steps 30 \
    --t5_cpu \
    --offload_model
```

## Results

With the cat story (10 shots across 3 scenes):
- **Generation time**: ~30 minutes on RTX 5090 (24GB)
- **Output**: 17-second video at 832×480, 24fps
- **Individual shots**: ~1.7 seconds each (41 frames)

## Files

- `pipeline_5B.py` - Main multi-shot generation pipeline for 5B model
- `run_5B.sh` - Convenience script with optimized settings

## Limitations

- No Memory-conditioned LoRA (requires 14B model)
- Shorter shots (41 frames vs 81+) due to VRAM constraints
- 480p resolution (720p causes OOM)
- Character consistency relies on I2V frame conditioning only

## Hardware Tested

- NVIDIA RTX 5090 Laptop GPU (24GB VRAM)
- Ubuntu Linux, CUDA 12.8, PyTorch 2.9.1
