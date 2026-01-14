#!/usr/bin/env python3
"""
StoryMem Multi-shot Pipeline for Wan2.2-TI2V-5B

This adapts the StoryMem multi-shot approach for the 5B model.
The 5B model supports both T2V and I2V in a single model.
"""
import os
import gc
import sys
import glob
import json5
import argparse
import subprocess
import logging
import torch
from PIL import Image

from wan.configs import WAN_CONFIGS, SIZE_CONFIGS, MAX_AREA_CONFIGS
from wan.textimage2video import WanTI2V
from wan.utils.utils import save_video


def _parse_args():
    parser = argparse.ArgumentParser(description='StoryMem 5B Pipeline')
    parser.add_argument("--story_script_path", type=str, default="./story/cat.json")
    parser.add_argument("--model_path", type=str, default="./models/Wan2.2-TI2V-5B")
    parser.add_argument("--size", type=str, default="832*480")
    parser.add_argument("--output_dir", type=str, default="./results")
    parser.add_argument("--log_file", type=str, default="./log_5B.txt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frame_num", type=int, default=41, help="Frames per shot (4n+1)")
    parser.add_argument("--sampling_steps", type=int, default=30)
    parser.add_argument("--guide_scale", type=float, default=5.0)
    parser.add_argument("--t5_cpu", action="store_true", default=True)
    parser.add_argument("--offload_model", action="store_true", default=True)
    args = parser.parse_args()
    return args


def _init_logging(log_file):
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        handlers=[
            logging.StreamHandler(stream=sys.stdout),
            logging.FileHandler(log_file, mode='a', encoding='utf-8')
        ])


def extract_last_frame(video_path):
    """Extract the last frame from a video file."""
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    
    # Go to the last frame
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames - 1)
    ret, frame = cap.read()
    cap.release()
    
    if ret:
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(frame_rgb)
    return None


def main(args):
    _init_logging(args.log_file)
    
    # Load story script
    story_script = json5.load(open(args.story_script_path, "r", encoding="utf-8"))
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Clear previous results
    for f in glob.glob(f"{args.output_dir}/*.mp4"):
        os.remove(f)
    for f in glob.glob(f"{args.output_dir}/*.jpg"):
        os.remove(f)
    
    # Load config
    config = WAN_CONFIGS['ti2v-5B']
    size = SIZE_CONFIGS[args.size]
    
    logging.info(f"Loading TI2V-5B model from {args.model_path}...")
    logging.info(f"Resolution: {size}, Frames per shot: {args.frame_num}")
    
    # Initialize model
    model = WanTI2V(
        config=config,
        checkpoint_dir=args.model_path,
        device_id=0,
        t5_cpu=args.t5_cpu,
        init_on_cpu=True,
    )
    
    # Collect all prompts with scene info
    all_shots = []
    for scene in story_script["scenes"]:
        scene_num = scene["scene_num"]
        cuts = scene.get("cut", [True] * len(scene["video_prompts"]))
        for i, prompt in enumerate(scene["video_prompts"]):
            all_shots.append({
                "scene_num": scene_num,
                "shot_num": i + 1,
                "prompt": prompt,
                "cut": cuts[i] if i < len(cuts) else True
            })
    
    logging.info(f"Story: {story_script.get('story_name', 'Unnamed')}")
    logging.info(f"Total shots to generate: {len(all_shots)}")
    
    last_video_path = None
    
    for idx, shot in enumerate(all_shots):
        scene_num = shot["scene_num"]
        shot_num = shot["shot_num"]
        prompt = shot["prompt"]
        is_cut = shot["cut"]
        
        logging.info(f"\n{'='*60}")
        logging.info(f"Generating Shot {idx+1}/{len(all_shots)}: Scene {scene_num}, Shot {shot_num}")
        logging.info(f"Prompt: {prompt[:100]}...")
        logging.info(f"Scene cut: {is_cut}")
        
        # Clear memory
        gc.collect()
        torch.cuda.empty_cache()
        
        # Determine if we should use I2V (continue from last frame)
        input_image = None
        if not is_cut and last_video_path and os.path.exists(last_video_path):
            logging.info(f"Continuing from last frame of: {last_video_path}")
            input_image = extract_last_frame(last_video_path)
            if input_image:
                logging.info(f"Using I2V mode with last frame ({input_image.size})")
            else:
                logging.warning("Failed to extract last frame, falling back to T2V")
        else:
            logging.info("Using T2V mode (new scene)")
        
        # Generate video
        try:
            if input_image is not None:
                # I2V mode
                video = model.generate(
                    input_prompt=prompt,
                    img=input_image,
                    max_area=MAX_AREA_CONFIGS.get(args.size, size[0] * size[1]),
                    frame_num=args.frame_num,
                    shift=config.sample_shift,
                    sampling_steps=args.sampling_steps,
                    guide_scale=args.guide_scale,
                    seed=args.seed + idx,
                    offload_model=args.offload_model,
                )
            else:
                # T2V mode
                video = model.generate(
                    input_prompt=prompt,
                    img=None,
                    size=size,
                    frame_num=args.frame_num,
                    shift=config.sample_shift,
                    sampling_steps=args.sampling_steps,
                    guide_scale=args.guide_scale,
                    seed=args.seed + idx,
                    offload_model=args.offload_model,
                )
            
            if video is not None:
                output_path = f"{args.output_dir}/{scene_num:02d}_{shot_num:02d}.mp4"
                save_video(
                    tensor=video[None],
                    save_file=output_path,
                    fps=config.sample_fps,
                    nrow=1,
                    normalize=True,
                    value_range=(-1, 1)
                )
                logging.info(f"Saved: {output_path}")
                last_video_path = output_path
                del video
            else:
                logging.error(f"Failed to generate shot {idx+1}")
                
        except Exception as e:
            logging.error(f"Error generating shot {idx+1}: {e}")
            import traceback
            traceback.print_exc()
            continue
        
        gc.collect()
        torch.cuda.empty_cache()
    
    # Concatenate all videos
    logging.info(f"\n{'='*60}")
    logging.info("Concatenating all shots into final video...")
    
    videos = sorted(glob.glob(f"{args.output_dir}/*.mp4"))
    if len(videos) > 1:
        list_path = os.path.join(args.output_dir, "concat_list.txt")
        with open(list_path, "w", encoding="utf-8") as f:
            for v in videos:
                if "final" not in v and "concat" not in os.path.basename(v):
                    f.write(f"file '{os.path.abspath(v)}'\n")
        
        story_name = story_script.get("story_name", "story").replace(" ", "_")
        out = os.path.join(args.output_dir, f"{story_name}_final.mp4")
        
        ret = subprocess.run(
            ["ffmpeg", "-f", "concat", "-safe", "0", "-i", list_path, "-c", "copy", "-y", out],
            capture_output=True
        )
        if ret.returncode != 0:
            subprocess.run([
                "ffmpeg", "-f", "concat", "-safe", "0", "-i", list_path,
                "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
                "-r", "24", "-y", out
            ], check=True)
        
        logging.info(f"Final video saved: {out}")
    elif len(videos) == 1:
        logging.info(f"Only one shot generated: {videos[0]}")
    else:
        logging.error("No videos were generated!")
    
    logging.info("Finished!")


if __name__ == "__main__":
    args = _parse_args()
    main(args)
