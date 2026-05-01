from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from generators.factory import create_generator
from utils.dataset import load_clips_meta
from utils.io import read_prompts_csv, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate per-frame T2I images for each benchmark clip."
    )
    parser.add_argument("--dataset_dir", type=Path, required=True)
    parser.add_argument("--prompts_csv", type=Path, required=True)
    parser.add_argument("--clips_meta", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs"))
    parser.add_argument("--model_mode", choices=["mock", "diffusers"], default="mock")
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument(
        "--clip_ids",
        type=str,
        default=None,
        help="Optional comma-separated clip ids to generate, for example Clip_001,Clip_002.",
    )
    parser.add_argument("--num_inference_steps", type=int, default=None)
    parser.add_argument("--guidance_scale", type=float, default=None)
    parser.add_argument("--max_sequence_length", type=int, default=None)
    parser.add_argument("--negative_prompt", type=str, default=None)
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument(
        "--dtype",
        choices=["auto", "float16", "fp16", "bfloat16", "bf16", "float32", "fp32"],
        default="auto",
    )
    parser.add_argument(
        "--cpu_offload",
        choices=["none", "model", "sequential"],
        default="none",
        help="Offload pipeline weights to CPU to reduce VRAM use. Useful for FLUX on 8GB GPUs.",
    )
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--no_safetensors", action="store_true")
    parser.add_argument("--disable_safety_checker", action="store_true")
    return parser.parse_args()


def frame_seed(base_seed: int | None, clip_index: int, frame_index: int) -> int | None:
    if base_seed is None:
        return None
    return base_seed + clip_index * 1000 + frame_index


def main() -> None:
    args = parse_args()
    prompts = read_prompts_csv(args.prompts_csv)
    clips = load_clips_meta(args.clips_meta)
    if args.clip_ids:
        wanted = {item.strip() for item in args.clip_ids.split(",") if item.strip()}
        clips = [clip for clip in clips if clip.clip_id in wanted]
        missing = wanted - {clip.clip_id for clip in clips}
        if missing:
            raise KeyError(f"Requested clip_ids not found in clips_meta: {sorted(missing)}")
        if not clips:
            raise ValueError("No clips selected after applying --clip_ids.")
    generator = create_generator(
        args.model_mode,
        model_name=args.model_name,
        variant=args.variant,
        use_safetensors=not args.no_safetensors,
        local_files_only=args.local_files_only,
        disable_safety_checker=args.disable_safety_checker,
        cache_dir=args.cache_dir,
        dtype=args.dtype,
        cpu_offload=args.cpu_offload,
    )

    gen_root = args.output_dir / "gen_images"
    gen_root.mkdir(parents=True, exist_ok=True)

    total_frames = sum(len(clip.frames) for clip in clips)
    progress = tqdm(total=total_frames, desc="Generating frames")

    for clip in clips:
        if clip.clip_id not in prompts:
            raise KeyError(
                f"Prompt not found for {clip.clip_id}. Add it to {args.prompts_csv}."
            )

        clip_dir = gen_root / clip.clip_id
        clip_dir.mkdir(parents=True, exist_ok=True)
        prompt = prompts[clip.clip_id]
        generation_log: list[dict[str, object]] = []

        for frame in clip.frames:
            seed = frame_seed(args.seed, clip.clip_index or 0, frame.frame_index)
            result = generator.generate(
                prompt=prompt,
                seed=seed,
                width=args.width,
                height=args.height,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                negative_prompt=args.negative_prompt,
                max_sequence_length=args.max_sequence_length,
            )
            output_path = clip_dir / f"frame_{frame.frame_index:04d}.png"
            result.image.save(output_path)

            metadata = dict(result.metadata)
            metadata.update(
                {
                    "clip_id": clip.clip_id,
                    "frame_index": frame.frame_index,
                    "output_path": str(output_path.as_posix()),
                    "source_image_name": frame.image_name,
                    "source_json_name": frame.json_name,
                }
            )
            generation_log.append(metadata)
            progress.update(1)

        write_json(
            {
                "clip_id": clip.clip_id,
                "prompt": prompt,
                "model_mode": args.model_mode,
                "model_name": args.model_name or generator.model_name,
                "base_seed": args.seed,
                "width": args.width,
                "height": args.height,
                "num_inference_steps": args.num_inference_steps,
                "guidance_scale": args.guidance_scale,
                "max_sequence_length": args.max_sequence_length,
                "negative_prompt": args.negative_prompt,
                "variant": args.variant,
                "cache_dir": args.cache_dir,
                "dtype": args.dtype,
                "cpu_offload": args.cpu_offload,
                "use_safetensors": not args.no_safetensors,
                "local_files_only": args.local_files_only,
                "disable_safety_checker": args.disable_safety_checker,
                "frames": generation_log,
            },
            clip_dir / "generation_log.json",
        )

    progress.close()
    print(f"[OK] Generated images saved to: {gen_root}")


if __name__ == "__main__":
    main()
