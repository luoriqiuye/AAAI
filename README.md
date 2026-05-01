# Non-Subject Entity Continuity Benchmark v0.1

This project is a minimal runnable benchmark pipeline for evaluating whether
text-to-image models preserve non-subject entities across independently
generated frames of the same clip.

The v0.1 baseline uses the same clip-level prompt for every frame in a clip.
It does not use image-to-image, previous-frame memory, or automatic object
detection. Presence/category judgments are intentionally pluggable and can be
provided by a manual CSV.

## File Tree

```text
project_root/
  run_generation.py
  evaluate.py
  requirements.txt
  README.md
  prompts.csv
  config/
    example_generation_config.json
  examples/
    example_manual_eval.csv
  generators/
    __init__.py
    base.py
    factory.py
    mock_generator.py
    diffusers_generator.py
  utils/
    __init__.py
    io.py
    dataset.py
    metrics.py
  dataset_v0.1/
    prompts.csv
    clip_meta.json
    images/
    annotations_processed/
    annotations_raw/
```

Your metadata file may be named `clip_meta.json` or `clips_meta.json`; pass the
actual path with `--clips_meta`.

## Install

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
```

For real Hugging Face diffusers generation, install optional dependencies:

```bash
pip install torch diffusers transformers accelerate safetensors
```

If you use a gated or private model, log in with the Hugging Face CLI first:

```bash
huggingface-cli login
```

## Dataset Files

Required files:

- `prompts.csv`: columns `clip_id,prompt`
- `clip_meta.json` or `clips_meta.json`: clip/frame index
- `annotations_processed/*.json`: processed ground truth object annotations

The expected annotation object fields are:

- `object_id`: same entity across frames inside a clip
- `category`: ground truth category
- `bbox` and `polygon`: ground truth geometry, stored but not used by v0.1 metrics
- `clip_id`, `frame_index`

If an annotation is missing `object_id`, the loader creates a frame-local
fallback id so the pipeline still runs.

## Mock Generation

Mock mode does not require a real model. It creates placeholder images with the
prompt text drawn on them.

```bash
python run_generation.py \
  --dataset_dir dataset_v0.1 \
  --prompts_csv dataset_v0.1/prompts.csv \
  --clips_meta dataset_v0.1/clip_meta.json \
  --output_dir outputs \
  --model_mode mock \
  --seed 42 \
  --width 512 \
  --height 512
```

On Windows PowerShell:

```powershell
python run_generation.py --dataset_dir dataset_v0.1 --prompts_csv dataset_v0.1/prompts.csv --clips_meta dataset_v0.1/clip_meta.json --output_dir outputs --model_mode mock --seed 42 --width 512 --height 512
```

Generated images are saved to:

```text
outputs/gen_images/{clip_id}/frame_0001.png
outputs/gen_images/{clip_id}/generation_log.json
```

## Diffusers Generation

Pass any standard text-to-image model supported by
`AutoPipelineForText2Image.from_pretrained`.

```bash
python run_generation.py \
  --dataset_dir dataset_v0.1 \
  --prompts_csv dataset_v0.1/prompts.csv \
  --clips_meta dataset_v0.1/clip_meta.json \
  --output_dir outputs_sd15 \
  --model_mode diffusers \
  --model_name stable-diffusion-v1-5/stable-diffusion-v1-5 \
  --seed 42 \
  --width 512 \
  --height 512 \
  --variant fp16 \
  --num_inference_steps 30 \
  --guidance_scale 7.5
```

PowerShell one-liner:

```powershell
python run_generation.py --dataset_dir dataset_v0.1 --prompts_csv dataset_v0.1/prompts.csv --clips_meta dataset_v0.1/clip_meta.json --output_dir outputs_sd15 --model_mode diffusers --model_name stable-diffusion-v1-5/stable-diffusion-v1-5 --seed 42 --width 512 --height 512 --variant fp16 --num_inference_steps 30 --guidance_scale 7.5
```

The diffusers generator:

- uses CUDA with `torch.float16` when available
- uses CPU with `torch.float32` otherwise
- raises a clear error if `diffusers` / `torch` are not installed
- raises a clear error if the model cannot be loaded locally or downloaded

To switch models, only change `--model_name`.

If the model is already downloaded in the Hugging Face cache and you do not
want the script to use the network, add:

```powershell
--local_files_only
```

For a faster smoke test, reduce the number of frames by editing
`dataset_v0.1/clip_meta.json` temporarily or run at smaller size:

```powershell
python run_generation.py --dataset_dir dataset_v0.1 --prompts_csv dataset_v0.1/prompts.csv --clips_meta dataset_v0.1/clip_meta.json --output_dir outputs_sd15_test --model_mode diffusers --model_name stable-diffusion-v1-5/stable-diffusion-v1-5 --seed 42 --width 256 --height 256 --variant fp16 --num_inference_steps 5 --guidance_scale 7.5
```

For tiny test pipelines or local research runs where the safety checker is not
needed, add:

```powershell
--disable_safety_checker
```

## FLUX.1 Schnell on D Drive

For a first FLUX smoke test on an 8GB GPU, keep the Hugging Face cache on D:

```powershell
$env:HF_HOME="D:\huggingface"
$env:HUGGINGFACE_HUB_CACHE="D:\huggingface\hub"
$env:TRANSFORMERS_CACHE="D:\huggingface\transformers"
$env:DIFFUSERS_CACHE="D:\huggingface\diffusers"
```

Then run one clip with CPU offload:

```powershell
python run_generation.py --dataset_dir dataset_v0.1 --prompts_csv dataset_v0.1/prompts.csv --clips_meta dataset_v0.1/clip_meta.json --output_dir outputs_flux_schnell_clip001 --model_mode diffusers --model_name black-forest-labs/FLUX.1-schnell --clip_ids Clip_001 --seed 42 --width 768 --height 768 --num_inference_steps 4 --guidance_scale 0 --max_sequence_length 256 --cache_dir D:\huggingface\hub --dtype bfloat16 --cpu_offload model
```

If it still runs out of memory, use the slower but smaller sequential offload:

```powershell
--cpu_offload sequential
```

For FLUX.1-dev, accept the gated model agreement on Hugging Face first:

```text
https://hf.co/black-forest-labs/FLUX.1-dev
```

Then use the same cache location with the dev model:

```powershell
python run_generation.py --dataset_dir dataset_v0.1 --prompts_csv dataset_v0.1/prompts.csv --clips_meta dataset_v0.1/clip_meta.json --output_dir outputs_flux_dev_clip001 --model_mode diffusers --model_name black-forest-labs/FLUX.1-dev --clip_ids Clip_001 --seed 42 --width 768 --height 768 --num_inference_steps 20 --guidance_scale 3.5 --max_sequence_length 256 --cache_dir D:\huggingface\hub --dtype bfloat16 --cpu_offload model
```

## Manual Evaluation CSV

Because v0.1 has no automatic detector, generated-image object presence is read
from a manual CSV.

Format:

```csv
clip_id,frame_index,object_id,present,matched_category
Clip_001,1,global_zuodian_001,1,zuodian
Clip_001,2,global_zuodian_001,0,
```

Columns:

- `clip_id`: clip id, for example `Clip_001`
- `frame_index`: integer frame index from the metadata
- `object_id`: ground truth object id
- `present`: `1` if the entity appears in the generated image, else `0`
- `matched_category`: generated/matched category label; empty when absent

Rows missing from the manual CSV are treated as `present=0`.

## Evaluation

Using manual labels:

```bash
python evaluate.py \
  --dataset_dir dataset_v0.1 \
  --clips_meta dataset_v0.1/clip_meta.json \
  --annotations_dir dataset_v0.1/annotations_processed \
  --manual_eval_csv examples/example_manual_eval.csv \
  --output_dir outputs
```

PowerShell one-liner:

```powershell
python evaluate.py --dataset_dir dataset_v0.1 --clips_meta dataset_v0.1/clip_meta.json --annotations_dir dataset_v0.1/annotations_processed --manual_eval_csv examples/example_manual_eval.csv --output_dir outputs
```

For a quick sanity check without manual labels, use stub mode:

```powershell
python evaluate.py --dataset_dir dataset_v0.1 --clips_meta dataset_v0.1/clip_meta.json --annotations_dir dataset_v0.1/annotations_processed --output_dir outputs --presence_mode stub --stub_present
```

Metrics are saved to:

```text
outputs/metrics/object_metrics.csv
outputs/metrics/clip_metrics.csv
outputs/metrics/summary.json
```

## Metrics

For each `object_id` in each clip:

- `expected_frames`: number of GT frames where this object appears
- `preserved_frames`: number of generated frames manually marked `present=1`
- `correct_category_frames`: preserved frames whose `matched_category` equals GT `category`

Entity Preservation Rate:

```text
EPR = preserved_frames / expected_frames
```

Category Consistency Rate:

```text
CCR = correct_category_frames / preserved_frames
```

If `preserved_frames == 0`, `CCR` is `null`.

Clip-level metrics average object-level metrics within each clip. Dataset
summary averages object-level metrics across all objects.

## Python API

The generator factory exposes the requested convenience function:

```python
from generators.factory import generate_image

image = generate_image(
    prompt="A Japanese-style room with a blue cushion.",
    seed=42,
    width=512,
    height=512,
    model_mode="mock",
)
```

For repeated generation, reuse a generator instance:

```python
from generators.factory import create_generator

generator = create_generator("mock")
result = generator.generate("A room with a table.", seed=42)
result.image.save("example.png")
print(result.metadata)
```
