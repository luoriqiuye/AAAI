from __future__ import annotations

from typing import Any

from generators.base import BaseGenerator, GenerationResult


class DiffusersGenerator(BaseGenerator):
    """Hugging Face diffusers text-to-image generator.

    Imports torch and diffusers lazily so mock mode can run without optional
    model dependencies installed.
    """

    def __init__(
        self,
        model_name: str | None,
        variant: str | None = None,
        use_safetensors: bool = True,
        local_files_only: bool = False,
        disable_safety_checker: bool = False,
        cache_dir: str | None = None,
        dtype: str = "auto",
        cpu_offload: str = "none",
    ) -> None:
        if not model_name:
            raise ValueError(
                "model_name is required when model_mode='diffusers'. "
                "Example: --model_name runwayml/stable-diffusion-v1-5"
            )

        try:
            import torch
            from diffusers import AutoPipelineForText2Image
        except ImportError as exc:
            raise ImportError(
                "diffusers mode requires optional dependencies. Install them with "
                "`pip install torch diffusers transformers accelerate safetensors`."
            ) from exc

        super().__init__(model_mode="diffusers", model_name=model_name)
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = self._resolve_dtype(dtype, model_name)
        self.cpu_offload = cpu_offload.lower().strip()
        if self.cpu_offload not in {"none", "model", "sequential"}:
            raise ValueError("--cpu_offload must be one of: none, model, sequential")

        try:
            load_kwargs: dict[str, Any] = {
                "torch_dtype": self.dtype,
                "use_safetensors": use_safetensors,
                "local_files_only": local_files_only,
                "low_cpu_mem_usage": True,
            }
            if variant:
                load_kwargs["variant"] = variant
            if cache_dir:
                load_kwargs["cache_dir"] = cache_dir
            self.pipe = AutoPipelineForText2Image.from_pretrained(model_name, **load_kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load diffusers model '{model_name}'. If the model is not "
                "available locally, make sure network access and Hugging Face access "
                "permissions are configured, or download the model beforehand."
            ) from exc

        if self.device == "cuda" and self.cpu_offload == "model":
            self.pipe.enable_model_cpu_offload()
        elif self.device == "cuda" and self.cpu_offload == "sequential":
            self.pipe.enable_sequential_cpu_offload()
        else:
            self.pipe = self.pipe.to(self.device)
        if disable_safety_checker and hasattr(self.pipe, "safety_checker"):
            self.pipe.safety_checker = None
        if self.device == "cuda" and hasattr(self.pipe, "enable_attention_slicing"):
            self.pipe.enable_attention_slicing()
        self.variant = variant
        self.use_safetensors = use_safetensors
        self.local_files_only = local_files_only
        self.disable_safety_checker = disable_safety_checker
        self.cache_dir = cache_dir

    def _resolve_dtype(self, dtype: str, model_name: str) -> Any:
        dtype = dtype.lower().strip()
        if dtype == "auto":
            if self.device != "cuda":
                return self.torch.float32
            if "flux" in model_name.lower():
                return self.torch.bfloat16
            return self.torch.float16
        mapping = {
            "float16": self.torch.float16,
            "fp16": self.torch.float16,
            "bfloat16": self.torch.bfloat16,
            "bf16": self.torch.bfloat16,
            "float32": self.torch.float32,
            "fp32": self.torch.float32,
        }
        if dtype not in mapping:
            raise ValueError("--dtype must be one of: auto, float16, bfloat16, float32")
        return mapping[dtype]

    def generate(
        self,
        prompt: str,
        seed: int | None = None,
        width: int = 512,
        height: int = 512,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        negative_prompt: str | None = None,
        max_sequence_length: int | None = None,
        **kwargs: Any,
    ) -> GenerationResult:
        generator = None
        if seed is not None:
            generator = self.torch.Generator(device=self.device).manual_seed(seed)

        kwargs: dict[str, Any] = {
            "prompt": prompt,
            "width": width,
            "height": height,
            **kwargs,
        }
        if num_inference_steps is not None:
            kwargs["num_inference_steps"] = num_inference_steps
        if guidance_scale is not None:
            kwargs["guidance_scale"] = guidance_scale
        if negative_prompt:
            kwargs["negative_prompt"] = negative_prompt
        if max_sequence_length is not None:
            kwargs["max_sequence_length"] = max_sequence_length
        if generator is not None:
            kwargs["generator"] = generator

        try:
            result = self.pipe(**kwargs)
        except TypeError:
            # Some older pipelines do not accept width/height.
            kwargs.pop("width", None)
            kwargs.pop("height", None)
            result = self.pipe(**kwargs)

        image = result.images[0]
        return GenerationResult(
            image=image,
            metadata={
                "model_mode": self.model_mode,
                "model_name": self.model_name,
                "prompt": prompt,
                "seed": seed,
                "width": width,
                "height": height,
                "device": self.device,
                "dtype": str(self.dtype),
                "variant": self.variant,
                "use_safetensors": self.use_safetensors,
                "local_files_only": self.local_files_only,
                "disable_safety_checker": self.disable_safety_checker,
                "cache_dir": self.cache_dir,
                "cpu_offload": self.cpu_offload,
                "num_inference_steps": num_inference_steps,
                "guidance_scale": guidance_scale,
                "negative_prompt": negative_prompt,
                "max_sequence_length": max_sequence_length,
            },
        )
