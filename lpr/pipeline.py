"""Image-only flow matching inference pipeline for light pollution removal."""

from typing import Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from diffusers.image_processor import PipelineImageInput, VaeImageProcessor
from diffusers.loaders import FluxLoraLoaderMixin
from diffusers.models import AutoencoderKL
from diffusers.pipelines import DiffusionPipeline
from diffusers.pipelines.flux.pipeline_flux_kontext import FluxPipelineOutput
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from diffusers.utils.torch_utils import randn_tensor

from .transformer import FluxImageTransformer


def _calculate_shift(
    image_seq_len: int,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
) -> float:
    slope = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    intercept = base_shift - slope * base_seq_len
    return image_seq_len * slope + intercept


class LPRPipeline(DiffusionPipeline, FluxLoraLoaderMixin):
    """Prompt-free flow matching pipeline for nighttime light pollution removal."""

    model_cpu_offload_seq = "transformer->vae"
    _optional_components: List[str] = []

    def __init__(
        self,
        scheduler: FlowMatchEulerDiscreteScheduler,
        vae: AutoencoderKL,
        transformer: FluxImageTransformer,
    ) -> None:
        super().__init__()
        self.register_modules(vae=vae, transformer=transformer, scheduler=scheduler)
        self.vae_scale_factor = (
            2 ** (len(self.vae.config.block_out_channels) - 1)
            if getattr(self, "vae", None)
            else 8
        )
        self.latent_channels = (
            self.vae.config.latent_channels if getattr(self, "vae", None) else 16
        )
        self.image_processor = VaeImageProcessor(
            vae_scale_factor=self.vae_scale_factor * 2
        )
        self.pollution_net = None

    def set_pollution_net(self, pollution_net) -> None:
        self.pollution_net = pollution_net

    def load_lora_weights(
        self,
        pretrained_model_name_or_path_or_dict: Union[str, Dict[str, torch.Tensor]],
        adapter_name: Optional[str] = None,
        hotswap: bool = False,
        **kwargs,
    ) -> None:
        if isinstance(pretrained_model_name_or_path_or_dict, dict):
            pretrained_model_name_or_path_or_dict = (
                pretrained_model_name_or_path_or_dict.copy()
            )
        kwargs["return_lora_metadata"] = True
        state_dict, network_alphas, metadata = self.lora_state_dict(
            pretrained_model_name_or_path_or_dict, return_alphas=True, **kwargs
        )
        if not any("lora" in k for k in state_dict):
            raise ValueError("Invalid LoRA checkpoint: no LoRA keys found.")
        self.load_lora_into_transformer(
            state_dict,
            network_alphas=network_alphas,
            transformer=self.transformer,
            adapter_name=adapter_name,
            metadata=metadata,
            _pipeline=self,
            low_cpu_mem_usage=kwargs.pop("low_cpu_mem_usage", True),
            hotswap=hotswap,
        )

    @staticmethod
    def _prepare_latent_image_ids(
        height: int, width: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        latent_image_ids = torch.zeros(height, width, 3)
        latent_image_ids[..., 1] = torch.arange(height)[:, None]
        latent_image_ids[..., 2] = torch.arange(width)[None, :]
        return latent_image_ids.reshape(height * width, 3).to(
            device=device, dtype=dtype
        )

    @staticmethod
    def _pack_latents(
        latents: torch.Tensor,
        batch_size: int,
        num_channels: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        latents = latents.view(batch_size, num_channels, height // 2, 2, width // 2, 2)
        latents = latents.permute(0, 2, 4, 1, 3, 5)
        return latents.reshape(batch_size, (height // 2) * (width // 2), num_channels * 4)

    @staticmethod
    def _unpack_latents(
        latents: torch.Tensor, height: int, width: int, vae_scale_factor: int
    ) -> torch.Tensor:
        batch_size, _, channels = latents.shape
        height = 2 * (int(height) // (vae_scale_factor * 2))
        width = 2 * (int(width) // (vae_scale_factor * 2))
        latents = latents.view(batch_size, height // 2, width // 2, channels // 4, 2, 2)
        latents = latents.permute(0, 3, 1, 4, 2, 5)
        return latents.reshape(batch_size, channels // 4, height, width)

    def _encode_image(self, image: torch.Tensor) -> torch.Tensor:
        latents = self.vae.encode(image).latent_dist.mode()
        return (latents - self.vae.config.shift_factor) * self.vae.config.scaling_factor

    @torch.no_grad()
    def __call__(
        self,
        image: PipelineImageInput,
        num_inference_steps: int = 28,
        guidance_scale: float = 3.5,
        generator: Optional[torch.Generator] = None,
        return_fields: bool = False,
        cache_condition: bool = True,
    ) -> FluxPipelineOutput:
        if image is None:
            raise ValueError("An input image is required.")
        if self.pollution_net is None or not hasattr(
            self.transformer, "pollution_processor_bank"
        ):
            raise RuntimeError(
                "Field predictor and Pollution-Aware Updater must be loaded before inference."
            )

        device = self._execution_device
        dtype = self.transformer.dtype
        multiple_of = self.vae_scale_factor * 2

        img = image[0] if isinstance(image, list) else image
        original_height, original_width = self.image_processor.get_default_height_width(
            img
        )
        height = max(multiple_of, original_height // multiple_of * multiple_of)
        width = max(multiple_of, original_width // multiple_of * multiple_of)

        processed = self.image_processor.resize(image, height, width)
        processed = self.image_processor.preprocess(processed, height, width)
        batch_size = processed.shape[0]

        grid_shape = (height // multiple_of, width // multiple_of)
        pollution_input = processed.to(device=device, dtype=dtype) * 0.5 + 0.5
        light_map, pollution_map, condition_tokens = self.pollution_net(
            pollution_input, grid_shape
        )

        bank = self.transformer.pollution_processor_bank
        pollution_prior = bank.pollution_map_to_tokens(pollution_map, grid_shape)

        num_channels = self.transformer.config.in_channels // 4
        latent_h = 2 * (height // multiple_of)
        latent_w = 2 * (width // multiple_of)

        image_latents = self._encode_image(processed.to(device=device, dtype=dtype))
        image_latents = self._pack_latents(
            image_latents, batch_size, num_channels, latent_h, latent_w
        )
        image_ids = self._prepare_latent_image_ids(
            latent_h // 2, latent_w // 2, device, dtype
        )
        image_ids[..., 0] = 1

        latent_ids = self._prepare_latent_image_ids(
            latent_h // 2, latent_w // 2, device, dtype
        )
        all_ids = torch.cat([latent_ids, image_ids], dim=0)

        latents = randn_tensor(
            (batch_size, num_channels, latent_h, latent_w),
            generator=generator,
            device=device,
            dtype=dtype,
        )
        latents = self._pack_latents(latents, batch_size, num_channels, latent_h, latent_w)

        sigmas = np.linspace(1.0, 1.0 / num_inference_steps, num_inference_steps)
        mu = _calculate_shift(
            latents.shape[1],
            self.scheduler.config.get("base_image_seq_len", 256),
            self.scheduler.config.get("max_image_seq_len", 4096),
            self.scheduler.config.get("base_shift", 0.5),
            self.scheduler.config.get("max_shift", 1.15),
        )
        self.scheduler.set_timesteps(sigmas=sigmas, device=device, mu=mu)
        timesteps = self.scheduler.timesteps
        self.scheduler.set_begin_index(0)

        guidance = (
            torch.full((batch_size,), guidance_scale, device=device, dtype=torch.float32)
            if self.transformer.config.guidance_embeds
            else None
        )
        condition_cache = {} if cache_condition else None

        with self.progress_bar(total=len(timesteps)) as progress_bar:
            for t in timesteps:
                latent_input = torch.cat([latents, image_latents], dim=1)
                timestep = t.expand(batch_size).to(latents.dtype)
                step_kwargs = {
                    "condition_tokens": condition_tokens,
                    "condition_target_len": latents.shape[1],
                    "pollution_prior": pollution_prior,
                    "source_grid_shape": grid_shape,
                }
                noise_pred = self.transformer(
                    hidden_states=latent_input,
                    timestep=timestep / 1000,
                    guidance=guidance,
                    img_ids=all_ids,
                    joint_attention_kwargs=step_kwargs,
                    condition_cache=condition_cache,
                    return_dict=False,
                )[0]
                noise_pred = noise_pred[:, : latents.size(1)]
                latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
                progress_bar.update()

        latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)
        latents = latents / self.vae.config.scaling_factor + self.vae.config.shift_factor
        decoded = self.vae.decode(latents, return_dict=False)[0]
        images = self.image_processor.postprocess(decoded, output_type="pil")
        images = [out.resize((original_width, original_height)) for out in images]

        output = FluxPipelineOutput(images=images)
        if return_fields:
            output.light_map = (
                F.interpolate(
                    light_map.float(),
                    size=(original_height, original_width),
                    mode="bilinear",
                    align_corners=False,
                )
                .detach()
                .cpu()
            )
            output.pollution_map = (
                F.interpolate(
                    pollution_map.float(),
                    size=(original_height, original_width),
                    mode="bilinear",
                    align_corners=False,
                )
                .detach()
                .cpu()
            )
        return output
