"""
RS-InternVL: multi-sensor InternVL3-1B with modality-specific S1/S2 ViT branches.

Re-implementation of the architecture in BigEarthNet.txt (arXiv:2603.29630, Section 4.2):

- Base: InternVL3-1B (RGB vision encoder + Qwen2.5 LLM).
- S1 branch: BigEarthNet-pretrained S1 ViT (frozen) + linear projection (trainable).
- S2 branch: BigEarthNet-pretrained S2 ViT (frozen) + linear projection (trainable).
- Token fusion: [S1 tokens] + [S2 tokens] + [RGB + text tokens] -> LLM.
- LoRA on the LLM only; all three ViTs are frozen.

S2 input is restricted to the 10 m + 20 m bands (60 m bands B01, B09 dropped).

The two BigEarthNet ViTs are loaded from a local directory containing
``model.safetensors`` or from a Hugging Face repo id. Defaults can be overridden
with the ``S1_VIT_PATH`` / ``S2_VIT_PATH`` environment variables.
"""

from __future__ import annotations

import os
from collections import defaultdict, deque
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_S1_VIT = "BIFOLD-BigEarthNetv2-0/vit_base_patch8_224-s1-v0.2.0"
DEFAULT_S2_VIT = "BIFOLD-BigEarthNetv2-0/vit_base_patch8_224-s2-v0.2.0"
DEFAULT_BASE_MODEL = "OpenGVLab/InternVL3-1B-hf"
LLM_LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

SENTINEL2_10M_BANDS = ("B02", "B03", "B04", "B08")
SENTINEL2_20M_BANDS = ("B05", "B06", "B07", "B8A", "B11", "B12")
SENTINEL2_10M_20M_BANDS = SENTINEL2_10M_BANDS + SENTINEL2_20M_BANDS

VIT_BASE_HIDDEN_SIZE = 768
INTERNVL3_LLM_HIDDEN_SIZE = 896
INTERNVL3_IMAGE_TOKEN_ID = 151667
VIT_INPUT_SIZE = 120  # BigEarthNet native patch size; ViTs were pretrained at this resolution

S2_VIT_INPUT_CHANNELS = 10  # 10m + 20m bands only (B01, B09 excluded by the pretrained ViT)
S1_VIT_INPUT_CHANNELS = 2   # VV, VH


def prepare_s2_10m_20m_tensor(
    s2_rgb: torch.Tensor,
    s2_extra: torch.Tensor,
) -> torch.Tensor:
    """Assemble the 10-channel S2 tensor (10 m + 20 m bands) for the S2 ViT.

    Output channel order is ``SENTINEL2_10M_20M_BANDS``:
    B02, B03, B04, B08, B05, B06, B07, B8A, B11, B12. The 60 m bands (B01, B09)
    are not used by the pretrained S2 ViT and are dropped.

    Parameters
    ----------
    s2_rgb : (3, H, W) or (B, 3, H, W)
        B04, B03, B02 (the data loader's ``s2_rgb`` order).
    s2_extra : (C, H, W) or (B, C, H, W)
        9 bands (``s2_bands="all"``: B01, B05, B06, B07, B08, B8A, B09, B11, B12)
        or 7 bands (``s2_bands="rs"``: the same without B01/B09).
    """
    band_to_rgb_idx = {"B04": 0, "B03": 1, "B02": 2}
    s2_extra_bands_9 = ("B01", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12")
    s2_extra_bands_7 = ("B05", "B06", "B07", "B08", "B8A", "B11", "B12")

    if s2_extra.shape[-3] == 9:
        band_to_extra_idx = {band: i for i, band in enumerate(s2_extra_bands_9)}
    elif s2_extra.shape[-3] == 7:
        band_to_extra_idx = {band: i for i, band in enumerate(s2_extra_bands_7)}
    else:
        raise ValueError(f"s2_extra must have 7 or 9 channels, got {s2_extra.shape[-3]}")

    kept_bands = SENTINEL2_10M_20M_BANDS  # 10 bands, no B01/B09
    single = s2_rgb.dim() == 3
    if single:
        s2_rgb = s2_rgb.unsqueeze(0)
        s2_extra = s2_extra.unsqueeze(0)
    batch, _, h, w = s2_rgb.shape
    out = torch.zeros(batch, len(kept_bands), h, w, dtype=s2_rgb.dtype, device=s2_rgb.device)

    for i, band in enumerate(kept_bands):
        if band in band_to_rgb_idx:
            out[:, i] = s2_rgb[:, band_to_rgb_idx[band]]
        elif band in band_to_extra_idx:
            out[:, i] = s2_extra[:, band_to_extra_idx[band]]
        else:
            raise ValueError(f"Band {band} not found in s2_rgb or s2_extra")
    return out[0] if single else out


def resize_for_vit(tensor: torch.Tensor, target_size: int = VIT_INPUT_SIZE) -> torch.Tensor:
    """Resize (B, C, H, W) tensor to (B, C, target_size, target_size) via bilinear."""
    if tensor.shape[-1] == target_size and tensor.shape[-2] == target_size:
        return tensor
    return F.interpolate(tensor, size=(target_size, target_size), mode="bilinear", align_corners=False)


def _resolve_vit_weights(vit_path: str) -> str:
    """Return a local ``model.safetensors`` path for a ViT directory, file or HF repo id."""
    if os.path.isdir(vit_path):
        path = os.path.join(vit_path, "model.safetensors")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"No model.safetensors found at {path}")
        return path
    if os.path.isfile(vit_path):
        return vit_path
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=vit_path, filename="model.safetensors")


def load_bigearthnet_vit(vit_path: str, channels: int, image_size: int = VIT_INPUT_SIZE) -> nn.Module:
    """Load a BigEarthNet-pretrained ViT (timm ``vit_base_patch8_224`` variant).

    The weights are published in configilm format, not as a standard Hugging Face
    model, so we build a timm ViT with the right input channels and image size and
    load the safetensors weights into it.
    """
    from safetensors.torch import load_file

    try:
        import timm
    except ImportError as exc:
        raise ImportError("timm is required to load the BigEarthNet ViTs: pip install timm") from exc

    vit = timm.create_model(
        "vit_base_patch8_224",
        pretrained=False,
        in_chans=channels,
        img_size=image_size,
        num_classes=0,
    )
    vit.head = nn.Identity()

    state_dict = load_file(_resolve_vit_weights(vit_path), device="cpu")

    new_state_dict = {}
    for key, value in state_dict.items():
        new_key = key
        if new_key.startswith("model."):
            new_key = new_key[len("model."):]
        if new_key.startswith("vision_encoder."):
            new_key = new_key[len("vision_encoder."):]
        if new_key.startswith("encoder."):
            new_key = new_key[len("encoder."):]
        if "patch_embed.proj.weight" in new_key and value.shape[1] != channels:
            continue
        if new_key.startswith("head.") or "fusion" in new_key:
            continue
        new_state_dict[new_key] = value

    missing, unexpected = vit.load_state_dict(new_state_dict, strict=False)
    if missing:
        print(f"[warn] BigEarthNet ViT missing keys: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    if unexpected:
        print(f"[info] BigEarthNet ViT skipped keys: {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")

    return vit


class RSInternVL(nn.Module):
    """Multi-sensor VLM: InternVL3-1B backbone with S1/S2 ViT branches.

    Architecture (RS-InternVL, BigEarthNet.txt paper Section 4.2):
        RGB image  -> InternVL3's InternVisionModel -> projector -> RGB tokens
        S1 tensor  -> BigEarthNet S1 ViT (frozen)   -> S1 projection -> S1 tokens
        S2 tensor  -> BigEarthNet S2 ViT (frozen)   -> S2 projection -> S2 tokens
        Text       -> Qwen2.5 embeddings            -> text tokens

    Token fusion: [S1 tokens] + [S2 tokens] + [RGB+text tokens] -> Qwen2.5 LLM -> logits

    All three ViTs are frozen. Only the two projection layers and LoRA adapters
    on the LLM are trainable.
    """

    def __init__(
        self,
        internvl_model: nn.Module,
        s1_vit: nn.Module,
        s2_vit: nn.Module,
        vit_hidden_size: int = VIT_BASE_HIDDEN_SIZE,
        llm_hidden_size: int = INTERNVL3_LLM_HIDDEN_SIZE,
        image_token_id: int = INTERNVL3_IMAGE_TOKEN_ID,
        s2_vit_input_channels: int = S2_VIT_INPUT_CHANNELS,
    ):
        super().__init__()
        self.internvl = internvl_model
        self.s1_vit = s1_vit
        self.s2_vit = s2_vit
        self.image_token_id = image_token_id
        self.s2_vit_input_channels = s2_vit_input_channels
        self.sensor_scale = 1.0

        for vit in (self.s1_vit, self.s2_vit):
            if hasattr(vit, "reset_classifier"):
                vit.reset_classifier(0)
            elif hasattr(vit, "head"):
                vit.head = nn.Identity()

        self.s1_projection = nn.Linear(vit_hidden_size, llm_hidden_size)
        self.s2_projection = nn.Linear(vit_hidden_size, llm_hidden_size)

        self._freeze_vits()

    def _freeze_vits(self) -> None:
        """Freeze all vision encoders, projector, LLM, and LM head.

        Per RS-InternVL paper: only the modality-specific projections and LoRA
        adapters (applied later) should be trainable. The entire LLM is frozen
        here before LoRA wraps it, so that LoRA adds the only trainable params
        on the LLM.
        """
        for name, module in [
            ("vision_tower", self.internvl.model.vision_tower),
            ("s1_vit", self.s1_vit),
            ("s2_vit", self.s2_vit),
        ]:
            for param in module.parameters():
                param.requires_grad = False

        for param in self.internvl.model.multi_modal_projector.parameters():
            param.requires_grad = False
        for param in self.internvl.lm_head.parameters():
            param.requires_grad = False
        for param in self.internvl.model.language_model.parameters():
            param.requires_grad = False

    def _get_rgb_tokens(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Run RGB through InternVL3's vision encoder + projector -> (B, 256, llm_hidden)."""
        return self.internvl.model.get_image_features(
            pixel_values=pixel_values,
            vision_feature_layer=-1,
            vision_feature_select_strategy="default",
        ).pooler_output

    def _get_vit_tokens(
        self, vit: nn.Module, projection: nn.Linear, tensor: torch.Tensor
    ) -> torch.Tensor:
        """Run a multi-spectral tensor through a frozen ViT + trainable projection.

        tensor: (B, C, H, W) — already resized to ViT input size and normalized.
        Returns: (B, num_patches, llm_hidden_size).
        """
        target_dtype = next(projection.parameters()).dtype
        tensor = tensor.to(dtype=target_dtype)

        if hasattr(vit, "forward_features"):
            features = vit.forward_features(tensor)
        else:
            outputs = vit(tensor)
            if hasattr(outputs, "last_hidden_state"):
                features = outputs.last_hidden_state
            elif isinstance(outputs, torch.Tensor):
                features = outputs
            else:
                features = outputs[0]

        if features.dim() == 4:
            B, H, W, C = features.shape
            features = features.reshape(B, H * W, C)

        if features.dim() == 2:
            features = features.unsqueeze(1)

        if features.dim() == 3 and features.shape[1] > 1:
            if hasattr(vit, "cls_token") or (hasattr(vit, "embeddings") and hasattr(vit.embeddings, "cls_token")):
                features = features[:, 1:, :]

        projected = projection(features)
        return projected

    def _embed_prompt(
        self,
        input_ids: torch.LongTensor | None,
        inputs_embeds: torch.Tensor | None,
        pixel_values: torch.Tensor | None,
    ) -> torch.Tensor:
        """Text embeddings with the RGB tokens scattered into the ``<image>`` placeholder."""
        if input_ids is not None and inputs_embeds is None:
            inputs_embeds = self.internvl.model.get_input_embeddings()(input_ids)
        if pixel_values is not None:
            rgb_tokens = self._get_rgb_tokens(pixel_values).to(inputs_embeds.device, inputs_embeds.dtype)
            special_image_mask = self.internvl.model.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=rgb_tokens
            )
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, rgb_tokens)
        return inputs_embeds

    def _sensor_tokens(
        self,
        s1_tensor: torch.Tensor | None,
        s2_tensor: torch.Tensor | None,
        like: torch.Tensor,
    ) -> torch.Tensor | None:
        """Concatenated [S1 tokens, S2 tokens] (B, N, llm_hidden), or None without sensor input."""
        parts = []
        if s1_tensor is not None:
            parts.append(self._get_vit_tokens(self.s1_vit, self.s1_projection, s1_tensor))
        if s2_tensor is not None:
            parts.append(self._get_vit_tokens(self.s2_vit, self.s2_projection, s2_tensor))
        if not parts:
            return None
        tokens = torch.cat(parts, dim=1).to(like.device, like.dtype)
        if self.sensor_scale != 1.0:
            if not getattr(self, "_sensor_scale_printed", False):
                self._sensor_scale_printed = True
                print(f"[rs_internvl] applying sensor_scale={self.sensor_scale} to S1/S2 tokens", flush=True)
            tokens = tokens * self.sensor_scale
        return tokens

    @staticmethod
    def _prepend(
        sensor_tokens: torch.Tensor,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        labels: torch.Tensor | None = None,
    ):
        """Prepend the sensor tokens; extend the attention mask (ones) and labels (-100)."""
        if inputs_embeds.dim() == 2:
            inputs_embeds = inputs_embeds.unsqueeze(0)
        if sensor_tokens.dim() == 2:
            sensor_tokens = sensor_tokens.unsqueeze(0)
        inputs_embeds = torch.cat([sensor_tokens, inputs_embeds], dim=1)
        extra_len = sensor_tokens.shape[1]
        if attention_mask is not None:
            if attention_mask.dim() == 1:
                attention_mask = attention_mask.unsqueeze(0)
            extra_mask = torch.ones(
                attention_mask.shape[0], extra_len, device=attention_mask.device, dtype=attention_mask.dtype,
            )
            attention_mask = torch.cat([extra_mask, attention_mask], dim=1)
        if labels is not None:
            if labels.dim() == 1:
                labels = labels.unsqueeze(0)
            extra_labels = torch.full(
                (labels.shape[0], extra_len), -100, device=labels.device, dtype=labels.dtype,
            )
            labels = torch.cat([extra_labels, labels], dim=1)
        return inputs_embeds, attention_mask, labels

    def _forward_backbone(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        s1_tensor: torch.Tensor | None = None,
        s2_tensor: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ):
        """Run the full pipeline up to (not including) the LM head.

        Returns a SimpleNamespace with ``last_hidden_state`` (text positions only),
        which is what TRL's chunked cross-entropy path expects from ``base_model``.
        """
        inputs_embeds = self._embed_prompt(input_ids, inputs_embeds, pixel_values)
        sensor_tokens = self._sensor_tokens(s1_tensor, s2_tensor, like=inputs_embeds)
        extra_len = 0
        if sensor_tokens is not None:
            inputs_embeds, attention_mask, _ = self._prepend(sensor_tokens, inputs_embeds, attention_mask)
            extra_len = sensor_tokens.shape[1]

        outputs = self.internvl.model.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        return SimpleNamespace(
            last_hidden_state=hidden_states[:, extra_len:, :],
            past_key_values=getattr(outputs, "past_key_values", None),
            hidden_states=getattr(outputs, "hidden_states", None),
            attentions=getattr(outputs, "attentions", None),
        )

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        s1_tensor: torch.Tensor | None = None,
        s2_tensor: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        num_items_in_batch: torch.Tensor | int | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Forward pass with multi-sensor token fusion.

        Parameters
        ----------
        input_ids : (B, seq_len)
            Text token IDs with ``<image>`` placeholders for the RGB image.
        pixel_values : (B, 3, 448, 448)
            RGB image tensor from the InternVL3 processor.
        s1_tensor : (B, 2, 120, 120)
            S1 SAR tensor (VV, VH), normalized.
        s2_tensor : (B, 10, 120, 120)
            S2 10 m + 20 m bands, normalized (see ``prepare_s2_10m_20m_tensor``).
        labels : (B, seq_len)
            Target token IDs (-100 = ignored). The sensor-prefix positions are
            padded with -100 internally so labels stay aligned with the logits.
        num_items_in_batch : int or Tensor, optional
            Number of non-masked label tokens in the whole gradient-accumulation
            window (passed by the Trainer). If given, the loss is ``sum / num_items``
            so accumulated gradients equal the global token mean; otherwise the
            per-batch mean is returned.

        Returns
        -------
        dict with ``loss`` and ``logits``. ``logits`` cover the text positions only
        (sensor-prefix logits are stripped), so they align 1:1 with ``labels``.
        """
        inputs_embeds = self._embed_prompt(input_ids, inputs_embeds, pixel_values)
        sensor_tokens = self._sensor_tokens(s1_tensor, s2_tensor, like=inputs_embeds)
        extra_len = 0
        if sensor_tokens is not None:
            inputs_embeds, attention_mask, labels = self._prepend(
                sensor_tokens, inputs_embeds, attention_mask, labels
            )
            extra_len = sensor_tokens.shape[1]

        outputs = self.internvl.model.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        logits = self.internvl.lm_head(hidden_states)

        loss = None
        if labels is not None:
            # Causal-LM loss with next-token shift, computed in float32.
            shift_logits = logits[..., :-1, :].float().reshape(-1, logits.size(-1))
            shift_labels = labels[..., 1:].reshape(-1)
            if num_items_in_batch is not None:
                loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100,
                                       reduction="sum") / num_items_in_batch
            else:
                loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"RSInternVL.forward produced a non-finite loss ({loss.item():.6f}); "
                    "failing fast instead of propagating NaN gradients."
                )

        return {"loss": loss, "logits": logits[:, extra_len:, :]}

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.LongTensor,
        pixel_values: torch.Tensor | None = None,
        s1_tensor: torch.Tensor | None = None,
        s2_tensor: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 128,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        **kwargs: Any,
    ) -> torch.LongTensor:
        """Greedy (or nucleus) decoding; returns the generated token IDs without the prompt.

        The vision-conditioned prefix (RGB tokens in the ``<image>`` placeholder plus
        the prepended S1/S2 tokens) is built once and kept for every decoding step.
        There is no KV cache: simple and correct, and fast enough for evaluation.

        ``repetition_penalty`` (>1) and ``no_repeat_ngram_size`` (>0) optionally
        suppress degenerate repetition on long outputs. ``do_sample`` with
        ``temperature``/``top_p`` switches to nucleus sampling. All are off by default.
        """
        batch_size = input_ids.shape[0]
        device = input_ids.device
        eos_token_id = self.internvl.config.text_config.eos_token_id

        prefix_embeds = self._embed_prompt(input_ids, None, pixel_values)
        attn_mask = attention_mask
        if attn_mask is not None and attn_mask.dim() == 1:
            attn_mask = attn_mask.unsqueeze(0)
        sensor_tokens = self._sensor_tokens(s1_tensor, s2_tensor, like=prefix_embeds)
        if sensor_tokens is not None:
            prefix_embeds, attn_mask, _ = self._prepend(sensor_tokens, prefix_embeds, attn_mask)

        gen_embeds_list: list[torch.Tensor] = []
        generated_ids: list[torch.Tensor] = []

        for _step in range(max_new_tokens):
            cur_embeds = torch.cat([prefix_embeds] + gen_embeds_list, dim=1) if gen_embeds_list else prefix_embeds
            out = self.forward(inputs_embeds=cur_embeds, attention_mask=attn_mask)
            scores = out["logits"][:, -1, :].float()

            if generated_ids:
                gen = torch.cat(generated_ids, dim=1)  # (B, T) generated so far
                for i in range(batch_size):
                    prev = gen[i]
                    # no_repeat_ngram (HF-style): block tokens that would repeat an n-gram.
                    if no_repeat_ngram_size > 0 and prev.numel() >= no_repeat_ngram_size:
                        forbid: dict = defaultdict(set)
                        for s in range(prev.numel() - no_repeat_ngram_size + 1):
                            ng = prev[s:s + no_repeat_ngram_size].tolist()
                            forbid[tuple(ng[:-1])].add(ng[-1])
                        prefix = tuple(prev[-(no_repeat_ngram_size - 1):].tolist())
                        blocked = forbid.get(prefix)
                        if blocked:
                            scores[i, list(blocked)] = float("-inf")
                    # Repetition penalty (CTRL / HF algorithm).
                    if repetition_penalty != 1.0:
                        for t in torch.unique(prev).tolist():
                            score = scores[i, t]
                            scores[i, t] = score / repetition_penalty if score > 0 else score * repetition_penalty

            if do_sample:
                probs = torch.softmax(scores / max(temperature, 1e-6), dim=-1)
                if top_p < 1.0:
                    sorted_p, sorted_idx = probs.sort(descending=True, dim=-1)
                    cum = sorted_p.cumsum(dim=-1)
                    sorted_p[cum - sorted_p >= top_p] = 0.0
                    sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-9)
                    probs = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_p)
                next_token = probs.view(batch_size, -1).multinomial(1).view(-1, 1)
            else:
                next_token = scores.argmax(dim=-1, keepdim=True)
            generated_ids.append(next_token)

            gen_embeds_list.append(self.internvl.model.get_input_embeddings()(next_token))
            if attn_mask is not None:
                attn_mask = torch.cat(
                    [attn_mask, torch.ones(batch_size, 1, device=device, dtype=attn_mask.dtype)], dim=1
                )

            if (next_token == eos_token_id).all():
                break

        if not generated_ids:
            return torch.empty(batch_size, 0, dtype=torch.long, device=device)
        return torch.cat(generated_ids, dim=1)

    def print_trainable_parameters(self) -> None:
        """Print trainable vs total parameter count (PEFT-compatible interface)."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"trainable params: {trainable:,} || all params: {total:,} || trainable%: {100 * trainable / total:.4f}")

    def prepare_inputs_for_generation(self, *args, **kwargs):
        """Delegate to InternVL3's prepare_inputs_for_generation (PEFT requires this)."""
        return self.internvl.prepare_inputs_for_generation(*args, **kwargs)

    @property
    def config(self):
        """Expose InternVL3's config (PEFT/GenerationMixin may access this)."""
        return self.internvl.config

    @property
    def generation_config(self):
        return self.internvl.generation_config

    @generation_config.setter
    def generation_config(self, value):
        self.internvl.generation_config = value

    @property
    def device(self):
        return self.internvl.device

    base_model_prefix = "internvl"

    @property
    def base_model(self):
        """Compat: TRL SFTTrainer's _chunked_ce_forward calls self.base_model(**inputs)
        and expects outputs.last_hidden_state. Return a callable wrapper that runs
        our backbone (S1/S2 fusion + LLM) without the LM head."""
        rs_self = self

        class _BackboneCallable:
            def __call__(self, **inputs):
                return rs_self._forward_backbone(**inputs)

        return _BackboneCallable()

    def get_input_embeddings(self):
        return self.internvl.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.internvl.model.language_model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.internvl.lm_head

    def gradient_checkpointing_enable(self, **kwargs):
        self.internvl.gradient_checkpointing_enable(**kwargs)

    def enable_input_require_grads(self):
        """Enable input gradients for training (required by TRL SFTTrainer)."""
        self.internvl.enable_input_require_grads()

    def add_model_tags(self, tags):
        """No-op; TRL's SFTTrainer calls this on the model."""

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str = DEFAULT_BASE_MODEL,
        s1_vit_path: str | None = None,
        s2_vit_path: str | None = None,
        lora_rank: int = 8,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        torch_dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        **kwargs: Any,
    ) -> "RSInternVL":
        """Load InternVL3 + the two BigEarthNet ViTs and wrap the result with PEFT LoRA.

        LoRA (paper defaults r=8, alpha=32, dropout=0.1) is applied to the LLM
        projections only; the S1/S2 projections are trained in full and saved
        through ``modules_to_save``. All three ViTs and the RGB projector stay frozen.
        ``s1_vit_path`` / ``s2_vit_path`` default to ``$S1_VIT_PATH`` / ``$S2_VIT_PATH``,
        then to the public BIFOLD checkpoints on the Hugging Face Hub.
        """
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForImageTextToText

        s1_vit_path = s1_vit_path or os.environ.get("S1_VIT_PATH") or DEFAULT_S1_VIT
        s2_vit_path = s2_vit_path or os.environ.get("S2_VIT_PATH") or DEFAULT_S2_VIT

        internvl = AutoModelForImageTextToText.from_pretrained(
            model_name_or_path,
            torch_dtype=torch_dtype or torch.float32,
            device_map=None,
            trust_remote_code=True,
        )
        internvl.config.use_cache = False

        s1_vit = load_bigearthnet_vit(s1_vit_path, channels=S1_VIT_INPUT_CHANNELS)
        s2_vit = load_bigearthnet_vit(s2_vit_path, channels=S2_VIT_INPUT_CHANNELS)

        model = cls(internvl, s1_vit, s2_vit, **kwargs)

        lora_config = LoraConfig(
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            r=lora_rank,
            bias="none",
            target_modules=LLM_LORA_TARGET_MODULES,
            task_type="CAUSAL_LM",
            modules_to_save=["s1_projection", "s2_projection"],
        )
        model = get_peft_model(model, lora_config)

        # The target-module names also match layers inside the ViTs; keep those frozen.
        for name, param in model.named_parameters():
            if "lora_" in name and any(v in name for v in ("vision_tower", "s1_vit", "s2_vit")):
                param.requires_grad = False

        if device is not None:
            model.to(device)
        return model


class SensorDataCollator:
    """Wraps TRL's SFT collator to pass S1/S2 tensors through to RSInternVL.

    TRL's SFTTrainer creates its own collator that processes messages + images
    into input_ids, pixel_values, etc. This wrapper intercepts the batch,
    extracts s1_tensor/s2_tensor from each record, lets the base collator
    handle the rest, then stacks the sensor tensors and adds them to the output.

    It also keeps a short history of the last few batches (dataset indices +
    answer previews) in ``recent_batches`` so a NaN-gradient skip can identify
    which records are pathological. The buffer is shared at the class level so
    it is found regardless of instance wiring.
    """

    recent_batches = deque(maxlen=3)

    def __init__(self, base_collator):
        self.base_collator = base_collator
        self.recent_batches = SensorDataCollator.recent_batches
        self.current_batch = None

    def __call__(self, features: list[dict]) -> dict:
        s1_tensors = []
        s2_tensors = []
        idxs: list = []
        previews: list = []
        for f in features:
            if "s1_tensor" in f:
                s1_tensors.append(f.pop("s1_tensor"))
            if "s2_tensor" in f:
                s2_tensors.append(f.pop("s2_tensor"))
            if "_record_idx" in f:
                idxs.append(f.pop("_record_idx"))
            msgs = f.get("messages")
            if isinstance(msgs, list) and msgs and isinstance(msgs[-1], dict):
                previews.append(str(msgs[-1].get("content", ""))[:80].replace("\n", " "))
            else:
                previews.append("?")

        # HF set_transform can deliver either per-sample dicts (scalar _record_idx)
        # or a single batched dict whose values are lists. Normalize both so
        # recent_batches always carries one index + one preview per sample.
        def _flatten(v):
            out = []
            for x in v:
                if isinstance(x, (list, tuple)):
                    out.extend(x)
                else:
                    out.append(x)
            return out

        flat_idxs = _flatten([p for p in idxs])
        flat_previews = _flatten([p for p in previews])
        self.recent_batches.append({"idxs": flat_idxs, "answers": flat_previews})
        # Deterministic per-batch attribution: the CURRENT batch's indices +
        # answer previews, read by NaNResilientSFTTrainer._clip_grad_norm when
        # a NaN gradient is found. Unlike the 3-batch window, this points at
        # exactly the batch being collated when the failure is attributed.
        self.current_batch = {"idxs": flat_idxs, "answers": flat_previews}

        batch = self.base_collator(features)

        if s1_tensors:
            batch["s1_tensor"] = torch.stack(s1_tensors)
        if s2_tensors:
            batch["s2_tensor"] = torch.stack(s2_tensors)

        return batch
