"""
Unit tests for RSInternVL: multi-sensor InternVL3-1B with S1/S2 ViT branches.

Tests:
1. All three ViTs are frozen (requires_grad=False on all params).
2. S1/S2 projection layers are trainable (requires_grad=True).
3. Forward pass produces correct output shape (B, seq_len, vocab_size).

Uses small mock modules, so no pretrained weights are downloaded (CPU only).
Run: python tests/test_rs_internvl.py   (or: pytest tests)
"""

from __future__ import annotations

import sys
import os

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from rs_internvl import RSInternVL, prepare_s2_10m_20m_tensor  # noqa: E402

MOCK_VIT_HIDDEN = 768
MOCK_LLM_HIDDEN = 896
MOCK_VOCAB_SIZE = 1000
MOCK_IMAGE_TOKEN_ID = 999
MOCK_VIT_INPUT_SIZE = 120
MOCK_VIT_NUM_PATCHES = (MOCK_VIT_INPUT_SIZE // 8) ** 2  # 225 for patch8 at 120px
MOCK_RGB_SEQ_LEN = 256  # after pixel shuffle downsample
MOCK_BATCH = 2
MOCK_TEXT_SEQ_LEN = 32


class MockVisionTower(nn.Module):
    """Mock InternVisionModel: (B, 3, 448, 448) -> (B, 1025, 1024)."""

    def __init__(self, hidden_size: int = 1024, num_patches: int = 1024):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_patches = num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.proj = nn.Linear(3, hidden_size)
        self.embeddings = nn.Module()
        self.embeddings.cls_token = self.cls_token

    def forward(self, pixel_values: torch.Tensor, **kwargs):
        b = pixel_values.shape[0]
        patches = self.proj(pixel_values.permute(0, 2, 3, 1).reshape(b, -1, 3))
        patches = patches[:, :self.num_patches, :]
        cls = self.cls_token.expand(b, -1, -1)
        last_hidden_state = torch.cat([cls, patches], dim=1)
        from collections import namedtuple
        Output = namedtuple("VisionOutput", ["last_hidden_state"])
        return Output(last_hidden_state=last_hidden_state)


class MockProjector(nn.Module):
    """Mock InternVLMultiModalProjector: (B, seq, vit_hidden*4) -> (B, seq, llm_hidden)."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.norm = nn.LayerNorm(in_features)
        self.fc1 = nn.Linear(in_features, out_features)
        self.fc2 = nn.Linear(out_features, out_features)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(self.norm(x))))


class MockLLM(nn.Module):
    """Mock Qwen2Model: (B, seq, hidden) -> (B, seq, hidden)."""

    def __init__(self, hidden_size: int, vocab_size: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.linear = nn.Linear(hidden_size, hidden_size)

    def get_input_embeddings(self):
        return self.embed_tokens

    def forward(self, inputs_embeds=None, attention_mask=None, **kwargs):
        from collections import namedtuple
        Output = namedtuple("LLMOutput", ["last_hidden_state"])
        return Output(last_hidden_state=self.linear(inputs_embeds))


class MockLMHead(nn.Module):
    def __init__(self, hidden_size: int, vocab_size: int):
        super().__init__()
        self.linear = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, x):
        return self.linear(x)


class MockInternVLModel(nn.Module):
    """Mock InternVLModel with the same interface as the real one."""

    def __init__(self):
        super().__init__()
        self.vision_tower = MockVisionTower(hidden_size=1024, num_patches=1024)
        self.multi_modal_projector = MockProjector(1024 * 4, MOCK_LLM_HIDDEN)
        self.language_model = MockLLM(MOCK_LLM_HIDDEN, MOCK_VOCAB_SIZE)
        self.config_image_token_id = MOCK_IMAGE_TOKEN_ID
        self.downsample_ratio = 0.5

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def get_image_features(self, pixel_values, vision_feature_layer=-1,
                           vision_feature_select_strategy="default", **kwargs):
        vision_out = self.vision_tower(pixel_values)
        features = vision_out.last_hidden_state[:, 1:, :]  # drop CLS
        b = features.shape[0]
        feat_size = int(features.shape[1] ** 0.5)
        features = features.reshape(b, feat_size, feat_size, -1)  # (B, 32, 32, C)
        scale = self.downsample_ratio
        h, w, c = feat_size, feat_size, features.shape[-1]
        features = features.view(b, w, int(h * scale), int(c / scale))
        features = features.permute(0, 2, 1, 3).contiguous()
        features = features.view(b, int(h * scale), int(w * scale), int(c / (scale ** 2)))
        features = features.permute(0, 2, 1, 3).contiguous()
        features = features.reshape(b, -1, features.shape[-1])
        features = self.multi_modal_projector(features)
        from collections import namedtuple
        Output = namedtuple("ImageOutput", ["pooler_output"])
        return Output(pooler_output=features)

    def get_placeholder_mask(self, input_ids, inputs_embeds, image_features):
        mask = (input_ids == self.config_image_token_id).unsqueeze(-1)
        return mask.to(inputs_embeds.device)


class MockInternVL(nn.Module):
    """Mock InternVLForConditionalGeneration."""

    def __init__(self):
        super().__init__()
        self.model = MockInternVLModel()
        self.lm_head = MockLMHead(MOCK_LLM_HIDDEN, MOCK_VOCAB_SIZE)


class MockViT(nn.Module):
    """Mock BigEarthNet ViT: (B, C, 224, 224) -> (B, 785, 768)."""

    def __init__(self, hidden_size: int = MOCK_VIT_HIDDEN, num_patches: int = MOCK_VIT_NUM_PATCHES,
                 input_channels: int = 3):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_patches = num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.proj = nn.Linear(input_channels, hidden_size)
        self.head = nn.Linear(hidden_size, 10)  # classification head (will be removed)
        self.embeddings = nn.Module()
        self.embeddings.cls_token = self.cls_token

    def forward(self, x, **kwargs):
        b = x.shape[0]
        c = x.shape[1]
        patches = self.proj(x.permute(0, 2, 3, 1).reshape(b, -1, c)[:, :self.num_patches, :])
        cls = self.cls_token.expand(b, -1, -1)
        last_hidden_state = torch.cat([cls, patches], dim=1)
        from collections import namedtuple
        Output = namedtuple("ViTOutput", ["last_hidden_state"])
        return Output(last_hidden_state=last_hidden_state)


def build_mock_rs_internvl() -> RSInternVL:
    """Build an RSInternVL with small mock components for testing."""
    internvl = MockInternVL()
    s1_vit = MockViT(input_channels=2)   # S1: VV, VH
    s2_vit = MockViT(input_channels=10)  # S2: 10 bands (10m + 20m, no 60m)
    model = RSInternVL(
        internvl_model=internvl,
        s1_vit=s1_vit,
        s2_vit=s2_vit,
        vit_hidden_size=MOCK_VIT_HIDDEN,
        llm_hidden_size=MOCK_LLM_HIDDEN,
        image_token_id=MOCK_IMAGE_TOKEN_ID,
    )
    return model


def test_freezing():
    """Verify all three ViTs are frozen and projections are trainable."""
    print("=== Test 1: ViT freezing + projection trainability ===")
    model = build_mock_rs_internvl()

    vision_tower_frozen = all(
        not p.requires_grad for p in model.internvl.model.vision_tower.parameters()
    )
    s1_vit_frozen = all(not p.requires_grad for p in model.s1_vit.parameters())
    s2_vit_frozen = all(not p.requires_grad for p in model.s2_vit.parameters())
    projector_frozen = all(
        not p.requires_grad for p in model.internvl.model.multi_modal_projector.parameters()
    )
    lm_head_frozen = all(not p.requires_grad for p in model.internvl.lm_head.parameters())

    s1_proj_trainable = all(p.requires_grad for p in model.s1_projection.parameters())
    s2_proj_trainable = all(p.requires_grad for p in model.s2_projection.parameters())

    assert vision_tower_frozen, "InternVL vision_tower should be frozen"
    assert s1_vit_frozen, "S1 ViT should be frozen"
    assert s2_vit_frozen, "S2 ViT should be frozen"
    assert projector_frozen, "Multi-modal projector should be frozen"
    assert lm_head_frozen, "LM head should be frozen"
    assert s1_proj_trainable, "S1 projection should be trainable"
    assert s2_proj_trainable, "S2 projection should be trainable"

    llm_frozen = all(not p.requires_grad for p in model.internvl.model.language_model.parameters())
    assert llm_frozen, "LLM should be frozen (LoRA adds trainable params later)"

    print(f"  vision_tower frozen: {vision_tower_frozen}")
    print(f"  s1_vit frozen: {s1_vit_frozen}")
    print(f"  s2_vit frozen: {s2_vit_frozen}")
    print(f"  projector frozen: {projector_frozen}")
    print(f"  lm_head frozen: {lm_head_frozen}")
    print(f"  llm frozen: {llm_frozen}")
    print(f"  s1_projection trainable: {s1_proj_trainable}")
    print(f"  s2_projection trainable: {s2_proj_trainable}")

    model.print_trainable_parameters()
    print("  PASSED\n")


def test_forward_shape():
    """Verify forward pass produces correct output shape."""
    print("=== Test 2: Forward pass output shape ===")
    model = build_mock_rs_internvl()
    model.eval()

    b = MOCK_BATCH
    text_len = MOCK_TEXT_SEQ_LEN
    num_image_tokens = MOCK_RGB_SEQ_LEN

    input_ids = torch.randint(0, MOCK_VOCAB_SIZE, (b, text_len))
    input_ids[:, 0] = MOCK_IMAGE_TOKEN_ID
    for i in range(1, num_image_tokens + 1):
        if i < text_len:
            input_ids[:, i] = MOCK_IMAGE_TOKEN_ID
    attention_mask = torch.ones(b, text_len, dtype=torch.long)
    labels = torch.randint(0, MOCK_VOCAB_SIZE, (b, text_len))
    labels[:, :8] = -100

    pixel_values = torch.randn(b, 3, 448, 448)
    s1_tensor = torch.randn(b, 2, MOCK_VIT_INPUT_SIZE, MOCK_VIT_INPUT_SIZE)
    s2_tensor = torch.randn(b, 10, MOCK_VIT_INPUT_SIZE, MOCK_VIT_INPUT_SIZE)

    with torch.no_grad():
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            s1_tensor=s1_tensor,
            s2_tensor=s2_tensor,
            labels=labels,
        )

    assert "loss" in output, "Output must contain 'loss'"
    assert "logits" in output, "Output must contain 'logits'"
    assert output["loss"] is not None, "Loss should not be None when labels are provided"
    assert isinstance(output["loss"], torch.Tensor), "Loss should be a tensor"
    assert output["loss"].dim() == 0, "Loss should be a scalar"

    s1_patches = MOCK_VIT_NUM_PATCHES
    s2_patches = MOCK_VIT_NUM_PATCHES
    expected_seq_len = text_len
    assert output["logits"].shape == (b, expected_seq_len, MOCK_VOCAB_SIZE), (
        f"Logits shape {output['logits'].shape} != expected ({b}, {expected_seq_len}, {MOCK_VOCAB_SIZE}); "
        "returned logits must be text-aligned (sensor prefix stripped), matching the batch labels"
    )
    assert torch.isfinite(output["loss"]), "Loss must be finite (labels must contain unmasked answer tokens)"

    print(f"  Input: batch={b}, text_len={text_len}, image_tokens={num_image_tokens}")
    print(f"  S1 tokens: {s1_patches}, S2 tokens: {s2_patches}")
    print(f"  Output logits: {output['logits'].shape}")
    print(f"  Expected: ({b}, {expected_seq_len}, {MOCK_VOCAB_SIZE})")
    print(f"  Loss: {output['loss'].item():.4f}")
    print("  PASSED\n")


def test_forward_without_s1s2():
    """Verify forward pass works with RGB-only (no S1/S2 tensors)."""
    print("=== Test 3: Forward pass without S1/S2 (RGB-only fallback) ===")
    model = build_mock_rs_internvl()
    model.eval()

    b = MOCK_BATCH
    text_len = MOCK_TEXT_SEQ_LEN
    num_image_tokens = MOCK_RGB_SEQ_LEN

    input_ids = torch.randint(0, MOCK_VOCAB_SIZE, (b, text_len))
    for i in range(min(num_image_tokens, text_len)):
        input_ids[:, i] = MOCK_IMAGE_TOKEN_ID
    attention_mask = torch.ones(b, text_len, dtype=torch.long)
    pixel_values = torch.randn(b, 3, 448, 448)

    with torch.no_grad():
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
        )

    assert output["logits"].shape == (b, text_len, MOCK_VOCAB_SIZE), (
        f"RGB-only logits shape {output['logits'].shape} != ({b}, {text_len}, {MOCK_VOCAB_SIZE})"
    )
    print(f"  Output logits (RGB-only): {output['logits'].shape}")
    print("  PASSED\n")


def test_s2_band_filtering():
    """Verify S2 10m+20m tensor assembly drops 60m bands correctly."""
    print("=== Test 4: S2 band filtering (10 bands, no B01/B09) ===")

    # Test "all" mode (9 extra bands, includes B01/B09 that get dropped)
    print("  Testing 'all' mode (9 extra bands)...")
    s2_rgb = torch.randn(2, 3, 120, 120)
    s2_extra = torch.randn(2, 9, 120, 120)

    out = prepare_s2_10m_20m_tensor(s2_rgb, s2_extra)
    assert out.shape == (2, 10, 120, 120), f"'all' mode: Expected (2, 10, 120, 120), got {out.shape}"

    assert torch.allclose(out[:, 0], s2_rgb[:, 2]), "Band 0 should be B02 from s2_rgb[2]"
    assert torch.allclose(out[:, 1], s2_rgb[:, 1]), "Band 1 should be B03 from s2_rgb[1]"
    assert torch.allclose(out[:, 2], s2_rgb[:, 0]), "Band 2 should be B04 from s2_rgb[0]"
    assert torch.allclose(out[:, 3], s2_extra[:, 4]), "Band 3 should be B08 from s2_extra[4]"
    assert torch.allclose(out[:, 4], s2_extra[:, 1]), "Band 4 should be B05 from s2_extra[1]"
    assert torch.allclose(out[:, 9], s2_extra[:, 8]), "Band 9 should be B12 from s2_extra[8]"

    print(f"    Input: s2_rgb {s2_rgb.shape}, s2_extra {s2_extra.shape}")
    print(f"    Output: {out.shape} (10 bands: B02-B08, B8A, B11, B12)")
    print("    PASSED")

    # Test "rs" mode (7 extra bands, no B01/B09 loaded at all)
    print("  Testing 'rs' mode (7 extra bands)...")
    s2_extra_rs = torch.randn(2, 7, 120, 120)

    out_rs = prepare_s2_10m_20m_tensor(s2_rgb, s2_extra_rs)
    assert out_rs.shape == (2, 10, 120, 120), f"'rs' mode: Expected (2, 10, 120, 120), got {out_rs.shape}"

    # Verify same bands come from RGB (B02, B03, B04 only - B08 is in extra!)
    assert torch.allclose(out_rs[:, 0], s2_rgb[:, 2]), "'rs': Band 0 should be B02"
    assert torch.allclose(out_rs[:, 1], s2_rgb[:, 1]), "'rs': Band 1 should be B03"
    assert torch.allclose(out_rs[:, 2], s2_rgb[:, 0]), "'rs': Band 2 should be B04"
    # B08 comes from s2_extra (index 3 in 7-band layout)
    assert torch.allclose(out_rs[:, 3], s2_extra_rs[:, 3]), "'rs': Band 3 should be B08 from s2_extra[3]"

    # Verify extra bands map correctly (7-band indexing)
    # s2_extra_rs order: B05(0), B06(1), B07(2), B08(3), B8A(4), B11(5), B12(6)
    assert torch.allclose(out_rs[:, 4], s2_extra_rs[:, 0]), "'rs': Band 4 should be B05 from s2_extra[0]"
    assert torch.allclose(out_rs[:, 5], s2_extra_rs[:, 1]), "'rs': Band 5 should be B06 from s2_extra[1]"
    assert torch.allclose(out_rs[:, 9], s2_extra_rs[:, 6]), "'rs': Band 9 should be B12 from s2_extra[6]"

    print(f"    Input: s2_rgb {s2_rgb.shape}, s2_extra_rs {s2_extra_rs.shape}")
    print(f"    Output: {out_rs.shape} (10 bands)")
    print("    PASSED\n")


def test_vit_head_removed():
    """Verify classification heads are removed from S1/S2 ViTs."""
    print("=== Test 5: ViT classification head removal ===")
    s1_vit = MockViT(input_channels=2)
    s2_vit = MockViT(input_channels=10)
    assert hasattr(s1_vit, "head") and isinstance(s1_vit.head, nn.Linear), "Mock should have Linear head"

    model = RSInternVL(
        internvl_model=MockInternVL(),
        s1_vit=s1_vit,
        s2_vit=s2_vit,
    )

    assert isinstance(model.s1_vit.head, nn.Identity), "S1 ViT head should be Identity"
    assert isinstance(model.s2_vit.head, nn.Identity), "S2 ViT head should be Identity"
    print("  S1 ViT head: Identity (removed)")
    print("  S2 ViT head: Identity (removed)")
    print("  PASSED\n")


def test_sensor_collator():
    """Verify SensorDataCollator strips and stacks S1/S2 tensors correctly."""
    print("=== Test 6: SensorDataCollator ===")
    from rs_internvl import SensorDataCollator

    class MockBaseCollator:
        def __call__(self, features):
            batch = {"input_ids": torch.stack([f["input_ids"] for f in features])}
            return batch

    collator = SensorDataCollator(MockBaseCollator())

    features = [
        {"input_ids": torch.tensor([1, 2, 3]),
         "s1_tensor": torch.randn(2, 224, 224),
         "s2_tensor": torch.randn(10, 224, 224)},
        {"input_ids": torch.tensor([4, 5, 6]),
         "s1_tensor": torch.randn(2, 224, 224),
         "s2_tensor": torch.randn(10, 224, 224)},
    ]

    batch = collator(features)

    assert "input_ids" in batch, "Base collator output should be preserved"
    assert batch["input_ids"].shape == (2, 3), f"input_ids shape: {batch['input_ids'].shape}"
    assert "s1_tensor" in batch, "S1 tensor should be in batch"
    assert "s2_tensor" in batch, "S2 tensor should be in batch"
    assert batch["s1_tensor"].shape == (2, 2, 224, 224), f"s1_tensor shape: {batch['s1_tensor'].shape}"
    assert batch["s2_tensor"].shape == (2, 10, 224, 224), f"s2_tensor shape: {batch['s2_tensor'].shape}"

    assert "s1_tensor" not in features[0], "S1 tensor should be popped from features"
    assert "s2_tensor" not in features[0], "S2 tensor should be popped from features"

    print(f"  Batch keys: {list(batch.keys())}")
    print(f"  input_ids: {batch['input_ids'].shape}")
    print(f"  s1_tensor: {batch['s1_tensor'].shape}")
    print(f"  s2_tensor: {batch['s2_tensor'].shape}")
    print("  PASSED\n")


def test_loss_alignment():
    """Loss must equal the properly-shifted CE over the returned (text-aligned) logits."""
    print("=== Test 7: Loss alignment (causal shift + num_items normalization) ===")
    torch.manual_seed(0)
    model = build_mock_rs_internvl()
    model.eval()

    b, text_len = MOCK_BATCH, MOCK_TEXT_SEQ_LEN
    input_ids = torch.randint(0, MOCK_VOCAB_SIZE, (b, text_len))
    input_ids[:, 0] = MOCK_IMAGE_TOKEN_ID
    attention_mask = torch.ones(b, text_len, dtype=torch.long)
    labels = torch.randint(0, MOCK_VOCAB_SIZE, (b, text_len))
    labels[:, :8] = -100
    pixel_values = torch.randn(b, 3, 448, 448)
    s1_tensor = torch.randn(b, 2, MOCK_VIT_INPUT_SIZE, MOCK_VIT_INPUT_SIZE)
    s2_tensor = torch.randn(b, 10, MOCK_VIT_INPUT_SIZE, MOCK_VIT_INPUT_SIZE)

    common = dict(input_ids=input_ids, attention_mask=attention_mask,
                  pixel_values=pixel_values, s1_tensor=s1_tensor, s2_tensor=s2_tensor)

    with torch.no_grad():
        out = model(labels=labels, **common)
    logits = out["logits"]
    assert logits.shape == (b, text_len, MOCK_VOCAB_SIZE), "returned logits must align with batch labels"

    ref = torch.nn.functional.cross_entropy(
        logits[:, :-1, :].float().reshape(-1, MOCK_VOCAB_SIZE),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    assert torch.allclose(out["loss"], ref, atol=1e-6), (
        f"loss {out['loss'].item():.6f} != shifted-CE reference {ref.item():.6f}; "
        "the causal shift in RSInternVL.forward is misaligned"
    )

    valid = int((labels[:, 1:] != -100).sum())
    with torch.no_grad():
        out_n = model(labels=labels, num_items_in_batch=valid, **common)
    ref_sum = torch.nn.functional.cross_entropy(
        logits[:, :-1, :].float().reshape(-1, MOCK_VOCAB_SIZE),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    assert torch.allclose(out_n["loss"], ref_sum / valid, atol=1e-6), (
        f"num_items loss {out_n['loss'].item():.6f} != sum/{valid} reference "
        f"{(ref_sum / valid).item():.6f}"
    )

    with torch.no_grad():
        backbone_out = model._forward_backbone(labels=labels, **common)
    assert backbone_out.last_hidden_state.shape == (b, text_len, MOCK_LLM_HIDDEN), (
        f"backbone hidden {backbone_out.last_hidden_state.shape} != ({b}, {text_len}, {MOCK_LLM_HIDDEN}); "
        "backbone output must be text-aligned for TRL's chunked-CE path"
    )

    print(f"  mean-mode loss: {out['loss'].item():.6f} == shifted-CE ref: {ref.item():.6f}")
    print(f"  num_items loss: {out_n['loss'].item():.6f} == sum/{valid} ref: {(ref_sum / valid).item():.6f}")
    print(f"  backbone hidden: {tuple(backbone_out.last_hidden_state.shape)} (text-aligned)")
    print("  PASSED\n")


def test_generate_matches_forward():
    """Greedy generate() must pick the argmax of a full forward pass at every step."""
    print("=== Test 8: generate() consistent with forward() ===")
    from types import SimpleNamespace

    torch.manual_seed(0)
    model = build_mock_rs_internvl()
    model.internvl.config = SimpleNamespace(text_config=SimpleNamespace(eos_token_id=-1))
    # Keep the image-placeholder token from being generated (its logit is 0, the max is > 0).
    model.internvl.lm_head.linear.weight.data[MOCK_IMAGE_TOKEN_ID] = 0.0
    model.eval()

    b, text_len = MOCK_BATCH, MOCK_TEXT_SEQ_LEN
    input_ids = torch.randint(0, MOCK_IMAGE_TOKEN_ID, (b, text_len))
    input_ids[:, 0] = MOCK_IMAGE_TOKEN_ID
    attention_mask = torch.ones(b, text_len, dtype=torch.long)
    sensors = dict(
        pixel_values=torch.randn(b, 3, 448, 448),
        s1_tensor=torch.randn(b, 2, MOCK_VIT_INPUT_SIZE, MOCK_VIT_INPUT_SIZE),
        s2_tensor=torch.randn(b, 10, MOCK_VIT_INPUT_SIZE, MOCK_VIT_INPUT_SIZE),
    )
    n_new = 4
    generated = model.generate(input_ids=input_ids, attention_mask=attention_mask,
                               max_new_tokens=n_new, **sensors)
    assert generated.shape == (b, n_new), generated.shape

    for k in range(n_new):
        ids = torch.cat([input_ids, generated[:, :k]], dim=1)
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), **sensors)["logits"]
        expected = logits[:, -1, :].argmax(dim=-1)
        assert torch.equal(expected, generated[:, k]), (k, expected, generated[:, k])
    print(f"  {n_new} greedy tokens match forward() argmax")
    print("  PASSED\n")


if __name__ == "__main__":
    print()
    test_freezing()
    test_forward_shape()
    test_forward_without_s1s2()
    test_s2_band_filtering()
    test_vit_head_removed()
    test_sensor_collator()
    test_loss_alignment()
    test_generate_matches_forward()
    print("=== ALL TESTS PASSED ===")
