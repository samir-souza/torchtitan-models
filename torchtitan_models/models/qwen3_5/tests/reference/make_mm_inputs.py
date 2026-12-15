"""Image-text parity inputs with Hugging Face's own Qwen3.5 processor (reference venv): token ids with the
``<|image_pad|>`` run, patches, grid and Hugging Face's multimodal RoPE position ids (``get_rope_index``).

    <ref venv>/bin/python make_mm_inputs.py --ckpt <dir> --image img.png --out in.pt
"""

import argparse

import torch
from PIL import Image


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--text", default="Describe the image in one sentence. The image shows")
    a = p.parse_args()
    from transformers import AutoConfig, AutoProcessor, Qwen3_5MoeForConditionalGeneration

    proc = AutoProcessor.from_pretrained(a.ckpt)
    text = "<|vision_start|><|image_pad|><|vision_end|>" + a.text  # base model: no chat template
    enc = proc(text=[text], images=[Image.open(a.image).convert("RGB")], return_tensors="pt")
    cfg = AutoConfig.from_pretrained(a.ckpt)
    cfg.text_config.num_hidden_layers, cfg.text_config.layer_types = 1, cfg.text_config.layer_types[:1]
    cfg.vision_config.depth = 1
    with torch.device("meta"):
        model = Qwen3_5MoeForConditionalGeneration(cfg)
    pos, _ = model.model.get_rope_index(enc["input_ids"], enc["image_grid_thw"], None, attention_mask=enc["attention_mask"])
    out = {"input_ids": enc["input_ids"], "pixel_values": enc["pixel_values"], "image_grid_thw": enc["image_grid_thw"],
           "position_ids": pos, "image_token_id": cfg.image_token_id}
    torch.save(out, a.out)
    print({k: tuple(v.shape) if torch.is_tensor(v) else v for k, v in out.items()})


if __name__ == "__main__":
    main()
