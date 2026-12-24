"""Export a merged Qwen2.5 HF model to GGUF using an existing GGUF as metadata/tensor template.

The template's tokenizer, chat template and architecture metadata are preserved verbatim;
only the tensor payload is replaced by the trained weights. Produces an f16 GGUF suitable
for `llama-quantize.exe ... Q4_K_M`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from gguf import GGUFReader, GGUFWriter
from gguf.constants import GGUFValueType


def hf_name_to_gguf(name: str) -> str:
    if name == "model.embed_tokens.weight":
        return "token_embd.weight"
    if name == "model.norm.weight":
        return "output_norm.weight"
    if name in ("lm_head.weight", "output.weight"):
        return "output.weight"
    if not name.startswith("model.layers."):
        return ""
    parts = name.split(".")
    idx = parts[2]
    rest = ".".join(parts[3:])
    mapping = {
        "self_attn.q_proj.weight": "attn_q.weight",
        "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.v_proj.weight": "attn_v.weight",
        "self_attn.o_proj.weight": "attn_output.weight",
        "self_attn.q_proj.bias": "attn_q.bias",
        "self_attn.k_proj.bias": "attn_k.bias",
        "self_attn.v_proj.bias": "attn_v.bias",
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
    }
    suffix = mapping.get(rest)
    return f"blk.{idx}.{suffix}" if suffix else ""


def load_hf_state(hf_dir: Path) -> dict[str, Any]:
    sf = hf_dir / "model.safetensors"
    if sf.is_file():
        from safetensors.torch import load_file

        return load_file(str(sf), device="cpu")
    bin_path = hf_dir / "pytorch_model.bin"
    if bin_path.is_file():
        return torch.load(str(bin_path), map_location="cpu", weights_only=True)
    shards = sorted(hf_dir.glob("model-*.safetensors"))
    if shards:
        from safetensors.torch import load_file

        state: dict[str, Any] = {}
        for shard in shards:
            state.update(load_file(str(shard), device="cpu"))
        return state
    raise SystemExit(f"no HF weights found in {hf_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-dir", required=True)
    parser.add_argument("--template", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    hf_dir = Path(args.hf_dir)
    reader = GGUFReader(str(args.template))
    state = load_hf_state(hf_dir)
    template_names = {t.name for t in reader.tensors}
    mapped = {g: v for k, v in state.items() if (g := hf_name_to_gguf(k)) and g in template_names}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = GGUFWriter(str(out), arch=reader.fields["general.architecture"].contents())
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key in ("general.architecture", "general.file_type", "general.quantization_version"):
            continue
        val = field.contents()
        vtype = field.types[0]
        sub_type = field.types[1] if len(field.types) > 1 else None
        writer.add_key_value(key, val, vtype, sub_type=sub_type)

    missing: list[str] = []
    mismatched: list[str] = []
    with torch.inference_mode():
        for tensor in reader.tensors:
            name = tensor.name
            if name not in mapped:
                missing.append(name)
                continue
            arr = mapped[name].detach().to(torch.float16).cpu().numpy()
            # Template may be quantized (4D padded shape); compare against squeezed dims.
            # Tensor bytes must be C-contiguous in `expected` order (GGUF row-major),
            # while GGUFWriter reverses raw_shape when writing dimensions to the header.
            expected = tuple(int(x) for x in tensor.shape if int(x) != 1)
            if tuple(arr.shape) != expected:
                if tuple(reversed(arr.shape)) == expected:
                    arr = np.ascontiguousarray(arr.T)
                else:
                    mismatched.append(f"{name}: hf={arr.shape} gguf={expected}")
                    continue
            writer.add_tensor(name, arr, raw_shape=tuple(reversed(expected)))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(json.dumps({"out": str(out), "tensors": len(reader.tensors), "missing": missing[:20],
                      "mismatched": mismatched[:20], "missing_count": len(missing),
                      "mismatched_count": len(mismatched)}, ensure_ascii=False))
    if missing or mismatched:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
