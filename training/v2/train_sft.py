from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_DATASET = Path("training/v2/train_clean.jsonl")
DEFAULT_OUTPUT_DIR = Path("models/v2/coach-v2-0.5b-lora")
DEFAULT_MERGED_DIR = Path("models/v2/coach-v2-0.5b-merged")
DEFAULT_GGUF = Path("models/v2/coach-v2-0.5b-q4.gguf")
DEFAULT_PROMPT = Path("training/v2/coach_v2_prompt.md")
DEFAULT_REGISTRY = Path("training/v2/drill_registry.json")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _load_prompt(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _load_registry(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _row_to_messages(row: dict[str, Any], prompt_text: str, registry: dict[str, Any]) -> dict[str, str]:
    evidence = row.get("evidence") or row.get("input_evidence") or row.get("coach_evidence") or {}
    question = row.get("question") or row.get("input_question") or "Разбери этот скор и дай конкретный план."
    response = row.get("teacher_response") or row.get("response") or row.get("output") or row.get("answer") or ""
    if row.get("kind") == "chat":
        user = f"Вопрос: {question}"
    else:
        playmode = ((evidence.get("meta") or {}).get("playmode"))
        allowed = [d["id"] for d in registry.get("drills", []) if d.get("playmode") == playmode]
        user = (
            f"Вопрос: {question}\n\n"
            f"Разрешённые drill ID: {', '.join(allowed)}\n\n"
            f"coach_evidence.json:\n{json.dumps(evidence, ensure_ascii=False, indent=2)}"
        )
    return {"system": prompt_text, "user": user, "assistant": str(response)}


def build_text_dataset(rows: list[dict[str, Any]], prompt_text: str, registry: dict[str, Any], tokenizer: Any, max_seq_length: int = 768):
    """Pre-tokenize with prompt tokens masked (-100) so loss trains only on the answer."""
    from datasets import Dataset  # type: ignore

    def render(row: dict[str, Any]) -> list[dict[str, Any]]:
        msgs = _row_to_messages(row, prompt_text, registry)
        messages = [
            {"role": "system", "content": msgs["system"]},
            {"role": "user", "content": msgs["user"]},
            {"role": "assistant", "content": msgs["assistant"]},
        ]
        if hasattr(tokenizer, "apply_chat_template"):
            prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
            full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
            ids = tokenizer(full, add_special_tokens=False)["input_ids"]
        else:
            prefix = (
                f"<|im_start|>system\n{msgs['system']}<|im_end|>\n"
                f"<|im_start|>user\n{msgs['user']}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
            full = prefix + msgs["assistant"] + "<|im_end|>"
            prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
            ids = tokenizer(full, add_special_tokens=False)["input_ids"]
        boundary = len(prefix_ids)
        labels = list(ids)
        labels[:boundary] = [-100] * min(boundary, len(labels))
        if tokenizer.eos_token_id is not None and ids and ids[-1] != tokenizer.eos_token_id:
            ids.append(tokenizer.eos_token_id)
            labels.append(tokenizer.eos_token_id)
        if len(ids) > max_seq_length:
            ids = ids[-max_seq_length:]
            labels = labels[-max_seq_length:]
        if all(t == -100 for t in labels):
            return []
        return [{"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}]

    records: list[dict[str, Any]] = []
    for row in rows:
        if row.get("teacher_response") or row.get("response") or row.get("output") or row.get("answer"):
            records.extend(render(row))
    return Dataset.from_list(records)

def _has_cuda() -> bool:
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def train(args: argparse.Namespace) -> None:
    import torch  # type: ignore
    from peft import LoraConfig, get_peft_model  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    from trl import SFTConfig, SFTTrainer  # type: ignore

    dataset_path = Path(args.dataset)
    rows = _load_jsonl(dataset_path)
    if not rows:
        raise SystemExit(f"dataset is empty: {dataset_path}")

    prompt_text = _load_prompt(Path(args.prompt))
    registry = _load_registry(Path(args.drill_registry))

    use_cuda = _has_cuda()
    print(f"CUDA_AVAILABLE={use_cuda}")

    base_model = Path(args.base_model) if os.path.isdir(args.base_model) else args.base_model
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
    }

    if use_cuda:
        # T4 has 16 GB VRAM: 0.5B fits in fp16. No bitsandbytes -> clean GGUF export.
        model_kwargs["torch_dtype"] = torch.float16
        model_kwargs["device_map"] = {"": 0}
    else:
        # CPU/AMD fallback: no BitsAndBytes, small LoRA model fits in modest RAM.
        dtype = torch.float32
        if hasattr(torch, "bfloat16"):
            # keep fp32 by default for widest CPU compatibility; bf16 can be enabled by env
            if os.environ.get("COACH_V2_TRAIN_BF16", "0") == "1":
                dtype = torch.bfloat16
        model_kwargs["torch_dtype"] = dtype
        model_kwargs["device_map"] = {"": "cpu"}
        model_kwargs["low_cpu_mem_usage"] = True

    model = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)

    # No bitsandbytes kbit prep: enable input grads for LoRA on both CPU and GPU.
    model.enable_input_require_grads()

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    ds = build_text_dataset(rows, prompt_text, registry, tokenizer, args.max_seq_length)

    optim = "adamw_torch"
    training_args = SFTConfig(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        fp16=use_cuda,
        bf16=False,
        optim=optim,
        report_to=[],
        max_length=args.max_seq_length,
        packing=False,
        use_cpu=not use_cuda,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=ds,
        args=training_args,
    )
    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    if args.merge:
        merged = model.merge_and_unload()
        if hasattr(merged.config, "quantization_config"):
            merged.config.quantization_config = None
        merged.save_pretrained(str(args.merged_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(args.merged_dir))
        print(f"MERGED_DIR={args.merged_dir}")

    print(f"LORA_DIR={args.output_dir}")
    if args.export_gguf:
        export_gguf(args)


def _find_llama_cpp_converter(llama_cpp_dir: Path) -> Path | None:
    candidates = [
        llama_cpp_dir / "convert_hf_to_gguf.py",
        llama_cpp_dir / "convert-hf-to-gguf.py",
        Path("tools/llama.cpp/convert_hf_to_gguf.py"),
        Path("tools/llama/convert_hf_to_gguf.py"),
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def _find_llama_quantize(llama_cpp_dir: Path) -> Path | None:
    names = ["llama-quantize.exe", "llama-quantize", "quantize.exe", "quantize"]
    for name in names:
        p = llama_cpp_dir / name
        if p.exists():
            return p
        found = shutil_which(name)
        if found:
            return Path(found)
    local = Path("tools/llama") / ("llama-quantize.exe" if os.name == "nt" else "llama-quantize")
    if local.exists():
        return local
    return None


def shutil_which(name: str) -> str | None:
    import shutil

    return shutil.which(name)


def _export_with_python_gguf(merged_dir: Path, gguf_out: Path) -> bool:
    # Minimal fallback: use gguf package presence to provide a clear path.
    # Full HF->GGUF conversion is provided by llama.cpp's convert_hf_to_gguf.py.
    try:
        import gguf  # type: ignore  # noqa: F401
    except Exception:
        return False
    # If llama.cpp converter script exists in site-packages adjacent locations, not expected.
    # Return False to let caller print manual instructions including gguf availability.
    return False


def export_gguf(args: argparse.Namespace) -> None:
    merged_dir = Path(args.merged_dir)
    gguf_path = Path(args.gguf_out)
    gguf_path.parent.mkdir(parents=True, exist_ok=True)

    llama_cpp_dir = Path(args.llama_cpp_dir)
    converter = _find_llama_cpp_converter(llama_cpp_dir)
    quantize = _find_llama_quantize(llama_cpp_dir)

    f16_path = gguf_path.with_suffix(".f16.gguf")
    if converter is None:
        local_converter = Path(__file__).resolve().parents[2] / "tools" / "llama.cpp_convert" / "convert_hf_to_gguf.py"
        if local_converter.is_file():
            env = dict(os.environ)
            env["NO_LOCAL_GGUF"] = "1"
            subprocess.run(
                [sys.executable, str(local_converter), str(merged_dir),
                 "--outfile", str(f16_path), "--outtype", "f16"],
                check=True,
                env=env,
            )
        else:
            has_gguf = False
            try:
                import gguf  # type: ignore  # noqa: F401

                has_gguf = True
            except Exception:
                has_gguf = False
            print("GGUF export skipped: converter not found.")
            print(f"llama_cpp_dir={llama_cpp_dir}")
            print(f"python_gguf_installed={has_gguf}")
            print("Manual export:")
            print(f"  python <llama.cpp>/convert_hf_to_gguf.py {merged_dir} --outfile {f16_path} --outtype f16")
            print(f"  <llama.cpp>/llama-quantize {f16_path} {gguf_path} Q4_K_M")
            return
    else:
        subprocess.run([sys.executable, str(converter), str(merged_dir), "--outfile", str(f16_path), "--outtype", "f16"], check=True)
    if quantize and quantize.exists():
        subprocess.run([str(quantize), str(f16_path), str(gguf_path), "Q4_K_M"], check=True)
        print(f"GGUF={gguf_path}")
    else:
        print(f"F16_GGUF={f16_path}")
        print("Quantize step skipped: llama-quantize not found.")
        print(f"Manual quantize: llama-quantize {f16_path} {gguf_path} Q4_K_M")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SFT/LoRA training for Coach v2 B1-micro (0.5B).")
    p.add_argument("--dataset", default=str(DEFAULT_DATASET))
    p.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--merged-dir", default=str(DEFAULT_MERGED_DIR))
    p.add_argument("--gguf-out", default=str(DEFAULT_GGUF))
    p.add_argument("--prompt", default=str(DEFAULT_PROMPT))
    p.add_argument("--drill-registry", default=str(DEFAULT_REGISTRY))
    p.add_argument("--max-seq-length", type=int, default=768)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--merge", action="store_true", default=True)
    p.add_argument("--no-merge", dest="merge", action="store_false")
    p.add_argument("--export-gguf", action="store_true", default=False)
    p.add_argument("--llama-cpp-dir", default=os.environ.get("LLAMA_CPP_DIR", "tools/llama.cpp"))
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
