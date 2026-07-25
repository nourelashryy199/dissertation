"""
llm_client.py  (HPC version -- multi-GPU, Llama-3.3-70B-Instruct)

Loads Llama-3.3-70B-Instruct from your local models/Llama-3.3-70B-Instruct/
folder, using the `transformers` library with `accelerate`-managed
multi-GPU sharding (device_map="auto"). This is NOT the MacBook/MPS
version -- there is no single-GPU fallback here; this assumes you're
running on an HPC node with multiple CUDA GPUs visible.

Prerequisites (run once, in your HPC venv/module environment):
    pip install torch transformers accelerate sentencepiece protobuf

Memory note: at bf16, a 70B-parameter model needs roughly 140GB just for
weights, before activations/KV-cache. `device_map="auto"` (via accelerate)
will shard the model's layers across all CUDA devices torch can see on
the node. Check `nvidia-smi` / your scheduler's GPU allocation to confirm
you have enough total VRAM across the GPUs assigned to your job before
running anything beyond --pilot.

Sampling note: this study intentionally uses sampling (do_sample=True),
not greedy decoding, because part of what's being measured is the model's
run-to-run variability across REPEATS_PER_REPHRASING repeats of the same
prompt (see prompts.py). A fixed global seed is set once, at the start of
the whole experiment (see run_experiment.py's `main()`), so the overall
run is reproducible end-to-end -- but individual repeats of the same
prompt will still differ from each other, since the RNG advances between
calls.

Parallelism note: with a single sharded model, real throughput comes from
BATCHING multiple prompts into one generate() call, not from Python-level
concurrency. BATCH_SIZE below controls this -- tune it up from the
conservative default once you've confirmed memory headroom on your
allocated GPUs.
"""

from __future__ import annotations
import json
import re
from typing import Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "models/Llama-3.3-70B-Instruct"
BATCH_SIZE = 4            # conservative starting point -- raise once you've
                            # confirmed headroom on your allocated GPUs
MAX_NEW_TOKENS = 600       # longer than the 8B/Ollama version: the 6-section
                            # frameworks (TREACC, CREAC) need more room for
                            # CoT-style reasoning + final answer line

# Sampling parameters (see "Sampling note" above -- this study wants
# genuine run-to-run variability, not deterministic greedy output).
TEMPERATURE = 0.7
TOP_P = 0.9

_model = None
_tokenizer = None


def _load_model():
    """
    Lazily loads the model + tokenizer on first use (module-level singleton,
    so this only happens once per Python process, not once per call).
    """
    global _model, _tokenizer

    if _model is not None:
        return

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPUs visible to torch. This client is for HPC "
            "multi-GPU nodes -- check your job's GPU allocation / module "
            "load / CUDA_VISIBLE_DEVICES."
        )

    n_gpus = torch.cuda.device_count()
    print(f"Loading model from {MODEL_PATH} across {n_gpus} visible GPU(s) "
          f"... (this can take several minutes for a 70B checkpoint)")

    _tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if _tokenizer.pad_token is None:
        _tokenizer.pad_token = _tokenizer.eos_token
    _tokenizer.padding_side = "left"  # required for correct batched generation

    _model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",       # accelerate shards layers across all visible GPUs
        attn_implementation="sdpa",  # built into recent transformers, no extra
                                      # dependency; faster/lighter than "eager"
    )
    _model.eval()

    print(f"Model loaded. Device map spans: {sorted(set(_model.hf_device_map.values()))}")


def _wrap_chat_template(user_content: str) -> str:
    """
    Llama-3.3-Instruct expects chat-formatted input, not raw text.
    This wraps a plain instruction string into that format.
    """
    messages = [{"role": "user", "content": user_content}]
    return _tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def generate_batch(prompts: list[str]) -> list[str]:
    """
    Runs a batch of prompts through the model in a single forward pass.
    Returns a list of raw text responses, same order as input prompts.
    Uses sampling (see TEMPERATURE / TOP_P above), not greedy decoding.
    """
    _load_model()

    chat_prompts = [_wrap_chat_template(p) for p in prompts]

    # With device_map="auto" across multiple GPUs, inputs should be placed
    # on the device holding the model's first layer (model.device gives
    # that), and accelerate's hooks handle moving activations across
    # devices internally as they flow through the sharded layers.
    inputs = _tokenizer(
        chat_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=4096,
    ).to(_model.device)

    with torch.no_grad():
        output_ids = _model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            pad_token_id=_tokenizer.pad_token_id,
        )

    # Slice off the input tokens so we only decode the newly generated text
    input_length = inputs["input_ids"].shape[1]
    new_tokens = output_ids[:, input_length:]

    decoded = _tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    return decoded


class GenerationError(Exception):
    pass


# ---------------------------------------------------------------------------
# Answer parsing (unchanged -- model-agnostic)
# ---------------------------------------------------------------------------

UNPARSEABLE = "__UNPARSEABLE__"


def extract_label(raw_output: str, valid_labels: Sequence[str]) -> str:
    """
    Pull the model's final classification out of its raw text output.

    Strategy:
      1. Try to find a JSON object with a "classification" key
         (for the `structured` prompting strategy).
      2. Try to find an explicit "Final Answer: <label>" line.
      3. Fall back to scanning the whole text for any valid label,
         preferring the LAST occurrence (final answers tend to come
         at the end of reasoning-heavy responses).
      4. If nothing matches, return UNPARSEABLE.
    """
    text = raw_output.strip()

    json_match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if json_match:
        try:
            parsed = json.loads(json_match.group(0))
            candidate = str(parsed.get("classification", "")).strip()
            match = _match_label(candidate, valid_labels)
            if match:
                return match
        except (json.JSONDecodeError, AttributeError):
            pass

    final_answer_match = re.search(
        r"final answer\s*:\s*(.+)", text, re.IGNORECASE
    )
    if final_answer_match:
        candidate = final_answer_match.group(1).strip()
        match = _match_label(candidate, valid_labels)
        if match:
            return match

    last_match = None
    last_position = -1
    for label in valid_labels:
        pattern = r"\b" + re.escape(label) + r"\b"
        for occurrence in re.finditer(pattern, text, re.IGNORECASE):
            if occurrence.start() > last_position:
                last_position = occurrence.start()
                last_match = label

    if last_match:
        return last_match

    return UNPARSEABLE


def _match_label(candidate: str, valid_labels: Sequence[str]) -> str | None:
    candidate_clean = candidate.strip().strip('."\'').lower()
    for label in valid_labels:
        if label.strip().lower() == candidate_clean:
            return label
    for label in valid_labels:
        if label.strip().lower() in candidate_clean:
            return label
    return None
