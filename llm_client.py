"""
llm_client.py  (REVISED for local Hugging Face checkpoint, not Ollama)

Loads Llama-3.1-8B-Instruct directly from your local
models/Llama-3.1-8B-Instruct/ folder, using the `transformers` library
with Apple Silicon's MPS (Metal) backend for GPU acceleration.

Prerequisites (run once, in your venv):
    pip install torch transformers accelerate sentencepiece protobuf

Memory note: this model needs ~16GB just for weights at bf16 precision.
On a 24GB unified-memory Mac, that leaves a narrow margin. Watch Activity
Monitor's memory pressure while running the pilot. If you see swapping
(yellow/red memory pressure, or things slowing to a crawl), lower
BATCH_SIZE to 1 before doing anything else.

Parallelism note: with a single in-process model, real throughput comes
from BATCHING multiple prompts into one generate() call, not from
Python-level concurrency (threads won't help -- GPU work from the same
model serializes regardless). BATCH_SIZE below controls this.
"""

from __future__ import annotations
import json
import re
from typing import Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "models/Llama-3.1-8B-Instruct"
BATCH_SIZE = 2          # start conservative given 24GB unified memory
MAX_NEW_TOKENS = 400     # enough for CoT/TREACC-style reasoning + final answer line

_model = None
_tokenizer = None
_device = None


def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    print("[WARNING] MPS not available -- falling back to CPU. This will be very slow.")
    return torch.device("cpu")


def _load_model():
    """
    Lazily loads the model + tokenizer on first use (module-level singleton,
    so this only happens once per Python process, not once per call).
    """
    global _model, _tokenizer, _device

    if _model is not None:
        return

    print(f"Loading model from {MODEL_PATH} ... (this can take a minute or two)")
    _device = _get_device()

    _tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if _tokenizer.pad_token is None:
        _tokenizer.pad_token = _tokenizer.eos_token
    _tokenizer.padding_side = "left"  # required for correct batched generation

    _model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
    )
    _model.to(_device)
    _model.eval()

    print(f"Model loaded on device: {_device}")


def _wrap_chat_template(user_content: str) -> str:
    """
    Llama-3.1-Instruct expects chat-formatted input, not raw text.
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
    """
    _load_model()

    chat_prompts = [_wrap_chat_template(p) for p in prompts]

    inputs = _tokenizer(
        chat_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=4096,
    ).to(_device)

    with torch.no_grad():
        output_ids = _model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,          # greedy decoding -- deterministic, matches
                                       # temperature=0 convention used throughout
                                       # the papers this study is built on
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
# Answer parsing (unchanged from the Ollama version -- model-agnostic)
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
