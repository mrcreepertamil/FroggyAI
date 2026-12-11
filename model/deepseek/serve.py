"""Self-hosted DeepSeek-R1-Distill-Qwen-1.5B chat service.

Run from the repository root:
    DEEPSEEK_SERVICE_TOKEN="..." uvicorn serve:app --app-dir model/deepseek --host 0.0.0.0 --port 8000

The model weights are downloaded from Hugging Face on first startup and cached
outside the repository. This service is separate from the existing FCT server.
"""
from __future__ import annotations

import os
import re
import threading
from typing import Literal

import torch
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.getenv(
    "DEEPSEEK_MODEL_ID",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
)
API_TOKEN = os.getenv("DEEPSEEK_SERVICE_TOKEN", "")
DEVICE_MAP = os.getenv("DEEPSEEK_DEVICE_MAP", "auto")
MAX_INPUT_TOKENS = max(512, int(os.getenv("DEEPSEEK_MAX_INPUT_TOKENS", "4096")))
MODEL = None
TOKENIZER = None
MODEL_LOCK = threading.Lock()

app = FastAPI(title="FroggyAI DeepSeek Inference", version="1.0.0")


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(max_length=8000)


class GenerateRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=16)
    max_new_tokens: int = Field(default=256, ge=1, le=1024)
    temperature: float = Field(default=0.6, ge=0, le=2)
    top_k: int = Field(default=40, ge=0, le=200)


def _load_model() -> None:
    global MODEL, TOKENIZER
    if MODEL is not None and TOKENIZER is not None:
        return

    TOKENIZER = AutoTokenizer.from_pretrained(MODEL_ID)
    if TOKENIZER.pad_token_id is None:
        TOKENIZER.pad_token = TOKENIZER.eos_token

    # Let Transformers select an appropriate checkpoint dtype. device_map=auto
    # uses available accelerators when supported and otherwise runs on CPU.
    MODEL = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype="auto",
        device_map=DEVICE_MAP,
        low_cpu_mem_usage=True,
    )
    MODEL.eval()


@app.on_event("startup")
def startup() -> None:
    _load_model()


@app.get("/health")
def health() -> dict:
    return {
        "ok": MODEL is not None,
        "model": MODEL_ID,
        "backend": "DeepSeek-R1-Distill-Qwen-1.5B",
        "device": str(getattr(MODEL, "device", "auto")) if MODEL is not None else None,
    }


def _messages_for_model(messages: list[Message]) -> list[dict[str, str]]:
    # Keep the model's native user/assistant conversation format. System
    # instructions are folded into the first user turn for broad template
    # compatibility with the published DeepSeek-R1 recommendations.
    system_text = "\n".join(m.content.strip() for m in messages if m.role == "system" and m.content.strip())
    conversation = [
        {"role": m.role, "content": m.content}
        for m in messages
        if m.role in {"user", "assistant"} and m.content.strip()
    ]
    if not conversation or not any(m["role"] == "user" for m in conversation):
        raise HTTPException(status_code=400, detail="At least one user message is required.")
    if system_text:
        first_user = next(i for i, m in enumerate(conversation) if m["role"] == "user")
        conversation[first_user]["content"] = (
            "Instructions:\n" + system_text + "\n\n" + conversation[first_user]["content"]
        )
    return conversation


def _visible_answer(text: str) -> str:
    # DeepSeek-R1 may include explicit reasoning tags. Return the final answer
    # section to the chat UI rather than exposing the tagged reasoning section.
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = text.replace("<｜begin▁of▁sentence｜>", "").strip()
    return text


@app.post("/generate")
def generate(
    request: GenerateRequest,
    authorization: str | None = Header(default=None),
) -> dict:
    if not API_TOKEN:
        raise HTTPException(status_code=503, detail="DEEPSEEK_SERVICE_TOKEN is not configured.")
    if authorization != f"Bearer {API_TOKEN}":
        raise HTTPException(status_code=401, detail="Invalid DeepSeek service token.")

    conversation = _messages_for_model(request.messages)
    try:
        with MODEL_LOCK, torch.inference_mode():
            encoded = TOKENIZER.apply_chat_template(
                conversation,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                truncation=True,
                max_length=MAX_INPUT_TOKENS,
            )
            model_device = next(MODEL.parameters()).device
            encoded = {key: value.to(model_device) for key, value in encoded.items()}
            generation = {
                "max_new_tokens": request.max_new_tokens,
                "pad_token_id": TOKENIZER.pad_token_id,
                "eos_token_id": TOKENIZER.eos_token_id,
                "use_cache": True,
                "repetition_penalty": 1.05,
            }
            if request.temperature > 0:
                generation.update(
                    do_sample=True,
                    temperature=max(0.1, request.temperature),
                    top_k=request.top_k or 0,
                )
            else:
                generation["do_sample"] = False

            output = MODEL.generate(**encoded, **generation)
            new_tokens = output[0, encoded["input_ids"].shape[-1]:]
            raw_reply = TOKENIZER.decode(new_tokens, skip_special_tokens=True)
            reply = _visible_answer(raw_reply)

        if not reply:
            raise HTTPException(status_code=502, detail="DeepSeek returned an empty answer.")
        return {
            "reply": reply,
            "model": "DeepSeek-R1-Distill-Qwen-1.5B",
            "model_version": "1.5B",
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"DeepSeek inference failed: {type(exc).__name__}.",
        ) from exc
