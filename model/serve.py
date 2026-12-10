"""Small HTTP inference service for a locally trained FCT checkpoint.

Run from the repository root with:
    PYTHONPATH=model FCT_CHECKPOINT=model/checkpoints/fct-chat.pt uvicorn serve:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import base64
import io
import os
import threading
from pathlib import Path
from typing import Literal

import torch
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

try:
    from .froggy_model import FCT, FCT_VERSION, model_from_checkpoint
    from .response_guard import fallback_response, is_readable_response, load_response_examples
    from .knowledge import load_knowledge, retrieve_answer
except ImportError:
    from froggy_model import FCT, FCT_VERSION, model_from_checkpoint
    from response_guard import fallback_response, is_readable_response, load_response_examples
    from knowledge import load_knowledge, retrieve_answer

CHECKPOINT = Path(os.getenv("FCT_CHECKPOINT", "model/checkpoints/fct-chat.pt"))
API_TOKEN = os.getenv("FCT_API_TOKEN", "")
DEVICE_NAME = os.getenv("FCT_DEVICE", "auto")
CPU_THREADS = max(1, int(os.getenv("FCT_CPU_THREADS", "2")))
CPU_QUANTIZATION = os.getenv("FCT_CPU_QUANTIZATION", "0").strip().lower() in {"1", "true", "yes"}
MODEL: FCT | None = None
MODEL_VERSION: str | None = None
DEVICE: torch.device | None = None
MODEL_LOCK = threading.Lock()
RESPONSE_EXAMPLES: list[tuple[str, str]] = []
KNOWLEDGE_FILE = Path(os.getenv("FCT_KNOWLEDGE_FILE", "model/knowledge.json"))
KNOWLEDGE_ENTRIES: list[dict] = []

app = FastAPI(title="FCT Inference", version=FCT_VERSION)


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(max_length=8000)


class GenerateRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=16)
    max_new_tokens: int = Field(default=64, ge=1, le=256)
    temperature: float = Field(default=0.8, gt=0, le=2)
    top_k: int = Field(default=40, ge=0, le=256)


def choose_device() -> torch.device:
    if DEVICE_NAME == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(DEVICE_NAME)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("FCT_DEVICE=cuda but CUDA is unavailable.")
    return device


def load_checkpoint(path: Path, device: torch.device) -> dict:
    """Load a binary checkpoint or a Base64-encoded checkpoint secret file."""
    if path.suffix == ".b64":
        encoded = path.read_text(encoding="ascii").strip()
        checkpoint_bytes = base64.b64decode(encoded, validate=True)
        return torch.load(io.BytesIO(checkpoint_bytes), map_location=device, weights_only=True)
    return torch.load(path, map_location=device, weights_only=True)


@app.on_event("startup")
def load_model() -> None:
    global MODEL, MODEL_VERSION, DEVICE, RESPONSE_EXAMPLES, KNOWLEDGE_ENTRIES
    RESPONSE_EXAMPLES = load_response_examples(Path(__file__).resolve().parent / "data" / "conversations.jsonl")
    knowledge_path = KNOWLEDGE_FILE
    if not knowledge_path.is_absolute():
        knowledge_path = Path(__file__).resolve().parent.parent / knowledge_path
    KNOWLEDGE_ENTRIES = load_knowledge(knowledge_path)
    if not CHECKPOINT.is_file():
        return
    DEVICE = choose_device()
    if DEVICE.type == "cpu":
        torch.set_num_threads(CPU_THREADS)
    checkpoint = load_checkpoint(CHECKPOINT, DEVICE)
    MODEL = model_from_checkpoint(checkpoint).to(DEVICE)
    MODEL.load_state_dict(checkpoint["model_state"])
    if DEVICE.type == "cpu" and CPU_QUANTIZATION:
        # Opt-in dynamic INT8 quantization; benchmark on the actual host first.
        MODEL = torch.ao.quantization.quantize_dynamic(
            MODEL, {torch.nn.Linear}, dtype=torch.qint8
        )
    MODEL_VERSION = checkpoint.get("model_version", "0.x-legacy-checkpoint")
    MODEL.eval()


@app.get("/health")
def health() -> dict:
    return {
        "ok": MODEL is not None,
        "model": "FCT",
        "model_version": MODEL_VERSION or FCT_VERSION,
        "release_version": FCT_VERSION,
        "checkpoint_loaded": MODEL is not None,
        "knowledge_entries": len(KNOWLEDGE_ENTRIES),
        "knowledge_file": str(KNOWLEDGE_FILE),
        "checkpoint_path": str(CHECKPOINT),
        "device": str(DEVICE) if DEVICE is not None else None,
        "cpu_threads": CPU_THREADS if DEVICE is not None and DEVICE.type == "cpu" else None,
        "cpu_dynamic_quantization": bool(CPU_QUANTIZATION and DEVICE is not None and DEVICE.type == "cpu"),
    }


@app.post("/generate")
def generate(
    request: GenerateRequest,
    authorization: str | None = Header(default=None),
) -> dict:
    if not API_TOKEN:
        raise HTTPException(status_code=503, detail="FCT_API_TOKEN is not configured on the inference service.")
    if authorization != f"Bearer {API_TOKEN}":
        raise HTTPException(status_code=401, detail="Invalid FCT API token.")
    # Curated knowledge can answer known questions even if the model checkpoint
    # is temporarily unavailable. Only high-overlap matches are returned.
    latest_user = next(
        (message.content.strip() for message in reversed(request.messages)
         if message.role == "user"),
        "",
    )
    if not latest_user:
        raise HTTPException(status_code=400, detail="At least one user message is required.")
    knowledge_match = retrieve_answer(latest_user, KNOWLEDGE_ENTRIES)
    if knowledge_match:
        return {
            "reply": knowledge_match["answer"],
            "model": "FCT",
            "model_version": MODEL_VERSION or "knowledge-retrieval",
            "knowledge_used": True,
            "knowledge_source": knowledge_match["title"],
        }
    if MODEL is None or DEVICE is None:
        raise HTTPException(
            status_code=503,
            detail="FCT checkpoint is not available. Train FCT and set FCT_CHECKPOINT.",
        )

    # The checkpoint has a very short byte-level context window. Keep a
    # bounded system instruction and prioritize the latest user turn rather
    # than silently discarding system messages or blindly slicing the prompt.
    context_budget = max(1, MODEL.block_size - 1)
    system_text = "\n".join(
        message.content.strip()
        for message in request.messages
        if message.role == "system" and message.content.strip()
    )
    system_budget = min(160, max(0, context_budget // 3))
    system_bytes = system_text.encode("utf-8")[-system_budget:] if system_budget else b""
    suffix = b"\nFCT:"
    prefix = (b"System: " + system_bytes + b"\n") if system_bytes else b""
    user_label = b"User: "
    available_for_user = max(1, context_budget - len(prefix) - len(user_label) - len(suffix))
    user_bytes = latest_user.encode("utf-8")[-available_for_user:]
    prompt_bytes = prefix + user_label + user_bytes + suffix
    if len(prompt_bytes) > context_budget:
        prompt_bytes = prompt_bytes[-context_budget:]
    input_ids = torch.tensor([list(prompt_bytes)], dtype=torch.long, device=DEVICE)

    try:
        with MODEL_LOCK, torch.inference_mode():
            output = MODEL.generate(
                input_ids,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
            )
        generated_bytes = bytes(output[0, input_ids.shape[1]:].tolist())
        reply = generated_bytes.decode("utf-8", errors="replace")
        for stop in ("\nUser:", "\nFCT:"):
            if stop in reply:
                reply = reply.split(stop, 1)[0]
        reply = reply.strip()
        if not is_readable_response(reply):
            latest_user_text = next(
                (message.content for message in reversed(request.messages) if message.role == "user"),
                "",
            )
            reply = fallback_response(latest_user_text, RESPONSE_EXAMPLES)
        return {
            "reply": reply,
            "model": "FCT",
            "model_version": MODEL_VERSION or "unknown",
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"FCT inference failed: {type(exc).__name__}.",
        ) from exc
