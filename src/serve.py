"""
FastAPI Serving Endpoint
=========================
Loads the fine-tuned model (base + LoRA adapter) and serves
predictions via a REST API.

Endpoints:
  POST /generate  — generate response using fine-tuned model
  GET  /health    — health check

Usage:
  uv run uvicorn src.serve:app --port 8001
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler


# Global model references (loaded once at startup)
_model = None
_tokenizer = None

MODEL_NAME = "mlx-community/Llama-3.2-3B-Instruct-4bit"
ADAPTER_PATH = str(Path(__file__).parent.parent / "adapters")

SYSTEM_PROMPT = (
    "You are a procurement domain expert with deep knowledge of "
    "procurement policies, approval processes, supplier management, "
    "contract lifecycle, and public sector procurement regulations."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model at startup, cleanup at shutdown."""
    global _model, _tokenizer

    adapter_file = Path(ADAPTER_PATH) / "adapters.safetensors"
    if adapter_file.exists():
        print(f"Loading fine-tuned model with adapter from {ADAPTER_PATH}...")
        _model, _tokenizer = load(MODEL_NAME, adapter_path=ADAPTER_PATH)
        print("Fine-tuned model loaded.")
    else:
        print("No adapter found, loading base model...")
        _model, _tokenizer = load(MODEL_NAME)
        print("Base model loaded (no fine-tuning applied).")

    yield

    _model = None
    _tokenizer = None


app = FastAPI(
    title="LLM Fine-Tuning API",
    description="Serves the LoRA fine-tuned procurement domain model",
    lifespan=lifespan,
)


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.1


class GenerateResponse(BaseModel):
    response: str
    model: str
    adapter_used: bool


@app.post("/generate", response_model=GenerateResponse)
def generate_response(request: GenerateRequest):
    """Generate a response using the fine-tuned model."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": request.prompt},
    ]
    prompt = _tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    response = generate(
        _model,
        _tokenizer,
        prompt=prompt,
        max_tokens=request.max_tokens,
        sampler=make_sampler(temp=request.temperature),
        verbose=False,
    )

    adapter_used = (Path(ADAPTER_PATH) / "adapters.safetensors").exists()

    return GenerateResponse(
        response=response,
        model=MODEL_NAME,
        adapter_used=adapter_used,
    )


@app.get("/health")
def health():
    """Health check endpoint."""
    return {
        "status": "healthy" if _model is not None else "loading",
        "model": MODEL_NAME,
        "adapter_path": ADAPTER_PATH,
    }
