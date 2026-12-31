"""Local attention inspector for a fixed, untrained encoder-decoder."""

from pathlib import Path
from typing import Annotated

import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from .core.transformer import Transformer

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="Attentify", version="0.2.0", redoc_url=None)
Token = Annotated[int, Field(strict=True, ge=0, lt=32)]
Sequence = Annotated[list[Token], Field(min_length=1, max_length=32)]


class Probe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: Sequence
    target: Sequence


with torch.random.fork_rng(devices=[]):
    torch.random.default_generator.manual_seed(42)
    model = Transformer(
        32, 32, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_len=32
    ).eval()


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "app/static/index.html")


@app.get("/study", include_in_schema=False)
def study():
    return FileResponse(ROOT / "docs/index.html")


@app.get("/health")
def health():
    return {"status": "ok", "trained": False}


@app.post("/api/attention")
def inspect_attention(probe: Probe):
    with torch.inference_mode():
        weights = model.get_attention_weights(
            torch.tensor([probe.source]), torch.tensor([probe.target])
        )
    return {name: tensor[0].tolist() for name, tensor in weights.items()}


@app.get("/lab.html", include_in_schema=False)
def scalar_lab():
    return FileResponse(ROOT / "docs/lab.html")
