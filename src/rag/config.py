import gc

import torch
from qdrant_client import models

RETRIEVAL_TOP_K = 25
RERANK_TOP_N = 3

XML_PAYLOAD_INDEXES = (
    ("metadata.parent", models.PayloadSchemaType.KEYWORD),
    ("metadata.depth", models.PayloadSchemaType.INTEGER),
    ("metadata.xpath", models.PayloadSchemaType.TEXT),
    ("metadata.doc_id", models.PayloadSchemaType.KEYWORD),
)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_preferred_dtype(device: torch.device | None = None) -> torch.dtype:
    dev = device or get_device()
    if dev.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if dev.type == "mps":
        return torch.float16
    return torch.float32


def cleanup_vram(model=None) -> None:
    if model is not None:
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()
