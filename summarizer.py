import os
import re
import time
from typing import List, Dict, Any

import torch
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "facebook/bart-large-cnn")
FORCE_DEVICE = os.getenv("FORCE_DEVICE")  # "cuda" / "cpu" / None


def clean_text(text: str) -> str:
    """
    Clean input text to avoid garbled summaries:
    - Remove non-UTF8 chars
    - Strip strange symbols (e.g., from PDFs)
    - Normalize whitespace
    """
    if not text:
        return ""

    # Ensure UTF-8 encoding
    text = text.encode("utf-8", "ignore").decode("utf-8")

    # Replace unusual characters with space
    text = re.sub(r"[^a-zA-Z0-9À-ž.,!?;:'\"()\\-\\s]", " ", text)

    # Collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


class Summarizer:
    _pipe_cache: Dict[str, Any] = {}

    @staticmethod
    def _get_device():
        if FORCE_DEVICE:
            return 0 if FORCE_DEVICE == "cuda" else -1
        return 0 if torch.cuda.is_available() else -1

    @classmethod
    def get_pipeline(cls, model_id: str = DEFAULT_MODEL):
        if model_id in cls._pipe_cache:
            return cls._pipe_cache[model_id]

        device = cls._get_device()
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
        pipe = pipeline(
            "summarization",
            model=model,
            tokenizer=tokenizer,
            device=device,
            framework="pt",
        )
        cls._pipe_cache[model_id] = pipe
        return pipe

    @classmethod
    def summarize(
        cls,
        text: str,
        model_id: str = DEFAULT_MODEL,
        min_length: int = 40,
        max_length: int = 140,
        temperature: float = 1.0,
        do_sample: bool = False,
    ) -> Dict[str, Any]:
        start = time.time()
        pipe = cls.get_pipeline(model_id)

        text = clean_text(text)  

        # T5 models require "summarize:" prefix
        if model_id.lower().startswith("t5") or "t5" in model_id.lower():
            if not text.lower().startswith("summarize:"):
                text = "summarize: " + text

        out = pipe(
            text,
            min_length=min_length,
            max_length=max_length,
            do_sample=do_sample,
            temperature=temperature,
            truncation=True,
        )[0]["summary_text"]

        latency_ms = int((time.time() - start) * 1000)
        tokens_in = len(text.split())
        tokens_out = len(out.split())
        return {
            "summary": out,
            "model_id": model_id,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "latency_ms": latency_ms,
        }

    @classmethod
    def summarize_batch(
        cls,
        texts: List[str],
        model_id: str = DEFAULT_MODEL,
        min_length: int = 40,
        max_length: int = 140,
        temperature: float = 1.0,
        do_sample: bool = False,
    ) -> Dict[str, Any]:
        start = time.time()
        pipe = cls.get_pipeline(model_id)

        processed = []
        for t in texts:
            t = clean_text(t)  # ✅ auto-clean each text
            if model_id.lower().startswith("t5") or "t5" in model_id.lower():
                if not t.lower().startswith("summarize:"):
                    t = "summarize: " + t
            processed.append(t)

        outputs = pipe(
            processed,
            min_length=min_length,
            max_length=max_length,
            do_sample=do_sample,
            temperature=temperature,
            truncation=True,
        )
        summaries = [o["summary_text"] for o in outputs]
        latency_ms = int((time.time() - start) * 1000)
        tokens_in = sum(len(t.split()) for t in processed)
        tokens_out = sum(len(s.split()) for s in summaries)
        return {
            "summaries": summaries,
            "model_id": model_id,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "latency_ms": latency_ms,
        }
