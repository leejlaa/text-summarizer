# Text Summarizer (Hugging Face BART/T5)

Production-ready summarization microservice + CLI using Hugging Face Transformers.
- **Models**: `facebook/bart-large-cnn` (default), `t5-small`, `t5-base`, or any seq2seq summarization model
- **API**: FastAPI (`/summarize` for single text, `/summarize-batch` for multiple)
- **CLI**: `python summarize.py -t "your text"`
- **UI** (optional): Gradio demo at `/`

> ⚠️ First run downloads model weights from Hugging Face (internet required). Subsequent runs use the local cache at `~/.cache/huggingface/`.

---

## 1) Quickstart

```bash
# 1. Create venv (recommended)
python3 -m venv .venv && source .venv/bin/activate

# 2. Install dependencies
pip install -U pip
pip install -r requirements.txt

# 3. Run API
uvicorn app:app --host 0.0.0.0 --port 8000 --reload

# 4. Test (single text)
curl -X POST "http://localhost:8000/summarize"   -H "Content-Type: application/json"   -d '{"text": "Apple is looking at buying U.K. startup for $1 billion"}'
```

Response:
```json
{"summary": "...", "model_id": "facebook/bart-large-cnn", "tokens_in": 14, "tokens_out": 13, "latency_ms": 120}
```

### Batch example
```bash
curl -X POST "http://localhost:8000/summarize-batch"   -H "Content-Type: application/json"   -d '{"texts": ["long text 1...", "long text 2..."], "min_length": 40, "max_length": 140}'
```

### CLI example
```bash
python summarize.py -f samples/elon-mars.txt -m facebook/bart-large-cnn -o output.txt
```

---

## 2) Project layout

```
text-summarizer-bart-t5/
├── app.py                # FastAPI service (single + batch endpoints)
├── summarizer.py         # Lazy-loading pipeline wrapper
├── summarize.py          # CLI tool
├── requirements.txt
├── Dockerfile
├── samples/
│   └── elon-mars.txt
└── README.md
```

---

## 3) Tuning knobs

- **Model**: `model_id` in request body. Defaults to `facebook/bart-large-cnn`.
- **Lengths**: `min_length` and `max_length`. Default: 40–140 tokens.
- **Prompting (T5)**: For T5 models, the wrapper prefixes text with `summarize: ` automatically.
- **Truncation**: Long inputs are truncated to `max_input_tokens` (default 1024 for BART).
- **Device**: Auto-selects GPU if available (`cuda`), else CPU. Set env var `FORCE_DEVICE=cuda`/`cpu` to override.

---

## 4) Docker (optional)

```bash
# Build
docker build -t text-summarizer .

# Run
docker run -p 8000:8000 text-summarizer

# Test
curl -X POST "http://localhost:8000/summarize" -H "Content-Type: application/json" -d '{"text":"... long text ..."}'
```

> If running on GPU, use a CUDA base and `--gpus all`. See notes in Dockerfile.

---

## 5) Gradio UI (optional)
After starting the server (`uvicorn app:app ...`), open `http://localhost:8000/` for a simple UI.

---

## 6) Notes & Tips

- **Languages**: BART/T5 are strongest on English. For other languages, try multilingual models like `google/mt5-base`, `facebook/mbart-large-50-many-to-many-mmt`, or specialized summarization models from HF Hub.
- **Long documents**: Consider chunking (e.g., split by paragraph/sentences) and summarize-then-combine (map-reduce).
- **Throughput**: Use `/summarize-batch` with `batch_size > 1` on GPU. You can also run multiple `uvicorn` workers.
- **Determinism**: Set `do_sample=false` for deterministic summaries (default here). For more variety, set `do_sample=true` and adjust `temperature`, `top_p`, `top_k`.
- **Safety**: This is a text transformer; it may produce inaccurate content. Always review critical outputs.

---

## 7) API schema

```
POST /summarize
Body: {
  "text": "str",
  "model_id": "str?",
  "min_length": "int?",
  "max_length": "int?",
  "temperature": "float?",
  "do_sample": "bool?"
}

POST /summarize-batch
Body: {
  "texts": ["str", ...],
  "model_id": "str?",
  "min_length": "int?",
  "max_length": "int?",
  "temperature": "float?",
  "do_sample": "bool?"
}
```
