from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import List, Optional
from summarizer import Summarizer, DEFAULT_MODEL
import gradio as gr

app = FastAPI(title="Text Summarizer (BART/T5)", version="1.0.0")

class SummarizeReq(BaseModel):
    text: str = Field(..., description="Long text to summarize")
    model_id: Optional[str] = Field(DEFAULT_MODEL, description="HF model id")
    min_length: Optional[int] = 40
    max_length: Optional[int] = 140
    temperature: Optional[float] = 1.0
    do_sample: Optional[bool] = False

class SummarizeBatchReq(BaseModel):
    texts: List[str] = Field(..., description="List of texts")
    model_id: Optional[str] = Field(DEFAULT_MODEL, description="HF model id")
    min_length: Optional[int] = 40
    max_length: Optional[int] = 140
    temperature: Optional[float] = 1.0
    do_sample: Optional[bool] = False

@app.post("/summarize")
def summarize(req: SummarizeReq):
    return Summarizer.summarize(
        text=req.text,
        model_id=req.model_id or DEFAULT_MODEL,
        min_length=req.min_length,
        max_length=req.max_length,
        temperature=req.temperature,
        do_sample=req.do_sample,
    )

@app.post("/summarize-batch")
def summarize_batch(req: SummarizeBatchReq):
    return Summarizer.summarize_batch(
        texts=req.texts,
        model_id=req.model_id or DEFAULT_MODEL,
        min_length=req.min_length,
        max_length=req.max_length,
        temperature=req.temperature,
        do_sample=req.do_sample,
    )

# Simple Gradio UI (served under FastAPI root)
def gradio_fn(text, model_id, min_len, max_len, do_sample):
    out = Summarizer.summarize(
        text=text,
        model_id=model_id,
        min_length=int(min_len),
        max_length=int(max_len),
        do_sample=bool(do_sample),
    )
    return out["summary"]

with gr.Blocks() as demo:
    gr.Markdown("""# Text Summarizer (BART/T5)
Type/paste your text and get a concise summary.
""")
    with gr.Row():
        text = gr.Textbox(label="Input text", lines=10)
    with gr.Row():
        model_id = gr.Dropdown(choices=[
            "facebook/bart-large-cnn",
            "t5-small",
            "t5-base",
            "google/mt5-base",
            "facebook/mbart-large-50-many-to-many-mmt",
        ], value="facebook/bart-large-cnn", label="Model")
        min_len = gr.Number(value=40, precision=0, label="min_length")
        max_len = gr.Number(value=140, precision=0, label="max_length")
        do_sample = gr.Checkbox(value=False, label="do_sample")
    btn = gr.Button("Summarize")
    out = gr.Textbox(label="Summary", lines=8)
    btn.click(gradio_fn, inputs=[text, model_id, min_len, max_len, do_sample], outputs=out)

@app.get("/")
def root():
    return {"message": "Go to /gradio for the UI, or use /summarize endpoints."}

app = gr.mount_gradio_app(app, demo, path="/gradio")
