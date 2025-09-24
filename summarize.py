import argparse
from pathlib import Path
from summarizer import Summarizer, DEFAULT_MODEL

def main():
    p = argparse.ArgumentParser(description="CLI Text Summarizer (BART/T5)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("-t", "--text", type=str, help="Raw text to summarize")
    g.add_argument("-f", "--file", type=str, help="Path to text file")
    p.add_argument("-m", "--model", type=str, default=DEFAULT_MODEL, help="HF model id")
    p.add_argument("--min_length", type=int, default=40)
    p.add_argument("--max_length", type=int, default=140)
    p.add_argument("-o", "--out", type=str, help="Optional path to save summary")
    args = p.parse_args()

    if args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    else:
        text = args.text

    result = Summarizer.summarize(
        text=text,
        model_id=args.model,
        min_length=args.min_length,
        max_length=args.max_length,
    )
    summary = result["summary"]
    if args.out:
        Path(args.out).write_text(summary, encoding="utf-8")
        print(f"Saved summary to {args.out}")
    else:
        print(summary)

if __name__ == "__main__":
    main()
