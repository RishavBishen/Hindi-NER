"""Compare the same 500 Hindi training sentences, not the test set."""
import argparse
from .common import MODEL_ID, read_jsonl

def main():
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-file", default="data/train_5000.jsonl")
    args = parser.parse_args()
    sentences = [row["input"] for row in list(read_jsonl(args.training_file))[:500]]
    words = sum(len(text.split()) for text in sentences)
    for name in (MODEL_ID, "HuggingFaceTB/SmolLM2-360M-Instruct"):
        tokenizer = AutoTokenizer.from_pretrained(name)
        total = sum(len(tokenizer.encode(text, add_special_tokens=False)) for text in sentences)
        print(name, "average tokens:", round(total/len(sentences), 2),
              "tokens/word:", round(total/words, 2))

if __name__ == "__main__":
    main()
