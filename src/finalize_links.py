"""Replace the repository's submission-link placeholders before pushing to GitHub."""
import argparse
from pathlib import Path
from urllib.parse import urlparse

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-user",required=True)
    parser.add_argument("--resume-url",required=True)
    parser.add_argument("--model-name",default="hindi-ner-qwen-lora")
    parser.add_argument("--dataset-name",default="hindi-ner-naamapadam-cleaned")
    args=parser.parse_args()
    if urlparse(args.resume_url).scheme not in ("http","https"):
        parser.error("Resume must use a public HTTP(S) link, not a local file path.")
    root=Path(__file__).resolve().parents[1]
    for path in (root/"README.md",root/"huggingface/model_card.md",root/"huggingface/dataset_card.md"):
        text=path.read_text(encoding="utf-8")
        text=text.replace("__HF_MODEL_REPO__",f"{args.hf_user}/{args.model_name}")
        text=text.replace("__HF_DATASET_REPO__",f"{args.hf_user}/{args.dataset_name}")
        text=text.replace("__RESUME_URL__",args.resume_url)
        path.write_text(text,encoding="utf-8")
    print("Submission links updated. Verify public access in a signed-out browser.")

if __name__=="__main__":
    main()
