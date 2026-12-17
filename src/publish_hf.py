"""Publish the saved LoRA adapter(s) and exact processed dataset to Hugging Face.

Authenticate locally with hf auth login, or in Colab with notebook_login().
No GPU is used. This command creates public repositories under your account.
"""
import argparse
import json
import shutil
import tempfile
from pathlib import Path
from .common import MODEL_ID,write_json

ADAPTER_FILES={
    "adapter_config.json","adapter_model.safetensors","adapter_model.bin",
    "tokenizer.json","tokenizer_config.json","special_tokens_map.json","added_tokens.json",
    "vocab.json","merges.txt","chat_template.jinja","chat_template.json","generation_config.json"
}

def copy_adapter(source,dest):
    source=Path(source)
    configuration=json.loads((source/"adapter_config.json").read_text())
    if configuration["base_model_name_or_path"]!=MODEL_ID or configuration.get("r")!=16:
        raise ValueError("Adapter configuration does not match the experiment")
    if not any((source/x).is_file() for x in ("adapter_model.safetensors","adapter_model.bin")):
        raise FileNotFoundError("Missing trained adapter weights")
    dest.mkdir(parents=True,exist_ok=True)
    for filename in ADAPTER_FILES:
        if (source/filename).is_file():
            shutil.copy2(source/filename,dest/filename)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-dir",required=True)
    parser.add_argument("--ablation-dir",help="Optional separately trained 2500-row adapter")
    parser.add_argument("--model-name",default="hindi-ner-qwen-lora")
    parser.add_argument("--dataset-name",default="hindi-ner-naamapadam-cleaned")
    parser.add_argument("--confirm-public",action="store_true",
                        help="Confirm that the two public repos should be created")
    args=parser.parse_args()
    if not args.confirm_public:
        parser.error("Use --confirm-public to publish the selected artifacts.")
    from huggingface_hub import HfApi
    api=HfApi()
    username=api.whoami()["name"]
    model_repo=f"{username}/{args.model_name}"
    dataset_repo=f"{username}/{args.dataset_name}"
    root=Path(__file__).resolve().parents[1]

    def card(name):
        return (root/"huggingface"/name).read_text(encoding="utf-8").replace(
            "__HF_MODEL_REPO__",model_repo).replace("__HF_DATASET_REPO__",dataset_repo)

    # Stage and validate both uploads before making public changes.
    with tempfile.TemporaryDirectory() as tmp:
        stage=Path(tmp)
        model_dir,dataset_dir=stage/"model",stage/"dataset"
        copy_adapter(args.adapter_dir,model_dir)
        if args.ablation_dir:
            copy_adapter(args.ablation_dir,model_dir/"ablation_2500")
        model_card=card("model_card.md")
        if args.ablation_dir:
            model_card += "\nThe separately trained 2,500-row ablation adapter is available in the `ablation_2500/` subfolder.\n"
        (model_dir/"README.md").write_text(model_card,encoding="utf-8")
        dataset_dir.mkdir()
        for name in ("train_5000.jsonl","train_2500.jsonl","validation_500.jsonl"):
            shutil.copy2(root/"data"/name,dataset_dir/name)
        (dataset_dir/"README.md").write_text(card("dataset_card.md"),encoding="utf-8")
        api.create_repo(repo_id=model_repo,repo_type="model",private=False,exist_ok=True)
        api.upload_folder(repo_id=model_repo,repo_type="model",folder_path=model_dir,commit_message="Publish Hindi NER LoRA adapter and model card")
        api.create_repo(repo_id=dataset_repo,repo_type="dataset",private=False,exist_ok=True)
        api.upload_folder(repo_id=dataset_repo,repo_type="dataset",folder_path=dataset_dir,commit_message="Publish audited Hindi NER training and validation splits")

    # Print only public links, never an access token.
    links={"model":f"https://huggingface.co/{model_repo}","dataset":f"https://huggingface.co/datasets/{dataset_repo}"}
    write_json(root/"hf_links.json",links)
    print("Model repository:",links["model"])
    print("Dataset repository:",links["dataset"])
    print("Check that both repositories are publicly accessible before submitting.")

if __name__=="__main__":
    main()
