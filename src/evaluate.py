"""Generate predictions and score the original test split using fixed decoding."""
import argparse
import json
import time
from pathlib import Path
from .common import (MODEL_ID, MAX_NEW_TOKENS, make_prompt, archive_path, load_test,
                     read_jsonl, write_jsonl, write_json, versions)
from .scorer import evaluate_predictions, parse_prediction

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", help="Local adapter folder or published HF model repository. Omit for baseline.")
    parser.add_argument("--adapter-revision", help="Optional commit of published adapter")
    parser.add_argument("--archive")
    parser.add_argument("--revision", help="Optional dataset revision")
    parser.add_argument("--out", required=True)
    parser.add_argument("--resume", action="store_true", help="Resume same adapter/data run only")
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from tqdm.auto import tqdm

    assert torch.cuda.is_available(), "Use GPU FP16 to match the original evaluation conditions."
    test = load_test(archive_path(args.archive,args.revision))
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    raw_path = out/"raw_predictions.jsonl"
    run = {"base_model":MODEL_ID, "adapter":args.adapter, "adapter_revision":args.adapter_revision,
           "dataset_revision":args.revision, "max_new_tokens":MAX_NEW_TOKENS,
           "do_sample":False, "dtype":"float16"}
    manifest = out/"run_config.json"

    # Guard against accidentally appending predictions from another experiment.
    records = []
    if raw_path.exists():
        if not args.resume:
            raise FileExistsError("Prediction file exists; use a new output directory or --resume.")
        if not manifest.exists() or json.loads(manifest.read_text()) != run:
            raise ValueError("Saved inference configuration differs from requested run.")
        records = list(read_jsonl(raw_path))
        assert len(records) <= len(test)
        assert all(r["id"] == gold["id"] for r,gold in zip(records,test))
    write_json(manifest,run)
    write_json(out/"environment.json",versions())

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to("cuda")
    if args.adapter:
        model = PeftModel.from_pretrained(model,args.adapter,revision=args.adapter_revision)
    model.eval()
    model.config.use_cache = True

    # Serial generation with CUDA synchronization matches the recorded evaluation.
    with raw_path.open("a",encoding="utf-8") as file:
        for row in tqdm(test[len(records):], initial=len(records), total=len(test)):
            torch.cuda.synchronize()
            start = time.perf_counter()
            prompt = make_prompt(tokenizer,row["input"])
            inputs = tokenizer(prompt,return_tensors="pt",add_special_tokens=False).to("cuda")
            with torch.inference_mode():
                output = model.generate(**inputs,max_new_tokens=MAX_NEW_TOKENS,
                                        do_sample=False,pad_token_id=tokenizer.pad_token_id)
            prediction = tokenizer.decode(output[0,inputs["input_ids"].shape[1]:],
                                           skip_special_tokens=True).strip()
            torch.cuda.synchronize()
            record = {"id":row["id"],"prediction":prediction,"inference_time":time.perf_counter()-start}
            file.write(json.dumps(record,ensure_ascii=False)+"\n")
            file.flush()
            records.append(record)

    predictions = [row["prediction"] for row in records]
    results = evaluate_predictions(test,predictions)
    results["total_predictions"] = len(records)
    results["inference_time"] = sum(row["inference_time"] for row in records)
    results["average_tokens"] = sum(len(tokenizer.encode(row["input"],add_special_tokens=False)) for row in test)/len(test)
    write_json(out/"metrics.json",results)
    # Invalid raw JSON is represented by empty entities in the required submission.
    # Raw outputs remain available to reproduce invalid JSON rate.
    write_jsonl(out/"predictions.jsonl",({"entities":parse_prediction(p)[0]} for p in predictions))
    print(json.dumps(results,indent=2))

if __name__ == "__main__":
    main()
