"""Verify saved artefacts; optionally recompute all scores from original gold labels."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from .common import archive_path, load_test, read_jsonl, sentence_key
from .scorer import parse_prediction, evaluate_predictions, read_predictions
from .review_errors import sample_errors

def assert_close(actual, expected):
    if isinstance(expected, dict):
        for key,value in expected.items():
            assert_close(actual[key],value)
    elif isinstance(expected,list):
        assert len(actual)==len(expected)
        for a,b in zip(actual,expected):
            assert_close(a,b)
    elif isinstance(expected,(float,int)):
        assert math.isclose(actual,expected,rel_tol=1e-9,abs_tol=1e-9),(actual,expected)
    else:
        assert actual==expected,(actual,expected)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-only",action="store_true",help="Check files without downloading the dataset")
    parser.add_argument("--archive")
    parser.add_argument("--revision")
    parser.add_argument("--test-reference",help="Optional private reference JSONL; do not commit this file")
    args=parser.parse_args()
    results=Path("results")

    # Verify the original processed subset bytes before checking the contents.
    manifest=json.loads((results/"processed_data_manifest.json").read_text())
    for name, info in manifest.items():
        observed=hashlib.sha256((Path("data")/name).read_bytes()).hexdigest()
        assert observed==info["sha256"],f"Subset checksum mismatch: {name}"

    # Verify the exact, nested ablation subset and no train/validation overlap.
    main=list(read_jsonl("data/train_5000.jsonl"))
    small=list(read_jsonl("data/train_2500.jsonl"))
    val=list(read_jsonl("data/validation_500.jsonl"))
    assert len(main)==5000 and len(small)==2500 and len(val)==500
    assert small==main[:2500]
    train_keys={sentence_key([x["input"]]) for x in main}
    val_keys={sentence_key([x["input"]]) for x in val}
    assert len(train_keys)==5000 and len(val_keys)==500 and train_keys.isdisjoint(val_keys)
    assert sum(not x["output"]["entities"] for x in main)==466

    # Verify each preserved raw prediction and cleaned submission row.
    files={
        "baseline":("baseline_predictions.jsonl","baseline_results.json"),
        "fine_tuned":("fine_tuned_raw_predictions.jsonl","fine_tuned_results.json"),
        "ablation":("ablation_predictions.jsonl","ablation_results.json")
    }
    saved={}
    for name,(raw_path,metric_path) in files.items():
        raw=list(read_jsonl(results/raw_path))
        assert len(raw)==867 and [x["id"] for x in raw]==list(range(867))
        predictions=[x["prediction"] for x in raw]
        metrics=json.loads((results/metric_path).read_text())
        invalid=sum(not parse_prediction(p)[1] for p in predictions)
        assert_close(invalid/867,metrics["invalid_json_rate"])
        if all("inference_time" in x for x in raw):
            assert_close(sum(x["inference_time"] for x in raw),metrics["inference_time"])
        saved[name]=(predictions,metrics)
        print(name,"rows:",len(raw),"invalid:",invalid)

    submission=list(read_jsonl("predictions.jsonl"))
    assert submission==[{"entities":parse_prediction(p)[0]} for p in saved["fine_tuned"][0]]
    annotations=json.loads((results/"error_analysis_30.json").read_text())
    original_sample=json.loads((results/"error_review_30.json").read_text())
    assert len(annotations["annotations"])==30
    from collections import Counter
    assert dict(Counter(x["primary_category"] for x in annotations["annotations"]))==annotations["category_counts"]
    assert [x["id"] for x in original_sample]==[x["id"] for x in annotations["annotations"]]
    print("Local artifact checks passed.")

    if args.local_only:
        return

    test=list(read_jsonl(args.test_reference)) if args.test_reference else load_test(archive_path(args.archive,args.revision))
    assert len(test)==867 and [r["id"] for r in test]==list(range(867))
    test_keys={sentence_key([r["input"]]) for r in test}
    assert train_keys.isdisjoint(test_keys) and val_keys.isdisjoint(test_keys)
    for name,(predictions,recorded) in saved.items():
        metrics=evaluate_predictions(test,predictions)
        for key,value in metrics.items():
            assert_close(value,recorded[key])
        print(name,"recomputed scores match recorded results.")
    from .bootstrap import bootstrap_results
    intervals=bootstrap_results(test,saved["baseline"][0],saved["fine_tuned"][0])
    assert_close(intervals,json.loads((results/"bootstrap_results.json").read_text()))
    count,samples=sample_errors(test,saved["fine_tuned"][0])
    assert count==649 and samples==original_sample
    print("Bootstrap intervals, 30 sampled errors and test leakage checks passed.")

if __name__=="__main__":
    main()
