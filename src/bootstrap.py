"""Reproduce the 2,000 paired row-bootstrap F1 confidence intervals."""
import argparse
import numpy as np
from .common import archive_path, load_test, read_jsonl, write_json
from .scorer import LABELS, entity_counter, parse_prediction, read_predictions

def sentence_counts(test, predictions):
    assert len(test) == len(predictions)
    counts = np.zeros((len(test),4,3),dtype=np.int64)
    for i,(row,response) in enumerate(zip(test,predictions)):
        gold = entity_counter(row["gold"]["entities"])
        pred = entity_counter(parse_prediction(response)[0])
        for j,category in enumerate((gold & pred,pred-gold,gold-pred)):
            for (_,label),count in category.items():
                counts[i,LABELS.index(label),j] += count
                counts[i,3,j] += count
    return counts

def get_f1(counts):
    tp,fp,fn = counts[:,0],counts[:,1],counts[:,2]
    return 2*tp / np.maximum(2*tp+fp+fn,1)

def bootstrap_results(test, baseline, fine):
    base_counts = sentence_counts(test,baseline)
    fine_counts = sentence_counts(test,fine)
    rng = np.random.default_rng(42)
    base_scores, fine_scores = [], []
    for _ in range(2000):
        indices = rng.integers(0,len(test),size=len(test))
        base_scores.append(get_f1(base_counts[indices].sum(axis=0)))
        fine_scores.append(get_f1(fine_counts[indices].sum(axis=0)))
    base_scores, fine_scores = np.array(base_scores),np.array(fine_scores)
    gain = fine_scores-base_scores
    return {label:{
        "baseline_f1_ci":(np.percentile(base_scores[:,i],[2.5,97.5])*100).tolist(),
        "fine_tuned_f1_ci":(np.percentile(fine_scores[:,i],[2.5,97.5])*100).tolist(),
        "gain_ci":(np.percentile(gain[:,i],[2.5,97.5])*100).tolist(),
        } for i,label in enumerate(LABELS)}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",default="results/baseline_predictions.jsonl")
    parser.add_argument("--fine",default="results/fine_tuned_raw_predictions.jsonl")
    parser.add_argument("--archive")
    parser.add_argument("--revision")
    parser.add_argument("--test-reference")
    parser.add_argument("--out",default="work/bootstrap_results.json")
    args = parser.parse_args()
    test = list(read_jsonl(args.test_reference)) if args.test_reference else load_test(archive_path(args.archive,args.revision))
    results=bootstrap_results(test,read_predictions(args.baseline,test),read_predictions(args.fine,test))
    write_json(args.out,results)
    print(results)

if __name__ == "__main__":
    main()
