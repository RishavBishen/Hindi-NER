"""Recreate the random 30-case review sample from the saved main predictions."""
import argparse
import random
from .common import archive_path,load_test,read_jsonl,write_json
from .scorer import read_predictions,entity_counter,parse_prediction

def sample_errors(test,predictions):
    errors=[]
    for row,response in zip(test,predictions):
        predicted,valid=parse_prediction(response)
        gold=entity_counter(row["gold"]["entities"])
        pred=entity_counter(predicted)
        missing,extra=gold-pred,pred-gold
        if not valid or missing or extra:
            errors.append({
                "id":row["id"],"sentence":row["input"],
                "gold_entities":row["gold"]["entities"],"predicted_entities":predicted,"valid_json":valid,
                "missing_entities":[{"text":t,"type":l} for t,l in missing.elements()],
                "extra_entities":[{"text":t,"type":l} for t,l in extra.elements()],
                "raw_prediction":response
            })
    return len(errors),random.Random(42).sample(errors,30)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions",default="results/fine_tuned_raw_predictions.jsonl")
    parser.add_argument("--archive")
    parser.add_argument("--revision")
    parser.add_argument("--test-reference")
    parser.add_argument("--out",default="work/error_review_30.json")
    args=parser.parse_args()
    test=list(read_jsonl(args.test_reference)) if args.test_reference else load_test(archive_path(args.archive,args.revision))
    count,samples=sample_errors(test,read_predictions(args.predictions,test))
    write_json(args.out,samples)
    print(f"Incorrect rows: {count}; sampled: {len(samples)}")

if __name__=="__main__":
    main()
