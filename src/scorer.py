"""Exact entity occurrence scorer used for all three experiments."""
import argparse
import json
import unicodedata
from collections import Counter
from .common import ENTITY_TYPES, archive_path, load_test, read_jsonl, write_json

LABELS = ENTITY_TYPES + ["Overall"]


def parse_prediction(response):
    """Require exactly the specified JSON object/schema. No JSON repair."""
    try:
        data = json.loads(response)
        if not isinstance(data, dict) or set(data) != {"entities"}:
            return [], False
        if not isinstance(data["entities"], list):
            return [], False
        for entity in data["entities"]:
            if not isinstance(entity, dict) or set(entity) != {"text", "type"}:
                return [], False
            if not isinstance(entity["text"], str) or not entity["text"].strip():
                return [], False
            if entity["type"] not in ENTITY_TYPES:
                return [], False
        return data["entities"], True
    except (ValueError, TypeError):
        return [], False


def entity_counter(entities):
    """Match exact Unicode NFC-normalized entity text and type, using multiplicity."""
    return Counter((unicodedata.normalize("NFC", item["text"]), item["type"]) for item in entities)


def calculate_metrics(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate_predictions(test_data, predictions):
    if len(test_data) != len(predictions):
        raise ValueError("Prediction count does not match test rows")
    scores = {label: Counter() for label in LABELS}
    invalid_json = 0
    for row, response in zip(test_data, predictions):
        predicted, valid = parse_prediction(response)
        invalid_json += not valid
        gold = entity_counter(row["gold"]["entities"])
        pred = entity_counter(predicted)
        for category, entities in (("TP", gold & pred), ("FP", pred-gold), ("FN", gold-pred)):
            for (_, label), count in entities.items():
                scores[label][category] += count
                scores["Overall"][category] += count
    results = {label: calculate_metrics(c["TP"], c["FP"], c["FN"]) for label,c in scores.items()}
    results["invalid_json_rate"] = invalid_json / len(test_data)
    return results


def read_predictions(path, test):
    """Read raw records with ids or the submission's plain JSON objects."""
    rows = list(read_jsonl(path))
    if len(rows) != len(test):
        raise ValueError(f"Expected {len(test)} predictions, got {len(rows)}")
    if rows and "prediction" in rows[0]:
        if not all(row["id"] == gold["id"] for row,gold in zip(rows,test)):
            raise ValueError("Prediction IDs do not match original test order")
        return [row["prediction"] for row in rows]
    return [json.dumps(row, ensure_ascii=False) for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--archive")
    parser.add_argument("--revision")
    parser.add_argument("--test-reference", help="Optional private reference JSONL built from the source archive")
    parser.add_argument("--out")
    args = parser.parse_args()
    test = list(read_jsonl(args.test_reference)) if args.test_reference else load_test(archive_path(args.archive,args.revision))
    results = evaluate_predictions(test, read_predictions(args.predictions, test))
    print(json.dumps(results, indent=2))
    if args.out:
        write_json(args.out, results)


if __name__ == "__main__":
    main()
