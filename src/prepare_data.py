"""Reproduce the original audit, cleaning, samples and leakage checks."""
import argparse
import random
from collections import Counter
from pathlib import Path
from .common import (archive_path, read_split, sentence_key, has_invalid_bio,
                     VALID_TAGS, convert_example, read_jsonl, write_jsonl, write_json, SEED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", help="Optional local original hi_IndicNER_v1.0.zip")
    parser.add_argument("--revision", help="Optional upstream dataset commit")
    parser.add_argument("--out", default="work/prepared")
    args = parser.parse_args()
    archive = archive_path(args.archive, args.revision)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Scan all three original splits before cleaning.
    split_counts = {}
    audit = Counter()
    tag_counts = Counter()
    for split in ("train", "validation", "test"):
        counts = Counter()
        for row in read_split(archive, split):
            words, tags = row["words"], row["ner"]
            counts[sentence_key(words)] += 1
            if split == "train":
                audit["empty_rows"] += not words
                audit["length_mismatches"] += len(words) != len(tags)
                audit["invalid_labels"] += sum(tag not in VALID_TAGS for tag in tags)
                audit["invalid_bio_rows"] += has_invalid_bio(tags)
                audit["no_entity_rows"] += bool(tags) and all(tag == "O" for tag in tags)
                tag_counts.update(tags)
        split_counts[split] = counts
    original = {split: sum(c.values()) for split, c in split_counts.items()}
    assert original == {"train": 985787, "validation": 13460, "test": 867}
    assert not any(audit[k] for k in ("empty_rows", "length_mismatches", "invalid_labels"))
    duplicates = {s: sum(c.values()) - len(c) for s, c in split_counts.items()}
    pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
    overlaps = {f"{a}_vs_{b}": len(split_counts[a].keys() & split_counts[b].keys()) for a,b in pairs}
    test_keys = set(split_counts["test"])
    val_keys = set(split_counts["validation"])
    del split_counts

    # The order of these rules matters: each removed row is counted once.
    clean_stats = {}
    accepted_keys = {}
    for split in ("train", "validation"):
        seen = set()
        stats = Counter()
        def clean_rows():
            for row in read_split(archive, split):
                key = sentence_key(row["words"])
                if key in test_keys:
                    stats["Test overlap"] += 1
                elif split == "train" and key in val_keys:
                    stats["Validation overlap"] += 1
                elif split == "train" and has_invalid_bio(row["ner"]):
                    stats["Invalid BIO"] += 1
                elif key in seen:
                    stats["Duplicates"] += 1
                else:
                    seen.add(key)
                    stats["Accepted rows"] += 1
                    yield row
        write_jsonl(out/f"clean_{split}.jsonl", clean_rows())
        assert sum(stats.values()) == original[split]
        clean_stats[split] = dict(stats)
        accepted_keys[split] = seen

    # Assert exact normalized disjointness after cleaning.
    assert accepted_keys["train"].isdisjoint(test_keys)
    assert accepted_keys["validation"].isdisjoint(test_keys)
    assert accepted_keys["train"].isdisjoint(accepted_keys["validation"])

    # The original experiment sampled cleaned training row indices, then shuffled.
    rng = random.Random(SEED)
    selected = set(rng.sample(range(clean_stats["train"]["Accepted rows"]), 5000))
    training = [convert_example(row) for i, row in enumerate(read_jsonl(out/"clean_train.jsonl")) if i in selected]
    rng.shuffle(training)
    assert len(training) == 5000
    validation = random.Random(SEED).sample(
        [convert_example(row, repair=True) for row in read_jsonl(out/"clean_validation.jsonl")], 500
    )
    write_jsonl(out/"train_5000.jsonl", training)
    write_jsonl(out/"train_2500.jsonl", training[:2500])
    write_jsonl(out/"validation_500.jsonl", validation)

    # Reproduce the twenty-example training-label inspection sample.
    rng = random.Random(SEED)
    samples = []
    for index, row in enumerate(read_jsonl(out/"clean_train.jsonl")):
        if index < 20:
            samples.append((index, row))
        else:
            position = rng.randint(0, index)
            if position < 20:
                samples[position] = (index, row)
    write_json(out/"training_noise_sample_20.json", [
        {"cleaned_row_index": i, **convert_example(row)} for i,row in samples
    ])

    report = {
        "source_archive": str(archive),
        "rows": original,
        "duplicate_rows": duplicates,
        "cross_split_unique_overlaps": overlaps,
        "train_quality": dict(audit),
        "tag_distribution": dict(tag_counts),
        "cleaning_counts": clean_stats,
        "post_cleaning_overlaps": {f"{a}_vs_{b}": 0 for a,b in pairs},
        "training_examples": len(training),
        "training_no_entities": sum(not x["output"]["entities"] for x in training),
        "ablation_examples": 2500,
        "validation_examples": len(validation),
        "seed": SEED,
    }
    write_json(out/"data_audit.json", report)
    print(report)
    print("Prepared files saved in", out)


if __name__ == "__main__":
    main()
