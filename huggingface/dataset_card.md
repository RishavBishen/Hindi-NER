---
language:
- hi
task_categories:
- text-generation
- token-classification
pretty_name: Hindi NER — Naamapadam cleaned subsets
tags:
- hindi
- named-entity-recognition
- json
configs:
- config_name: main
  default: true
  data_files:
  - split: train
    path: train_5000.jsonl
  - split: validation
    path: validation_500.jsonl
- config_name: ablation
  data_files:
  - split: train
    path: train_2500.jsonl
  - split: validation
    path: validation_500.jsonl
---

# Hindi NER — Cleaned Naamapadam training subsets

**Prepared by:** Rishav Bishen

From [AI4Bharat Naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam), Hindi archive `data/hi_IndicNER_v1.0.zip`. Original dataset and paper: [Naamapadam](https://arxiv.org/abs/2212.10168). The upstream public card states CC0-1.0, while the legacy [loader script](https://huggingface.co/datasets/ai4bharat/naamapadam/blob/main/naamapadam.py) contains a CC BY-NC 4.0 license field. This discrepancy is disclosed; refer to the upstream repository terms. No additional independent license claim is made here.

- [Code and report](https://github.com/RishavBishen/Hindi-NER)
- [Trained adapter](https://huggingface.co/RishavBishen/hindi-ner-qwen-lora)

## Data format and subsets

Each row contains a Hindi input sentence and JSON named-entity output with PER, ORG or LOC labels.

```json
{"input":"ऋषभ पटना में रहता है ।","output":{"entities":[{"text":"ऋषभ","type":"PER"},{"text":"पटना","type":"LOC"}]}}
```

The example is illustrative, not a new training row.

| File | Rows | No-entity rows | PER mentions | ORG mentions | LOC mentions |
|---|---:|---:|---:|---:|---:|
| `train_2500.jsonl` | 2,500 | 218 | 1,908 | 1,736 | 1,824 |
| `train_5000.jsonl` | 5,000 | 466 | 3,945 | 3,451 | 3,658 |
| `validation_500.jsonl` | 500 | 43 | 377 | 349 | 354 |

The `ablation` configuration is exactly the first 2,500 examples of the full shuffled 5,000-row sample. Both configurations use the same 500-row validation sample. This dataset intentionally contains no test sentences or test gold labels.

## Processing

I read the original JSON-lines archive directly to avoid the legacy script compatibility issue. The downloaded files contain 985,787 train, 13,460 validation and 867 test rows. The upstream card's Hindi test row count is outdated (437); the actual 867 matched the task.

Sentence identity uses SHA-256 of NFC-normalized and whitespace-collapsed joined words. Original unique overlaps were 16 (train–test), 357 (validation–test), and 559 (train–validation).

| Sequential removal rule | Train removed | Validation removed |
|---|---:|---:|
| Test overlap | 20 | 357 |
| Original validation overlap | 670 | — |
| Invalid BIO transitions | 3,822 | — |
| Duplicate sentence | 22,391 | 5 |
| Remaining | 958,884 | 13,098 |

Raw scan: 3,825 invalid BIO rows, no empty rows, no length mismatches, and no unknown labels in training. Removal categories are mutually exclusive. After cleaning, the three splits had zero exact normalized overlap. The source labels can still be wrong semantically; they were not globally relabelled. Examples include merged organisation names and generic phrases incorrectly labelled as locations.

The main training indices were drawn without replacement with seed 42 from cleaned training rows, read in source order and then shuffled with the same RNG. The validation sample was obtained using a separate seed-42 random sample from cleaned validation; malformed I-X transitions were interpreted as new B-X spans. The BIO sequences were converted to JSON with exact joined-word spans. No test row was used in training or validation.

## Reproducibility

The linked GitHub repository includes `src/prepare_data.py`, the original notebook, the audit counts and exact processed-file SHA-256 digests.

| File | SHA-256 |
|---|---|
| `train_2500.jsonl` | `295a998e710ca0b6cb77dcc5d68967d4281616a5d100b289c424e938e873d01d` |
| `train_5000.jsonl` | `21d158fae421e0f203e7de6ce5d2ff058310ee738ffb175b2a4c4454a3c00bd7` |
| `validation_500.jsonl` | `977ef002b08229dde10530215de3e3ddf0a27d176091ae065a1cbfb34bf2eb4c` |

This dataset is intended for research and experimentation. Training and validation labels are noisy machine-projected annotations and should not be treated as human-verified gold. The source copyright and attribution remain with the original dataset and contributors.
