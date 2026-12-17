# Hindi Named Entity Recognition with Qwen2.5 and LoRA

**Rishav Bishen — AI Research Intern take-home assessment**

- [GitHub profile](https://github.com/RishavBishen)
- [Fine-tuned model on Hugging Face](https://huggingface.co/RishavBishen/hindi-ner-qwen-lora)
- [Processed training dataset on Hugging Face](https://huggingface.co/datasets/RishavBishen/hindi-ner-naamapadam-cleaned)
- [Resume](https://drive.google.com/file/d/16w5aVwgfeKz445zgc9OFbmRLpY0sUzz7/view?usp=sharing)

## Overview

I fine-tuned a small instruction model to extract person (PER), organisation (ORG) and location (LOC) entities from Hindi sentences and return JSON. I used the original Naamapadam Hindi archive, audited label noise and cross-split overlaps, prepared reproducible subsets, and trained two independent LoRA adapters on a free Google Colab Tesla T4. All 867 original test sentences were evaluated in their original order.

The main model improved overall entity-level F1 from **8.15% to 52.44%** (+44.29 percentage points). Invalid JSON decreased from 21.80% to 1.27%. The model still misses entities and has span/type errors; the improvement does not imply production readiness.

## 1. Dataset audit and preparation

Source: [ai4bharat/naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam), Hindi archive `data/hi_IndicNER_v1.0.zip`. The old loader uses a dataset script unsupported by the current viewer; I downloaded the official archive directly and processed its original JSON lines (`words`, `ner`). This does not substitute another dataset.

| Original split | Rows | Unique normalized sentences | Duplicate rows |
|---|---:|---:|---:|
| Train | 985,787 | 963,172 | 22,615 |
| Validation | 13,460 | 13,455 | 5 |
| Test | 867 | 864 | 3 |

### Dataset card discrepancies

- The upstream card's Hindi split table lists 437 test rows and marks its table as needing an update. The actual archived Hindi test file contains 867, matching the assessment. I used all 867.
- The displayed data example uses numeric NER labels; the raw ZIP uses string BIO tags, e.g. `B-PER`, `I-PER`, `O`. The loader script maps raw fields to its own schema. I used the raw representation.
- The public dataset card lists CC0-1.0 (also stated in the assessment). The legacy [loader script](https://huggingface.co/datasets/ai4bharat/naamapadam/blob/main/naamapadam.py) declares CC BY-NC 4.0 in its internal license field. This is a metadata inconsistency; the processed dataset card preserves that disclosure and attributes the original dataset.

### Label noise investigation

A complete scan found **3,825 invalid BIO-sequence rows**, 94,350 rows with only O labels, zero empty rows, zero token/tag count mismatches and zero unknown labels. Structurally valid tags can still be semantically incorrect. I inspected five initial converted examples and a reproducible reservoir sample of 20 cleaned training examples. Illustrative observations:

| Observed training annotation | Issue | Plausible interpretation |
|---|---|---|
| किरोसीन मुक्त चंडीगढ़ → ORG (cleaned row 870458) | Wrong type and boundary | चंडीगढ़ is a LOC; descriptive words should not be part of the location. |
| राजगढ़ - मांड ) के खुलने से आशा है कि दक्षिण पश्चिमी कोलफील्ड लिमिटेड → LOC (cleaned row 311423) | Merged span across unrelated words | Separate the location from the organisation and surrounding prose. |
| देवामेची → PER (cleaned row 734942) | Likely spurious person | The context describes a plant hybrid rather than a named person. |
| छात्रावास सुविधा → LOC (first sampled training row) | Spurious generic phrase | Hostel facilities are not a specific named place in the sentence. |
| मध्य रेलवे एवं पश्चिम रेलवे → ORG (second cleaned row) | Possibly merged organisations | Two railway organisations appear to be joined into one span. |

These qualitative findings are suggestions, not new gold labels. I did not automatically relabel those examples based on an unvalidated heuristic. The training subset therefore remains noisy. The 20 examples are preserved in `results/training_noise_sample_20.json`.

### Duplicate and cross-split leakage checks

Sentence keys are SHA-256 hashes of token strings joined by spaces, Unicode NFC-normalized and whitespace-collapsed. The original unique cross-split overlaps were:

| Comparison | Before cleaning | After cleaning |
|---|---:|---:|
| Train vs validation | 559 | 0 |
| Train vs test | 16 | 0 |
| Validation vs test | 357 | 0 |

Applied rules in this order (row counts are mutually exclusive because the first matching removal rule wins):

| Rule | Train removed | Validation removed |
|---|---:|---:|
| Present in original test | 20 | 357 |
| Present in original validation | 670 | — |
| Invalid BIO transition | 3,822 | — |
| Duplicate normalized sentence (keep first accepted) | 22,391 | 5 |
| **Retained** | **958,884** | **13,098** |

The 16 unique train/test overlaps correspond to 20 removed occurrences. The raw 3,825 invalid-BIO rows include three already removed by earlier overlap rules. Retaining the first duplicate is a simple reproducible rule, not a conflict-resolution method. Exact normalized disjointness was verified again after cleaning. This is an exact-text leakage check; paraphrases and near duplicates are not ruled out.

I sampled 5,000 cleaned training row indices uniformly without replacement, using Python seed 42, preserved source order while collecting, then shuffled with the same RNG. The 2,500-row ablation is the first half of this shuffled set. I used a separate seed-42 sample of 500 cleaned validation rows. Invalid I-X transitions in validation and test were interpreted as new B-X spans when needed, without modifying the stored upstream files. In test, this affected 7 rows. The 3 duplicate test rows were retained and none of the 867 originals were removed. Test sentences were used only for leakage exclusion and final scoring, never training or checkpoint selection.

| Exact processed file | Rows | No-entity rows | PER occurrences | ORG occurrences | LOC occurrences |
|---|---:|---:|---:|---:|---:|
| `train_2500.jsonl` | 2,500 | 218 | 1,908 | 1,736 | 1,824 |
| `train_5000.jsonl` | 5,000 | 466 | 3,945 | 3,451 | 3,658 |
| `validation_500.jsonl` | 500 | 43 | 377 | 349 | 354 |

The full audit is recorded in `results/data_audit.json`. SHA-256 checksums of all three exact subsets are in `results/processed_data_manifest.json`.

## 2. Model and tokenizer choice

Base model: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), Apache 2.0 base-model license, **0.49B total parameters** according to its model card; the loaded parameter count was 494,032,768. It fits the under-2B constraint and supports instruction following and structured generation. I compared two tokenizers on the same first 500 shuffled training sentences, excluding special tokens.

| Candidate tokenizer | Mean tokens/sentence | Tokens/word |
|---|---:|---:|
| Qwen2.5-0.5B-Instruct | 99.64 | 4.47 |
| SmolLM2-360M-Instruct | 118.39 | 5.32 |

Qwen used about 15.84% fewer tokens for this sample. This is evidence of tokenization efficiency, not a comparison of NER accuracy. The comparison can be rerun with `python -m src.tokenizer_analysis`.

## 3. Training method and compute

I used supervised response-only causal language-model loss: apply the Qwen chat template to the system prompt and Hindi sentence, concatenate the JSON answer and EOS token, mask prompt labels with -100, and dynamically pad batches. No sentence was truncated (maximum token length 1,020 train; 916 validation). Both experiments used a fresh base model with frozen base weights and the same LoRA configuration.

| Setting | Value |
|---|---|
| GPU and memory | Free Tesla T4, 14.56 GiB reported capacity |
| Numeric precision | FP16 mixed precision (BF16 disabled) |
| LoRA | rank 16, alpha 32, dropout 0.05, bias none |
| Target modules | q_proj, k_proj, v_proj, o_proj |
| Trainable parameters | 2,162,688 of 496,195,456 total (0.4359%) |
| Batch / gradient accumulation | 2 / 8 (effective batch size 16) |
| Epochs | 2 |
| Learning rate and optimizer | 2e-4, AdamW, linear scheduler, 20 warmup steps |
| Weight decay | 0.01 |
| Gradient checkpointing | Enabled, non-reentrant |
| Random seeds | 42 |
| Validation and saving | Every 100 optimizer steps; best measured validation loss |

FP16 was chosen to fit T4 hardware and reduce memory; gradient checkpointing further reduced memory. I did not use quantization. Both checkpoints were chosen solely by the lowest observed loss on the same 500 cleaned validation rows.

| Experiment | Training time (min) | Peak allocated GPU memory (GiB) | Mean training loss | Best validation loss | Selected checkpoint |
|---|---:|---:|---:|---:|---|
| 5,000 rows | 32.13 | 4.53 | 0.102935 | 0.097090 | checkpoint-626 |
| 2,500 rows | 17.93 | 4.53 | 0.117804 | 0.112823 | checkpoint-314 |

The primary training took 626 optimizer steps and the ablation 314. The combined measured successful training time was 50.06 min. Recorded loss histories and full configurations are in `results/`. The original Colab packages were installed without exact version pins; exact numerical regeneration across environments is not guaranteed. The archived notebook preserves the executed code and outputs. Refactored CLI scripts are included for clearer reproduction and log package versions on new runs.

## 4. Evaluation

### Matching and scoring

The original 867 test sentences are scored without reordering or dropping duplicates. A zero-shot instruction prompt requests only JSON, entities copied from the input and labels restricted to PER, ORG, LOC. Identical prompts and decoding are used for the base and both trained models (greedy decoding, max 256 new tokens, same pad/EOS token, single-sentence inference). The exact prompt is in `src/common.py`.

Entity matching is exact text after Unicode NFC normalization plus exact type. No case-folding, whitespace relaxation, partial-span matching or fuzzy match is used for entity scoring. Within each sentence, Counters match duplicate entity occurrences one-to-one. Unmatched predictions are FP and unmatched gold occurrences FN. Overall precision/recall/F1 are micro-averaged by summing counts across types and sentences. A response that fails JSON parsing or the required schema contributes an empty prediction list and is separately counted as invalid. No extraction of partial JSON is performed. Required `predictions.jsonl` contains one schema-valid object per test row; the invalid raw responses are represented as empty entity lists, exactly as used by the scorer. The raw files are retained so the original invalid JSON rate is reproducible.

### Baseline versus fine-tuned (5,000 examples)

| Type | Baseline precision | Baseline recall | Baseline F1 | Fine-tuned precision | Fine-tuned recall | Fine-tuned F1 |
|---|---:|---:|---:|---:|---:|---:|
| PER | 5.67% | 5.06% | 5.35% | 54.78% | 53.67% | 54.22% |
| ORG | 7.68% | 15.81% | 10.34% | 41.12% | 50.29% | 45.24% |
| LOC | 16.24% | 6.19% | 8.96% | 55.21% | 58.63% | 56.87% |
| Overall | 7.97% | 8.35% | 8.15% | 50.68% | 54.33% | 52.44% |

### Confidence intervals

I used 2,000 paired bootstrap resamples of the 867 test rows, with replacement and NumPy seed 42. For each resample, both models are scored on identical sampled indices. The 2.5th and 97.5th percentiles form the 95% intervals. This estimates test-sample variability, not variability across training seeds. The three duplicate test rows are retained as in the original scoring; row-level bootstrap may underrepresent correlation among them.

| Type | Baseline F1 95% CI (%) | Fine-tuned F1 95% CI (%) | F1 gain 95% CI (percentage points) |
|---|---:|---:|---:|
| PER | 3.75–7.12 | 49.97–58.34 | 44.58–53.05 |
| ORG | 8.03–12.74 | 40.71–49.74 | 30.57–39.15 |
| LOC | 5.76–12.37 | 52.37–61.27 | 42.98–53.09 |
| Overall | 6.76–9.56 | 49.78–55.16 | 41.51–47.03 |

The overall gain interval (41.51–47.03 points) excludes zero by a wide margin. This is evidence of a gain relative to the fixed baseline under test-sample variation. It is not proof of performance on another domain or language.

### Ablation: training set size

| Type | Original base F1 | 2,500 examples F1 | 5,000 examples F1 |
|---|---:|---:|---:|
| PER | 5.35% | 47.01% | 54.22% |
| ORG | 10.34% | 37.85% | 45.24% |
| LOC | 8.96% | 52.70% | 56.87% |
| Overall | 8.15% | 46.09% | 52.44% |

The 5,000-row run improves overall F1 by 6.35 points over the 2,500-row run. The same hyperparameters, tokenizer, validation split, seed and inference procedure were used. Both runs trained for two epochs; increasing the sample size therefore also increased optimizer steps (314 to 626). The comparison measures data size at a fixed epoch budget, not a controlled equal-step or equal-compute comparison.

| Experiment | Invalid JSON | Count out of 867 | Test inference time (min) |
|---|---:|---:|---:|
| Baseline | 21.80% | 189 | 41.76 |
| LoRA 2,500 rows | 1.15% | 10 | 50.50 |
| LoRA 5,000 rows | 1.27% | 11 | 44.32 |

The selected Qwen tokenizer used **102.36 tokens per original Hindi test sentence** on average, excluding the system prompt and special tokens. The combined recorded successful training and test inference time was approximately 186.64 minutes. This excludes installation, downloads and a partially interrupted inference run. Time is measured wall-clock inference/training duration on the GPU runtime, not a precise amount of active GPU compute.

### Error analysis

649 test rows had a mismatch or invalid response. I selected 30 distinct incorrect rows using Python seed 42, reviewed the reference and raw model predictions with AI assistance and assigned a single primary category per row. Secondary issues and reference ambiguities are documented separately.

| Primary failure | Cases |
|---|---:|
| Entity boundary | 14 |
| Spurious entity | 6 |
| Missed entity | 4 |
| Wrong entity type | 2 |
| Repeated-mention undercount | 2 |
| Invalid JSON | 2 |

For example, row 372 predicts एयरवेज instead of जेट एयरवेज; row 810 classifies नगर निगम as PER instead of ORG; row 603 misses अमेरिकन एकेडमी ऑफ पीडियाट्रिक्स. The two invalid sampled outputs end in incomplete JSON lists. A generation-length limit is a plausible contributor, but this was not verified. Full row-by-row observations, proposed fixes and limitations are in [error analysis](results/error_analysis.md), with structured annotations and source sample in `results/`. Counts describe sampled incorrect rows, not error frequencies over the full test set. No test labels or checkpoint choices were changed after the review.

## 5. What did not work and next steps

- The zero-shot baseline had poor entity recall and schema compliance. Even after adaptation, ORG F1 was only 45.24%; multiword names, abbreviations and repeated mentions remain difficult.
- In a custom non-test example about Rishav in Patna and the State Bank of India, the fine-tuned response still omitted the person's name and misclassified Patna as PER. Training improved aggregate scores but did not fix every example.
- Structural BIO cleaning and deduplication leave semantic label noise. I did not claim that the resulting automatic labels were manually corrected or estimate noise prevalence from a small qualitative inspection.
- The smaller ablation had slightly fewer invalid JSON responses (10 versus 11), even though its F1 was lower. More training data did not improve every metric.
- The original data loader had compatibility limitations; direct ZIP processing resolved this. Colab disconnected during one inference attempt and a later GPU quota limit required a CPU-only recovery for analysis. Checkpointing and per-row prediction backups prevented the need for retraining. Exact package versions and upstream commit hashes were not pinned in the original session; the archived notebook, raw outputs, exact subsets and configuration records preserve the evidence.

With another week I would manually audit a larger validation sample, refine multiword span labels and negative examples, add explicit repeated-mention supervision, compare clean vs noisy data of the same size, and validate a longer decoding budget or constrained JSON generation before a new held-out evaluation. With a larger GPU I would use a larger but still task-compliant candidate model, more cleaned diverse training data, greater effective throughput, independent training seeds and a more controlled equal-step data-size experiment.

## Reproduce the experiments

From the repository root, install the dependencies in a Python environment with CUDA-enabled PyTorch for GPU work. The requirements specify a compatible range, not the unrecovered original version lock. The executed notebook is [notebooks/Hindi_NER.ipynb](notebooks/Hindi_NER.ipynb); this is an archived interactive run including recovery cells and prior outputs. Use the standalone scripts below for a clean execution.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.verify --local-only
```

**Recompute scores from the recorded outputs (CPU; source archive downloaded automatically):**

```bash
python -m src.verify
```

The verification script was also run locally against the privately exported 867-row Colab test reference. All recorded per-type and overall precision, recall and F1 metrics for the three runs, invalid JSON rates, bootstrap intervals and the 30-error sample matched. The exact processed training and validation subsets had zero exact-normalized-text overlap with that reference. See `results/verification.json`. The full test reference is not distributed. This is a re-score of recorded outputs, not a fresh model inference run.

The default command reloads the official Hindi test archive, applies the recorded BIO interpretation, verifies no exact overlap with the processed subsets, recomputes all three score tables and paired bootstrap intervals, and recreates the 30-error sample. It never trains on test data. To score only one run:

```bash
python -m src.scorer --predictions results/fine_tuned_raw_predictions.jsonl
```

**Regenerate test predictions from the published main adapter (one free GPU, FP16):**

```bash
python -m src.evaluate --adapter RishavBishen/hindi-ner-qwen-lora --out work/reproduced_main
python -m src.scorer --predictions work/reproduced_main/raw_predictions.jsonl
```

The evaluation script writes raw predictions, schema-valid submission predictions and metrics in the output directory without overwriting the recorded results. Use `--resume` with the same arguments if interrupted. Exact numerical equality of regenerated outputs is subject to library version/model revision/hardware differences. Re-scoring the stored raw predictions with the matching test archive is the exact reproducibility check.

**Reproduce from raw data and train again (optional, GPU needed for train/evaluate):**

```bash
python -m src.prepare_data --out work/prepared
python -m src.train --size 5000 --data-dir work/prepared --out work/train_5000
python -m src.train --size 2500 --data-dir work/prepared --out work/train_2500
python -m src.evaluate --out work/baseline
python -m src.evaluate --adapter work/train_5000/adapter --out work/fine
python -m src.evaluate --adapter work/train_2500/adapter --out work/ablation
python -m src.bootstrap --baseline work/baseline/raw_predictions.jsonl --fine work/fine/raw_predictions.jsonl
```

The exact original subsets are also in `data/` and are uploaded to the dataset repository. For a fully data-reproduced run, compare SHA-256 checksums of regenerated subset files against `results/processed_data_manifest.json` before training. Never include the test split in training or validation.

## Repository layout

```text
src/              Data preparation, training, inference, scoring, verification
notebooks/        Original executed Colab notebook
data/             Exact 5,000/2,500 training subsets and 500 validation rows
results/          Actual metrics, raw predictions, confidence intervals, logs, review
huggingface/      Model and dataset card templates
tests/            CPU unit tests for matching and BIO interpretation
predictions.jsonl One prediction object per original test row (867 rows)
```

## Resources and assistance

- [Naamapadam dataset card](https://huggingface.co/datasets/ai4bharat/naamapadam) and [Naamapadam paper](https://arxiv.org/abs/2212.10168)
- [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [SmolLM2-360M-Instruct model card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)
- [LoRA paper](https://arxiv.org/abs/2106.09685), [Hugging Face PEFT documentation](https://huggingface.co/docs/peft/), [Transformers Trainer documentation](https://huggingface.co/docs/transformers/main_classes/trainer)
- [Hugging Face Hub upload guide](https://huggingface.co/docs/huggingface_hub/guides/upload) and [dataset configuration](https://huggingface.co/docs/hub/datasets-manual-configuration)
- Google Colab free GPU runtime, PyTorch, Hugging Face Transformers, Datasets, PEFT, Accelerate and NumPy.

OpenAI ChatGPT was used for step-by-step coding assistance, debugging, review of the selected errors and preparation of the repository/documentation. Model outputs, timing and metrics come from the candidate's actual Colab experiments. The candidate should verify and be prepared to explain the implementation and observations independently.
