---
library_name: peft
base_model: Qwen/Qwen2.5-0.5B-Instruct
pipeline_tag: text-generation
language:
- hi
tags:
- named-entity-recognition
- lora
- hindi
datasets:
- RishavBishen/hindi-ner-naamapadam-cleaned
---

# Hindi NER — Qwen2.5-0.5B-Instruct LoRA

**Author:** Rishav Bishen

This adapter extracts PER, ORG and LOC entities from Hindi text as JSON. It is a research assessment model, not a validated production NER system. The base Qwen model has 0.49B parameters and its model card states Apache 2.0. The trained LoRA adds 2,162,688 trainable parameters. See the original [base model license](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [upstream dataset](https://huggingface.co/datasets/ai4bharat/naamapadam) terms.

- [Project code and evaluation report](https://github.com/RishavBishen/Hindi-NER)
- [Exact processed training dataset](https://huggingface.co/datasets/RishavBishen/hindi-ner-naamapadam-cleaned)

## Training and results

The primary adapter was trained for two epochs on 5,000 cleaned Hindi examples using a free Tesla T4, FP16, LoRA rank 16, alpha 32, dropout 0.05, q/k/v/o attention projections, learning rate 2e-4 and effective batch size 16. Best checkpoint 626 was selected by validation loss on a disjoint 500-example validation subset. No test rows were used in training or checkpoint selection.

All 867 original test sentences were scored by exact NFC-normalized text and entity type, including occurrence multiplicity. Invalid JSON was scored as an empty prediction and separately counted.

| Type | Baseline F1 | Fine-tuned precision | Fine-tuned recall | Fine-tuned F1 |
|---|---:|---:|---:|---:|
| PER | 5.35% | 54.78% | 53.67% | 54.22% |
| ORG | 10.34% | 41.12% | 50.29% | 45.24% |
| LOC | 8.96% | 55.21% | 58.63% | 56.87% |
| Overall | 8.15% | 50.68% | 54.33% | 52.44% |

Overall gain: +44.29 percentage points (paired bootstrap 95% CI 41.51–47.03). Invalid JSON rate: 1.27% (11/867). The model can miss names, over-tag common nouns, truncate long JSON lists and confuse entity boundaries or types. Do not use its output as authoritative annotations without review.

## Loading the adapter

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base_id = "Qwen/Qwen2.5-0.5B-Instruct"
adapter_id = "RishavBishen/hindi-ner-qwen-lora"

tokenizer = AutoTokenizer.from_pretrained(base_id)
tokenizer.pad_token = tokenizer.eos_token
base = AutoModelForCausalLM.from_pretrained(
    base_id, torch_dtype=torch.float16
).to("cuda")
model = PeftModel.from_pretrained(base, adapter_id)
model.eval()
```

To reproduce test scores, clone the linked GitHub repository and use its documented `src.evaluate` command. It uses the exact system prompt, greedy decoding and a 256-new-token limit from the original evaluation.

## Limitations and attribution

The training labels were projected from machine-generated English NER labels and remain imperfect after structural cleaning. The bootstrap interval estimates test-row variation, not training-seed variance. This was a research assignment performed using free compute and AI-assisted coding/documentation. Model weights are the trained LoRA adapter, not a complete standalone base model.
