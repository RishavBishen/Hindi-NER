"""Shared dataset, BIO, prompt and JSON helpers.

Run scripts from the repository root with python -m src.<module>.
"""
import hashlib
import json
import unicodedata
import zipfile
from pathlib import Path

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DATASET_ID = "ai4bharat/naamapadam"
ARCHIVE_NAME = "data/hi_IndicNER_v1.0.zip"
SPLIT_FILES = {"train": "hi_train.json", "validation": "hi_val.json", "test": "hi_test.json"}
ENTITY_TYPES = ["PER", "ORG", "LOC"]
VALID_TAGS = {"O"} | {f"{prefix}-{kind}" for prefix in ("B", "I") for kind in ENTITY_TYPES}
SEED = 42
MAX_NEW_TOKENS = 256

# Preserve the exact zero-shot instructions used in the Colab experiments.
SYSTEM_PROMPT = """
Extract named entities from the given Hindi sentence.

Entity types:
PER = Person
ORG = Organisation
LOC = Location

Return only valid JSON in this format:
{"entities": [{"text": "entity name", "type": "PER"}]}

Copy entity text exactly from the sentence.
Use only PER, ORG or LOC.
If no entities exist, return {"entities": []}.
Do not provide any explanation.
"""


def read_jsonl(path):
    """Yield one decoded object per line, preserving file order."""
    with open(path, encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def write_jsonl(path, rows):
    """Write UTF-8 JSON lines, using exactly the original serialization."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def archive_path(path=None, revision=None):
    """Use a local upstream archive or download the official Hindi archive.

    Direct ZIP loading avoids the upstream legacy dataset-loader script.
    """
    if path:
        return Path(path)
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(
        repo_id=DATASET_ID, filename=ARCHIVE_NAME, repo_type="dataset", revision=revision
    ))


def read_split(archive, split):
    """Stream a split directly from its original ZIP; no test-row reordering."""
    with zipfile.ZipFile(archive) as zipped:
        with zipped.open(SPLIT_FILES[split]) as file:
            for line in file:
                yield json.loads(line)


def sentence_key(words):
    """NFC + whitespace normalization, followed by SHA-256."""
    sentence = unicodedata.normalize("NFC", " ".join(words))
    return hashlib.sha256(" ".join(sentence.split()).encode("utf-8")).digest()


def has_invalid_bio(tags):
    previous = "O"
    for tag in tags:
        if tag.startswith("I-") and previous not in {"B-" + tag[2:], "I-" + tag[2:]}:
            return True
        previous = tag
    return False


def normalize_bio(tags):
    """Interpret an invalid I-X continuation as a new B-X span."""
    normalized = []
    previous = "O"
    for tag in tags:
        if tag.startswith("I-") and previous not in {"B-" + tag[2:], "I-" + tag[2:]}:
            tag = "B-" + tag[2:]
        normalized.append(tag)
        previous = tag
    return normalized


def bio_to_json(words, tags):
    """Convert token-level BIO labels into exact text/type entity occurrences."""
    if len(words) != len(tags):
        raise ValueError("Word and tag count mismatch")
    if has_invalid_bio(tags) or any(tag not in VALID_TAGS for tag in tags):
        raise ValueError("Invalid BIO sequence")
    entities = []
    current_words = []
    current_type = None
    for word, tag in zip(words, tags):
        if tag == "O" or tag.startswith("B-"):
            if current_words:
                entities.append({"text": " ".join(current_words), "type": current_type})
                current_words = []
                current_type = None
        if tag.startswith("B-"):
            current_words = [word]
            current_type = tag[2:]
        elif tag.startswith("I-"):
            current_words.append(word)
    if current_words:
        entities.append({"text": " ".join(current_words), "type": current_type})
    return {"entities": entities}


def convert_example(row, repair=False):
    tags = normalize_bio(row["ner"]) if repair else row["ner"]
    return {"input": " ".join(row["words"]), "output": bio_to_json(row["words"], tags)}


def load_test(archive):
    """Keep all 867 test rows and interpret exactly the seven malformed BIO rows."""
    test = []
    repairs = 0
    for i, row in enumerate(read_split(archive, "test")):
        tags = normalize_bio(row["ner"])
        repairs += tags != row["ner"]
        test.append({"id": i, "input": " ".join(row["words"]), "gold": bio_to_json(row["words"], tags)})
    if len(test) != 867 or repairs != 7:
        raise ValueError(f"Upstream test data changed: rows={len(test)}, BIO-normalized={repairs}")
    return test


def make_prompt(tokenizer, sentence):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": sentence},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def tokenize_example(tokenizer, example):
    """Learn the JSON answer; ignore prompt tokens in the loss."""
    prompt_ids = tokenizer.encode(make_prompt(tokenizer, example["input"]), add_special_tokens=False)
    answer = json.dumps(example["output"], ensure_ascii=False)
    answer_ids = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    input_ids = prompt_ids + answer_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [-100] * len(prompt_ids) + answer_ids,
    }


def versions():
    """Capture package versions for future runs (original run was not pinned)."""
    from importlib.metadata import PackageNotFoundError, version
    import platform
    result = {"python": platform.python_version()}
    for package in ("torch", "transformers", "peft", "datasets", "accelerate", "huggingface_hub", "numpy", "tqdm"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            pass
    return result
