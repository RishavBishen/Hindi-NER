"""Train a fresh LoRA adapter on 5,000 or 2,500 prepared rows on a GPU."""
import argparse
import time
from pathlib import Path
from .common import MODEL_ID, SEED, read_jsonl, tokenize_example, write_json, versions

def main():
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForSeq2Seq, set_seed
    from peft import LoraConfig, get_peft_model, TaskType

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=[2500,5000], default=5000)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", required=True, help="Separate run directory")
    parser.add_argument("--resume", help="Optional checkpoint from the same run")
    args = parser.parse_args()
    assert torch.cuda.is_available(), "Use a free GPU runtime for training."
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    data = Path(args.data_dir)
    examples = list(read_jsonl(data/f"train_{args.size}.jsonl"))
    validation = list(read_jsonl(data/"validation_500.jsonl"))
    assert len(examples) == args.size and len(validation) == 500

    # Freeze the base weights and attach exactly the original LoRA configuration.
    # The main notebook set the seed before adapter creation; the ablation used
    # the same seed before loading the fresh base model.
    if args.size == 2500:
        set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to("cuda")
    if args.size == 5000:
        set_seed(SEED)
    config = LoraConfig(r=16, lora_alpha=32,
                        target_modules=["q_proj","k_proj","v_proj","o_proj"],
                        lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM)
    model = get_peft_model(base, config)
    model.config.use_cache = False
    model.print_trainable_parameters()

    train = Dataset.from_list([tokenize_example(tokenizer,row) for row in examples])
    val = Dataset.from_list([tokenize_example(tokenizer,row) for row in validation])
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, label_pad_token_id=-100)
    train_args = TrainingArguments(
        output_dir=str(root/"checkpoints"),
        num_train_epochs=2,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        warmup_steps=20,
        weight_decay=0.01,
        fp16=True, bf16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant":False},
        logging_steps=10,
        eval_strategy="steps", eval_steps=100,
        save_strategy="steps", save_steps=100, save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        prediction_loss_only=True,
        optim="adamw_torch", report_to="none", seed=SEED, data_seed=SEED
    )
    trainer = Trainer(model=model, args=train_args, train_dataset=train,
                      eval_dataset=val, data_collator=collator, processing_class=tokenizer)
    # Save versions for each new experiment; the original notebook installed unpinned packages.
    write_json(root/"environment.json", versions())

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=args.resume)
    torch.cuda.synchronize()
    duration = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 1024**3
    # load_best_model_at_end selects the lowest observed validation loss.
    trainer.save_model(str(root/"adapter"))
    tokenizer.save_pretrained(root/"adapter")
    summary = {
        "model_name":MODEL_ID,"gpu":torch.cuda.get_device_name(0),
        "training_examples":len(train), "validation_examples":len(val),
        "training_time_seconds":duration,"peak_gpu_memory_gib":peak,
        "training_loss":result.training_loss,"best_validation_loss":trainer.state.best_metric,
        "best_checkpoint":trainer.state.best_model_checkpoint,"training_config":train_args.to_dict()
    }
    write_json(root/"training_summary.json", summary)
    write_json(root/"training_history.json", trainer.state.log_history)
    print("Saved adapter:", root/"adapter")

if __name__ == "__main__":
    main()
