import os
import sys
import torch
import json

# Fix Windows console UTF-8 printing
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from datasets import load_dataset
from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments

def main():
    print("Initializing Unsloth + Gemma 4 4B (E4B) Fine-Tuning Pipeline...")
    
    max_seq_length = 4096
    dataset_path = os.environ.get("TRAIN_DATA_PATH", "data/output/ai_guru_train.jsonl")
    val_dataset_path = os.environ.get("VAL_DATA_PATH", "data/output/ai_guru_val.jsonl")
    output_dir = os.environ.get("SM_MODEL_DIR", "outputs/gemma4_ai_guru")
    
    # 1. Load Model & Tokenizer
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = "unsloth/gemma-4-e4b-it-bnb-4bit",
        max_seq_length = max_seq_length,
        load_in_4bit = True,
    )

    # 2. Set up LoRA Target Modules
    model = FastLanguageModel.get_peft_model(
        model,
        r = 16,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha = 16,
        lora_dropout = 0,
        bias = "none",
        use_gradient_checkpointing = "unsloth",
        random_state = 3407,
    )

    # 3. Load & Format Dataset
    def format_prompts(batch):
        texts = []
        for messages in batch["messages"]:
            formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            texts.append(formatted)
        return {"text": texts}

    print(f"Loading training data from {dataset_path}...")
    raw_dataset = load_dataset("json", data_files={"train": dataset_path, "eval": val_dataset_path})
    formatted_dataset = raw_dataset.map(format_prompts, batched=True)

    # 4. Configure Trainer
    trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = formatted_dataset["train"],
        eval_dataset = formatted_dataset["eval"],
        dataset_text_field = "text",
        max_seq_length = max_seq_length,
        dataset_num_proc = 0 if os.name == "nt" else 2,
        packing = False,
        args = TrainingArguments(
            per_device_train_batch_size = 2,
            gradient_accumulation_steps = 4,
            warmup_ratio = 0.05,
            num_train_epochs = 2,
            learning_rate = 2e-4,
            fp16 = not torch.cuda.is_bf16_supported(),
            bf16 = torch.cuda.is_bf16_supported(),
            logging_steps = 10,
            optim = "adamw_8bit",
            weight_decay = 0.01,
            lr_scheduler_type = "cosine",
            seed = 3407,
            output_dir = output_dir,
            eval_strategy = "steps",
            eval_steps = 500,
            save_strategy = "steps",
            save_steps = 500,
            save_total_limit = 2,
        ),
    )

    print("Starting Training...")
    trainer_stats = trainer.train()

    print("Saving LoRA Adapters & GGUF...")
    # Save local LoRA adapter
    model.save_pretrained(f"{output_dir}/lora_model")
    tokenizer.save_pretrained(f"{output_dir}/lora_model")
    
    # Save GGUF for Ollama (Q4_K_M quantization)
    model.save_pretrained_gguf(f"{output_dir}/gguf", tokenizer, quantization_method = "q4_k_m")
    
    print("Fine-Tuning Complete! GGUF ready for deployment.")

if __name__ == "__main__":
    main()
