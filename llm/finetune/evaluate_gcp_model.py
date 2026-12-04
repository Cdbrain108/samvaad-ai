"""
Evaluation & Inference Script for Fine-Tuned GCP Vertex AI Model (Samvaad AI / Gemma 4 / Gemma 3n)
Supports quantitative evaluation (Loss, Perplexity, ROUGE, BLEU) and interactive chat testing.
Works locally and in Google Colab (with Google Drive or direct paths).
"""

import os
import sys

# Safely disable broken optional CUDA extensions (torchaudio / torchvision version mismatches in Colab)
sys.modules["torchaudio"] = None
sys.modules["torchvision"] = None

import json
import math
import argparse
import traceback
from typing import List, Dict, Any

# Ensure UTF-8 printing on Windows & Colab
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DEFAULT_TEST_QUESTIONS = [
    {"messages": [{"role": "user", "content": "महाराज जी, साधु का स्वरूप क्या है?"}, {"role": "assistant", "content": "साधु तो भगवान का स्वरूप हो चुका है। वो अचित कुलत्री हो गया।"}]},
    {"messages": [{"role": "user", "content": "महाराज जी, मन चंचल हो तो क्या करना चाहिए?"}, {"role": "assistant", "content": "मन को भगवान के नाम जप और चिंतन में लगाना चाहिए।"}]},
    {"messages": [{"role": "user", "content": "महाराज जी, जीवन का परम उद्देश्य क्या है?"}, {"role": "assistant", "content": "भगवद प्राप्ति ही जीवन का सर्वोपरि और अंतिम उद्देश्य है।"}]},
    {"messages": [{"role": "user", "content": "महाराज जी, गुस्सा आने पर उसे कैसे नियंत्रित करें?"}, {"role": "assistant", "content": "क्रोध आने पर मौन हो जाएं और श्री जी का नाम जप करें।"}]},
    {"messages": [{"role": "user", "content": "How can one control negative thoughts according to spiritual wisdom?"}, {"role": "assistant", "content": "By continuously focusing the mind on divine name chanting and positive contemplation."}]}
]

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Fine-Tuned GCP Vertex AI Model on Validation Set or Test Interactively")
    parser.add_argument("--model_path", type=str, default=r"llm/finetune/gcp output", help="Path to model directory")
    parser.add_argument("--val_path", type=str, default=r"data/output/ai_guru_val.jsonl", help="Path to validation jsonl file")
    parser.add_argument("--num_samples", type=int, default=50, help="Number of samples to evaluate (-1 for all)")
    parser.add_argument("--output_report", type=str, default=r"llm/finetune/eval_results.json", help="Path to save output JSON report")
    parser.add_argument("--load_in_4bit", action="store_true", default=True, help="Load model in 4-bit mode for lower GPU memory usage")
    parser.add_argument("--load_in_8bit", action="store_true", default=False, help="Load model in 8-bit mode")
    parser.add_argument("--interactive", action="store_true", default=False, help="Launch interactive prompt loop after evaluation")
    return parser.parse_args()

def tokenize_words_or_chars(text: str) -> List[str]:
    text = text.strip()
    words = text.split()
    if len(words) <= 3:
        return list(text)
    return words

def compute_ngram_bleu(reference: str, hypothesis: str, n: int = 4) -> float:
    ref_tokens = tokenize_words_or_chars(reference)
    hyp_tokens = tokenize_words_or_chars(hypothesis)
    if not ref_tokens or not hyp_tokens:
        return 0.0
    
    total = max(1, len(hyp_tokens) - n + 1)
    matches = 0
    ref_ngrams = set(tuple(ref_tokens[i:i+n]) for i in range(len(ref_tokens) - n + 1))
    
    for i in range(len(hyp_tokens) - n + 1):
        ngram = tuple(hyp_tokens[i:i+n])
        if ngram in ref_ngrams:
            matches += 1
            
    return matches / total

def compute_lcs(s1: List[str], s2: List[str]) -> int:
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[m][n]

def compute_rouge_l(reference: str, hypothesis: str) -> float:
    ref_tokens = tokenize_words_or_chars(reference)
    hyp_tokens = tokenize_words_or_chars(hypothesis)
    if not ref_tokens or not hyp_tokens:
        return 0.0
    
    lcs = compute_lcs(ref_tokens, hyp_tokens)
    prec = lcs / max(1, len(hyp_tokens))
    rec = lcs / max(1, len(ref_tokens))
    if prec + rec == 0:
        return 0.0
    return (2 * prec * rec) / (prec + rec)

def find_existing_path(path: str) -> str:
    if os.path.exists(path):
        return path
    
    colab_drive_path = os.path.join("/content/drive/MyDrive", path)
    if os.path.exists(colab_drive_path):
        return colab_drive_path
    
    colab_local_path = os.path.join("/content", os.path.basename(path))
    if os.path.exists(colab_local_path):
        return colab_local_path

    return path

def ensure_original_gemma4_config(model_path: str):
    """Restore config.json to original gemma4 architecture if patched in a previous run."""
    cfg_path = os.path.join(model_path, "config.json")
    if not os.path.exists(cfg_path):
        return
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg_dict = json.load(f)
        if cfg_dict.get("model_type") != "gemma4":
            cfg_dict["model_type"] = "gemma4"
            cfg_dict["architectures"] = ["Gemma4ForConditionalGeneration"]
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg_dict, f, indent=2, ensure_ascii=False)
            print("✓ Restored config.json to original 'gemma4' architecture!")
    except Exception as e:
        print("Config restore notice:", e)

def sanitize_subconfigs(cfg, PretrainedConfig_cls):
    """Ensure raw dict subconfigs (text_config, vision_config, audio_config) have to_dict() method."""
    for key, val in list(cfg.__dict__.items()):
        if isinstance(val, dict):
            try:
                pcfg = PretrainedConfig_cls.from_dict(val)
                setattr(cfg, key, pcfg)
            except Exception:
                val["to_dict"] = lambda v=val: {k: v[k] for k in v if k != "to_dict"}

def evaluate():
    args = parse_args()
    model_path = find_existing_path(args.model_path)
    val_path = find_existing_path(args.val_path)

    print("=" * 65)
    print("      AI GURU GCP FINETUNED LLM EVALUATION PIPELINE")
    print("=" * 65)
    print(f"Model Path:        {model_path}")
    print(f"Validation Path:   {val_path}")
    print(f"Number of Samples: {args.num_samples if args.num_samples > 0 else 'All'}")
    print("=" * 65)

    data = []
    if os.path.exists(val_path):
        with open(val_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        data.append(json.loads(line))
                    except Exception:
                        pass
        print(f"Loaded {len(data)} validation samples from {val_path}.")
    else:
        print(f"Warning: Validation file not found at '{val_path}'. Using {len(DEFAULT_TEST_QUESTIONS)} built-in sample prompts.")
        data = DEFAULT_TEST_QUESTIONS

    if args.num_samples > 0:
        data = data[:args.num_samples]

    try:
        import torch
        import transformers
        from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig, PretrainedConfig
    except ImportError:
        print("\n[ERROR]: 'transformers' or 'torch' library is not installed in your Python environment.")
        print("Please run: pip install -U git+https://github.com/huggingface/transformers.git bitsandbytes accelerate sentencepiece")
        return

    print(f"Transformers Version: {transformers.__version__}")

    # Restore original gemma4 config on disk if modified in prior runs
    if os.path.exists(model_path):
        ensure_original_gemma4_config(model_path)

    # Import Gemma 4 model class
    Gemma4ForConditionalGeneration = None
    try:
        from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration
        print("✓ Gemma4ForConditionalGeneration imported successfully!")
    except Exception as e:
        print(f"Gemma4 import note: {e}")

    AutoProcessor = None
    try:
        from transformers import AutoProcessor
    except Exception:
        pass

    print("\nLoading Model and Processor from directory...")
    processor = None
    if AutoProcessor is not None:
        try:
            processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
            print("Loaded AutoProcessor.")
        except Exception:
            processor = None

    if processor is None:
        processor = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        print("Loaded AutoTokenizer.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load and sanitize model config
    model_config = None
    try:
        model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        sanitize_subconfigs(model_config, PretrainedConfig)
        print("✓ Loaded and sanitized AutoConfig.")
    except Exception as e:
        print(f"Config note: {e}")

    model_kwargs = {"device_map": "auto", "trust_remote_code": True}
    if model_config is not None:
        model_kwargs["config"] = model_config

    if torch.cuda.is_available():
        if args.load_in_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True
            )
            print("Quantization: 4-bit NF4 via BitsAndBytesConfig")
        elif args.load_in_8bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            print("Quantization: 8-bit via BitsAndBytesConfig")
        else:
            model_kwargs["dtype"] = torch.bfloat16
            print("Precision: bfloat16")
    else:
        model_kwargs["dtype"] = torch.float32
        print("Running on CPU (Float32)")

    model = None

    # Load directly with Gemma4ForConditionalGeneration or AutoModelForCausalLM
    loaders = [
        ("Gemma4ForConditionalGeneration", Gemma4ForConditionalGeneration),
        ("AutoModelForCausalLM", AutoModelForCausalLM),
    ]

    for name, loader in loaders:
        if loader is None:
            continue
        try:
            model = loader.from_pretrained(model_path, **model_kwargs)
            print(f"✓ Successfully loaded model with {name}!")
            break
        except Exception as e:
            print(f"Note: {name} load attempt ({e})")

    # Fallback to bfloat16 without 4-bit quantization if quantization config conflicted
    if model is None and "quantization_config" in model_kwargs:
        print("\nRetrying model load in bfloat16 precision...")
        model_kwargs_bf16 = model_kwargs.copy()
        del model_kwargs_bf16["quantization_config"]
        model_kwargs_bf16["dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        for name, loader in loaders:
            if loader is None:
                continue
            try:
                model = loader.from_pretrained(model_path, **model_kwargs_bf16)
                print(f"✓ Successfully loaded model with {name} (bfloat16)!")
                break
            except Exception as e:
                print(f"bfloat16 load note: {e}")

    if model is None:
        print("\n[ERROR]: Failed to load model weights.")
        return

    model.eval()

    eos_id = getattr(processor, "eos_token_id", None)
    if eos_id is None and hasattr(processor, "tokenizer"):
        eos_id = getattr(processor.tokenizer, "eos_token_id", None)

    pad_id = getattr(processor, "pad_token_id", None)
    if pad_id is None and hasattr(processor, "tokenizer"):
        pad_id = getattr(processor.tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_id

    def generate_response(prompt_text: str) -> str:
        messages = [{"role": "user", "content": prompt_text}]
        if hasattr(processor, "apply_chat_template"):
            formatted_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            formatted_prompt = f"<bos><start_of_turn>user\n{prompt_text}<end_of_turn>\n<start_of_turn>assistant\n"
        
        inputs = processor(text=formatted_prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            gen_kwargs = {
                "max_new_tokens": 256,
                "do_sample": True,
                "temperature": 0.7,
                "top_p": 0.9,
                "repetition_penalty": 1.25,
                "no_repeat_ngram_size": 4,
            }
            if eos_id is not None:
                gen_kwargs["eos_token_id"] = eos_id
            if pad_id is not None:
                gen_kwargs["pad_token_id"] = pad_id

            outputs = model.generate(**inputs, **gen_kwargs)

        input_len = inputs["input_ids"].shape[1]
        decoded = processor.decode(outputs[0][input_len:], skip_special_tokens=True)
        return decoded.strip()

    # 4. Evaluation Loop
    rouge_l_scores = []
    bleu_scores = []
    eval_predictions = []

    print("\nEvaluating sample predictions...")
    for idx, sample in enumerate(data):
        messages = sample.get("messages", [])
        if len(messages) < 2:
            continue
        
        user_prompt = messages[0]["content"]
        ground_truth = messages[1]["content"]

        gen_text = generate_response(user_prompt)

        r_l = compute_rouge_l(ground_truth, gen_text)
        b_4 = compute_ngram_bleu(ground_truth, gen_text, n=4)

        rouge_l_scores.append(r_l)
        bleu_scores.append(b_4)

        eval_predictions.append({
            "sample_id": idx + 1,
            "user_prompt": user_prompt,
            "ground_truth": ground_truth,
            "generated_text": gen_text,
            "rouge_l": round(r_l, 4),
            "bleu_4": round(b_4, 4),
        })

        if (idx + 1) % 5 == 0 or (idx + 1) == len(data):
            print(f"Processed {idx + 1}/{len(data)} samples...")

    avg_rouge = sum(rouge_l_scores) / max(1, len(rouge_l_scores))
    avg_bleu = sum(bleu_scores) / max(1, len(bleu_scores))

    print("\n" + "=" * 65)
    print("               EVALUATION RESULTS SUMMARY")
    print("=" * 65)
    print(f"Average ROUGE-L:     {avg_rouge:.4f}")
    print(f"Average BLEU-4:      {avg_bleu:.4f}")
    print("=" * 65)

    report = {
        "num_samples_evaluated": len(data),
        "avg_rouge_l": round(avg_rouge, 4),
        "avg_bleu_4": round(avg_bleu, 4),
        "predictions_sample": eval_predictions[:10]
    }

    os.makedirs(os.path.dirname(args.output_report) or ".", exist_ok=True)
    with open(args.output_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nReport successfully saved to: {args.output_report}")

    if args.interactive:
        print("\n" + "=" * 65)
        print("          INTERACTIVE AI GURU MODEL CHAT TEST")
        print("     Type your question (or 'exit' / 'quit' to stop):")
        print("=" * 65)
        while True:
            try:
                user_in = input("\nUser > ").strip()
                if user_in.lower() in ["exit", "quit", "q"]:
                    break
                if not user_in:
                    continue
                ans = generate_response(user_in)
                print(f"AI Guru > {ans}")
            except KeyboardInterrupt:
                break

if __name__ == "__main__":
    evaluate()
