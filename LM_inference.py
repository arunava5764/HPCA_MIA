#!/usr/bin/env python3
"""
Run text generation with a fine-tuned Pythia model on one tokenized input.

The input is a JSON file holding one tokenized sample (it must contain
"input_ids" and may contain "attention_mask"), as written by
LM_model_GPU_execution_data_collection.py. This script is meant to be launched
under Nsight Compute (ncu) so the attention kernels run during generation
can be profiled.

Example:
    python3 LM_inference.py input_data.json \
        --model_path ./pythia_70m_wikitext_10_epochs_target/final \
        --max_new_tokens 6
"""

import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Only these keys of the tokenized sample are passed to model.generate().
MODEL_INPUT_KEYS = ("input_ids", "attention_mask")


def parse_args():
    parser = argparse.ArgumentParser(description="Pythia text generation on a tokenized input")
    parser.add_argument("input_json", type=str,
                        help="JSON file holding one tokenized sample")
    parser.add_argument("--model_path", type=str,
                        default="./pythia_70m_wikitext_10_epochs_target/final",
                        help="Directory of the fine-tuned model and tokenizer")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to run on (default: cuda)")
    parser.add_argument("--max_new_tokens", type=int, default=6,
                        help="Number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.2,
                        help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.95,
                        help="Nucleus sampling top-p")
    parser.add_argument("--repetition_penalty", type=float, default=1.5,
                        help="Repetition penalty")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducible sampling (default: not set)")
    parser.add_argument("--print_output", action="store_true",
                        help="Print the generated text")
    return parser.parse_args()


def load_model(model_path, device):
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True)
    model.to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def generate_text(sample, model, tokenizer, device, max_new_tokens,
                  temperature, top_p, repetition_penalty):
    inputs = {
        k: torch.tensor(sample[k]).unsqueeze(0).to(device)
        for k in MODEL_INPUT_KEYS if k in sample
    }
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def main():
    args = parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    model, tokenizer = load_model(args.model_path, args.device)

    with open(args.input_json, "r") as f:
        sample = json.load(f)

    output = generate_text(
        sample, model, tokenizer, args.device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
    )

    if args.print_output:
        print(output)


if __name__ == "__main__":
    main()
