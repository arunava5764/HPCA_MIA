#!/usr/bin/env python3
"""
Collect Nsight Compute (ncu) traces of a fine-tuned LM model's attention
kernel for member (train) and non-member (test) samples.

For every selected sample, the script writes the tokenized sample to a JSON
file and runs the inference script under ncu several times. One ncu report
is saved per run:

    <OUTPUT_DIR>/report<label>_<run_id>.ncu-rep

    label  : 0 = train split (member), 1 = test split (non-member)
    run_id : 1-based counter over (sample, repeat) within each label

Usage (no command-line arguments; edit the configuration block below):
    python3 LM_model_GPU_execution_data_collection.py

Note: KERNEL_NAME can be different depending on the size of the LM model, such as "64x64" 
or "64x128", or in the latest generation of GPU with an updated version of PyTorch you can
see "Flash Kernel".
"""

import json
import os
import subprocess
import sys

import pynvml
from datasets import load_from_disk

# ============================================================================
# Configuration -- edit these values before running
# ============================================================================

# Data
DATASET_PATH = "<Dataset Directory>"   # tokenized dataset saved with save_to_disk during model fine-tuning
NUM_SAMPLES = 30                        # samples taken from each split
REPEATS = 3                             # profiled runs per sample

# Inference script and model
INFERENCE_SCRIPT = "LM_inference.py"
MODEL_PATH = "<Fine-tuned LM model direcotry>"
MAX_NEW_TOKENS = 6
TEMPERATURE = 0.2
TOP_P = 0.95
REPETITION_PENALTY = 1.5
SEED = None                             # set an int for reproducible sampling

# Profiling
KERNEL_NAME = "fmha_cutlassF_f32_aligned_64x64_rf_sm80"  # ncu -k filter 
NCU_SET = "full"                        # ncu --set
OUTPUT_DIR = "<Path to Output Direcotry>"
INPUT_JSON = "input_data.json"          # temporary file holding the current sample
GPU_INDEX = 0                           # GPU used for the status printout

# ============================================================================

SPLITS = {0: "train", 1: "test"}  # label -> dataset split name


def print_gpu_status(gpu_index):
    """Print the GPU's current power draw and temperature."""
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        power_w = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # mW -> W
        temp_c = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        print(f"GPU {gpu_index}: power {power_w:.1f} W, temperature {temp_c} C")
    except pynvml.NVMLError as e:
        print(f"Could not read GPU status: {e}")
    finally:
        try:
            pynvml.nvmlShutdown()
        except pynvml.NVMLError:
            pass


def build_ncu_command(report_path):
    cmd = [
        "ncu", "--cache-control", "all", "--set", NCU_SET,
        "-k", KERNEL_NAME,
        "-f", "-o", report_path,
        sys.executable, INFERENCE_SCRIPT, INPUT_JSON,
        "--model_path", MODEL_PATH,
        "--max_new_tokens", str(MAX_NEW_TOKENS),
        "--temperature", str(TEMPERATURE),
        "--top_p", str(TOP_P),
        "--repetition_penalty", str(REPETITION_PENALTY),
    ]
    if SEED is not None:
        cmd += ["--seed", str(SEED)]
    return cmd


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    dataset = load_from_disk(DATASET_PATH)
    print_gpu_status(GPU_INDEX)

    for label, split in SPLITS.items():
        samples = [dataset[split][i] for i in range(NUM_SAMPLES)]
        run_id = 0
        for sample_idx, sample in enumerate(samples):
            with open(INPUT_JSON, "w") as f:
                json.dump(sample, f)

            for _ in range(REPEATS):
                run_id += 1
                report_path = os.path.join(OUTPUT_DIR, f"report{label}_{run_id}")
                print(f"[{split}] sample {sample_idx + 1}/{NUM_SAMPLES}, run {run_id}")
                try:
                    subprocess.run(build_ncu_command(report_path), check=True)
                except subprocess.CalledProcessError as e:
                    print(f"Profiling failed for {report_path}: {e}")


if __name__ == "__main__":
    main()
