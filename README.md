# HPCA 2027 Artifact

This repository contains the artifact for the paper:

**_Etched in Execution: GPU Microarchitectural Leakage of Membership Signals from Attention Kernels_**  
*Accepted to the 33rd IEEE International Symposium on High-Performance Computer Architecture (HPCA) 2027.*

This artifact provides a proof-of-concept implementation of our proposed GPU side-channel attack model. The included Jupyter Notebooks demonstrate how GPU attention-kernel performance counters can be used to perform Membership Inference attacks (MIA) against Language Models (LM).

This repository reproduces the experimental results reported in **Table 3** and **Subsection V-B (Attack on Real Cloud Environment)** of the paper, showing that our attack identifies different LM models' training samples with competitive accuracy across different NVIDIA GPU architectures. We also provide the artifact for the **Proposed Mitigation** results given in **Table 7** of the paper, for our newly introduced **Hadamard Transformation-based** mitigation approach.

The artifact has two parts:

1. **Attack evaluation on the provided traces** (main part, no GPU needed): Jupyter Notebooks that train the MI classifier on our released traces and reproduce the paper's numbers.
2. **Collecting new GPU traces** (optional, small-scale, needs an NVIDIA GPU): two Python scripts that profile an LM's attention kernel with Nsight Compute for member and non-member samples, so evaluators can check that the leakage shows up on their own hardware. Please note, before collecting the traces, you need to fine-tune the model on those particular datasets for a few epochs, and both model fine-tuning and data collection will take at least 6 to 8 hours depending on the model size.

---

## 📦 Repository Contents

- **`LLM_MIA_<Model>_<Dataset>.ipynb`** — one notebook per model/dataset pair (e.g. `LLM_MIA_Pythia_70M_WikiText.ipynb`). Each notebook:
  - Loads shadow model traces
  - Trains a Membership Inference classifier
  - Evaluates the attack on target model traces
  - Reproduces the corresponding results reported in the paper
- **`LLM_MIA_<Model>_WikiText_Mitigation.ipynb`** — the same attack evaluated on traces collected with the Hadamard Transformation-based mitigation (Table 7).
- **`LM_inference.py`** — runs text generation with a fine-tuned LM on one tokenized sample. It is launched under Nsight Compute by the collection script.
- **`LM_model_GPU_execution_data_collection.py`** — collects Nsight Compute traces of the attention kernel for member (train) and non-member (test) samples.
- Utility code and processing logic (embedded in the notebooks)

---

## 📂 Dataset Download

Both the shadow model traces and target model traces used in the paper can be downloaded from Zenodo:

👉 **Dataset link:** [https://zenodo.org/records/24712297](https://zenodo.org/records/24712297)

After downloading, extract the ZIP files inside the same folder where all the notebook files are downloaded.

---

### Software
- Python **3.10.12+**
- Jupyter Notebook / JupyterLab
- Standard Python ML/data libraries (NumPy, Scikit-learn, Pandas, Matplotlib, etc.)

Only for collecting *new* traces (not required for running the provided ones):
- An NVIDIA GPU with a CUDA driver, and **NVIDIA Nsight Compute** (`ncu` on your `PATH`)
- PyTorch with CUDA, Hugging Face `transformers` and `datasets`, and `nvidia-ml-py` (provides `pynvml`):
  ```bash
  pip install torch transformers datasets nvidia-ml-py
  ```

---

## ▶️ Part 1: Reproduce the Results from the Provided Traces

1. **Download & extract** the trace dataset from Zenodo.
2. Open the notebook:  Set the Dataset Path. Inside the notebook, locate the following placeholder in the 2nd code block:

```python
...........
for i in range(2):
    temp1=[]
    for j in range(1,301):
        path='mem_csv_pythia_70m_wikitext/report'+str(i)+'_'+str(j)+'.csv' //Shadow Model Traces
        data=pd.read_csv(path)
        temp1.append(data)
    llm_shadow_data.append(temp1)

for i in range(2):
    temp1=[]
    for j in range(1,91):
        path='mem_csv_pythia_70m_wikitext_test/report'+str(i)+'_'+str(j)+'.csv' //Target Model Traces
        data=pd.read_csv(path)
        temp1.append(data)
    llm_target_data.append(temp1)
.............
```
3. Replace it with the actual path where you extracted the dataset.
4. Run the Notebook: From the Jupyter interface, select: Kernel → Restart & Run All. The notebook will automatically
     1. load the shadow model traces.
     2. Train the Membership Inference (MI) classifier.
     3. Evaluate the classifier on the target model traces.
     4. Output accuracy metrics, including the attack success rate (ASR) or Test Accuracy on Target model data, AUC, F1 Score and TPR @ 0.1 FPR.

---

## 📑 Expected Output

After running all cells successfully, the notebook will generate:

1. Plots showing training and validation curves for the classifier
2. A confusion matrix and related accuracy metrics
3. Final Membership Inference accuracy matching the results reported in the paper

## 🎯 Supported Claims (per the Paper)

This artifact supports and validates the following claims:
1. GPU attention-kernel performance counters leak sufficient information to enable Membership Inference attacks.
2. Leakage characteristics differ between training and non-training samples.
3. On NVIDIA Ampere GPUs, this leakage enables near-perfect MI attacks against LM-Base models.

---

## 🔬 Part 2 (Optional): Collect New GPU Traces for a Small Analysis (Run time 6 to 8 Hours minimum)

This part lets you collect a fresh, small set of attention-kernel traces on your own GPU and run the attack notebook on them. With the default settings (30 member + 30 non-member samples, 3 profiled runs each), it produces **90 traces per class**, which is exactly the size of the target-trace set the notebooks expect (`report0_1` … `report0_90` and `report1_1` … `report1_90`).

### What you need

- **A fine-tuned LM directory**, saved with Hugging Face `save_pretrained` (it must contain the model's config, weights and tokenizer files).
- **The tokenized dataset used to fine-tune it**, saved with `datasets.save_to_disk`. It must have a `train` split (members) and a `test` split (non-members), and each sample must contain `input_ids` (and optionally `attention_mask`).
- **Permission to read GPU performance counters.** By default, NVIDIA restricts this to admin users. Either run the collection with `sudo`, or allow non-admin profiling as described in NVIDIA's [ERR_NVGPUCTRPERM guide](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters).
- **GPU Memory** You need atleast 24 GB of NVIDIA GPU memory to fine-tune the  model and also to collect the traces. 

### Step 1: Configure the collection script

The collection script takes **no command-line arguments**. Open `LM_model_GPU_execution_data_collection.py` and edit the configuration block at the top:

| Variable | Meaning | Default |
|---|---|---|
| `DATASET_PATH` | Tokenized dataset directory (from `save_to_disk`) | — (must set) |
| `MODEL_PATH` | Fine-tuned LM directory | — (must set) |
| `OUTPUT_DIR` | Where the Nsight Compute reports are written | — (must set) |
| `NUM_SAMPLES` | Samples taken from each split (train and test) | `30` |
| `REPEATS` | Profiled runs per sample | `3` |
| `MAX_NEW_TOKENS`, `TEMPERATURE`, `TOP_P`, `REPETITION_PENALTY` | Generation settings passed to `LM_inference.py` | `6`, `0.2`, `0.95`, `1.5` |
| `SEED` | Set an integer for reproducible sampling | `None` |
| `KERNEL_NAME` | Attention kernel profiled by `ncu -k` | `fmha_cutlassF_f32_aligned_64x64_rf_sm80` . In older PyTorch versions (>2.4.1 and <=2.8.1) we generally see FMHA but above 2.8.1 `flash_forward_kernel` is invocked|
| `NCU_SET` | Nsight Compute metric set | `full` |
| `INPUT_JSON` | Temporary file holding the current sample | `input_data.json` |
| `GPU_INDEX` | GPU whose power and temperature are printed at start | `0` |

**Check the kernel name on your GPU.** The attention kernel's name depends on the GPU architecture, the model size and the PyTorch version. For example, the tile size can be `64x64` or `64x128`, and newer GPUs with recent PyTorch versions may use a Flash Attention kernel instead. To find the name on your setup, profile one sample and look for the attention kernel in the summary:

```bash
# Write one sample to input_data.json first (or run the collection script once and stop it).
ncu --launch-count 300 --metrics gpu__time_duration.sum --print-summary per-kernel \
    python3 LM_inference.py input_data.json --model_path <Fine-tuned LM model directory>
```

Copy the attention kernel's name (e.g. the one starting with `fmha_` or containing `flash`) into `KERNEL_NAME`.

### Step 2: Run the collection

Run it from the repository folder, so the script can find `LM_inference.py`:

```bash
python3 LM_model_GPU_execution_data_collection.py
```

If you need `sudo` for the performance counters, keep your Python environment so the same interpreter and packages are used:

```bash
sudo -E env "PATH=$PATH" python3 LM_model_GPU_execution_data_collection.py
```

The script prints the GPU's power and temperature, then profiles every sample. It writes one report per run to `OUTPUT_DIR`:

```
<OUTPUT_DIR>/report<label>_<run_id>.ncu-rep
    label  : 0 = train split (member), 1 = test split (non-member)
    run_id : 1 … NUM_SAMPLES × REPEATS, counted separately for each label
```

With the default settings this is 180 profiled runs. Because the `full` metric set replays each kernel many times, expect this to take a while. For a quicker first check, lower `NUM_SAMPLES` or `REPEATS` (but see Step 4 on matching the notebook).

You can also run the inference script on its own to check that the model loads and generates:

```bash
python3 LM_inference.py input_data.json --model_path <Fine-tuned LM model directory> --print_output
```

### Step 3: Convert the reports to CSV

The notebooks read CSV files. Export each report's raw metrics with Nsight Compute:

```bash
mkdir -p mem_csv_new_target
for f in <OUTPUT_DIR>/*.ncu-rep; do
    ncu --import "$f" --page raw --csv > mem_csv_new_target/$(basename "$f" .ncu-rep).csv
done
```

This gives `mem_csv_new_target/report0_1.csv` … `report1_90.csv`, in the same layout as the target-trace folders on Zenodo.

### Step 4: Run the attack on the new traces

1. Open the notebook that matches the model and dataset you profiled (e.g. `LLM_MIA_Pythia_70M_WikiText.ipynb` for a Pythia-70M model fine-tuned on WikiText).
2. In the 2nd code block, keep the shadow-trace path pointing to the Zenodo shadow traces, and change the target-trace path to your new folder:
   ```python
   path='mem_csv_new_target/report'+str(i)+'_'+str(j)+'.csv'   # Target Model Traces (newly collected)
   ```
3. If your `KERNEL_NAME` differs from `fmha_cutlassF_f32_aligned_64x64_rf_sm80`, update the `kernel_name` list in the notebook's Section 3 to the full kernel name shown in the CSV's `Kernel Name` column. In case if the kernel name differs like `flash_forward_kernel`, then you need to collect the full set of traces for the shadow model as well. 
4. Select Kernel → Restart & Run All. The classifier is trained on the shadow traces and evaluated on your traces.

**Notes for a meaningful comparison:**
- The provided shadow traces were collected on NVIDIA Ampere and Ada Lovelace GPU. The classifier transfers best when your traces come from the **same GPU architecture, model and dataset** as the shadow traces.
- The notebooks expect **90 traces per class** for the target set. If you change `NUM_SAMPLES` or `REPEATS`, update the `range(1,91)` and `range(90)` loops in the notebook to `NUM_SAMPLES × REPEATS`.
- To run the whole pipeline on your own hardware, you can also collect a shadow set with the same scripts (the notebooks expect 300 traces per class, e.g. `NUM_SAMPLES = 100`, `REPEATS = 3`, from a separately fine-tuned shadow model) and point the shadow-trace path to it.

### Troubleshooting

- **`ERR_NVGPUCTRPERM`**: you don't have permission to read performance counters. See *What you need* above.
- **`==WARNING== No kernels were profiled`** (and empty or missing reports): `KERNEL_NAME` doesn't match any kernel on your setup. Find the right name as shown in Step 1.
- **`ModuleNotFoundError` when using `sudo`**: `sudo` switched to a different Python. Use the `sudo -E env "PATH=$PATH" …` form above.

---
