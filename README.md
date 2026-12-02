# HPCA 2027 Artifact

This repository contains the artifact for the paper:

**_Etched in Execution: GPU Microarchitectural Leakage of Membership Signals from Attention Kernels_**  
*Accepted to the 33th IEEE International Symposium on High-Performance Computer Architecture (HPCA) 2027.*

This artifact provides a proof-of-concept implementation of our proposed GPU side-channel attack model. The included Jupyter Notebooks demonstrate how GPU attention-kernel performance counters can be used to perform Membership Inference attacks (MIA) against Language Models (LM).

This repository reproduces the experimental results reported in **Tables 3** and **Subsection V-B (Attack on Real Cloud Environment)** of the paper, showing that our attack identifies different LM models' training samples with competitive accuracy across different NVIDIA GPU architectures. Also, we have given the artifact for the **Proposed Mitigation** results given in **Table 7** in the paper against our newly introduced **Hadamard Transformation-based*** mitigation approach.

---

## 📦 Repository Contents

- **`Table_X...`** — X denotes the table number in the paper. Each notebook in the folder:
  - Loads shadow model traces
  - Trains a Membership Inference classifier
  - Evaluates the attack on target model traces
  - Reproduces the corresponding results of the table **X** reported in the paper
- Utility code and processing logic (embedded in the notebook)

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
- CUDA + CUPTI (only needed if collecting *new* traces; not required for running the provided ones)

---

## ▶️ How to Reproduce the Results

1. **Download & extract** the trace dataset from Zenodo.
2. Open the notebook:  Set the Dataset Path. Inside the notebook, locate the following placeholder in the 2nd code block:

```python
...........
for i in range(2):
    temp1=[]
    for j in range(1,301):
        path='mem_csv_opt_350m_agnews/report'+str(i)+'_'+str(j)+'.csv' //Shadow Model Traces
        data=pd.read_csv(path)
        temp1.append(data)
    llm_shadow_data.append(temp1)

for i in range(2):
    temp1=[]
    for j in range(1,91):
        path='mem_csv_opt_350m_agnews_test/report'+str(i)+'_'+str(j)+'.csv' //Target Model Traces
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

