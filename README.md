# IT Job Market and Skill Demand Analysis Using Machine Learning

**Academic Programme:** Master of Computer Applications (MCA)  
**Scope:** Indian IT Job Market (with Special Analytical Focus on Bengaluru)

## Project Structure

```text
ML_PROJECT/
├── IT_Job_Market_ML_Project.ipynb   # Main executable Jupyter Notebook (Phases 1–4)
├── requirements.txt                 # Python library dependencies
├── README.md                        # Setup and execution guide
├── data/
│   ├── raw/                         # Original untouched datasets (Naukri JSONL + Jobspiq CSV)
│   └── processed/                   # Cleaned dataset and 70/30 stratified train/test splits
├── src/                             # Modular Python helper functions
│   ├── __init__.py
│   └── data_prep.py                 # Phase 1 loading, cleaning, normalization, splitting
└── outputs/
    ├── figures/                     # Saved charts and plots
    └── models/                      # Saved trained ML models and vectorizers
```

## How to Run in Anaconda Jupyter Notebook

1. Open **Anaconda Navigator** and launch **Jupyter Notebook** (or open Anaconda Prompt in this folder and run `jupyter notebook`).
2. Navigate to this project directory and open `IT_Job_Market_ML_Project.ipynb`.
3. Execute cells sequentially using **Shift + Enter** (or **Cell → Run All**).
4. All paths are relative to the project root — no external environment or hardcoded absolute paths are required.

### Installing Missing Libraries (if needed)
```bash
pip install -r requirements.txt
```

## Datasets & Attribution

- **Primary Dataset:** `princejhaa/naukri-jobs-dataset` (Hugging Face, License: CC BY-NC 4.0) — Historical Indian IT job postings from Naukri (`naukri_data_scientist.jsonl`, `naukri_software_engineer.jsonl`).
- **Supplementary Benchmark:** `jaydeepgoswami/Jobspiq` (Hugging Face, License: CC BY 4.0) — Aggregated Indian IT skill demand and stated salary statistics (`skills-demand-india.csv`, `tech-salaries-stated-india.csv`).
