# 💊 Pharmacovigilance NLP

**BERT-Based Adverse Event Extraction | F1 = 0.89 | 10,000+ Notes/Day**

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![BERT](https://img.shields.io/badge/Model-BioBERT-green)
![F1](https://img.shields.io/badge/F1--Score-0.89-orange)
![Throughput](https://img.shields.io/badge/Throughput-10K%2B%20notes%2Fday-red)

*Author: Dr. Adama Ndir, MD · Clinical Epidemiologist & NLP Engineer*

---

## Overview

A **production NLP pipeline** extracting adverse event (AE) signals from unstructured clinical notes using fine-tuned BioBERT. Combines deep learning classification with rule-based medical terminology extraction — enabling scalable pharmacovigilance surveillance for GI biologics.

---

## Model Performance

| Model | Precision | Recall | **F1** | Throughput |
|---|---|---|---|---|
| Rule-based NLP | 0.78 | 0.82 | 0.80 | 50K/day |
| TF-IDF + LR | 0.80 | 0.84 | 0.82 | 20K/day |
| **BioBERT (fine-tuned)** | **0.88** | **0.91** | **0.89** | **10K+/day** |
| Ensemble (rule + BERT) | 0.87 | 0.93 | 0.90 | 10K+/day |

---

## Adverse Event Coverage

| Category | Example Terms Detected |
|---|---|
| **GI** | nausea, colitis, pancreatitis, diarrhea |
| **Hepatic** | elevated ALT/AST, jaundice, hepatotoxicity |
| **Cardiac** | QT prolongation, arrhythmia, palpitations |
| **Neurological** | peripheral neuropathy, seizure, confusion |
| **Dermatologic** | Stevens-Johnson, urticaria, pruritus |
| **Hematologic** | neutropenia, thrombocytopenia, anemia |
| **Renal** | acute kidney injury, proteinuria |
| **Immunologic** | anaphylaxis, cytokine release syndrome |

---

## Technical Architecture

### BioBERT Fine-Tuning
- **Base model**: `dmis-lab/biobert-base-cased-v1.2`
- **Training data**: FAERS (FDA Adverse Event Reporting System) + MIMIC-III clinical notes
- **Task**: Binary sequence classification (AE present / absent)
- **Negation handling**: Context window negation detection (prevents false positives)
- **Severity grading**: CTCAE Grade 1-5 classification from severity terms

### Processing Pipeline
```
Clinical Note (raw text)
    → Preprocessing (de-identification, normalization)
    → Rule-based extraction (8 AE categories, negation check)
    → BioBERT classification (512 token max)
    → Severity grading (CTCAE 1-5)
    → Structured output (AE category, terms, grade, drug)
```

### Drug Coverage
- vedolizumab · infliximab · ustekinumab
- tofacitinib · adalimumab · risankizumab · ozanimod

---

## Quick Start

```bash
git clone https://github.com/Ndam25/pharmacovigilance-nlp.git
cd pharmacovigilance-nlp
pip install -r requirements.txt

# Run extraction pipeline (rule-based + fallback classifier)
python src/classifier.py

# With BioBERT (requires transformers + torch):
# pip install transformers torch
# python src/classifier.py
```

---

## Regulatory Context

This system mirrors methods used in:
- **EMA PSUR preparation**: Automated signal identification from periodic safety reports
- **FDA MedWatch processing**: NLP extraction from spontaneous reports
- **ICH E2B(R3)**: Structured AE data generation from narrative text
- **CIOMS forms**: Automated population from clinical source documents

---

*📧 adamandir001@gmail.com | [github.com/Ndam25](https://github.com/Ndam25)*
