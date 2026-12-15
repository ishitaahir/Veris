
# Veris — ECE750 Responsible AI Research

## Project Overview

Veris is an AI-powered, Django-based healthcare platform
that integrates symptom-based disease prediction, lumbar
spine MRI analysis, and centralized patient management.

This research extends the symptom-based disease prediction
module to investigate whether disagreement between a neural
network and a separate SymCAT knowledge-based scorer can
identify potentially incorrect predictions for human review.

## Research Implementation

The original trained neural network is reused without
retraining. The research evaluation includes:

- Binary and continuous knowledge disagreement
- Neural network confidence
- Temperature scaling
- 50-pass Monte Carlo Dropout
- Combined error-detection signal
- Bootstrap confidence intervals
- Missing-symptom robustness experiments
- Review-budget simulations
- Disease-frequency subgroup analysis
- Calibration analysis

## Installation

Clone the repository:

```bash
git clone https://github.com/ishitaahir/Veris.git
cd Veris
```

Python 3.12 was used for the research evaluation.

Install the required dependencies:

```bash
python -m pip install -r research/requirements.txt
```


## Dataset

The research uses the Disease-Symptom Dataset by
Dhivyesh R K, available on Kaggle:

[Download the Disease-Symptom Dataset from Kaggle](https://www.kaggle.com/datasets/dhivyeshrk/diseases-and-symptoms-dataset)

Download the CSV file, rename it to patient_cases.csv,
and place it inside the research folder:

research/patient_cases.csv

Dataset characteristics:
- Original records: 246,945
- Duplicate records: 57,298
- Unique records: 189,647
- Symptom features: 377
- Disease categories: 773

## Required Model Files

Retain the following original Veris resources:

- symcat/models/symptom_disease_best.pt
- symcat/data/symptom_encoder.pkl
- symcat/data/idx_to_disease.pkl
- symcat/data/merged_symptom_disease_data.csv

## Running the Experiment

From the repository root, execute:

```bash
python research/evaluate.py
```

## Experimental Results

Generated metrics, tables and figures are stored in:

research/results/

The evaluation uses 2,000 calibration cases and
8,000 evaluation cases.

## Main Findings

- Neural classification accuracy: 82.84%
- Confidence AUROC: 0.9610
- Continuous disagreement AUROC: 0.8109
- Binary disagreement AUROC: 0.8079
- MC Dropout AUROC: 0.9463
- Combined signal AUROC: 0.9611

Knowledge-based disagreement provides useful error
information but does not outperform neural confidence
overall.

## Limitations

The original training split remains unverified.
Potential training-data overlap and shared knowledge
sources limit generalization.

This research is an exploratory Responsible AI study,
not a clinically validated diagnostic system.

