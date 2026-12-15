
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
pip install torch==2.15.0 numpy pandas scipy scikit-learn matplotlib joblib
```

## Dataset

Download the Disease Prediction Using Symptoms Dataset
from Kaggle and save it as:

research/patient_cases.csv

The recovered dataset contains:

- 246,945 original records
- 189,647 unique records after deduplication
- 377 symptom features
- 773 disease categories

The original training/test split could not be verified.
Consequently, the results are exploratory rather than
independent estimates of generalization performance.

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

