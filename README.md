# Meal Detection ML

Machine-learning project for classifying meal versus no-meal glucose time series.

## Overview

The project trains a classifier to distinguish meal and no-meal windows from CGM and insulin data. It includes feature extraction from raw time series, model training with scikit-learn, a saved classifier for inference, and a test script that writes predictions to `Result.csv`.

## Contents

- `train.py` extracts meal and no-meal windows, builds features, trains the classifier, and saves `classifier.pickle`.
- `test.py` loads the saved classifier and writes predictions for `test.csv` style input data to `Result.csv`.
- `classifier.pickle` contains the trained model saved with the project.
- `CGMData.csv`, `InsulinData.csv`, `CGM_patient2.csv`, and `Insulin_patient2.csv` contain the training data used in the project workflow.
- `CSE-572_Project-2-Machine-Model-Training_Overview-Document.pdf` outlines the project requirements and expected output format.

## Review

- The overview PDF outlines the project flow: extracting meal and no-meal sequences, selecting discriminative features, training the model, and outputting prediction labels.
- `train.py` shows the feature engineering and model-training workflow, including FFT-based and differential features.
- `test.py` shows the standalone inference path used to generate `Result.csv` from unseen samples.

## Context

This project was completed for `CSE 572 - Data Mining` at ASU. It focuses on machine-model training for meal detection from glucose and insulin time-series data and is kept separate as a standalone classification project.
