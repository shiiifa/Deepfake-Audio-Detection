# Deepfake-Audio-Detection
# Deepfake Audio Detection: Final Project Part A

## Group 1 Members
* Suzie Agatha W. Youoyou
* Shifa Amankwa-Gabbey
* Elisa Maame Nhyira B. Okyere
* Kofi Sakyi Quao Agyei
* Mirriam Sarfo

## Project Overview
This project implements a deepfake audio detection system utilizing the SceneFake dataset. The objective is to accurately classify audio clips as either "real" (genuine speech) or "fake" (AI-generated speech). The pipeline includes data preprocessing, feature extraction (MFCCs and Log Mel-Spectrograms), and the training of four distinct machine learning models: a Random Forest baseline, a Convolutional Neural Network (CNN), a Long Short-Term Memory (LSTM) network, and a Hybrid CNN-LSTM architecture.

## Dataset
* **Source:** SceneFake dataset, which contains over 195,000 labelled audio clips.
* **Data Split:** To handle the dataset's heavy class imbalance (approximately 4x more fake clips than real ones) and manage training time, a perfectly balanced subset of 2,000 total samples was created (1,000 real and 1,000 fake). The data was divided using a stratified 80/20 train-test split and normalized using a `StandardScaler`.

## Audio Preprocessing & Feature Extraction
Audio files undergo rigorous preprocessing and feature extraction to prepare them for modeling:
* **Resampling:** All audio is converted to a 16,000 Hz sample rate to standardize time resolution.
* **Silence Trimming:** Leading and trailing silences are removed (top_db=20) to ensure the model focuses purely on speech content.
* **Fixed Length Padding/Truncation:** Clips are zero-padded or truncated to exactly 5 seconds, resulting in a fixed 80,000-sample shape required for neural networks.
* **MFCCs:** 39-dimensional MFCC vectors (13 static, 13 first-order delta, and 13 second-order delta-delta coefficients) are extracted for the Random Forest and LSTM models.
* **Log Mel-Spectrograms:** 128x501 Log Mel-Spectrograms (converted to decibels) are computed to serve as 2D image-like inputs for the CNN and Hybrid models.

## Model Architectures and Performance
Four models were trained, tuned, and evaluated on Accuracy, Precision, Recall, F1-Score, and AUC-ROC. Below are the actual results from the test run:

| Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|---|---|---|---|---|---|
| **Random Forest** | 95.00% | 92.86% | 97.50% | 95.12% | 95.00% |
| **CNN** | **98.00%** | 98.48% | 97.50% | 97.99% | **99.64%** |
| **LSTM** | 90.50% | 90.10% | 91.00% | 90.55% | 95.04% |
| **Hybrid CNN-LSTM**| 61.25% | 56.34% | 100.00%| 72.07% | 94.34% |

## Key Engineering Observations
During the development and training phases, several critical interventions were made to stabilize the models:
* **CNN:** Initially stuck at 50% accuracy (random guessing). Adding `BatchNormalization` after every `Conv2D` layer stabilized training and yielded a highly successful 98% accuracy.
* **LSTM:** Faced high validation loss without clean convergence. Adding `BatchNormalization`, lowering the learning rate to 0.0005, and increasing patience to 15 epochs helped it reach 90.5% accuracy.
* **Hybrid CNN-LSTM:** The model stalled and predicted almost everything as "fake" (100% recall, 56% precision). This underperformance was tracked to a severely low initial learning rate (0.00005) which decayed to near zero, meaning effective gradient updates became negligible and the fusion layers failed to converge. Future work should involve restarting training with a higher learning rate (e.g., 0.001) and unfreezing the BatchNorm layers.
* **Random Forest:** Served as a very strong, tuning-free baseline. By using 100 decision trees and majority voting, it achieved a 95% test accuracy right out of the box.

## Environment and Dependencies
The project relies on the following Python libraries:
* `librosa`, `soundfile`: Audio loading, resampling, and feature extraction.
* `numpy`, `pandas`: Numerical operations and tabular data management.
* `matplotlib`, `seaborn`: Data visualization (spectrograms, confusion matrices, ROC curves, etc.).
* `scikit-learn`: Random Forest classifier, train/test splitting, StandardScaler normalization, and evaluation metrics.
* `tensorflow` / `keras`: Construction and training of the CNN, LSTM, and Hybrid models.
* `tqdm`, `joblib`: Progress bar tracking and model/scaler persistence.
