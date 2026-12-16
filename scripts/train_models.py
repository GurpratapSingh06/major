"""
Standalone script to train and validate machine learning models.
Executes leak-free patient-split training on MIT-BIH Arrhythmia Database.
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model_training import train_ecg_arrhythmia_model

if __name__ == "__main__":
    print("=" * 60)
    print("STARTING ECG ARRHYTHMIA MODEL TRAINING (PATIENT SPLIT)")
    print("=" * 60)
    
    results = train_ecg_arrhythmia_model(target_mode="binary")
    
    print("\nTraining complete!")
    print(f"Test Accuracy: {results['accuracy'] * 100:.2f}%")
    print(f"Balanced Accuracy: {results['balanced_accuracy'] * 100:.2f}%")
    print(f"Test Precision: {results['precision'] * 100:.2f}%")
    print(f"Test Recall: {results['recall'] * 100:.2f}%")
    print(f"Test F1-Score: {results['f1_score'] * 100:.2f}%")
