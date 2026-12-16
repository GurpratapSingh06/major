"""
Configuration and constants for the AI-Based Cardiovascular Hospital Resource Strategy Optimizer.
"""

from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset Paths
MIMIC_DIR = PROJECT_ROOT / "mimic-iv-clinical-database-demo-2.2"
MITBIH_DIR = PROJECT_ROOT / "mitbih_database"
PTB_DIR = PROJECT_ROOT / "PTB diagnostic ecg database csv files"

# Output and Artifact Paths
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DEMO_DATA_DIR = DATA_DIR / "demo"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Ensure runtime directories exist
for p in [MODELS_DIR, PROCESSED_DATA_DIR, DEMO_DATA_DIR, REPORTS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# ECG Constants
MITBIH_SAMPLING_RATE = 360  # Hz
PTB_SAMPLING_RATE = 1000    # Hz (Standard PTB diagnostic ecg rate)

# AAMI EC57 Heartbeat Class Mapping
# N: Normal beat (N, L, R, e, j)
# S: Supraventricular ectopic beat (A, a, J, S)
# V: Ventricular ectopic beat (V, E)
# F: Fusion beat (F)
# Q: Unknown / unclassifiable beat (/, f, Q)
AAMI_CLASSES = {
    'N': ['N', 'L', 'R', 'e', 'j'],
    'S': ['A', 'a', 'J', 'S'],
    'V': ['V', 'E'],
    'F': ['F'],
    'Q': ['/', 'f', 'Q']
}

AAMI_CLASS_NAMES = {
    'N': 'Normal Beat',
    'S': 'Supraventricular Ectopic',
    'V': 'Ventricular Ectopic',
    'F': 'Fusion Beat',
    'Q': 'Paced / Unknown'
}

# Cardiovascular ICD Code Ranges
# ICD-9: 390-459 (Diseases of the circulatory system)
# ICD-10: I00-I99 (Diseases of the circulatory system)
CV_ICD9_PREFIXES = tuple(str(i) for i in range(390, 460))
CV_ICD10_PREFIXES = tuple(f"I{str(i).zfill(2)}" for i in range(0, 100))

# Standard Hospital Resource Optimizer Default Departments
DEFAULT_DEPARTMENTS = [
    {
        "name": "Cardiac Intensive Care Unit (CCU)",
        "code": "CCU",
        "default_demand": 24,
        "default_beds": 20,
        "priority_weight": 3.0,
        "staff_per_bed": 1.0,     # 1:1 or 1:2 intensive nurse/staff ratio
        "min_staff_required": 16,
        "max_capacity": 30
    },
    {
        "name": "Cardiology Inpatient Ward",
        "code": "CARD",
        "default_demand": 45,
        "default_beds": 40,
        "priority_weight": 2.2,
        "staff_per_bed": 0.35,    # ~1:3 nurse-to-bed ratio
        "min_staff_required": 12,
        "max_capacity": 60
    },
    {
        "name": "Emergency & Triage (Cardiac Track)",
        "code": "ED_CARD",
        "default_demand": 35,
        "default_beds": 30,
        "priority_weight": 2.5,
        "staff_per_bed": 0.40,    # ~1:2.5 ratio
        "min_staff_required": 10,
        "max_capacity": 45
    },
    {
        "name": "General Medical / Step-Down",
        "code": "STEP_MED",
        "default_demand": 50,
        "default_beds": 50,
        "priority_weight": 1.5,
        "staff_per_bed": 0.25,    # ~1:4 ratio
        "min_staff_required": 10,
        "max_capacity": 70
    }
]
