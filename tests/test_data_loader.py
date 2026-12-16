"""
Tests for Data Loaders (src/data_loader.py).
Verifies non-destructive reading, correct column headers, and schema parsing.
"""

import pytest
import pandas as pd
from pathlib import Path

from src.data_loader import (
    get_dataset_inventory,
    load_mimic_admissions,
    load_mimic_cardiovascular_admissions,
    get_mitbih_record_list,
    load_mitbih_record,
    get_ptb_record_list,
    load_ptb_record
)


def test_dataset_inventory():
    """Verify that all 3 datasets are detected and have valid metadata."""
    inv = get_dataset_inventory()
    assert "mimic" in inv
    assert "mitbih" in inv
    assert "ptb" in inv

    assert inv["mimic"]["exists"] is True
    assert inv["mimic"]["files_found"] > 0

    assert inv["mitbih"]["exists"] is True
    assert inv["mitbih"]["record_pairs"] > 0

    assert inv["ptb"]["exists"] is True
    assert inv["ptb"]["files_found"] > 0


def test_load_mimic_admissions():
    """Verify admissions loading, timestamp parsing, and LOS calculation."""
    df = load_mimic_admissions()
    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert "hadm_id" in df.columns
    assert "admittime" in df.columns
    assert "los_days" in df.columns
    assert pd.api.types.is_datetime64_any_dtype(df["admittime"])
    assert (df["los_days"].dropna() >= 0).all()


def test_load_mimic_cardiovascular():
    """Verify join with diagnoses_icd to isolate cardiovascular cases."""
    adm_df, cv_diag = load_mimic_cardiovascular_admissions()
    assert "is_cardiovascular" in adm_df.columns
    assert isinstance(cv_diag, pd.DataFrame)
    assert adm_df["is_cardiovascular"].sum() > 0


def test_load_mitbih_record():
    """Verify MIT-BIH signal and annotation loading."""
    records = get_mitbih_record_list()
    assert len(records) > 0

    rec_id = records[0]
    sig_df, annot_df = load_mitbih_record(rec_id, max_samples=1000)
    
    assert isinstance(sig_df, pd.DataFrame)
    assert not sig_df.empty
    assert "sample_index" in sig_df.columns
    assert "time_sec" in sig_df.columns
    # Check that quotes were removed from column headers
    assert not any("'" in c for c in sig_df.columns)

    assert isinstance(annot_df, pd.DataFrame)
    if not annot_df.empty:
        assert "symbol" in annot_df.columns
        assert "sample_num" in annot_df.columns


def test_load_ptb_record():
    """Verify PTB 15-lead signal loading."""
    ptb_records = get_ptb_record_list()
    assert len(ptb_records) > 0

    sample_file = ptb_records[0]
    df = load_ptb_record(sample_file, max_samples=2000)

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2000
    assert "time_sec" in df.columns
    assert "i" in df.columns
    assert "ii" in df.columns
    assert "v1" in df.columns


def test_load_missing_record_raises():
    """Verify error handling on invalid files."""
    with pytest.raises(FileNotFoundError):
        load_mitbih_record("non_existent_record_999")

    with pytest.raises(FileNotFoundError):
        load_ptb_record("non_existent_file.csv")
