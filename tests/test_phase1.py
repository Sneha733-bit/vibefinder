"""Phase 1 tests: dataset config, mocked HF loading, error handling, and schema inspection."""

import builtins
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.config import Settings
from app.services.dataset_loader import (
    DatasetEmptyError,
    DatasetLoadResult,
    DatasetNetworkError,
    DatasetSplitNotFoundError,
    load_hf_dataset,
)
from scripts.inspect_dataset import inspect_dataset, write_inspection_reports


class _FakeDataset:
    """Minimal in-memory Dataset stand-in supporting slicing, len, column_names, features, and info."""

    def __init__(self, rows: list[dict], features: dict | None = None) -> None:
        self._rows = rows
        self.column_names = list(rows[0].keys()) if rows else []
        self.features = features or {col: "Value(dtype='string')" for col in self.column_names}
        self.info = SimpleNamespace(
            version="0.0.0",
            download_checksums={
                "hf://datasets/ManikaSaini/zomato-restaurant-recommendation@abc123def456/zomato.csv": {}
            },
        )

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, item):
        if isinstance(item, slice):
            sliced = self._rows[item]
            return {col: [r[col] for r in sliced] for col in self.column_names}
        return self._rows[item]


def test_dataset_configuration_defaults() -> None:
    """Dataset configuration uses the authoritative Hugging Face ID, split, and cache path."""
    settings = Settings(_env_file=None)
    assert settings.DATASET_ID == "ManikaSaini/zomato-restaurant-recommendation"
    assert settings.DATASET_SPLIT == "train"
    assert settings.DATASET_CACHE_DIR == "data/raw/hf_cache"


def test_successful_dataset_loading_mocked(tmp_path: Path) -> None:
    """load_hf_dataset returns DatasetLoadResult with provenance when mocked."""
    fake_ds = _FakeDataset(
        [
            {
                "name": "Jalsa",
                "location": "Banashankari",
                "cuisines": "North Indian",
                "rate": "4.1/5",
                "approx_cost(for two people)": "800",
                "reviews_list": "[('Rated 4.0', 'Great food')]",
                "phone": "080 123456",
            }
        ]
    )
    settings = Settings(_env_file=None, DATASET_CACHE_DIR=str(tmp_path / "hf_cache"))

    with patch("datasets.load_dataset", return_value=fake_ds) as mock_load:
        result = load_hf_dataset(settings=settings)

    mock_load.assert_called_once_with(
        "ManikaSaini/zomato-restaurant-recommendation",
        split="train",
        cache_dir=str(tmp_path / "hf_cache"),
        revision="refs/convert/parquet",
    )
    assert result.dataset_id == "ManikaSaini/zomato-restaurant-recommendation"
    assert result.split == "train"
    assert result.num_rows == 1
    assert result.revision == "abc123def456"
    assert "name" in result.column_names


def test_missing_split_handling(tmp_path: Path) -> None:
    """Missing split raises DatasetSplitNotFoundError."""
    settings = Settings(_env_file=None, DATASET_CACHE_DIR=str(tmp_path / "hf_cache"))
    with patch("datasets.load_dataset", side_effect=ValueError("Unknown split 'validation'")):
        with pytest.raises(DatasetSplitNotFoundError):
            load_hf_dataset(split="validation", settings=settings)


def test_network_failure_handling(tmp_path: Path) -> None:
    """Network errors raise DatasetNetworkError."""
    settings = Settings(_env_file=None, DATASET_CACHE_DIR=str(tmp_path / "hf_cache"))
    with patch("datasets.load_dataset", side_effect=ConnectionError("HF unreachable")):
        with pytest.raises(DatasetNetworkError):
            load_hf_dataset(settings=settings)


def test_empty_dataset_handling(tmp_path: Path) -> None:
    """Zero-row split raises DatasetEmptyError."""
    empty_ds = _FakeDataset([])
    settings = Settings(_env_file=None, DATASET_CACHE_DIR=str(tmp_path / "hf_cache"))
    with patch("datasets.load_dataset", return_value=empty_ds):
        with pytest.raises(DatasetEmptyError):
            load_hf_dataset(settings=settings)


def test_no_fallback_to_old_csv(tmp_path: Path, monkeypatch) -> None:
    """Failure to load Hugging Face dataset never falls back to a local CSV file."""
    dummy_csv = tmp_path / "zomato.csv"
    dummy_csv.write_text("name,location\nOldPlace,OldCity\n", encoding="utf-8")

    real_open = builtins.open

    def guarded_open(file, *args, **kwargs):
        if str(file).endswith(".csv"):
            raise AssertionError("Loader must never fall back to local CSV files")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    settings = Settings(_env_file=None, DATASET_CACHE_DIR=str(tmp_path / "hf_cache"))

    with patch("datasets.load_dataset", side_effect=ConnectionError("Offline")):
        with pytest.raises(DatasetNetworkError):
            load_hf_dataset(settings=settings)


def test_schema_inspection_and_missing_value_reporting(tmp_path: Path) -> None:
    """inspect_dataset reports schema, missing values, duplicates, redacts phone, and writes files."""
    rows = [
        {
            "name": "Jalsa",
            "location": "Banashankari",
            "cuisines": "North Indian",
            "rate": "4.1/5",
            "approx_cost(for two people)": "800",
            "reviews_list": "[('Rated 4.0', 'Peaceful vibe')]",
            "phone": "080 999999",
        },
        {
            "name": "Spice",
            "location": "",
            "cuisines": None,
            "rate": "4.0/5",
            "approx_cost(for two people)": "600",
            "reviews_list": "[]",
            "phone": None,
        },
        {
            "name": "Jalsa",
            "location": "Banashankari",
            "cuisines": "North Indian",
            "rate": "4.1/5",
            "approx_cost(for two people)": "800",
            "reviews_list": "[('Rated 4.0', 'Peaceful vibe')]",
            "phone": "080 999999",
        },
    ]
    fake_ds = _FakeDataset(rows)
    load_result = DatasetLoadResult(
        dataset=fake_ds,
        dataset_id="ManikaSaini/zomato-restaurant-recommendation",
        split="train",
        cache_dir=str(tmp_path / "hf_cache"),
        num_rows=len(rows),
        column_names=fake_ds.column_names,
        features=fake_ds.features,
        revision="abc123def456",
        version="0.0.0",
    )

    report = inspect_dataset(load_result, sample_size=2, batch_size=2)
    assert report["total_rows"] == 3
    assert report["duplicate_row_count"] == 1
    assert report["unique_row_count"] == 2
    assert report["missing_values_per_column"]["location"] == 1
    assert report["missing_values_per_column"]["cuisines"] == 1
    assert report["sample_records"][0]["phone"] == "[REDACTED]"
    assert "location" in report["supported_filters"]
    assert "cuisine" in report["supported_filters"]
    assert "budget" in report["supported_filters"]
    assert "rating" in report["supported_filters"]

    json_path, md_path = write_inspection_reports(report, output_dir=tmp_path / "processed")
    assert json_path.exists()
    assert md_path.exists()
    loaded_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded_json["total_rows"] == 3
