"""Inspect the actual Hugging Face dataset schema, stats, and sample records (Phase 1).

Usage:
    python -m scripts.inspect_dataset
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from app.services.dataset_loader import DatasetLoadResult, load_hf_dataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

SENSITIVE_OR_UNNECESSARY_FIELDS = {"phone"}
DEFAULT_OUTPUT_DIR = Path("data/processed")


def _is_missing(value: Any) -> bool:
    """Return True if a field value is None or an empty/whitespace string."""
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def _sanitize_sample_record(row: Dict[str, Any], max_str_len: int = 280) -> Dict[str, Any]:
    """Redact sensitive fields and truncate long text fields for readable reports."""
    sanitized: Dict[str, Any] = {}
    for key, val in row.items():
        if key.lower() in SENSITIVE_OR_UNNECESSARY_FIELDS:
            sanitized[key] = "[REDACTED]" if not _is_missing(val) else None
        elif isinstance(val, str) and len(val) > max_str_len:
            sanitized[key] = val[:max_str_len] + "..."
        else:
            sanitized[key] = val
    return sanitized


def _classify_columns(column_names: List[str]) -> Dict[str, List[str]]:
    """Classify verified columns by role without inventing nonexistent fields."""
    classified: Dict[str, List[str]] = {
        "restaurant_name_fields": [],
        "review_text_fields": [],
        "location_fields": [],
        "cuisine_fields": [],
        "cost_fields": [],
        "rating_fields": [],
        "other_metadata_fields": [],
    }

    for col in column_names:
        low = col.lower()
        if low == "name" or "restaurant" in low:
            classified["restaurant_name_fields"].append(col)
        elif "review" in low:
            classified["review_text_fields"].append(col)
        elif any(tok in low for tok in ("location", "city", "address", "area")):
            classified["location_fields"].append(col)
        elif any(tok in low for tok in ("cuisine", "dish")):
            classified["cuisine_fields"].append(col)
        elif any(tok in low for tok in ("cost", "price")):
            classified["cost_fields"].append(col)
        elif any(tok in low for tok in ("rate", "rating", "votes")):
            classified["rating_fields"].append(col)
        else:
            classified["other_metadata_fields"].append(col)

    return classified


def inspect_dataset(
    load_result: DatasetLoadResult,
    sample_size: int = 2,
    batch_size: int = 2000,
) -> Dict[str, Any]:
    """Inspect a loaded dataset and return structured inspection metrics."""
    ds = load_result.dataset
    columns = load_result.column_names
    missing_counts: Dict[str, int] = {col: 0 for col in columns}
    seen_hashes: set[bytes] = set()
    duplicate_rows = 0
    samples: List[Dict[str, Any]] = []

    total = len(ds)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch = ds[start:end]
        batch_len = end - start

        for idx in range(batch_len):
            row = {col: batch[col][idx] for col in columns}
            if len(samples) < sample_size:
                samples.append(_sanitize_sample_record(row))

            for col in columns:
                if _is_missing(row[col]):
                    missing_counts[col] += 1

            row_digest = hashlib.blake2b(
                json.dumps(row, sort_keys=True, default=str).encode("utf-8"),
                digest_size=16,
            ).digest()
            if row_digest in seen_hashes:
                duplicate_rows += 1
            else:
                seen_hashes.add(row_digest)

    field_roles = _classify_columns(columns)

    supported_filters: Dict[str, List[str]] = {}
    if field_roles["location_fields"]:
        supported_filters["location"] = field_roles["location_fields"]
    if field_roles["cuisine_fields"]:
        supported_filters["cuisine"] = field_roles["cuisine_fields"]
    if field_roles["cost_fields"]:
        supported_filters["budget"] = field_roles["cost_fields"]
    if field_roles["rating_fields"]:
        supported_filters["rating"] = field_roles["rating_fields"]
    for toggle in ("book_table", "online_order"):
        if toggle in columns:
            supported_filters[toggle] = [toggle]

    return {
        "dataset_id": load_result.dataset_id,
        "split": load_result.split,
        "revision": load_result.revision,
        "version": load_result.version,
        "cache_dir": load_result.cache_dir,
        "total_rows": load_result.num_rows,
        "duplicate_row_count": duplicate_rows,
        "unique_row_count": load_result.num_rows - duplicate_rows,
        "column_count": len(columns),
        "columns": columns,
        "features": load_result.features,
        "missing_values_per_column": missing_counts,
        "field_roles": field_roles,
        "supported_filters": supported_filters,
        "sample_records": samples,
    }


def _render_markdown_report(report: Dict[str, Any]) -> str:
    """Format the inspection dictionary as a readable Markdown report."""
    lines = [
        "# VibeFinder Dataset Inspection Report",
        "",
        f"- **Dataset ID:** `{report['dataset_id']}`",
        f"- **Split:** `{report['split']}`",
        f"- **Revision:** `{report['revision'] or 'N/A'}`",
        f"- **Version:** `{report['version'] or 'N/A'}`",
        f"- **Cache Directory:** `{report['cache_dir']}`",
        f"- **Total Rows:** `{report['total_rows']}`",
        f"- **Exact Duplicate Rows:** `{report['duplicate_row_count']}`",
        f"- **Unique Rows:** `{report['unique_row_count']}`",
        f"- **Total Columns:** `{report['column_count']}`",
        "",
        "## Schema & Missing Values",
        "",
        "| Column | Feature Type | Missing Count |",
        "| :--- | :--- | ---: |",
    ]
    for col in report["columns"]:
        feat = report["features"].get(col, "unknown")
        miss = report["missing_values_per_column"].get(col, 0)
        lines.append(f"| `{col}` | `{feat}` | {miss} |")

    lines.extend(["", "## Verified Field Classification", ""])
    for role, cols in report["field_roles"].items():
        cols_fmt = ", ".join(f"`{c}`" for c in cols) if cols else "_None_"
        lines.append(f"- **{role}:** {cols_fmt}")

    lines.extend(["", "## Dataset-Supported Filters", ""])
    for fname, cols in report["supported_filters"].items():
        cols_fmt = ", ".join(f"`{c}`" for c in cols)
        lines.append(f"- **{fname}:** {cols_fmt}")

    lines.extend(["", "## Sample Records (Sanitized)", ""])
    for idx, sample in enumerate(report["sample_records"], start=1):
        lines.append(f"### Sample {idx}")
        lines.append("```json")
        lines.append(json.dumps(sample, indent=2, ensure_ascii=False))
        lines.append("```")

    return "\n".join(lines) + "\n"


def write_inspection_reports(
    report: Dict[str, Any],
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> tuple[Path, Path]:
    """Write dataset_inspection.json and dataset_inspection_report.md."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "dataset_inspection.json"
    md_path = output_dir / "dataset_inspection_report.md"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(_render_markdown_report(report), encoding="utf-8")
    return json_path, md_path


def main() -> None:
    """Run dataset loading and inspection, saving reports to data/processed/."""
    load_result = load_hf_dataset()
    report = inspect_dataset(load_result)
    json_path, md_path = write_inspection_reports(report)
    logger.info("Saved JSON report to %s", json_path)
    logger.info("Saved Markdown report to %s", md_path)


if __name__ == "__main__":
    main()
