from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE_WORKBOOK = ROOT / "Public Mutual Fund 10Y data.xlsx"

WORKBOOK_METADATA_FILENAME = "public_mutual_fund_workbook_1e.csv"
PROFILE_FILENAME = "public_mutual_fund_profile_1e.csv"


def sanitize_sheet_name(sheet_name: str) -> str:
    normalized = sheet_name.strip().lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized)
    normalized = normalized.strip("_")
    return normalized or "sheet"


def load_workbook() -> pd.ExcelFile:
    if not SOURCE_WORKBOOK.exists():
        raise FileNotFoundError(f"Source workbook not found: {SOURCE_WORKBOOK}")
    return pd.ExcelFile(SOURCE_WORKBOOK)


def export_workbook(output_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    output_path = Path(output_dir)
    workbook = load_workbook()

    workbook_rows: list[dict[str, object]] = []
    profile_rows: list[dict[str, object]] = []

    for sheet_name in workbook.sheet_names:
        frame = workbook.parse(sheet_name, dtype=object, keep_default_na=False)
        sheet_slug = sanitize_sheet_name(sheet_name)
        csv_filename = f"public_mutual_fund_{sheet_slug}_1e.csv"
        csv_path = output_path / csv_filename
        frame.to_csv(csv_path, index=False)

        workbook_rows.append(
            {
                "sheet_name": sheet_name,
                "sheet_slug": sheet_slug,
                "csv_filename": csv_filename,
                "row_count": int(frame.shape[0]),
                "column_count": int(frame.shape[1]),
            }
        )

        for index, column_name in enumerate(frame.columns, start=1):
            series = frame[column_name]
            profile_rows.append(
                {
                    "sheet_name": sheet_name,
                    "column_position": index,
                    "column_name": str(column_name),
                    "non_empty_count": int((series.astype(str) != "").sum()),
                    "sample_value": "" if series.empty else str(series.iloc[0]),
                }
            )

    workbook_metadata = pd.DataFrame(workbook_rows)
    profile = pd.DataFrame(profile_rows)

    workbook_metadata.to_csv(output_path / WORKBOOK_METADATA_FILENAME, index=False)
    profile.to_csv(output_path / PROFILE_FILENAME, index=False)
    return workbook_metadata, profile


def load_saved_outputs(output_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    output_path = Path(output_dir)
    workbook_metadata = pd.read_csv(output_path / WORKBOOK_METADATA_FILENAME)
    profile = pd.read_csv(output_path / PROFILE_FILENAME)
    return workbook_metadata, profile


def main() -> None:
    output_dir = Path(__file__).resolve().parent
    workbook_metadata, profile = export_workbook(output_dir)
    print(f"Source workbook: {SOURCE_WORKBOOK}")
    print(f"Saved workbook metadata to {output_dir / WORKBOOK_METADATA_FILENAME}")
    print(f"Saved column profile to {output_dir / PROFILE_FILENAME}")
    print()
    print(workbook_metadata.to_string(index=False))
    print()
    print(profile.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
