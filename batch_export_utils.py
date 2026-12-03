"""
batch_export_utils.py
---------------------
Modular helper for Admin Batch Metadata Extraction & Export.

Responsibilities:
- Accept a list of (filename, raw_bytes) pairs.
- For each file, call the existing extraction & verification pipeline
  (_decode_all from extractor.py) without modifying any core module.
- Return a structured pandas DataFrame with one row per image.
- Provide helpers to serialise the DataFrame to CSV bytes and an
  in-memory openpyxl .xlsx BytesIO buffer.

This module has ZERO DCT / AES / SHA-256 logic of its own.
It only orchestrates calls to the existing backend functions.
"""

from __future__ import annotations

import io
import os
import tempfile
from typing import List, Tuple

import pandas as pd

# Existing backend – imported, never rewritten.
from extractor import extract_full_details
from capacity_utils import calculate_capacity
from env_utils import get_stego_key

# ---------------------------------------------------------------------------
# Schema definition (column order preserved throughout the module)
# ---------------------------------------------------------------------------
COLUMNS: List[str] = [
    "No",
    "File Name",
    "Integrity Status",
    "Current Status",
    "Creator Email",
    "Created At",
    "Last Modified By",
    "Total Edits / Logs",
    "Full Credential History",
    "Payload Size (Bytes)",
    "Capacity Used (%)",
]


def _fmt_history(history: list) -> str:
    """Format credential_history list into a single readable string."""
    if not history:
        return "-"
    parts = []
    for i, entry in enumerate(history, 1):
        action = entry.get("action", "?")
        email  = entry.get("user_email", "?")
        ts     = entry.get("timestamp", "")
        date   = ts[:10] if ts else "?"
        parts.append(f"{i}. {action} by {email} ({date})")
    return " | ".join(parts)


def _process_one(
    filename: str,
    raw_bytes: bytes,
    stego_key: str,
    index: int,
) -> dict:
    """
    Extract and verify metadata from a single image's raw bytes.

    Returns one row dict conforming to COLUMNS.
    Never raises – errors are captured as row-level status strings.
    """
    row: dict = {
        "No": index,
        "File Name": filename,
        "Integrity Status": "NO METADATA",
        "Current Status": "-",
        "Creator Email": "-",
        "Created At": "-",
        "Last Modified By": "-",
        "Total Edits / Logs": 0,
        "Full Credential History": "-",
        "Payload Size (Bytes)": 0,
        "Capacity Used (%)": 0.0,
    }

    # Write bytes to a temp file so the existing dct_utils / extract_payload
    # functions can open it by path (they don't accept BytesIO).
    suffix = os.path.splitext(filename)[1] or ".png"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        # --- Resilient extraction + dual-layer tamper check --------------
        details = extract_full_details(tmp_path, stego_key)
        status_code = details["status_code"]

        if status_code == "NO_METADATA":
            row["Integrity Status"] = "NO METADATA"
            return row

        extracted_bits = details["extracted_bits"]
        row["Payload Size (Bytes)"] = extracted_bits // 8

        avail_bits = calculate_capacity(details["curr_width"], details["curr_height"])
        row["Capacity Used (%)"] = round(
            (extracted_bits / avail_bits * 100) if avail_bits > 0 else 0.0, 2
        )

        if status_code == "VALID":
            row["Integrity Status"] = "VALID"
        elif status_code == "TAMPERED_CROPPED":
            row["Integrity Status"] = (
                f"TAMPERED (Cropped {details['orig_width']}x{details['orig_height']} "
                f"-> {details['curr_width']}x{details['curr_height']} - Metadata Recovered)"
            )
        else:
            row["Integrity Status"] = "TAMPERED"

        if details["payload_recovered"]:
            pub_data = details["pub_data"]
            creator_cred = details["creator_credential"]
            cred_history = details["credential_history"]
            row["Current Status"] = pub_data.get("current_status", "-")
            row["Last Modified By"] = pub_data.get("last_modified_by", "-")
            row["Creator Email"] = creator_cred.get("creator_email", "-")
            row["Created At"] = creator_cred.get("created_at", "-")
            row["Total Edits / Logs"] = len(cred_history)
            row["Full Credential History"] = _fmt_history(cred_history)
        elif details["pub_data"]:
            row["Current Status"] = details["pub_data"].get("current_status", "-")
            row["Last Modified By"] = details["pub_data"].get("last_modified_by", "-")

    except Exception as exc:  # completely unexpected failures
        row["Integrity Status"] = f"ERROR: {str(exc)[:80]}"
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    return row


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_batch_extraction(
    files: List[Tuple[str, bytes]],
) -> pd.DataFrame:
    """
    Process a list of (filename, raw_bytes) tuples.

    Parameters
    ----------
    files : list of (str, bytes)
        Each element is a (filename, file_bytes) pair.

    Returns
    -------
    pd.DataFrame
        One row per image, columns matching COLUMNS.
    """
    stego_key = get_stego_key()
    rows = [
        _process_one(fname, data, stego_key, idx)
        for idx, (fname, data) in enumerate(files, 1)
    ]
    return pd.DataFrame(rows, columns=COLUMNS)


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Return UTF-8 encoded CSV bytes for the DataFrame."""
    return df.to_csv(index=False).encode("utf-8")


def df_to_excel_bytes(df: pd.DataFrame) -> bytes:
    """
    Return an in-memory .xlsx BytesIO buffer for the DataFrame.
    Uses openpyxl engine; auto-adjusts column widths for readability.
    No temporary files are written to disk.
    """
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Batch_Stego_Extraction")
        ws = writer.sheets["Batch_Stego_Extraction"]

        # Auto-fit column widths (capped at 60 chars)
        for col_cells in ws.columns:
            max_len = max(
                (len(str(cell.value)) if cell.value is not None else 0)
                for cell in col_cells
            )
            col_letter = col_cells[0].column_letter
            ws.column_dimensions[col_letter].width = min(max_len + 4, 64)

    return buf.getvalue()
