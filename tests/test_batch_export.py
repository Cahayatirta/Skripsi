"""
tests/test_batch_export.py
--------------------------
Integration tests for the Admin Batch Extraction & Export feature.

Coverage:
1. Multi-image batch produces a properly structured DataFrame.
2. Mixed input (valid stego + non-stego / corrupt images) is handled
   gracefully – no exceptions propagate, failure rows contain a
   meaningful Integrity Status string.
3. CSV output is non-empty and valid UTF-8.
4. Excel (.xlsx) output is a non-empty, parseable BytesIO buffer.

All tests import only batch_export_utils (the new helper module) and
the existing backend helpers. Core modules are NOT modified.
"""

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path regardless of where pytest is invoked.
# ---------------------------------------------------------------------------
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from env_utils import load_env, get_stego_key
from embedder import embed
from batch_export_utils import (
    run_batch_extraction,
    df_to_csv_bytes,
    df_to_excel_bytes,
    COLUMNS,
)

load_env()  # Load .env so get_stego_key() works in tests


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_rgb_image(w: int = 200, h: int = 200) -> bytes:
    """Return PNG bytes for a small synthetic RGB gradient image."""
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for i in range(h):
        for j in range(w):
            arr[i, j] = [i % 256, j % 256, (i + j) % 256]
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_valid_stego_png(w: int = 300, h: int = 300) -> bytes:
    """
    Create a real stego PNG by embedding metadata via the existing
    embed() function. Returns the stego PNG as bytes.
    """
    stego_key = get_stego_key()
    cover_bytes = _make_rgb_image(w, h)

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_in:
        tmp_in.write(cover_bytes)
        tmp_in_path = tmp_in.name

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_out:
        tmp_out_path = tmp_out.name

    try:
        embed(
            cover_path=tmp_in_path,
            output_path=tmp_out_path,
            user_email="test@gmail.com",
            status="Original",
            stego_key=stego_key,
            image_width=w,
            image_height=h,
        )
        with open(tmp_out_path, "rb") as f:
            return f.read()
    finally:
        for p in (tmp_in_path, tmp_out_path):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


def _make_corrupt_png() -> bytes:
    """Return bytes that look like a PNG but contain no valid stego payload."""
    return _make_rgb_image(64, 64)  # Too small / plain – no stego data


# ---------------------------------------------------------------------------
# Test Cases
# ---------------------------------------------------------------------------

class TestBatchExtractionSchema(unittest.TestCase):
    """DataFrame schema is correct regardless of input content."""

    def setUp(self):
        self.valid_stego = _make_valid_stego_png()
        self.plain_image = _make_corrupt_png()

    def test_dataframe_has_correct_columns(self):
        pairs = [("img1.png", self.valid_stego)]
        df = run_batch_extraction(pairs)
        for col in COLUMNS:
            self.assertIn(col, df.columns, f"Missing column: {col}")

    def test_row_count_matches_input(self):
        pairs = [
            ("a.png", self.valid_stego),
            ("b.png", self.plain_image),
            ("c.png", self.plain_image),
        ]
        df = run_batch_extraction(pairs)
        self.assertEqual(len(df), 3)

    def test_no_numbers_start_from_1(self):
        pairs = [("x.png", self.valid_stego), ("y.png", self.plain_image)]
        df = run_batch_extraction(pairs)
        self.assertEqual(df["No"].tolist(), [1, 2])

    def test_filenames_preserved(self):
        pairs = [("alpha.png", self.valid_stego), ("beta.png", self.plain_image)]
        df = run_batch_extraction(pairs)
        self.assertEqual(df["File Name"].tolist(), ["alpha.png", "beta.png"])


class TestBatchExtractionIntegrity(unittest.TestCase):
    """Valid stego images decode correctly; invalid ones fail gracefully."""

    def setUp(self):
        self.valid_stego = _make_valid_stego_png()
        self.plain_image = _make_corrupt_png()

    def test_valid_stego_reports_valid_integrity(self):
        df = run_batch_extraction([("valid.png", self.valid_stego)])
        self.assertEqual(df.loc[0, "Integrity Status"], "VALID")

    def test_valid_stego_has_creator_email(self):
        df = run_batch_extraction([("valid.png", self.valid_stego)])
        self.assertEqual(df.loc[0, "Creator Email"], "test@gmail.com")

    def test_valid_stego_has_status(self):
        df = run_batch_extraction([("valid.png", self.valid_stego)])
        self.assertEqual(df.loc[0, "Current Status"], "Original")

    def test_plain_image_reports_no_metadata(self):
        df = run_batch_extraction([("plain.png", self.plain_image)])
        status = df.loc[0, "Integrity Status"]
        # Expect NO METADATA or an ERROR string – never VALID
        self.assertNotEqual(status, "VALID")

    def test_mixed_batch_no_exception(self):
        """Mixed valid + invalid input must never raise."""
        pairs = [
            ("valid.png", self.valid_stego),
            ("plain.png", self.plain_image),
            ("also_plain.png", self.plain_image),
        ]
        try:
            df = run_batch_extraction(pairs)
        except Exception as exc:
            self.fail(f"run_batch_extraction raised unexpectedly: {exc}")
        self.assertEqual(len(df), 3)

    def test_mixed_batch_valid_count(self):
        pairs = [
            ("v1.png", self.valid_stego),
            ("v2.png", self.valid_stego),
            ("p1.png", self.plain_image),
        ]
        df = run_batch_extraction(pairs)
        valid_count = (df["Integrity Status"] == "VALID").sum()
        self.assertEqual(valid_count, 2)

    def test_corrupt_bytes_handled_gracefully(self):
        """Completely corrupt bytes must not raise, just record an error status."""
        pairs = [("corrupt.png", b"\x89PNG\r\n\x1a\ngarbage_data_xyz")]
        try:
            df = run_batch_extraction(pairs)
        except Exception as exc:
            self.fail(f"Corrupt bytes raised unexpectedly: {exc}")
        self.assertEqual(len(df), 1)
        self.assertNotEqual(df.loc[0, "Integrity Status"], "VALID")


class TestExportOutputs(unittest.TestCase):
    """CSV and Excel exports produce valid, non-empty downloadable buffers."""

    @classmethod
    def setUpClass(cls):
        valid = _make_valid_stego_png()
        plain = _make_corrupt_png()
        pairs = [("valid.png", valid), ("plain.png", plain)]
        cls.df = run_batch_extraction(pairs)

    def test_csv_is_nonempty_bytes(self):
        csv_bytes = df_to_csv_bytes(self.df)
        self.assertIsInstance(csv_bytes, bytes)
        self.assertGreater(len(csv_bytes), 0)

    def test_csv_has_header_row(self):
        csv_bytes = df_to_csv_bytes(self.df)
        first_line = csv_bytes.decode("utf-8").splitlines()[0]
        self.assertIn("File Name", first_line)

    def test_csv_row_count(self):
        csv_bytes = df_to_csv_bytes(self.df)
        lines = [l for l in csv_bytes.decode("utf-8").splitlines() if l.strip()]
        # Header + 2 data rows
        self.assertEqual(len(lines), 3)

    def test_excel_is_nonempty_bytes(self):
        xlsx_bytes = df_to_excel_bytes(self.df)
        self.assertIsInstance(xlsx_bytes, bytes)
        self.assertGreater(len(xlsx_bytes), 0)

    def test_excel_starts_with_pk_magic(self):
        """xlsx is a zip file and must start with PK magic bytes."""
        xlsx_bytes = df_to_excel_bytes(self.df)
        self.assertEqual(xlsx_bytes[:2], b"PK")

    def test_excel_parseable_by_pandas(self):
        """The xlsx buffer must be re-readable by pandas without error."""
        import pandas as pd
        xlsx_bytes = df_to_excel_bytes(self.df)
        df_reload = pd.read_excel(io.BytesIO(xlsx_bytes), engine="openpyxl")
        self.assertEqual(len(df_reload), len(self.df))
        self.assertIn("File Name", df_reload.columns)


if __name__ == "__main__":
    unittest.main(verbosity=2)
