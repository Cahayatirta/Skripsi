"""
tests/test_cropping_resilience.py
---------------------------------
Unit and integration tests for cropping-resilient DCT steganography
and dual-layer tamper reporting.
"""

import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from embedder import embed
from env_utils import load_env, get_stego_key
from extractor import extract_and_verify, extract_full_details, extract_public_only
from batch_export_utils import run_batch_extraction

load_env()

TEST_KEY = "cropping_resilience_test_key_2026"
CREATOR_EMAIL = "cahayatirta11@gmail.com"
EDITOR_EMAIL = "editor.crop@gmail.com"


def _make_cover_png(path: str, w: int = 512, h: int = 512) -> None:
    """Generate a natural-looking synthetic RGB gradient image."""
    x = np.linspace(0, 1, w)
    y = np.linspace(0, 1, h)
    xx, yy = np.meshgrid(x, y)
    r = np.clip((np.sin(xx * 6) + 1.0) * 90 + 35, 0, 255).astype(np.uint8)
    g = np.clip((np.cos(yy * 6) + 1.0) * 90 + 35, 0, 255).astype(np.uint8)
    b = np.clip((np.sin((xx + yy) * 4) + 1.0) * 90 + 35, 0, 255).astype(np.uint8)
    Image.fromarray(np.dstack((r, g, b)), mode="RGB").save(path, format="PNG")


class TestCroppingResilience(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.cover_path = os.path.join(cls.tmp_dir.name, "cover_512.png")
        cls.stego_path = os.path.join(cls.tmp_dir.name, "stego_512.png")
        _make_cover_png(cls.cover_path, 512, 512)

        with contextlib.redirect_stdout(io.StringIO()):
            embed(
                cover_path=cls.cover_path,
                output_path=cls.stego_path,
                user_email=CREATOR_EMAIL,
                status="AI Generated",
                stego_key=TEST_KEY,
                image_width=512,
                image_height=512,
            )
            embed(
                cover_path=cls.stego_path,
                output_path=cls.stego_path,
                user_email=EDITOR_EMAIL,
                status="Edited",
                stego_key=TEST_KEY,
                image_width=512,
                image_height=512,
            )

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_uncropped_image_is_valid(self):
        details = extract_full_details(self.stego_path, TEST_KEY)
        self.assertEqual(details["status_code"], "VALID")
        self.assertTrue(details["integrity_ok"])
        self.assertTrue(details["payload_recovered"])
        self.assertEqual(details["orig_width"], 512)
        self.assertEqual(details["orig_height"], 512)
        self.assertEqual(details["pub_data"]["current_status"], "Edited")
        self.assertEqual(details["creator_credential"]["creator_email"], CREATOR_EMAIL)
        self.assertEqual(len(details["credential_history"]), 2)

    def test_bottom_right_crop_recovers_and_flags_tampered(self):
        cropped_path = os.path.join(self.tmp_dir.name, "crop_br_350.png")
        with Image.open(self.stego_path) as im:
            im.crop((0, 0, 350, 350)).save(cropped_path, format="PNG")

        details = extract_full_details(cropped_path, TEST_KEY)
        self.assertEqual(details["status_code"], "TAMPERED_CROPPED")
        self.assertFalse(details["integrity_ok"])
        self.assertTrue(details["payload_recovered"])
        self.assertIn("TAMPERED", details["integrity_label"])
        self.assertEqual(details["orig_width"], 512)
        self.assertEqual(details["orig_height"], 512)
        self.assertEqual(details["curr_width"], 350)
        self.assertEqual(details["curr_height"], 350)
        self.assertEqual(details["pub_data"]["current_status"], "Edited")
        self.assertEqual(details["creator_credential"]["creator_email"], CREATOR_EMAIL)
        self.assertEqual(len(details["credential_history"]), 2)

    def test_top_left_non_multiple_of_8_crop_resyncs_and_flags_tampered(self):
        # Crop 21px from left (21 % 8 = 5 -> dx=3) and 13px from top (13 % 8 = 5 -> dy=3)
        cropped_path = os.path.join(self.tmp_dir.name, "crop_tl_21_13.png")
        with Image.open(self.stego_path) as im:
            im.crop((21, 13, 371, 363)).save(cropped_path, format="PNG")

        details = extract_full_details(cropped_path, TEST_KEY)
        self.assertEqual(details["status_code"], "TAMPERED_CROPPED")
        self.assertFalse(details["integrity_ok"])
        self.assertTrue(details["payload_recovered"])
        self.assertEqual(details["grid_offset"], (3, 3))
        self.assertEqual(details["pub_data"]["current_status"], "Edited")
        self.assertEqual(details["creator_credential"]["creator_email"], CREATOR_EMAIL)
        self.assertEqual(len(details["credential_history"]), 2)

    def test_center_crop_recovers_and_flags_tampered(self):
        # Center crop 350x350 from (81, 81) -> 81 % 8 = 1 -> offset (7, 7)
        cropped_path = os.path.join(self.tmp_dir.name, "crop_center_350.png")
        with Image.open(self.stego_path) as im:
            im.crop((81, 81, 431, 431)).save(cropped_path, format="PNG")

        details = extract_full_details(cropped_path, TEST_KEY)
        self.assertEqual(details["status_code"], "TAMPERED_CROPPED")
        self.assertFalse(details["integrity_ok"])
        self.assertTrue(details["payload_recovered"])
        self.assertEqual(details["grid_offset"], (7, 7))
        self.assertEqual(details["creator_credential"]["creator_email"], CREATOR_EMAIL)

    def test_severe_crop_handles_gracefully(self):
        tiny_path = os.path.join(self.tmp_dir.name, "crop_tiny_48.png")
        with Image.open(self.stego_path) as im:
            im.crop((0, 0, 48, 48)).save(tiny_path, format="PNG")

        details = extract_full_details(tiny_path, TEST_KEY)
        self.assertIn(details["status_code"], ("NO_METADATA", "TAMPERED_CORRUPTED"))
        self.assertFalse(details["integrity_ok"])

    def test_cli_extract_and_verify_displays_tampered_and_recovered_data(self):
        cropped_path = os.path.join(self.tmp_dir.name, "crop_cli_350.png")
        with Image.open(self.stego_path) as im:
            im.crop((21, 13, 371, 363)).save(cropped_path, format="PNG")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            extract_and_verify(
                image_path=cropped_path,
                stego_key=TEST_KEY,
                user_email=CREATOR_EMAIL,
                show_stats=True,
            )
        out = buf.getvalue()
        self.assertIn("TAMPERED", out)
        self.assertIn(CREATOR_EMAIL, out)
        self.assertIn("Edited", out)

    def test_guest_public_only_verification_without_key(self):
        pub = extract_public_only(self.stego_path)
        self.assertEqual(pub["status_code"], "VALID")
        self.assertTrue(pub["sha256_ok"])
        self.assertEqual(pub["status_history"], ["AI Generated", "Edited"])
        self.assertEqual(pub["pub_data"]["current_status"], "Edited")
        self.assertEqual(pub["creator_credential"], {})
        self.assertEqual(pub["credential_history"], [])

    def test_batch_export_reports_cropped_as_tampered_with_metadata(self):
        env_key = get_stego_key()
        stego_env = os.path.join(self.tmp_dir.name, "stego_env_512.png")
        cropped_env = os.path.join(self.tmp_dir.name, "crop_env_350.png")
        with contextlib.redirect_stdout(io.StringIO()):
            embed(
                cover_path=self.cover_path,
                output_path=stego_env,
                user_email=CREATOR_EMAIL,
                status="Original",
                stego_key=env_key,
                image_width=512,
                image_height=512,
            )
        with Image.open(stego_env) as im:
            im.crop((21, 13, 371, 363)).save(cropped_env, format="PNG")

        with open(stego_env, "rb") as f1, open(cropped_env, "rb") as f2:
            df = run_batch_extraction([
                ("uncropped.png", f1.read()),
                ("cropped.png", f2.read()),
            ])

        self.assertEqual(len(df), 2)
        self.assertEqual(df.loc[0, "Integrity Status"], "VALID")
        self.assertIn("TAMPERED", df.loc[1, "Integrity Status"])
        self.assertIn("Metadata Recovered", df.loc[1, "Integrity Status"])
        self.assertEqual(df.loc[1, "Creator Email"], CREATOR_EMAIL)
        self.assertEqual(df.loc[1, "Current Status"], "Original")


if __name__ == "__main__":
    unittest.main(verbosity=2)
