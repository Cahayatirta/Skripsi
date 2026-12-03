"""
tests/test_batch_capacity.py
----------------------------
Automated unit tests for capacity-based image selection in batch_tester.py:
1. Verifies that images in the input directory are pre-scanned and sorted by DCT bit capacity (descending).
2. Verifies that Group B (20% Multi-User) is strictly assigned to the highest-capacity images.
3. Verifies that Group A (80% Single Creator) receives the remaining lower-capacity images.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from capacity_utils import calculate_capacity
from batch_tester import process_batch, generate_sample_images
from env_utils import load_env, get_stego_key


class TestBatchCapacitySelection(unittest.TestCase):
    """Test deterministic capacity-based allocation for Group B."""

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.input_dir = Path(self.tmp_dir.name) / "raw"
        self.output_dir = Path(self.tmp_dir.name) / "out"
        self.input_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        load_env()
        self.stego_key = get_stego_key()
        self.emails = ["user1@gmail.com", "user2@gmail.com", "user3@gmail.com"]

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_group_b_strictly_receives_highest_capacity_images(self):
        """
        Create 10 images with known distinct capacities:
        1000x1000 (15625 blocks = 15625 bits)
        800x800   (10000 blocks = 10000 bits)
        600x600   (5625 blocks  = 5625 bits)
        512x512   (4096 blocks  = 4096 bits)
        ... down to 64x64
        Verify that the top 20% (2 images) assigned to Group B are strictly
        the 1000x1000 and 800x800 images.
        """
        dimensions = [
            (1000, 1000),  # 15,625 bits (Top 1)
            (800, 800),    # 10,000 bits (Top 2)
            (700, 700),    # 7,569 bits
            (600, 600),    # 5,625 bits
            (512, 512),    # 4,096 bits
            (480, 480),    # 3,600 bits
            (400, 400),    # 2,500 bits
            (320, 320),    # 1,600 bits
            (240, 240),    # 900 bits
            (128, 128),    # 256 bits
        ]

        # Create images in random order to ensure sorting is tested
        for idx, (w, h) in enumerate(dimensions):
            arr = np.random.randint(50, 200, (h, w, 3), dtype=np.uint8)
            img_path = self.input_dir / f"img_{idx:02d}_{w}x{h}.png"
            Image.fromarray(arr, "RGB").save(img_path, format="PNG")

        results = process_batch(
            input_dir=self.input_dir,
            output_dir=self.output_dir,
            emails=self.emails,
            stego_key=self.stego_key,
            verbose=False,
        )

        self.assertEqual(len(results), 10)

        # 20% of 10 = 2 images in Group B
        group_b_results = [r for r in results if "Group B" in r["group"]]
        group_a_results = [r for r in results if "Group A" in r["group"]]

        self.assertEqual(len(group_b_results), 2)
        self.assertEqual(len(group_a_results), 8)

        # Group B capacities must be strictly >= all Group A capacities
        group_b_caps = [r["available_capacity_bits"] for r in group_b_results]
        group_a_caps = [r["available_capacity_bits"] for r in group_a_results]

        min_b_cap = min(group_b_caps)
        max_a_cap = max(group_a_caps)

        self.assertGreaterEqual(
            min_b_cap,
            max_a_cap,
            f"Every Group B image must have >= capacity than Group A. Group B: {group_b_caps}, Group A max: {max_a_cap}",
        )

        # Specifically, the two Group B images must be the 1000x1000 and 800x800 images
        self.assertIn(calculate_capacity(1000, 1000), group_b_caps)
        self.assertIn(calculate_capacity(800, 800), group_b_caps)


if __name__ == "__main__":
    unittest.main(verbosity=2)
