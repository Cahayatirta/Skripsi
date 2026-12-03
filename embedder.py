"""
embedder.py
-----------
Module 1: Ultra-Compact Binary Metadata Embedding & Append Pipeline.

Workflow:
  1. Attempt to extract existing payload from input image.
  2. If found: append new entry to credential_history.
     If not found: initialise creator + credential_history.
  3. Encode public status sequence as 1-byte enum codes (STATUS_BYTES).
  4. Serialize deduplicated private JSON {"h": [[email, unix_ts], ...], "w": W, "ht": H},
     compress with zlib (level=9), encrypt with AES-128-CBC, hash with SHA-256.
  5. Pack compact binary frame, validate capacity, embed via DCT, save PNG.
"""

import json
import zlib
from datetime import datetime, timezone
from typing import List, Tuple

from capacity_utils import check_capacity, print_capacity_stats, print_bit_stats
from crypto_utils import aes_encrypt_bytes, sha256_hash
from dct_utils import compute_compact_frame_bits, embed_compact_frame

VALID_STATUSES = {"AI Generated", "Edited", "Original", "Asli"}

STATUS_TO_CODE = {
    "AI Generated": 1,
    "Edited": 2,
    "Original": 3,
    "Asli": 4,
}
CODE_TO_STATUS = {v: k for k, v in STATUS_TO_CODE.items()}


def _current_iso_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _iso_to_unix(ts_iso: str) -> int:
    try:
        dt = datetime.strptime(ts_iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except Exception:
        return int(datetime.now(timezone.utc).timestamp())


def _try_extract_existing(image_path: str, stego_key: str):
    """
    Attempt to extract and decrypt existing embedded metadata.

    Returns (creator_credential dict, credential_history list) or
    (None, None) if no valid stego payload is found.
    """
    try:
        from extractor import _decode_payload as decode
        return decode(image_path, stego_key)
    except Exception:
        return None, None


def _build_compact_components(
    cover_path: str,
    user_email: str,
    status: str,
    stego_key: str,
    image_width: int,
    image_height: int,
) -> Tuple[bytes, bytes, bytes, bytes, str]:
    """
    Assemble compact binary payload components:
      (status_codes, iv, ciphertext, integrity_hash, now_ts)
    """
    now_ts = _current_iso_timestamp()
    creator_credential, credential_history = _try_extract_existing(cover_path, stego_key)

    if creator_credential is None:
        credential_history = []

    credential_history.append(
        {
            "action": status,
            "user_email": user_email,
            "timestamp": now_ts,
        }
    )

    status_codes = bytes(STATUS_TO_CODE[entry["action"]] for entry in credential_history)
    private_compact = {
        "h": [
            [entry["user_email"], _iso_to_unix(entry["timestamp"])]
            for entry in credential_history
        ],
        "w": image_width,
        "ht": image_height,
    }
    private_bytes = json.dumps(
        private_compact, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    compressed = zlib.compress(private_bytes, level=9)
    ciphertext, iv = aes_encrypt_bytes(compressed, stego_key)
    integrity_hash = sha256_hash(ciphertext)

    return status_codes, iv, ciphertext, integrity_hash, now_ts


def simulate_compact_payload_bits(
    cover_path: str,
    user_email: str,
    status: str,
    stego_key: str,
    image_width: int,
    image_height: int,
) -> int:
    """Compute exact compact frame bit length without modifying the image."""
    status_codes, iv, ciphertext, integrity_hash, _ = _build_compact_components(
        cover_path, user_email, status, stego_key, image_width, image_height
    )
    return compute_compact_frame_bits(status_codes, iv, ciphertext, integrity_hash)


def embed(
    cover_path: str,
    output_path: str,
    user_email: str,
    status: str,
    stego_key: str,
    image_width: int,
    image_height: int,
) -> None:
    """
    Full ultra-compact embedding pipeline.

    Raises:
        ValueError: On invalid status or insufficient image capacity.
    """
    if status not in VALID_STATUSES:
        raise ValueError(
            f"Invalid status '{status}'. Must be one of: {sorted(VALID_STATUSES)}"
        )

    status_codes, iv, ciphertext, integrity_hash, now_ts = _build_compact_components(
        cover_path, user_email, status, stego_key, image_width, image_height
    )

    required_bits = compute_compact_frame_bits(
        status_codes, iv, ciphertext, integrity_hash
    )

    # 1. Capacity check FIRST: immediately abort if image capacity is insufficient
    check_capacity(image_width, image_height, required_bits)

    # 2. Display capacity stats BEFORE embedding
    print_capacity_stats(image_width, image_height, required_bits, label="Embedding")

    # 3. DCT embedding -> save lossless PNG
    total_bits_embedded = embed_compact_frame(
        cover_path,
        output_path,
        status_codes,
        iv,
        ciphertext,
        integrity_hash,
    )

    # 4. Display capacity stats AFTER embedding
    print_capacity_stats(image_width, image_height, required_bits, label="Embedding")

    print(f"\n[OK] Embedding complete.")
    print(f"     Output : {output_path}")
    print(f"     Bits embedded : {total_bits_embedded}")
    print(f"     Status  : {status}")
    print(f"     User    : {user_email}")
    print(f"     Timestamp: {now_ts}")
