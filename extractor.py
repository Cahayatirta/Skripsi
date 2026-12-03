"""
extractor.py
------------
Module 2: Cropping-Resilient Metadata Extraction, Public Guest Verification,
Dual-Layer Integrity Verification & RBAC Output.

Supports:
  - Compact Binary Frame (STATUS_BYTES public section + zlib/AES-128 private section).
  - Unauthenticated Guest verification (`extract_public_only`) without STEGO_SECRET_KEY.
  - Full Creator/Admin verification (`extract_full_details`) with SHA-256 + dimension check.
  - Legacy 4-segment JSON frame fallback.
"""

import json
import zlib
from datetime import datetime, timezone
from typing import Dict, List, Optional

from PIL import Image

from capacity_utils import print_capacity_stats, print_bit_stats
from crypto_utils import aes_decrypt, aes_decrypt_bytes, verify_sha256
from dct_utils import (
    SYNC_HEADER_BITS,
    compute_payload_bits,
    extract_payload_resilient,
)
from embedder import CODE_TO_STATUS
from rbac_utils import Role, determine_role, is_full_access, role_label

BLOCK: int = 8


def _unix_to_iso(ts_unix: int) -> str:
    try:
        return datetime.fromtimestamp(int(ts_unix), tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
    except Exception:
        return str(ts_unix)


# ---------------------------------------------------------------------------
# Internal decode helpers
# ---------------------------------------------------------------------------

def _decode_payload(image_path: str, stego_key: str):
    """
    Extract + decrypt private metadata without printing anything.

    Returns:
        (creator_credential dict, credential_history list)

    Raises:
        ValueError: on SHA-256 mismatch, decryption failure, or parse error.
    """
    _, _, creator_credential, credential_history = _decode_all(image_path, stego_key)
    return creator_credential, credential_history


def _decode_all(image_path: str, stego_key: str):
    """
    Extract + decrypt the full payload without printing.

    Returns:
        (pub_data dict, integrity_ok bool, creator_credential dict, credential_history list)

    Raises:
        ValueError: on SHA-256 mismatch, decryption failure, or parse error.
    """
    details = extract_full_details(image_path, stego_key)
    if details["status_code"] == "NO_METADATA":
        raise ValueError("Invalid header length — no valid stego payload detected.")
    if not details["payload_recovered"]:
        raise ValueError(
            details.get("error_message") or "INTEGRITY ERROR: Metadata has been altered or corrupted."
        )
    return (
        details["pub_data"],
        True,
        details["creator_credential"],
        details["credential_history"],
    )


def extract_full_details(image_path: str, stego_key: Optional[str] = None) -> Dict:
    """
    Full cropping-resilient extraction with dual-layer tamper detection.
    If *stego_key* is None, skips private decryption and populates public
    status history only (Guest mode).
    """
    with Image.open(image_path) as img:
        curr_w, curr_h = img.size

    res = extract_payload_resilient(image_path)

    base: Dict = {
        "status_code": "NO_METADATA",
        "integrity_label": "NO METADATA (No valid stego payload detected)",
        "integrity_ok": False,
        "payload_recovered": False,
        "sha256_ok": False,
        "orig_width": None,
        "orig_height": None,
        "curr_width": curr_w,
        "curr_height": curr_h,
        "grid_offset": res.get("grid_offset", (0, 0)),
        "extracted_bits": 0,
        "status_history": [],
        "pub_data": {},
        "creator_credential": {},
        "credential_history": [],
        "partial_fragments": res.get("partial_fragments"),
        "error_message": "",
    }

    if not res["found"]:
        base["error_message"] = "No valid stego payload detected."
        return base

    fmt = res.get("format")

    if fmt == "compact":
        base["extracted_bits"] = SYNC_HEADER_BITS + len(res["raw_body"]) * 8
        status_history: List[str] = [
            CODE_TO_STATUS.get(code, f"Unknown({code})")
            for code in res["status_codes"]
        ]
        base["status_history"] = status_history
        base["pub_data"] = {
            "current_status": status_history[-1] if status_history else "N/A",
            "status_history": status_history,
            "last_modified_by": "Restricted (Login Required)",
        }

        if not res["sha256_ok"]:
            base["status_code"] = "TAMPERED_CORRUPTED"
            base["integrity_label"] = (
                "TAMPERED / CORRUPTED (Insufficient surviving blocks to reconstruct metadata)"
            )
            base["error_message"] = "SHA-256 integrity mismatch — payload damaged or tampered."
            return base

        base["sha256_ok"] = True

        # Public-only Guest mode (no stego_key)
        if stego_key is None:
            base["status_code"] = "VALID"
            base["integrity_ok"] = True
            base["integrity_label"] = "VALID (SHA-256 Match — Public Status Verified)"
            return base

        # Decrypt + decompress private section
        try:
            compressed = aes_decrypt_bytes(res["cipher_bytes"], res["iv"], stego_key)
            private_json = zlib.decompress(compressed).decode("utf-8")
            private_data = json.loads(private_json)
        except Exception as exc:
            base["status_code"] = "TAMPERED_CORRUPTED"
            base["integrity_label"] = "TAMPERED / CORRUPTED (Decryption failed)"
            base["error_message"] = f"Decryption/parse failed: {exc}"
            return base

        h_list = private_data.get("h", [])
        orig_w = private_data.get("w")
        orig_h = private_data.get("ht")

        credential_history = []
        for idx, item in enumerate(h_list):
            email = item[0] if len(item) > 0 else "N/A"
            ts_iso = _unix_to_iso(item[1]) if len(item) > 1 else ""
            action = status_history[idx] if idx < len(status_history) else "N/A"
            credential_history.append(
                {
                    "action": action,
                    "user_email": email,
                    "timestamp": ts_iso,
                }
            )

        creator_credential = (
            {
                "creator_email": credential_history[0]["user_email"],
                "created_at": credential_history[0]["timestamp"],
            }
            if credential_history
            else {}
        )

        if credential_history:
            base["pub_data"]["last_modified_by"] = credential_history[-1]["user_email"]

        base["payload_recovered"] = True
        base["creator_credential"] = creator_credential
        base["credential_history"] = credential_history
        base["orig_width"] = orig_w
        base["orig_height"] = orig_h

    else:
        # Legacy 4-segment JSON frame
        header_bytes = res["header_bytes"]
        pub_bytes = res["pub_bytes"]
        cipher_bytes = res["cipher_bytes"]
        sha256_bytes = res["sha256_bytes"]

        base["extracted_bits"] = compute_payload_bits(
            header_bytes, pub_bytes, cipher_bytes, sha256_bytes
        )
        try:
            base["pub_data"] = json.loads(pub_bytes.decode("utf-8"))
        except Exception:
            base["pub_data"] = {}

        if base["pub_data"].get("current_status"):
            base["status_history"] = [base["pub_data"]["current_status"]]

        if not res["sha256_ok"]:
            base["status_code"] = "TAMPERED_CORRUPTED"
            base["integrity_label"] = (
                "TAMPERED / CORRUPTED (Insufficient surviving blocks to reconstruct metadata)"
            )
            base["error_message"] = "SHA-256 integrity mismatch — payload damaged or tampered."
            return base

        base["sha256_ok"] = True
        if stego_key is None:
            base["status_code"] = "VALID"
            base["integrity_ok"] = True
            base["integrity_label"] = "VALID (SHA-256 Match — Public Status Verified)"
            return base

        try:
            header_dict = json.loads(header_bytes.decode("utf-8"))
            iv = bytes.fromhex(header_dict["iv"])
            private_json = aes_decrypt(cipher_bytes, iv, stego_key)
            private_data = json.loads(private_json)
        except Exception as exc:
            base["status_code"] = "TAMPERED_CORRUPTED"
            base["integrity_label"] = "TAMPERED / CORRUPTED (Decryption failed)"
            base["error_message"] = f"Decryption/parse failed: {exc}"
            return base

        base["payload_recovered"] = True
        base["creator_credential"] = private_data.get("creator_credential", {})
        base["credential_history"] = private_data.get("credential_history", [])
        fp = private_data.get("image_fingerprint", {})
        orig_w = fp.get("orig_width")
        orig_h = fp.get("orig_height")
        base["orig_width"] = orig_w
        base["orig_height"] = orig_h

    # Layer 2: Structural / Dimension Integrity Check
    if orig_w is not None and orig_h is not None and (curr_w != orig_w or curr_h != orig_h):
        base["status_code"] = "TAMPERED_CROPPED"
        base["integrity_ok"] = False
        base["integrity_label"] = (
            f"TAMPERED (Warning: Image has been cropped/altered from "
            f"{orig_w}x{orig_h} to {curr_w}x{curr_h}, surviving metadata recovered)"
        )
    else:
        base["status_code"] = "VALID"
        base["integrity_ok"] = True
        base["integrity_label"] = "VALID (SHA-256 Match & Original Dimensions Intact)"

    return base


def extract_public_only(image_path: str) -> Dict:
    """
    Unauthenticated Guest verification: extracts SHA-256 status and
    unencrypted public status history without touching STEGO_SECRET_KEY.
    """
    return extract_full_details(image_path, stego_key=None)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _fmt_timestamp(ts_raw: str) -> str:
    """Parse ISO UTC timestamp into readable local format."""
    try:
        dt = datetime.strptime(ts_raw, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError):
        return ts_raw


def _render_full_report(
    integrity_label: str,
    role: Role,
    pub_data: dict,
    creator_credential: dict,
    credential_history: list,
    tamper_warning: Optional[str] = None,
) -> None:
    """Render the full access verification report (Admin / Creator)."""
    sep = "=" * 54
    print()
    print(sep)
    print("  SECURE METADATA VERIFICATION REPORT")
    print(sep)
    print(f"  [STATUS INTEGRITAS] : {integrity_label}")
    if tamper_warning:
        print(f"  [PERINGATAN]        : {tamper_warning}")
    print(f"  [ROLE]              : {role_label(role)}")
    print(f"  [STATUS TERAKHIR]   : {pub_data.get('current_status', 'N/A')}")
    print(f"  [LAST MODIFIED BY]  : {pub_data.get('last_modified_by', 'N/A')}")
    print()
    print("  [CREATOR CREDENTIAL]:")
    print(f"    Creator Email : {creator_credential.get('creator_email', 'N/A')}")
    print(f"    Created At    : {creator_credential.get('created_at', 'N/A')}")
    print()
    print("  [CREDENTIAL HISTORY]:")
    for idx, entry in enumerate(credential_history, start=1):
        ts_fmt = _fmt_timestamp(entry.get("timestamp", ""))
        print(
            f"    {idx}. {entry.get('action', '')} oleh "
            f"{entry.get('user_email', '')} ({ts_fmt})"
        )
    print(sep)


def _render_restricted_report(
    integrity_label: str,
    pub_data: dict,
    tamper_warning: Optional[str] = None,
) -> None:
    """Render the restricted access report (Guest)."""
    sep = "=" * 54
    print()
    print(sep)
    print("  SECURE METADATA VERIFICATION REPORT")
    print(sep)
    print(f"  [STATUS INTEGRITAS] : {integrity_label}")
    if tamper_warning:
        print(f"  [PERINGATAN]        : {tamper_warning}")
    print(f"  [ROLE]              : Guest (Restricted)")
    print(f"  [STATUS TERAKHIR]   : {pub_data.get('current_status', 'N/A')}")
    if pub_data.get("status_history"):
        print(f"  [RIWAYAT STATUS]    : {' -> '.join(pub_data['status_history'])}")
    print()
    print("  ACCESS DENIED: Private metadata is restricted")
    print("  to Image Creator or System Admin.")
    print(sep)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_and_verify(
    image_path: str,
    stego_key: str,
    user_email: str = None,
    admin_key_input: str = None,
    env_admin_key: str = None,
    show_stats: bool = True,
) -> None:
    """
    Full extraction + dual-layer integrity verification + RBAC-aware report pipeline.
    """
    details = extract_full_details(image_path, stego_key)
    w, h = details["curr_width"], details["curr_height"]

    if show_stats:
        print_capacity_stats(w, h, required_bits=details["extracted_bits"], label="Extraction")

    status_code = details["status_code"]
    if status_code == "NO_METADATA":
        print(f"\n[ERROR] {details['error_message']}")
        if details["partial_fragments"]:
            print(f"  [PARTIAL FRAGMENTS] : {details['partial_fragments']}")
        return

    if status_code == "TAMPERED_CORRUPTED":
        sep = "=" * 54
        print(f"\n{sep}")
        print("  SECURE METADATA VERIFICATION REPORT")
        print(sep)
        print(f"  [STATUS INTEGRITAS] : {details['integrity_label']}")
        print(f"  INTEGRITY ERROR: {details['error_message']}")
        if details["pub_data"]:
            print(f"  [SURVIVING PUBLIC]  : {details['pub_data']}")
        elif details["partial_fragments"]:
            print(f"  [PARTIAL FRAGMENTS] : {details['partial_fragments']}")
        print(sep)
        return

    pub_data = details["pub_data"]
    creator_credential = details["creator_credential"]
    credential_history = details["credential_history"]
    creator_email = creator_credential.get("creator_email", "")

    tamper_warning = None
    if status_code == "TAMPERED_CROPPED":
        tamper_warning = (
            f"Image Cropped / Modified ({details['orig_width']}x{details['orig_height']} "
            f"-> {w}x{h}), grid offset={details['grid_offset']}"
        )

    role = determine_role(
        user_email=user_email or "",
        admin_key_input=admin_key_input or "",
        creator_email=creator_email,
        env_admin_key=env_admin_key or "",
    )

    if is_full_access(role):
        _render_full_report(
            details["integrity_label"],
            role,
            pub_data,
            creator_credential,
            credential_history,
            tamper_warning=tamper_warning,
        )
    else:
        _render_restricted_report(
            details["integrity_label"],
            pub_data,
            tamper_warning=tamper_warning,
        )
