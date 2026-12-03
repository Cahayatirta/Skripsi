"""
batch_tester.py
---------------
Automated Batch Testing & Dataset Generator for DCT Steganography.

Capabilities:
1. Scans an input folder of raw cover images (.png, .jpg, .jpeg).
2. Distributes images:
   - 80% Group A: Single-creator metadata entry.
   - 20% Group B: Multi-user editing (Creator -> Editor append).
3. Graceful capacity guard: images with insufficient DCT capacity are skipped
   without interrupting the batch.
4. Automatic post-embedding verification:
   - SHA-256 integrity verification.
   - Credential history count & email sequence validation.
   - Peak Signal-to-Noise Ratio (PSNR) visual imperceptibility calculation.
5. Rich terminal summary reporting and CSV/JSON export.
"""

import argparse
import contextlib
import csv
import io
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

# Backend modules (strictly preserved)
from env_utils import load_env, get_stego_key, get_admin_key
from embedder import embed, VALID_STATUSES
from extractor import _decode_all
from crypto_utils import verify_sha256
from capacity_utils import calculate_capacity, get_embedded_payload_bits

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

VALID_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
DEFAULT_STATUS_CHOICES = ["AI Generated", "Edited", "Original"]


# ---------------------------------------------------------------------------
# Helper: PSNR Calculation
# ---------------------------------------------------------------------------
def calculate_psnr(cover_path: str, stego_path: str) -> float:
    """
    Compute Peak Signal-to-Noise Ratio (PSNR) in dB between cover and stego images.
    Returns float('inf') if images are identical, or 0.0 on dimension mismatch.
    """
    try:
        cover_arr = np.array(Image.open(cover_path).convert("RGB"), dtype=np.float64)
        stego_arr = np.array(Image.open(stego_path).convert("RGB"), dtype=np.float64)

        if cover_arr.shape != stego_arr.shape:
            return 0.0

        mse = np.mean((cover_arr - stego_arr) ** 2)
        if mse == 0.0:
            return float("inf")

        max_pixel = 255.0
        return float(20.0 * np.log10(max_pixel / np.sqrt(mse)))
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Helper: Sample Test Image Generator
# ---------------------------------------------------------------------------
def generate_sample_images(output_dir: Path, count: int = 10, include_tiny: bool = True) -> List[Path]:
    """
    Generate synthetic test images (various textures/sizes) for immediate testing.
    Includes 1 tiny image by default to demonstrate graceful capacity skipping.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []
    resolutions = [
        (512, 512),
        (600, 600),
        (640, 480),
        (768, 768),
        (800, 600),
        (1024, 768),
    ]

    for i in range(1, count + 1):
        # Last image can be intentionally tiny to test capacity guard
        if include_tiny and i == count:
            w, h = (32, 32)
            fname = f"sample_raw_{i:02d}_tiny_32x32.png"
        else:
            w, h = random.choice(resolutions)
            fname = f"sample_raw_{i:02d}_{w}x{h}.png"

        target_path = output_dir / fname
        if not target_path.exists():
            # Create synthetic patterned image with gentle gradients
            x = np.linspace(0, 1, w)
            y = np.linspace(0, 1, h)
            xx, yy = np.meshgrid(x, y)
            r = np.clip((np.sin(xx * 6) + 1.0) * 100 + 40, 0, 255).astype(np.uint8)
            g = np.clip((np.cos(yy * 6) + 1.0) * 100 + 40, 0, 255).astype(np.uint8)
            b = np.clip((np.sin((xx + yy) * 4) + 1.0) * 100 + 40, 0, 255).astype(np.uint8)
            img_arr = np.dstack((r, g, b))
            Image.fromarray(img_arr, mode="RGB").save(target_path, format="PNG")

        generated.append(target_path)

    return generated


# ---------------------------------------------------------------------------
# Helper: Email Pool Loader
# ---------------------------------------------------------------------------
def load_emails(emails_arg: Optional[str]) -> List[str]:
    """
    Load Gmail addresses from a file path or comma-separated string.
    Falls back to a default realistic list if file is absent or empty.
    """
    default_pool = [
        "cahayatirta11@gmail.com",
        "editor1.photo@gmail.com",
        "designer.alpha@gmail.com",
        "reviewer.team@gmail.com",
        "artist.studio@gmail.com",
        "curator.digital@gmail.com",
        "lead.editor@gmail.com",
        "qc.inspector@gmail.com",
    ]

    if not emails_arg:
        emails_path = Path("emails.txt")
        if emails_path.exists():
            emails_arg = str(emails_path)
        else:
            return default_pool

    # Check if arg is a path to existing file
    p = Path(emails_arg)
    if p.exists() and p.is_file():
        with open(p, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip() and not line.startswith("#")]
        return lines if lines else default_pool

    # Otherwise treat as comma-separated string
    candidates = [e.strip() for e in emails_arg.split(",") if e.strip()]
    return candidates if candidates else default_pool


# ---------------------------------------------------------------------------
# Core Batch Processor
# ---------------------------------------------------------------------------
def process_batch(
    input_dir: Path,
    output_dir: Path,
    emails: List[str],
    stego_key: str,
    verbose: bool = False,
) -> List[Dict]:
    """
    Execute batch processing across images in input_dir with 80/20 Group split.
    Returns list of result dictionaries for each image.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Scan image files and pre-compute their available DCT bit capacity
    scanned_candidates: List[Tuple[Path, int, int, int]] = []
    for p in input_dir.iterdir():
        if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS:
            try:
                with Image.open(p) as img:
                    w, h = img.size
                cap = calculate_capacity(w, h)
                scanned_candidates.append((p, cap, w, h))
            except Exception:
                continue

    total_images = len(scanned_candidates)
    if total_images == 0:
        return []

    # Sort descending by maximum available DCT bit capacity
    scanned_candidates.sort(key=lambda x: x[1], reverse=True)

    # 2. Deterministic Assignment: Top 20% by capacity strictly assigned to Group B
    if total_images >= 2:
        group_b_count = max(1, round(0.20 * total_images))
    else:
        group_b_count = 0
    group_a_count = total_images - group_b_count

    group_b_tuples = scanned_candidates[:group_b_count]
    group_a_tuples = scanned_candidates[group_b_count:]

    # Optionally shuffle Group A execution order while preserving Group B allocation
    random.shuffle(group_a_tuples)

    # Log capacity-based assignment
    print(f"\n[INFO] Pemindaian Kapasitas Selesai ({total_images} gambar valid terdeteksi).")
    print(f"[INFO] Alokasi Deterministik Berbasis Kapasitas:")
    print(f"       -> Group B (Multi-User, {group_b_count} Kapasitas Tertinggi):")
    for path, cap, w, h in group_b_tuples:
        print(f"          • [GROUP B - HIGH CAPACITY: {cap:,} bits ({cap // 8:,} bytes, {w}×{h} px)] {path.name}")
    if group_a_tuples:
        min_cap = min(c for _, c, _, _ in group_a_tuples)
        max_cap = max(c for _, c, _, _ in group_a_tuples)
        print(f"       -> Group A (Single Creator, {len(group_a_tuples)} gambar): Rentang kapasitas {min_cap:,} - {max_cap:,} bits.\n")

    # Combine assignments: Group B first (highest capacity), then Group A
    group_assignments: List[Tuple[Path, str, int, int, int]] = []
    for path, cap, w, h in group_b_tuples:
        group_assignments.append((path, "Group B (Multi-User)", cap, w, h))
    for path, cap, w, h in group_a_tuples:
        group_assignments.append((path, "Group A (Single)", cap, w, h))

    results: List[Dict] = []
    iterator = tqdm(group_assignments, desc="Processing Batch", unit="img") if tqdm and not verbose else group_assignments

    for item in iterator:
        cover_path, group, avail_bits, w, h = item
        filename = cover_path.name
        start_time = time.perf_counter()

        record: Dict = {
            "filename": filename,
            "group": group,
            "initial_status": "N/A",
            "creator_email": "N/A",
            "subsequent_status": "N/A",
            "editor_email": "N/A",
            "history_count": 0,
            "available_capacity_bits": avail_bits,
            "used_capacity_bits": 0,
            "capacity_usage_pct": 0.0,
            "psnr_db": 0.0,
            "sha256_integrity": "N/A",
            "history_verified": False,
            "overall_status": "PENDING",
            "error_message": "",
            "exec_time_ms": 0.0,
        }

        try:

            # Select output path
            out_name = f"stego_{cover_path.stem}.png"
            stego_path = output_dir / out_name

            # Suppress console noise from embedder unless verbose is enabled
            stdout_sink = sys.stdout if verbose else io.StringIO()

            if group == "Group A (Single)":
                # Single Creator
                creator = random.choice(emails)
                status = random.choice(DEFAULT_STATUS_CHOICES)
                record["creator_email"] = creator
                record["initial_status"] = status

                with contextlib.redirect_stdout(stdout_sink):
                    embed(
                        cover_path=str(cover_path),
                        output_path=str(stego_path),
                        user_email=creator,
                        status=status,
                        stego_key=stego_key,
                        image_width=w,
                        image_height=h,
                    )

            else:
                # Group B (Multi-User): Step 1 (Initial Creation) -> Step 2 (Subsequent Edit)
                email_pool_sample = random.sample(emails, 2) if len(emails) >= 2 else (emails[0], emails[0])
                creator = email_pool_sample[0]
                editor = email_pool_sample[1]
                initial_status = random.choice(["AI Generated", "Original"])
                subsequent_status = "Edited"

                record["creator_email"] = creator
                record["initial_status"] = initial_status
                record["editor_email"] = editor
                record["subsequent_status"] = subsequent_status

                # Step 1: Initial embed
                with contextlib.redirect_stdout(stdout_sink):
                    embed(
                        cover_path=str(cover_path),
                        output_path=str(stego_path),
                        user_email=creator,
                        status=initial_status,
                        stego_key=stego_key,
                        image_width=w,
                        image_height=h,
                    )

                # Step 2: Append edit to same output stego image
                with contextlib.redirect_stdout(stdout_sink):
                    embed(
                        cover_path=str(stego_path),
                        output_path=str(stego_path),
                        user_email=editor,
                        status=subsequent_status,
                        stego_key=stego_key,
                        image_width=w,
                        image_height=h,
                    )

            # --- POST-EMBEDDING VERIFICATION ---
            pub_data, integrity_ok, creator_cred, history = _decode_all(str(stego_path), stego_key)

            record["sha256_integrity"] = "VALID" if integrity_ok else "INVALID"
            record["history_count"] = len(history)

            # History verification check
            if group == "Group A (Single)":
                history_ok = (
                    len(history) == 1
                    and history[0].get("user_email") == creator
                    and history[0].get("action") == record["initial_status"]
                )
            else:
                history_ok = (
                    len(history) == 2
                    and history[0].get("user_email") == creator
                    and history[1].get("user_email") == editor
                    and history[1].get("action") == "Edited"
                )
            record["history_verified"] = history_ok

            # Metrics
            used_bits = get_embedded_payload_bits(str(stego_path))
            record["used_capacity_bits"] = used_bits
            record["capacity_usage_pct"] = round((used_bits / avail_bits * 100), 2) if avail_bits > 0 else 0.0
            record["psnr_db"] = round(calculate_psnr(str(cover_path), str(stego_path)), 2)

            if integrity_ok and history_ok:
                record["overall_status"] = "PASSED"
            else:
                record["overall_status"] = "FAILED (Verification Mismatch)"

        except ValueError as val_err:
            err_text = str(val_err)
            if "capacity insufficient" in err_text.lower():
                record["overall_status"] = "SKIPPED (Insufficient Capacity)"
                record["error_message"] = err_text
            else:
                record["overall_status"] = f"FAILED ({err_text})"
                record["error_message"] = err_text
        except Exception as exc:
            record["overall_status"] = f"FAILED ({type(exc).__name__})"
            record["error_message"] = str(exc)

        elapsed = (time.perf_counter() - start_time) * 1000.0
        record["exec_time_ms"] = round(elapsed, 2)
        results.append(record)

        if verbose or not tqdm:
            if "Group B" in record["group"]:
                cap_tag = f"[GROUP B - HIGH CAPACITY: {record['available_capacity_bits']:,} bits]"
            else:
                cap_tag = f"[GROUP A - SINGLE: {record['available_capacity_bits']:,} bits]"
            print(
                f"[{record['overall_status']:<18}] {cap_tag:<42} {filename:<30} "
                f"| Time: {record['exec_time_ms']:>6.1f} ms"
            )

    return results


# ---------------------------------------------------------------------------
# Report Generator
# ---------------------------------------------------------------------------
def generate_reports(
    results: List[Dict],
    csv_path: Path,
    json_path: Optional[Path] = None,
) -> Path:
    """Export results to CSV and optional JSON format. Returns the actual CSV path written."""
    if not results:
        return csv_path

    # Export CSV with permission lock fallback (e.g. if file is open in Excel)
    fieldnames = list(results[0].keys())
    target_csv = csv_path
    try:
        with open(target_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
    except PermissionError:
        ts_suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
        target_csv = csv_path.parent / f"{csv_path.stem}_{ts_suffix}{csv_path.suffix}"
        print(f"\n[WARNING] File '{csv_path.name}' sedang terkunci atau dibuka oleh aplikasi lain (misal: Excel).")
        print(f"[INFO] Menyimpan laporan ke file alternatif: '{target_csv.name}'")
        with open(target_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)

    # Export JSON
    if json_path:
        try:
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "generated_at": datetime.now().isoformat(),
                        "total_images": len(results),
                        "results": results,
                    },
                    f,
                    indent=2,
                )
        except PermissionError:
            pass

    return target_csv


def print_summary_terminal(results: List[Dict], csv_path: Path) -> None:
    """Render a clean summary table in the terminal."""
    total = len(results)
    if total == 0:
        print("\n[WARNING] Tidak ada gambar yang diproses.")
        return

    passed_count = sum(1 for r in results if r["overall_status"] == "PASSED")
    skipped_count = sum(1 for r in results if "SKIPPED" in r["overall_status"])
    failed_count = sum(1 for r in results if "FAILED" in r["overall_status"])

    group_a_count = sum(1 for r in results if "Group A" in r["group"] and r["overall_status"] == "PASSED")
    group_b_count = sum(1 for r in results if "Group B" in r["group"] and r["overall_status"] == "PASSED")

    processed_successful = passed_count
    pass_rate = (passed_count / (total - skipped_count) * 100.0) if (total - skipped_count) > 0 else 0.0

    passed_results = [r for r in results if r["overall_status"] == "PASSED"]
    avg_capacity = np.mean([r["capacity_usage_pct"] for r in passed_results]) if passed_results else 0.0
    avg_psnr = np.mean([r["psnr_db"] for r in passed_results]) if passed_results else 0.0
    avg_time = np.mean([r["exec_time_ms"] for r in results]) if results else 0.0

    sep = "=" * 68
    print("\n" + sep)
    print("       📊 DCT STEGANOGRAPHY BATCH TESTING SUMMARY REPORT")
    print(sep)
    print(f"  Total Images Scanned            : {total}")
    print(f"  Successfully Verified (PASSED)  : {passed_count} ({pass_rate:.1f}% of eligible)")
    print(f"    - Group A (80% Single Creator): {group_a_count}")
    print(f"    - Group B (20% Multi-User)    : {group_b_count}")
    print(f"  Skipped (Insufficient Capacity) : {skipped_count}")
    print(f"  Verification Failures (FAILED)  : {failed_count}")
    print("  " + "-" * 64)
    print(f"  Average Capacity Usage          : {avg_capacity:.2f}%")
    print(f"  Average Visual Imperceptibility : {avg_psnr:.2f} dB (PSNR)")
    print(f"  Average Execution Time          : {avg_time:.1f} ms / image")
    print(f"  CSV Report Output               : {csv_path.resolve()}")

    # Explicit summary log of Group B high-capacity allocations
    group_b_records = [r for r in results if "Group B" in r["group"]]
    if group_b_records:
        print("  " + "-" * 64)
        print("  Group B Multi-User Allocations (Top Capacity Images Selected):")
        for r in group_b_records:
            status_symbol = "✓ PASSED" if r["overall_status"] == "PASSED" else f"✗ {r['overall_status']}"
            print(
                f"    • [GROUP B - HIGH CAPACITY: {r['available_capacity_bits']:,} bits] "
                f"{r['filename']} -> {status_symbol} "
                f"(Usage: {r['capacity_usage_pct']}%, PSNR: {r['psnr_db']} dB)"
            )
    print(sep + "\n")


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entry Point
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="batch_tester",
        description="Automated Batch Testing & Dataset Generator for DCT Steganography",
    )
    parser.add_argument(
        "--input-dir",
        default="./test_images_raw",
        help="Directory containing raw cover images (default: ./test_images_raw)",
    )
    parser.add_argument(
        "--output-dir",
        default="./test_images_output",
        help="Directory where output stego PNGs will be saved (default: ./test_images_output)",
    )
    parser.add_argument(
        "--emails",
        default="emails.txt",
        help="Path to email list file or comma-separated emails (default: emails.txt)",
    )
    parser.add_argument(
        "--report-csv",
        default="batch_test_report.csv",
        help="Path for exported CSV summary report (default: batch_test_report.csv)",
    )
    parser.add_argument(
        "--report-json",
        default=None,
        help="Optional path for exported JSON summary report",
    )
    parser.add_argument(
        "--generate-samples",
        action="store_true",
        help="Automatically generate synthetic sample images if input directory is empty",
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        default=10,
        help="Number of synthetic sample images to generate when --generate-samples is active (default: 10)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Display detailed low-level DCT embedding logs during batch execution",
    )
    return parser


def main() -> None:
    # 1. Initialize environment & keys
    load_env()
    stego_key = get_stego_key()
    parser = build_parser()
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    csv_report_path = Path(args.report_csv)
    json_report_path = Path(args.report_json) if args.report_json else None

    # 2. Check input directory & auto-generate sample images if needed
    if not input_dir.exists() or len(list(input_dir.glob("*.*"))) == 0:
        print(f"[INFO] Direktori '{input_dir}' kosong atau belum ada.")
        print(f"[INFO] Menghasilkan {args.sample_count} citra sampel sintetis...")
        generate_sample_images(input_dir, count=args.sample_count, include_tiny=True)

    # 3. Load Gmail pool
    email_pool = load_emails(args.emails)
    print(f"[INFO] Memuat {len(email_pool)} akun Gmail dari daftar pengujian.")
    print(f"[INFO] Memulai batch processing pada direktori: {input_dir}")

    # 4. Execute Batch Processing
    results = process_batch(
        input_dir=input_dir,
        output_dir=output_dir,
        emails=email_pool,
        stego_key=stego_key,
        verbose=args.verbose,
    )

    # 5. Generate Reports
    actual_csv_path = generate_reports(results, csv_report_path, json_report_path)
    print_summary_terminal(results, actual_csv_path)


if __name__ == "__main__":
    main()
