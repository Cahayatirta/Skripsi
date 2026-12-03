"""
dct_utils.py
------------
Low-level DCT-domain bit embedding and extraction using scipy.fftpack.

Compact Binary Frame layout (with 48-bit synchronization marker):
  [4B SYNC_MAGIC (0xA55A1234)][2B FRAME_LEN]
  [1B STATUS_COUNT][N bytes STATUS_BYTES]
  [16B IV][2B CIPHER_LEN][CIPHERTEXT][32B SHA256_HASH]

Embedding strategy:
  - Convert image to YCbCr, operate on Y (luma) channel.
  - Divide Y into non-overlapping 8x8 blocks.
  - Apply 2D DCT-II to each block.
  - Target 2 mid-frequency coefficients per 8x8 block: [(2, 4), (4, 2)]
    with QUANTIZATION_STEP = 12.0 for high PSNR (>40 dB) and SSIM (>0.95).
  - Clip-aware QIM with minimal DC-headroom fallback on saturated blocks (0/255).
  - Cyclic 2D Macro-Block Tiling (32x32 blocks = 256x256 px = 2048 bits/tile)
    for cropping resilience.
"""

import json
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.fftpack import dct, idct

from crypto_utils import verify_sha256

# Mid-frequency coefficient positions within an 8x8 block (2 bits per block)
COEFF_POSITIONS: List[Tuple[int, int]] = [(2, 4), (4, 2)]
MID_ROW: int = 2
MID_COL: int = 4
QUANTIZATION_STEP: float = 12.0
BLOCK: int = 8

# Synchronization header: 32-bit magic + 16-bit frame body byte length (6 bytes = 48 bits)
SYNC_MAGIC: bytes = b"\xa5\x5a\x12\x34"
SYNC_HEADER_FORMAT: str = ">4sH"
SYNC_HEADER_BYTES: int = 6
SYNC_HEADER_BITS: int = SYNC_HEADER_BYTES * 8
SYNC_MAGIC_BITS: np.ndarray = np.array(
    [(b >> s) & 1 for b in SYNC_MAGIC for s in range(7, -1, -1)],
    dtype=np.uint8,
)

# 2D cyclic tile size in 8x8 blocks (32x32 blocks = 256x256 px = 2048 bits)
TILE_W: int = 32
TILE_H: int = 32


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _dct2(block: np.ndarray) -> np.ndarray:
    """2D DCT-II via two separable 1D DCT passes."""
    return dct(dct(block.T, norm="ortho").T, norm="ortho")


def _idct2(block: np.ndarray) -> np.ndarray:
    """2D IDCT-II (inverse of _dct2)."""
    return idct(idct(block.T, norm="ortho").T, norm="ortho")


def _to_bitstream(data: bytes) -> list:
    """Convert bytes to a list of integer bits (MSB-first per byte)."""
    bits = []
    for byte in data:
        for shift in range(7, -1, -1):
            bits.append((byte >> shift) & 1)
    return bits


def _from_bitstream(bits: list) -> bytes:
    """Convert a list or array of integer bits (MSB-first per byte) to bytes."""
    n = len(bits)
    if n % 8 != 0:
        raise ValueError("Bit list length must be a multiple of 8.")
    arr = np.asarray(bits, dtype=np.uint8).reshape(-1, 8)
    packed = np.packbits(arr, axis=1, bitorder="big").ravel()
    return packed.tobytes()


# ---------------------------------------------------------------------------
# Compact Binary Frame Packing / Unpacking
# ---------------------------------------------------------------------------

def _pack_compact_body(
    status_codes: bytes,
    iv: bytes,
    ciphertext: bytes,
    sha256_bytes: bytes,
) -> bytes:
    """
    Pack the ultra-compact binary frame body:
      [1B STATUS_COUNT][N B STATUS_BYTES][16B IV][2B CIPHER_LEN][CIPHERTEXT][32B SHA256]
    """
    if not (1 <= len(status_codes) <= 255):
        raise ValueError("status_codes length must be 1..255.")
    if len(iv) != 16:
        raise ValueError("AES-128 IV must be 16 bytes.")
    if len(sha256_bytes) != 32:
        raise ValueError("SHA-256 hash must be 32 bytes.")
    return (
        struct.pack("B", len(status_codes))
        + status_codes
        + iv
        + struct.pack(">H", len(ciphertext))
        + ciphertext
        + sha256_bytes
    )


def _pack_compact_frame(
    status_codes: bytes,
    iv: bytes,
    ciphertext: bytes,
    sha256_bytes: bytes,
) -> bytes:
    """Wrap compact body with 48-bit SYNC_MAGIC + FRAME_LEN header."""
    body = _pack_compact_body(status_codes, iv, ciphertext, sha256_bytes)
    if len(body) > 65535:
        raise ValueError("Compact frame exceeds 65535-byte limit.")
    return struct.pack(SYNC_HEADER_FORMAT, SYNC_MAGIC, len(body)) + body


def compute_compact_frame_bits(
    status_codes: bytes,
    iv: bytes,
    ciphertext: bytes,
    sha256_bytes: bytes,
) -> int:
    """Return total bit length of a compact framed payload (including sync header)."""
    return len(_pack_compact_frame(status_codes, iv, ciphertext, sha256_bytes)) * 8


def _unpack_compact_body(body: bytes) -> dict:
    """
    Unpack compact binary frame body.
    Raises ValueError if structure is invalid.
    """
    # Minimum size: 1 (count) + 1 (status) + 16 (iv) + 2 (cipher_len) + 16 (min AES) + 32 (sha) = 68 B
    if len(body) < 68:
        raise ValueError("Compact body too short.")
    status_count = body[0]
    if status_count == 0 or 1 + status_count + 18 + 32 > len(body):
        raise ValueError("Invalid status_count in compact frame.")
    pos = 1
    status_codes = body[pos : pos + status_count]
    pos += status_count

    iv = body[pos : pos + 16]
    pos += 16

    cipher_len = struct.unpack(">H", body[pos : pos + 2])[0]
    pos += 2
    if cipher_len == 0 or cipher_len % 16 != 0 or pos + cipher_len + 32 != len(body):
        raise ValueError("Invalid cipher_len in compact frame.")

    ciphertext = body[pos : pos + cipher_len]
    pos += cipher_len
    sha256_bytes = body[pos : pos + 32]

    return {
        "format": "compact",
        "status_codes": status_codes,
        "iv": iv,
        "cipher_bytes": ciphertext,
        "sha256_bytes": sha256_bytes,
        "raw_body": body,
    }


# ---------------------------------------------------------------------------
# Legacy 4-Segment Payload Packing (kept for low-level test compatibility)
# ---------------------------------------------------------------------------

def _pack_payload(
    header_bytes: bytes,
    pub_bytes: bytes,
    cipher_bytes: bytes,
    sha256_bytes: bytes,
) -> bytes:
    return (
        struct.pack(">I", len(header_bytes)) + header_bytes
        + struct.pack(">I", len(pub_bytes)) + pub_bytes
        + struct.pack(">I", len(cipher_bytes)) + cipher_bytes
        + sha256_bytes
    )


def _pack_frame(
    header_bytes: bytes,
    pub_bytes: bytes,
    cipher_bytes: bytes,
    sha256_bytes: bytes,
) -> bytes:
    payload = _pack_payload(header_bytes, pub_bytes, cipher_bytes, sha256_bytes)
    if len(payload) > 65535:
        raise ValueError("Payload exceeds 65535-byte frame limit.")
    return struct.pack(SYNC_HEADER_FORMAT, SYNC_MAGIC, len(payload)) + payload


def _unpack_payload(payload: bytes) -> tuple:
    offset = 0

    def read_segment(buf: bytes, pos: int):
        if pos + 4 > len(buf):
            raise ValueError("Payload truncated while reading length prefix.")
        length = struct.unpack(">I", buf[pos : pos + 4])[0]
        pos += 4
        if pos + length > len(buf):
            raise ValueError(f"Payload truncated: expected {length} bytes.")
        return buf[pos : pos + length], pos + length

    header_bytes, offset = read_segment(payload, offset)
    pub_bytes, offset = read_segment(payload, offset)
    cipher_bytes, offset = read_segment(payload, offset)

    if offset + 32 > len(payload):
        raise ValueError("Payload truncated while reading SHA-256 hash.")
    sha256_bytes = payload[offset : offset + 32]

    return header_bytes, pub_bytes, cipher_bytes, sha256_bytes


# ---------------------------------------------------------------------------
# Clip-Aware Block Embedding
# ---------------------------------------------------------------------------

def _embed_block_bits(
    blk_y: np.ndarray,
    blk_cb_img: Image.Image,
    blk_cr_img: Image.Image,
    target_bits: Tuple[int, ...],
) -> np.ndarray:
    """
    Embed len(COEFF_POSITIONS) bits into an 8x8 Y block, verifying survival
    across uint8 clipping and YCbCr -> RGB -> YCbCr roundtrip.
    """
    dct_block = _dct2(blk_y)

    chosen_qs = []
    cand_lists = []
    for (r_pos, c_pos), t_bit in zip(COEFF_POSITIONS, target_bits):
        exact_q = dct_block[r_pos, c_pos] / QUANTIZATION_STEP
        base_q = round(exact_q)
        cands = [
            base_q + delta
            for delta in (0, 1, -1, 2, -2, 3, -3, 4, -4)
            if (base_q + delta) % 2 == t_bit
        ]
        if len(cands) >= 2 and abs(cands[1] - exact_q) < abs(cands[0] - exact_q):
            cands[0], cands[1] = cands[1], cands[0]
        cand_lists.append(cands)
        chosen_qs.append(cands[0])

    def _test_qs(qs: list, dc_shift: float = 0.0) -> Tuple[np.ndarray, List[bool]]:
        d = dct_block.copy()
        d[0, 0] += dc_shift
        for (rp, cp), q_val in zip(COEFF_POSITIONS, qs):
            d[rp, cp] = q_val * QUANTIZATION_STEP
        rec = np.clip(_idct2(d), 0, 255).astype(np.uint8)
        sub_ycbcr = Image.merge("YCbCr", (Image.fromarray(rec), blk_cb_img, blk_cr_img))
        re_y = np.array(
            sub_ycbcr.convert("RGB").convert("YCbCr").split()[0],
            dtype=np.float64,
        )
        re_dct = _dct2(re_y)
        matches = [
            round(re_dct[rp, cp] / QUANTIZATION_STEP) % 2 == tb
            for (rp, cp), tb in zip(COEFF_POSITIONS, target_bits)
        ]
        return rec, matches

    rec, matches = _test_qs(chosen_qs)
    if all(matches):
        return rec

    for idx in range(len(COEFF_POSITIONS)):
        if not matches[idx]:
            for alt_q in cand_lists[idx][1:]:
                trial_qs = list(chosen_qs)
                trial_qs[idx] = alt_q
                trial_rec, trial_matches = _test_qs(trial_qs)
                if trial_matches[idx] and sum(trial_matches) >= sum(matches):
                    chosen_qs = trial_qs
                    rec = trial_rec
                    matches = trial_matches
                    if all(matches):
                        return rec
                    break

    direction = -1.0 if float(np.mean(blk_y)) >= 128.0 else 1.0
    for mag in (8.0, 16.0, 24.0, 32.0, 48.0, 64.0):
        trial_rec, trial_matches = _test_qs(chosen_qs, dc_shift=direction * mag)
        if all(trial_matches):
            return trial_rec
        if sum(trial_matches) > sum(matches):
            rec = trial_rec
            matches = trial_matches

    return rec


def _embed_frame_bytes(image_path: str, output_path: str, frame: bytes) -> int:
    """Tile *frame* cyclically across all 8x8 blocks of *image_path* and save PNG."""
    frame_bits = _to_bitstream(frame)
    frame_len_bits = len(frame_bits)

    img = Image.open(image_path).convert("RGB")
    img_ycbcr = img.convert("YCbCr")
    y_channel, cb, cr = img_ycbcr.split()

    y_array = np.array(y_channel, dtype=np.float64)
    cb_array = np.array(cb)
    cr_array = np.array(cr)
    h, w = y_array.shape

    bh = h // BLOCK
    bw = w // BLOCK
    bits_per_block = len(COEFF_POSITIONS)

    if bw >= TILE_W and bh >= TILE_H and frame_len_bits <= TILE_W * TILE_H * bits_per_block:
        tw, th = TILE_W, TILE_H
    else:
        tw, th = bw, bh

    for br in range(bh):
        row = br * BLOCK
        for bc in range(bw):
            col = bc * BLOCK
            tile_idx = (br % th) * tw + (bc % tw)
            base_pos = tile_idx * bits_per_block
            target_bits = tuple(
                frame_bits[(base_pos + k) % frame_len_bits]
                for k in range(bits_per_block)
            )
            blk_y = y_array[row : row + BLOCK, col : col + BLOCK]
            blk_cb = Image.fromarray(cb_array[row : row + BLOCK, col : col + BLOCK])
            blk_cr = Image.fromarray(cr_array[row : row + BLOCK, col : col + BLOCK])

            y_array[row : row + BLOCK, col : col + BLOCK] = _embed_block_bits(
                blk_y, blk_cb, blk_cr, target_bits
            )

    stego_ycbcr = Image.merge(
        "YCbCr", (Image.fromarray(y_array.astype(np.uint8)), cb, cr)
    )
    stego_rgb = stego_ycbcr.convert("RGB")
    stego_rgb.save(output_path, format="PNG")

    return frame_len_bits


# ---------------------------------------------------------------------------
# Public Embedding API
# ---------------------------------------------------------------------------

def embed_compact_frame(
    image_path: str,
    output_path: str,
    status_codes: bytes,
    iv: bytes,
    ciphertext: bytes,
    sha256_bytes: bytes,
) -> int:
    """Embed an ultra-compact binary frame into *image_path* and save PNG."""
    frame = _pack_compact_frame(status_codes, iv, ciphertext, sha256_bytes)
    return _embed_frame_bytes(image_path, output_path, frame)


def embed_bits(
    image_path: str,
    output_path: str,
    header_bytes: bytes,
    pub_bytes: bytes,
    cipher_bytes: bytes,
    sha256_bytes: bytes,
) -> int:
    """Legacy 4-part payload embedder (kept for low-level test compatibility)."""
    frame = _pack_frame(header_bytes, pub_bytes, cipher_bytes, sha256_bytes)
    return _embed_frame_bytes(image_path, output_path, frame)


# ---------------------------------------------------------------------------
# Public Extraction & Cropping-Resilient Search API
# ---------------------------------------------------------------------------

def _extract_grid_bits(y_array: np.ndarray, dy: int = 0, dx: int = 0) -> np.ndarray:
    """
    Extract len(COEFF_POSITIONS) bits per 8x8 block from *y_array* starting at
    pixel offset (dy, dx) using vectorized 2D DCT.
    """
    sub = y_array[dy:, dx:]
    bh = sub.shape[0] // BLOCK
    bw = sub.shape[1] // BLOCK
    if bh == 0 or bw == 0:
        return np.empty((0, 0, len(COEFF_POSITIONS)), dtype=np.uint8)

    cropped = sub[: bh * BLOCK, : bw * BLOCK]
    blocks = cropped.reshape(bh, BLOCK, bw, BLOCK).transpose(0, 2, 1, 3)
    dct_blocks = dct(dct(blocks, axis=2, norm="ortho"), axis=3, norm="ortho")

    bits_out = np.empty((bh, bw, len(COEFF_POSITIONS)), dtype=np.uint8)
    for k, (rp, cp) in enumerate(COEFF_POSITIONS):
        coeffs = dct_blocks[:, :, rp, cp]
        bits_out[:, :, k] = np.rint(coeffs / QUANTIZATION_STEP).astype(np.int64) % 2
    return bits_out


def extract_bits(image_path: str, num_bits: int) -> bytes:
    """Extract *num_bits* from offset (0,0) and return bytes."""
    img = Image.open(image_path).convert("RGB")
    y_channel, _, _ = img.convert("YCbCr").split()
    y_array = np.array(y_channel, dtype=np.float64)
    grid = _extract_grid_bits(y_array, 0, 0).reshape(-1)
    return _from_bitstream(grid[:num_bits].tolist())


def _try_parse_candidate(payload_bytes: bytes) -> Optional[dict]:
    """
    Try unpacking *payload_bytes* as either a compact binary frame or a legacy
    4-segment frame, and verify SHA-256.
    """
    # 1. Try compact binary frame first
    try:
        parsed = _unpack_compact_body(payload_bytes)
        sha_ok = verify_sha256(parsed["cipher_bytes"], parsed["sha256_bytes"])
        parsed["sha256_ok"] = sha_ok
        return parsed
    except Exception:
        pass

    # 2. Fallback: legacy 4-segment JSON frame
    try:
        header_bytes, pub_bytes, cipher_bytes, sha256_bytes = _unpack_payload(payload_bytes)
        header_dict = json.loads(header_bytes.decode("utf-8"))
        if "version" not in header_dict or "iv" not in header_dict:
            return None
        sha_ok = verify_sha256(cipher_bytes, sha256_bytes)
        return {
            "format": "legacy",
            "header_bytes": header_bytes,
            "pub_bytes": pub_bytes,
            "cipher_bytes": cipher_bytes,
            "sha256_bytes": sha256_bytes,
            "sha256_ok": sha_ok,
        }
    except Exception:
        return None


def _try_partial_fragments(raw_bytes: bytes) -> Optional[dict]:
    """Best-effort extraction of readable fields from damaged bytes."""
    fragments = {}
    try:
        text = raw_bytes.decode("utf-8", errors="ignore")
        for key in ("current_status", "last_modified_by"):
            idx = text.find(f'"{key}"')
            if idx != -1:
                snippet = text[idx : idx + 80]
                fragments[key] = snippet.split(",")[0].split("}")[0]
    except Exception:
        pass
    return fragments if fragments else None


def _search_1d_sync(flat_bits: np.ndarray) -> Tuple[Optional[dict], Optional[dict]]:
    """
    Scan 1D bit array for SYNC_MAGIC, perform majority voting across copies,
    and return (best_valid_candidate, best_partial_candidate).
    """
    n = len(flat_bits)
    if n < SYNC_HEADER_BITS + 64:
        return None, None

    magic_len = len(SYNC_MAGIC_BITS)
    windows = np.lib.stride_tricks.sliding_window_view(flat_bits, magic_len)
    match_indices = np.where(np.all(windows == SYNC_MAGIC_BITS, axis=1))[0]

    copies_by_len: Dict[int, List[np.ndarray]] = {}
    best_partial = None

    for pos in match_indices:
        if pos + SYNC_HEADER_BITS > n:
            continue
        len_bits = flat_bits[pos + 32 : pos + SYNC_HEADER_BITS]
        payload_len = int.from_bytes(_from_bitstream(len_bits.tolist()), "big")
        if payload_len < 44 or payload_len > 65535:
            continue
        end_pos = pos + SYNC_HEADER_BITS + payload_len * 8
        if end_pos <= n:
            p_bits = flat_bits[pos + SYNC_HEADER_BITS : end_pos]
            copies_by_len.setdefault(payload_len, []).append(p_bits)

            cand = _try_parse_candidate(_from_bitstream(p_bits.tolist()))
            if cand and cand["sha256_ok"]:
                return cand, None
            if cand and best_partial is None:
                best_partial = cand

    for payload_len, bit_arrays in copies_by_len.items():
        if len(bit_arrays) >= 2:
            stacked = np.stack(bit_arrays, axis=0)
            voted = (np.sum(stacked, axis=0) * 2 >= len(bit_arrays)).astype(np.uint8)
            cand = _try_parse_candidate(_from_bitstream(voted.tolist()))
            if cand and cand["sha256_ok"]:
                return cand, None
            if cand and best_partial is None:
                best_partial = cand

    return None, best_partial


def _search_2d_tile(bits_grid: np.ndarray) -> Tuple[Optional[dict], Optional[dict]]:
    """
    Fold *bits_grid* (bh, bw, bpb) modulo (TILE_H, TILE_W) with bit-level
    majority voting, then search all 2D (col_roll, row_start) shifts for SYNC_MAGIC.
    """
    bh, bw, bpb = bits_grid.shape
    if bh < TILE_H or bw < TILE_W:
        return None, None

    voted_tile = np.empty((TILE_H, TILE_W, bpb), dtype=np.uint8)
    for tr in range(TILE_H):
        r_slice = bits_grid[tr::TILE_H, :, :]
        for tc in range(TILE_W):
            obs = r_slice[:, tc::TILE_W, :].reshape(-1, bpb)
            voted_tile[tr, tc] = (np.sum(obs, axis=0) * 2 >= len(obs)).astype(np.uint8)

    tile_len = TILE_H * TILE_W * bpb
    row_stride = TILE_W * bpb
    row_starts = np.arange(0, tile_len, row_stride)
    magic_len = len(SYNC_MAGIC_BITS)
    idx_matrix = row_starts[:, None] + np.arange(magic_len)[None, :]
    best_partial = None

    for col_roll in range(TILE_W):
        rolled_2d = np.roll(voted_tile, shift=col_roll, axis=1)
        tile_1d = rolled_2d.reshape(-1)
        doubled = np.concatenate([tile_1d, tile_1d])

        matches = np.all(doubled[idx_matrix] == SYNC_MAGIC_BITS[None, :], axis=1)
        for start_pos in row_starts[matches]:
            len_bits = doubled[start_pos + 32 : start_pos + SYNC_HEADER_BITS]
            payload_len = int.from_bytes(_from_bitstream(len_bits.tolist()), "big")
            if payload_len < 44 or payload_len * 8 + SYNC_HEADER_BITS > tile_len:
                continue
            p_bits = doubled[
                start_pos + SYNC_HEADER_BITS : start_pos + SYNC_HEADER_BITS + payload_len * 8
            ]
            cand = _try_parse_candidate(_from_bitstream(p_bits.tolist()))
            if cand and cand["sha256_ok"]:
                return cand, None
            if cand and best_partial is None:
                best_partial = cand

    return None, best_partial


def extract_payload_resilient(image_path: str) -> dict:
    """
    Cropping-resilient payload extraction with 8x8 sub-grid offset search,
    2D tile majority voting, and 1D cyclic sync recovery.
    """
    img = Image.open(image_path).convert("RGB")
    y_channel, _, _ = img.convert("YCbCr").split()
    y_array = np.array(y_channel, dtype=np.float64)

    offsets = [(0, 0)] + [
        (dy, dx) for dy in range(BLOCK) for dx in range(BLOCK) if (dy, dx) != (0, 0)
    ]

    best_partial = None
    best_partial_offset = (0, 0)
    partial_frags = None

    for dy, dx in offsets:
        grid = _extract_grid_bits(y_array, dy, dx)
        if grid.size == 0:
            continue

        valid_cand, part_cand = _search_2d_tile(grid)
        if valid_cand:
            return {
                "found": True,
                "grid_offset": (dy, dx),
                "partial_fragments": None,
                **valid_cand,
            }
        if part_cand and best_partial is None:
            best_partial = part_cand
            best_partial_offset = (dy, dx)

        flat = grid.reshape(-1)
        valid_cand, part_cand = _search_1d_sync(flat)
        if valid_cand:
            return {
                "found": True,
                "grid_offset": (dy, dx),
                "partial_fragments": None,
                **valid_cand,
            }
        if part_cand and best_partial is None:
            best_partial = part_cand
            best_partial_offset = (dy, dx)

        if (dy, dx) == (0, 0) and partial_frags is None:
            usable = (len(flat) // 8) * 8
            if usable > 0:
                partial_frags = _try_partial_fragments(_from_bitstream(flat[:usable].tolist()))

    if best_partial is not None:
        return {
            "found": True,
            "grid_offset": best_partial_offset,
            "partial_fragments": partial_frags,
            **best_partial,
        }

    return {
        "found": False,
        "format": None,
        "sha256_ok": False,
        "grid_offset": (0, 0),
        "partial_fragments": partial_frags,
    }


def extract_payload(image_path: str) -> tuple:
    """
    Legacy tuple-returning extractor (for legacy callers).
    Raises ValueError if no valid stego payload is detected.
    """
    res = extract_payload_resilient(image_path)
    if not res["found"]:
        raise ValueError("Invalid header length — no valid stego payload detected.")
    if res.get("format") == "compact":
        # Synthesize minimal tuple for legacy callers
        return (
            json.dumps({"version": 1, "iv": res["iv"].hex()}).encode("utf-8"),
            b"{}",
            res["cipher_bytes"],
            res["sha256_bytes"],
        )
    return (
        res["header_bytes"],
        res["pub_bytes"],
        res["cipher_bytes"],
        res["sha256_bytes"],
    )


def compute_payload_bits(
    header_bytes: bytes,
    pub_bytes: bytes,
    cipher_bytes: bytes,
    sha256_bytes: bytes,
) -> int:
    """Return total bit length of a legacy framed payload (sync header + payload)."""
    frame = _pack_frame(header_bytes, pub_bytes, cipher_bytes, sha256_bytes)
    return len(frame) * 8
