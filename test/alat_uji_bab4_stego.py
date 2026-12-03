import os
import io
import math
import zipfile
import pandas as pd
import numpy as np
from PIL import Image, ExifTags
import streamlit as st
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Alat Uji Bab 4 - DCT & SHA-256 Steganography",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 Alat Pengujian & Evaluasi Bab 4 Tugas Akhir")
st.markdown(
    "Evaluasi **PSNR**, **SSIM**, **Perubahan Ukuran File**, **Stego Analyzer (Bit-Plane & Histogram)**, "
    "serta **Generator Serangan Cropping (10%, 20%, 30%)** untuk *Stego Image* berbasis DCT."
)

# ==========================================
# FUNGSI BANTUAN PERHITUNGAN METRIK
# ==========================================
def calculate_metrics(cover_img: Image.Image, stego_img: Image.Image, cover_bytes: int, stego_bytes: int):
    # Samakan ukuran jika ada perbedaan dimensi kecil
    if cover_img.size != stego_img.size:
        stego_resized = stego_img.resize(cover_img.size, Image.Resampling.LANCZOS)
    else:
        stego_resized = stego_img

    arr_cover = np.array(cover_img.convert("RGB"), dtype=np.uint8)
    arr_stego = np.array(stego_resized.convert("RGB"), dtype=np.uint8)

    # Hitung MSE, PSNR, SSIM
    mse_val = float(np.mean((arr_cover.astype(np.float64) - arr_stego.astype(np.float64)) ** 2))
    if mse_val == 0:
        psnr_val = float("inf")
    else:
        psnr_val = float(psnr_metric(arr_cover, arr_stego, data_range=255))

    ssim_val = float(ssim_metric(arr_cover, arr_stego, channel_axis=2, data_range=255))

    # Hitung perubahan ukuran file
    cover_kb = cover_bytes / 1024.0
    stego_kb = stego_bytes / 1024.0
    diff_kb = stego_kb - cover_kb
    diff_pct = (diff_kb / cover_kb * 100.0) if cover_kb > 0 else 0.0

    # Status standar penelitian (>40 dB & SSIM >0.98)
    status = "Layak (Imperceptible)" if (psnr_val >= 40.0 and ssim_val >= 0.98) else "Perlu Evaluasi"

    return {
        "Dimensi (px)": f"{cover_img.width}x{cover_img.height}",
        "Cover (KB)": round(cover_kb, 2),
        "Stego (KB)": round(stego_kb, 2),
        "Selisih (KB)": round(diff_kb, 2),
        "Perubahan (%)": round(diff_pct, 2),
        "MSE": round(mse_val, 4),
        "PSNR (dB)": round(psnr_val, 2) if not math.isinf(psnr_val) else 999.99,
        "SSIM": round(ssim_val, 6),
        "Status Kualitas": status,
    }


def apply_cropping_attack(img: Image.Image, crop_pct: int, mode: str = "Tepi (Border)"):
    """
    Melakukan simulasi cropping attack sebesar crop_pct (10%, 20%, 30%) dari total luas area gambar.
    """
    w, h = img.size
    keep_ratio = math.sqrt(1.0 - (crop_pct / 100.0))
    new_w = max(8, int(round(w * keep_ratio)))
    new_h = max(8, int(round(h * keep_ratio)))

    if mode == "Tepi (Border / Center Crop)":
        left = (w - new_w) // 2
        top = (h - new_h) // 2
        right = left + new_w
        bottom = top + new_h
        cropped = img.crop((left, top, right, bottom))
        return cropped
    elif mode == "Pojok Kanan Bawah (Top-Left Keep)":
        cropped = img.crop((0, 0, new_w, new_h))
        return cropped
    else:
        # Masking / Blackout area tepi (mempertahankan dimensi asli untuk blok 8x8 DCT)
        canvas = Image.new("RGB", (w, h), (0, 0, 0))
        left = (w - new_w) // 2
        top = (h - new_h) // 2
        cropped_part = img.crop((left, top, left + new_w, top + new_h))
        canvas.paste(cropped_part, (left, top))
        return canvas


def generate_difference_map(cover_img: Image.Image, stego_img: Image.Image, amplification: int = 30):
    arr1 = np.array(cover_img.convert("RGB"), dtype=np.int16)
    arr2 = np.array(stego_img.resize(cover_img.size).convert("RGB"), dtype=np.int16)
    diff = np.abs(arr1 - arr2) * amplification
    diff = np.clip(diff, 0, 255).astype(np.uint8)
    return Image.fromarray(diff)


def generate_bit_plane(img: Image.Image, bit: int = 0):
    gray = np.array(img.convert("L"), dtype=np.uint8)
    plane = ((gray >> bit) & 1) * 255
    return Image.fromarray(plane.astype(np.uint8))


# ==========================================
# NAVIGASI TAB UTAMA
# ==========================================
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 1. Uji Single (PSNR, SSIM & Size)",
    "📁 2. Uji Batch 30 Data Uji (Export Excel/CSV)",
    "🔍 3. Stego Checker & Visual Forensik",
    "✂️ 4. Generator Serangan Cropping (10%, 20%, 30%)"
])

# ------------------------------------------
# TAB 1: UJI SINGLE IMAGE
# ------------------------------------------
with tab1:
    st.subheader("Pengujian Perbandingan 1 Pasang Citra (Cover vs Stego)")
    col1, col2 = st.columns(2)
    with col1:
        cover_file = st.file_uploader("Upload Cover Image (Asli)", type=["png", "jpg", "jpeg"], key="s_cover")
    with col2:
        stego_file = st.file_uploader("Upload Stego Image (Hasil Sisip DCT)", type=["png", "jpg", "jpeg"], key="s_stego")

    if cover_file and stego_file:
        c_bytes = cover_file.getvalue()
        s_bytes = stego_file.getvalue()
        c_img = Image.open(io.BytesIO(c_bytes))
        s_img = Image.open(io.BytesIO(s_bytes))

        res = calculate_metrics(c_img, s_img, len(c_bytes), len(s_bytes))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("PSNR (dB)", f"{res['PSNR (dB)']} dB", "Target > 40 dB")
        m2.metric("SSIM", f"{res['SSIM']}", "Target > 0.98")
        m3.metric("Ukuran Cover → Stego", f"{res['Cover (KB)']} → {res['Stego (KB)']} KB", f"{res['Selisih (KB)']:+} KB ({res['Perubahan (%)']:+}%)")
        m4.metric("MSE", f"{res['MSE']}", res["Status Kualitas"])

        st.divider()
        v1, v2, v3 = st.columns(3)
        with v1:
            st.image(c_img, caption=f"Cover Image ({res['Cover (KB)']} KB)", use_container_width=True)
        with v2:
            st.image(s_img, caption=f"Stego Image ({res['Stego (KB)']} KB)", use_container_width=True)
        with v3:
            amp = st.slider("Faktor Perbesaran Selisih Piksel", 10, 100, 35)
            diff_img = generate_difference_map(c_img, s_img, amplification=amp)
            st.image(diff_img, caption=f"Peta Distorsi Piksel (Amplifikasi {amp}x)", use_container_width=True)

# ------------------------------------------
# TAB 2: UJI BATCH (UNTUK TABEL BAB 4)
# ------------------------------------------
with tab2:
    st.subheader("Pengujian Massal (Batch) untuk Rekapitulasi Tabel Bab 4")
    st.info("Pastikan nama file Cover dan file Stego memiliki urutan/nama yang sama agar pasangan otomatis cocok.")

    b_col1, b_col2 = st.columns(2)
    with b_col1:
        batch_covers = st.file_uploader("Upload Semua Cover Image", type=["png", "jpg", "jpeg"], accept_multiple_files=True, key="b_cov")
    with b_col2:
        batch_stegos = st.file_uploader("Upload Semua Stego Image", type=["png", "jpg", "jpeg"], accept_multiple_files=True, key="b_stg")

    if batch_covers and batch_stegos:
        covers_sorted = sorted(batch_covers, key=lambda x: x.name)
        stegos_sorted = sorted(batch_stegos, key=lambda x: x.name)

        pair_count = min(len(covers_sorted), len(stegos_sorted))
        records = []

        for i in range(pair_count):
            cf = covers_sorted[i]
            sf = stegos_sorted[i]
            c_bytes = cf.getvalue()
            s_bytes = sf.getvalue()
            c_img = Image.open(io.BytesIO(c_bytes))
            s_img = Image.open(io.BytesIO(s_bytes))

            metrics = calculate_metrics(c_img, s_img, len(c_bytes), len(s_bytes))
            row = {
                "No": i + 1,
                "Nama Cover": cf.name,
                "Nama Stego": sf.name,
                **metrics
            }
            records.append(row)

        df = pd.DataFrame(records)

        # Ringkasan Rata-rata
        avg_psnr = df["PSNR (dB)"].mean()
        avg_ssim = df["SSIM"].mean()
        avg_diff_pct = df["Perubahan (%)"].mean()

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Jumlah Pasangan Diuji", f"{pair_count} Citra")
        s2.metric("Rata-rata PSNR", f"{avg_psnr:.2f} dB")
        s3.metric("Rata-rata SSIM", f"{avg_ssim:.6f}")
        s4.metric("Rata-rata Perubahan Size", f"{avg_diff_pct:+.2f}%")

        st.dataframe(df, use_container_width=True)

        # Download CSV & Excel untuk langsung masuk Bab 4
        csv_data = df.to_csv(index=False).encode("utf-8")
        excel_buffer = io.BytesIO()
        with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Hasil_Uji_Bab4")

        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Download Hasil Tabel (.CSV)", data=csv_data, file_name="hasil_pengujian_psnr_ssim.csv", mime="text/csv")
        d2.download_button("⬇️ Download Hasil Tabel (.XLSX)", data=excel_buffer.getvalue(), file_name="hasil_pengujian_psnr_ssim.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ------------------------------------------
# HELPER: STEGO CHECKER EXCEL EXPORT (in-memory)
# ------------------------------------------
def _build_stego_excel(records: list) -> bytes:
    """Build a styled .xlsx audit summary from a list of inspection dicts."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Stego Audit Summary"

    headers = ["No", "File Name", "Format", "Color Mode", "Dimensions", "Size (KB)", "Header Metadata Status"]
    header_fill = PatternFill("solid", fgColor="2F5496")
    header_font = Font(bold=True, color="FFFFFF", size=11)
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    center = Alignment(horizontal="center", vertical="center")

    for col_idx, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col_idx, value=h)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center
        cell.border = border

    alt_fill = PatternFill("solid", fgColor="DCE6F1")
    for row_idx, rec in enumerate(records, 2):
        fill = alt_fill if row_idx % 2 == 0 else PatternFill("solid", fgColor="FFFFFF")
        values = [
            rec["No"], rec["File Name"], rec["Format"], rec["Color Mode"],
            rec["Dimensions"], rec["Size (KB)"], rec["Header Metadata Status"],
        ]
        for col_idx, val in enumerate(values, 1):
            cell = ws.cell(row=row_idx, column=col_idx, value=val)
            cell.alignment = center
            cell.border = border
            cell.fill = fill

    col_widths = [5, 30, 10, 12, 18, 12, 40]
    for i, w in enumerate(col_widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ------------------------------------------
# HELPER: BUILD STEGO CHECKER ZIP (in-memory)
# ------------------------------------------
def _build_stego_zip(uploaded_files) -> tuple[bytes, list]:
    """
    Process all uploaded images for the Stego Checker batch run.

    Returns
    -------
    zip_bytes : bytes
        In-memory ZIP archive ready for download.
    records : list[dict]
        Inspection metadata for each image (used for the audit table).
    """
    zip_buf = io.BytesIO()
    records = []
    bit_planes_cache = {}  # filename -> dict of bit_num -> PIL.Image

    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for no, f in enumerate(uploaded_files, 1):
            raw = f.getvalue()
            img = Image.open(io.BytesIO(raw))
            stem = os.path.splitext(f.name)[0]

            # --- Inspect metadata ---
            info_dict = img.info or {}
            has_meta = bool(info_dict)
            meta_status = "⚠️ Metadata Found: " + ", ".join(list(info_dict.keys())[:5]) if has_meta else "✅ Clean (No exposed header metadata)"

            records.append({
                "No": no,
                "File Name": f.name,
                "Format": img.format or "N/A",
                "Color Mode": img.mode,
                "Dimensions": f"{img.width} x {img.height}",
                "Size (KB)": f"{len(raw) / 1024:.2f}",
                "Header Metadata Status": meta_status,
            })

            # --- Generate bit-plane images ---
            bp_map = {}
            bit_labels = {0: "bit_0_LSB", 1: "bit_1", 2: "bit_2", 7: "bit_7_MSB"}
            folder = f"{no:02d}_{stem}/"
            for bit_num, label in bit_labels.items():
                bp_img = generate_bit_plane(img, bit=bit_num)
                bp_buf = io.BytesIO()
                bp_img.save(bp_buf, format="PNG")
                zip_name = f"{folder}{stem}_{label}.png"
                zf.writestr(zip_name, bp_buf.getvalue())
                bp_map[bit_num] = bp_img

            bit_planes_cache[f.name] = bp_map

        # --- Add Excel summary ---
        xlsx_bytes = _build_stego_excel(records)
        zf.writestr("stego_checker_audit_summary.xlsx", xlsx_bytes)

    return zip_buf.getvalue(), records, bit_planes_cache


# ------------------------------------------
# TAB 3: STEGO CHECKER & FORENSIK VISUAL  (BATCH)
# ------------------------------------------
with tab3:
    st.subheader("🔍 Stego Checker & Analisis Forensik Citra — Batch Mode")
    st.markdown(
        "Upload **satu atau banyak** stego image sekaligus. "
        "Sistem akan menganalisis setiap file, mengekstrak **4 Bit-Plane** per gambar, "
        "dan mengemas semua hasil ke dalam satu **file .ZIP** berikut **laporan Excel**."
    )

    chk_files = st.file_uploader(
        "Upload Stego Image(s) untuk Dianalisis",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key="chk_img_batch",
    )

    if chk_files:
        with st.spinner(f"Memproses {len(chk_files)} gambar…"):
            zip_bytes, audit_records, bp_cache = _build_stego_zip(chk_files)

        # ── Audit Summary Table ──────────────────────────────────────
        st.divider()
        st.markdown("### 📋 Tabel Audit Inspeksi File")
        df_audit = pd.DataFrame(audit_records)
        st.dataframe(df_audit, use_container_width=True, hide_index=True)

        # ── Bit-Plane Preview (dropdown selector) ────────────────────
        st.divider()
        st.markdown("### 🧩 Preview Bit-Plane per Gambar")
        file_names = [f.name for f in chk_files]
        selected_name = st.selectbox(
            "Pilih gambar untuk melihat preview Bit-Plane:",
            options=file_names,
            key="chk_bp_selector",
        )

        if selected_name and selected_name in bp_cache:
            bp_map = bp_cache[selected_name]
            bp_labels = {0: "Bit 0 (LSB)", 1: "Bit 1", 2: "Bit 2", 7: "Bit 7 (MSB)"}
            bp_cols = st.columns(4)
            for col_widget, (bit_num, label) in zip(bp_cols, bp_labels.items()):
                with col_widget:
                    st.image(bp_map[bit_num], caption=label, use_container_width=True)

        st.caption(
            "Pada metode DCT frekuensi menengah yang baik, bit-plane rendah (Bit 0–2) "
            "tetap terlihat acak alami **tanpa** pola kotak-kotak mencolok."
        )

        # ── ZIP Download ─────────────────────────────────────────────
        st.divider()
        st.download_button(
            label="📦 Download Semua Hasil (Bit-Plane + Excel Summary) sebagai .ZIP",
            data=zip_bytes,
            file_name="batch_stego_checker_results.zip",
            mime="application/zip",
            use_container_width=True,
        )

# ------------------------------------------
# TAB 4: GENERATOR SERANGAN CROPPING
# ------------------------------------------
with tab4:
    st.subheader("Generator Simulasi Cropping Attack (10%, 20%, 30%)")
    st.markdown(
        "Sesuai **Tabel 7.6 Proposal**, fitur ini memotong area citra sebesar **10%**, **20%**, dan **30%** "
        "agar hasilnya bisa langsung Anda masukkan kembali ke fitur **Ekstraksi & Verifikasi** pada aplikasi utama Anda."
    )

    crop_mode = st.selectbox(
        "Pilih Mode Pemotongan (Cropping):",
        [
            "Tepi (Border / Center Crop)",
            "Pojok Kanan Bawah (Top-Left Keep)",
            "Masking Hitam Area Terpotong (Dimensi Tetap untuk DCT 8x8)"
        ]
    )

    crop_files = st.file_uploader(
        "Upload Stego Image (Bisa 1 atau Banyak Sekaligus)",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key="crop_up"
    )

    if crop_files:
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in crop_files:
                base_name = os.path.splitext(f.name)[0]
                img_orig = Image.open(io.BytesIO(f.getvalue())).convert("RGB")

                if len(crop_files) == 1:
                    st.markdown(f"#### Hasil Cropping untuk `{f.name}` ({img_orig.width}x{img_orig.height} px)")
                    p_cols = st.columns(3)

                for idx, pct in enumerate([10, 20, 30]):
                    cropped_img = apply_cropping_attack(img_orig, crop_pct=pct, mode=crop_mode)
                    img_byte_arr = io.BytesIO()
                    cropped_img.save(img_byte_arr, format="PNG")
                    out_filename = f"{base_name}_crop_{pct}pct.png"
                    zf.writestr(out_filename, img_byte_arr.getvalue())

                    if len(crop_files) == 1:
                        with p_cols[idx]:
                            st.image(
                                cropped_img,
                                caption=f"Crop {pct}% ({cropped_img.width}x{cropped_img.height} px)",
                                use_container_width=True
                            )
                            st.download_button(
                                label=f"⬇️ Unduh Crop {pct}%",
                                data=img_byte_arr.getvalue(),
                                file_name=out_filename,
                                mime="image/png",
                                key=f"dl_{pct}_{base_name}"
                            )

        st.divider()
        st.download_button(
            label="📦 Download Semua Hasil Cropping (10%, 20%, 30%) dalam 1 File .ZIP",
            data=zip_buffer.getvalue(),
            file_name="dataset_serangan_cropping_10_20_30.zip",
            mime="application/zip"
        )