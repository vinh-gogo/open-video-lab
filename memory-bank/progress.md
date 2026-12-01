# Progress — Open Video Lab: LTX-2.5 (MSR V2) & MiniMax H3

> Theo dõi tiến độ phát triển, các tính năng đã hoàn thiện và lộ trình tương lai.

## 1. Tính năng đã hoàn thành (Completed Milestones)

### A. Module LTX-2.5 (`ltx/` — Luồng chính)
- [x] **Cell 1 (`ltx/download.py`):** Tải Distilled int8, Gemma 4 12B (INT8/BF16, tắt Prompt Enhancer ~5GB), VAEs, Spatial Upscaler x2, **Licon MSR V2** (`LTX-2.5-Licon-MSR-V2.safetensors`), Refine Details LoRA 1.0, `edge-tts`/`soundfile`.
- [x] **Cell 2 (`ltx/ltx2_5_msr.py`):**
  - MSR V2 (5 Act động → 4 slot + Background + **AVref `audio_ref1`/`audio_ref2`**).
  - Distilled int8 cố định 8 bước (`CFG = 1.0`), công thức frame chuẩn `8k + 1`.
  - Quy trình 2 bước **Nháp Stage 1 (`SaveLatent`) → Duyệt shot → Stage 2 Refine (`LoadLatent` + x2 Upscale + áp lại cùng bộ ref)** + chế độ Full 2-Stage.
  - Dispatch đủ 3 chế độ (MSR V2, Cinema Two-Stage, Ingredients IC-LoRA) và tương thích Gradio 6.0+.
- [x] **Pipeline A2V (`ltx/download_a2v.py`, `ltx/ltx2_5_a2v.py`):** Audio-to-Video Two-Stage Distilled (Audio Latent Freezing + Lossless Audio Muxing).
- [x] **Cell 3 (`ltx/rife_postprocess.py`):** Standalone RIFE v4.26 + Cloudflared tunnel + remux `-c:a copy` + Gradio 6.0+.
- [x] **Notebook Colab All-in-One:** `ltx/LTX_2_5_MSR_V2_Colab.ipynb` (Cell 1 + Cell 2 + Cell 3 đóng gói trong 1 file duy nhất).

### B. Module MiniMax H3 (`minimax/` — Luồng phụ)
- [x] **Cell 1 (`minimax/download.py`):** Hỗ trợ chọn `pruned_int8_convrot` (21GB) và **`pruned_w6a8` (16GB, ComfyUI ≥ 0.38.0)**, Video VAE `int8_convrot`, Qwen3-VL 32B (`int8`/`fp4 AWQ`), Turbo LoRAs; bỏ cài mặc định SageAttention để tránh méo cuối clip với `int8_convrot`.
- [x] **Cell 2 (`minimax/minimax.py`):**
  - Sửa chuẩn lưới frame **`17k + 5`** khớp `workflow/minimax/workflow.json`.
  - Hỗ trợ R2V/MSR (`ref2va`), I2V FLF (`fl2va`), Auto-Chain.
  - Preset nhanh Draft `0.4MP` (864×480) / Final R2V `0.98MP` (1344×768, tắt Turbo 20–25 steps).
  - Hỗ trợ khung prompt 6 phần chuẩn (`<d>...</d>`) + tích hợp **H3-Context-IR API** (`POST /v2/h3_context_ir`).
  - Sửa bug double FFmpeg post-process & socket health-check fallback; thêm thông báo License `"Powered by MiniMax H3"`.
- [x] **Cell 3 (`minimax/rife_postprocess.py`):** Standalone RIFE v4.26 (port `7861`, 2×/4×, slow-mo, bảo toàn audio `-c:a copy`).
- [x] **Notebooks Colab:** `minimax/MiniMax_H3_MSR_I2V_Colab.ipynb` (All-in-One Cell 1 + Cell 2 + Cell 3 bản nâng cấp đầy đủ), `MiniMax_H3_MSR_Colab.ipynb` (legacy).

### C. Kịch bản, Benchmark & Tài liệu
- [x] Kho kịch bản & ảnh tham chiếu trong `scripts/` (`01`–`04`, `cuu_menh_chien_vuong_eldoria`, `how_loneliness_hurts_your_body`, `minimax_h3`, `msr_midnight_snack_heist`, `phim_HD`, `psychology`, `ke_gac_den_vinh_cuu_alexandria.md`, `huong_dan_tao_video_doodle_anh_tinh.md`).
- [x] Bộ A/B Benchmark 3 shot chuẩn hóa: [scripts/ab_benchmark_ltx_vs_minimax.md](../scripts/ab_benchmark_ltx_vs_minimax.md).
- [x] Đồng bộ toàn bộ `.clinerules`, `README.md`, `CONTRIBUTING.md`, `memory-bank/`.

---

## 2. Kế hoạch phát triển tiếp theo (Future Roadmap)
- [ ] **Hoàn thiện bảng Scorecard A/B thực tế** trên 3 shot giữa LTX-2.5 MSR V2 và MiniMax H3 R2V.
- [ ] **Refactored Thin Colab Notebooks:** Chuyển các file `.ipynb` sang chỉ gọi `%run` các script `.py` để không phải duy trì code trùng lặp.
- [ ] **Direct Export to Cloud Drive:** Tự động sao lưu latent Stage 1 và video Master sang Google Drive khi chạy trên Colab.
