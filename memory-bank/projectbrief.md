# Project Brief — Open Video Lab: LTX-2.5 (MSR V2) & MiniMax H3

> Tổng quan cốt lõi, mục tiêu và phạm vi của hệ thống AI Video Studio.

## 1. Giới thiệu dự án
Hệ thống **Open Video Lab (AI Video Studio)** tích hợp hai mô hình sinh video đa phương thức qua **ComfyUI Backend** và **Gradio WebUI (6.0+)**:
- **Luồng chính — Lightricks LTX-2.5 (22B Distilled int8 + Licon MSR V2):** Chạy lịch cố định 8 bước (`CFG = 1.0`), tắt Prompt Enhancer để tối ưu VRAM/tốc độ, nháp nhanh bằng Stage 1 (lưu latent), duyệt shot rồi chạy Stage 2 (Latent Spatial Upscaler x2 + áp lại MSR V2 guide với cùng bộ ref + Refine Details IC-LoRA). Hỗ trợ thêm AVref (`audio_ref1`/`audio_ref2`) và pipeline Audio-to-Video (A2V).
- **Luồng phụ — MiniMax H3 (33B Omni-Modal `ref2va` / `fl2va`):** Tạo đồng thời video ~1MP (`0.4MP` draft / `0.98MP` final) và âm thanh stereo tự nhiên trong một pass duy nhất, hỗ trợ tối đa 4 ảnh tham chiếu (`<Picture 1>`–`<Picture 4>`), `pruned_int8_convrot` (21GB) / `pruned_w6a8` (16GB), và làm giàu prompt qua MiniMax H3-Context-IR API.

## 2. Mục tiêu cốt lõi (Core Objectives)
- **Kiểm soát tính nhất quán nhân vật (Character Consistency):** Khóa diện mạo nhân vật và bối cảnh xuyên suốt phân cảnh bằng **Licon MSR V2** (LTX-2.5) và **Ref2VA / R2V** (MiniMax H3).
- **Tối ưu tốc độ & chi phí GPU (Draft-to-Refine & Low VRAM):** Tách nháp Stage 1 và Stage 2 Refine trên LTX-2.5 (không chạy lại Stage 1 cho shot đã duyệt); dùng `int8_convrot` / `w6a8` / `fp4 AWQ` và VAE `int8_convrot` trên Colab/local GPU (16GB–80GB).
- **Chuẩn hóa Prompt theo từng mô hình & A/B Benchmark:** So sánh thực tế trên cùng bộ ảnh ref bằng đúng ngữ pháp bản địa (prose 6 yếu tố cho LTX-2.5 MSR V2; cấu trúc 6 phần + `<d>...</d>` cho MiniMax H3 R2V).
- **Hậu xử lý mượt mà & bảo toàn âm thanh:** Nâng 24fps lên 48/60/96fps qua RIFE v4.26 độc lập và remux âm thanh gốc bằng `-c:a copy`.

## 3. Các thành phần chính (Key Deliverables)
1. **Module LTX-2.5 (`ltx/`):**
   - `download.py`: Cài ComfyUI, custom nodes (`ComfyUI-LTXVideo`, `ComfyUI-LTX2.5-MSR`, `PromptRelay`, `KJNodes`, `VHS`...), tải Distilled int8, Gemma 4 12B (INT8/BF16, không tải Prompt Enhancer ~5GB), VAEs, Spatial Upscaler x2, **Licon MSR V2**, Refine Details LoRA 1.0.
   - `ltx2_5_msr.py`: Studio Gradio 6.0+ cho MSR V2 (+ AVref `audio_ref1`/`audio_ref2`), Cinema Two-Stage, Ingredients IC-LoRA, hỗ trợ quy trình **Stage 1 Draft (SaveLatent) → Duyệt shot → Stage 2 Refine (LoadLatent + cùng bộ ref)**.
   - `download_a2v.py` & `ltx2_5_a2v.py`: Pipeline Audio-to-Video Two-Stage Distilled (Audio Latent Freezing + Lossless Audio Muxing).
   - `rife_postprocess.py`: Standalone RIFE v4.26 + Cloudflared tunnel + `-c:a copy`.
2. **Module MiniMax H3 (`minimax/`):**
   - `download.py`: Tải ComfyUI (auto `git pull`), `pruned_int8_convrot` (21GB) / `pruned_w6a8` (16GB), Video VAE `int8_convrot` & `fp16`, Audio VAE `fp32`, Qwen3-VL 32B (`int8`/`fp4 AWQ`), Turbo LoRAs; bỏ cài mặc định SageAttention để tránh méo cuối clip với `int8_convrot`.
   - `minimax.py`: Studio Gradio 6.0+ chuẩn lưới frame `17k+5`, Preset Draft `0.4MP` / Final R2V `0.98MP` (`20–25` steps, tắt Turbo), hỗ trợ khung prompt 6 phần (`<d>...</d>`) và H3-Context-IR API (`/v2/h3_context_ir`).
   - `rife_postprocess.py`: Standalone RIFE v4.26 (port `7861`, slow-mo + audio integrity remux).
   - Notebooks Colab: `MiniMax_H3_MSR_Colab.ipynb`, `MiniMax_H3_MSR_I2V_Colab.ipynb`.
3. **Workflow ComfyUI (`workflow/`):** 15 JSON mẫu LTX-2.5 (`workflow/ltx/`) và `workflow/minimax/workflow.json`.
4. **Kịch bản, Dataset & Benchmark (`scripts/`):** Kho kịch bản phim tài liệu, anime, tâm lý học, hài hước kèm ảnh tham chiếu + bộ benchmark đối chiếu [ab_benchmark_ltx_vs_minimax.md](../scripts/ab_benchmark_ltx_vs_minimax.md).
