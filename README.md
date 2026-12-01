# 🎬 Open Video Lab — AI Video Studio: LTX-2.5 (MSR V2) & MiniMax H3

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-Integration-orange.svg)](https://github.com/comfyanonymous/ComfyUI)
[![Gradio](https://img.shields.io/badge/Gradio-UI%206.0%2B-orange?logo=gradio)](https://gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![HuggingFace LTX-2.5](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-LTX--2.5-ffcc00)](https://huggingface.co/Lightricks/LTX-2.5)
[![HuggingFace Licon MSR V2](https://img.shields.io/badge/%F0%9F%A4%97%20Licon-MSR%20V2-9c27b0)](https://huggingface.co/LiconStudio/LTX-2.5-Multiple-Subject-Reference)
[![HuggingFace MiniMax-H3](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-MiniMax--H3-blue)](https://huggingface.co/Comfy-Org/MiniMax-H3)

Hệ thống AI Video Studio chạy trên **ComfyUI Backend** kết hợp giao diện **Gradio WebUI (Gradio 6.0+)**, hỗ trợ hai đường sản xuất video có khóa nhân vật **Multi-Subject Reference**:
- **Luồng chính:** **Lightricks LTX-2.5 (22B Distilled int8) + Licon MSR V2 (+ AVref)** — nhanh (8 bước cố định, CFG 1.0), quy trình 2 bước *Nháp Stage 1 → Duyệt shot → Refine Stage 2*.
- **Luồng phụ:** **MiniMax H3 (33B Omni-Modal `ref2va` / `fl2va`)** — sinh đồng thời video ~1MP và âm thanh stereo tự nhiên trong 1 pass.

---

## 🌟 Điểm nổi bật & Kiến trúc 2 Luồng

### 1. ⚡ Lightricks LTX-2.5 Studio (`ltx/`) — Luồng Chính ⭐
- **Distilled int8 + Licon MSR V2 (`LTX-2.5-Licon-MSR-V2.safetensors`):**
  - Chạy lịch cố định **8 bước, `CFG = 1.0`**; **tắt Prompt Enhancer** (~5GB) để tiết kiệm VRAM và tránh mất thêm 1–2 phút mỗi shot. Tốc độ tinh chỉnh qua độ phân giải và số frame (`8k + 1`).
  - Hỗ trợ tới **5 Act nhân vật động** (tự động map tối đa 4 slot/cảnh + 1 Background) và **AVref (`audio_ref1`, `audio_ref2`)** ghép trực tiếp với `Pic 1`, `Pic 2` để khóa giọng nói.
- **Quy trình 2 bước Nháp → Refine (`ltx/ltx2_5_msr.py`):**
  1. **Nháp Stage 1:** Render nhanh ở ½ độ phân giải và tự động lưu `.latent` (video + audio) kèm manifest cấu hình.
  2. **Stage 2 Refine:** Chỉ tick chọn các shot đã duyệt → `LoadLatent` → **Spatial Upscaler x2** → áp lại **MSR V2 Guide với đúng bộ ref** → refine 4 bước (+ tùy chọn **Refine Details IC-LoRA 1.0**).
- **Audio-to-Video (`ltx/download_a2v.py`, `ltx/ltx2_5_a2v.py`):** Đóng băng audio latent (`noise_mask = 0`) + mux lossless âm thanh gốc, hỗ trợ Start Frame I2V.
- **RIFE Post-Processor (`ltx/rife_postprocess.py`):** Nâng 24fps → 48/60/96fps với RIFE v4.26, live progress + Cloudflared tunnel, giữ âm thanh gốc `-c:a copy`.

### 2. 🎬 MiniMax H3 Studio (`minimax/`) — Luồng Phụ
- **Checkpoint tối ưu cho Local / Colab (`minimax/download.py`, `minimax/minimax.py`):**
  - `pruned_int8_convrot` (**21GB**, mặc định) và `pruned_w6a8` (**16GB**, nhỏ nhất — yêu cầu **ComfyUI ≥ 0.38.0**).
  - Hỗ trợ cả **R2V / MSR (`ref2va`)**, **I2V First-Last Frame (`fl2va`)** và **Auto-Chain**.
- **Độ phân giải, Steps & Lưới Frame chuẩn ComfyUI Native:**
  - Lưới frame chuẩn **`17k + 5`** (`5s → 124 frames`, `8s → 192 frames`, `10s → 243 frames` @ 24fps).
  - Bản mở nhắm ~1 megapixel: **Draft `0.4MP` (`864×480`)**, **Final `0.98MP` (`1344×768`)** *(vượt `768×1344` chỉ chậm hơn, không tăng chi tiết)*.
  - Preset tích hợp sẵn: mặc định **Tắt Turbo (`20–25` bước)** cho R2V & thoại (vì Turbo 4-step làm yếu khóa ref và giọng nói cần ≥ 12 bước); chỉ bật Turbo khi chạy nháp nhanh.
- **Tăng tốc an toàn:** Video VAE `int8_convrot` (nhanh ~2×, cần ComfyUI ≥ 0.36.0) và dùng **attention mặc định của ComfyUI** *(KHÔNG cài/bật SageAttention mặc định vì dễ gây méo cuối clip khi đi cùng `int8_convrot`)*.
- **Chuẩn Prompt R2V & H3-Context-IR API:**
  - Nút chèn nhanh **khung 6 phần chính thức** (`subject_definitions`, `summary`, `retention_analysis`, `shot_descriptions` theo `[0s-Xs]` + thẻ thoại `<d>...</d>`, `overall_soundscape`, `non_diegetic_music`).
  - Tích hợp nút gọi **MiniMax H3-Context-IR API** (`POST https://api.minimax.io/v2/h3_context_ir`) để làm giàu prompt mà không tạo video cloud.
- **RIFE Post-Processor (`minimax/rife_postprocess.py`):** Standalone port `7861`, 2×/4× FPS & Slow-motion, bảo toàn audio gốc `-c:a copy`.

### 3. ⚖️ Bộ A/B Benchmark LTX-2.5 vs MiniMax H3 (`scripts/`)
- Xem [scripts/ab_benchmark_ltx_vs_minimax.md](scripts/ab_benchmark_ltx_vs_minimax.md): 3 shot kiểm thử dựng sẵn từ ảnh ref trong repo với 2 bản prompt bản địa riêng cho **LTX MSR V2** và **MiniMax H3 R2V** kèm bảng chấm điểm thực tế.

---

## 🚀 Hướng dẫn khởi chạy

### ☁️ Chạy trực tiếp trên Google Colab (chỉ cần upload **1 file duy nhất** cho mỗi pipeline)
| Pipeline | File duy nhất đưa lên Google Colab | Bao gồm sẵn bên trong |
| :--- | :--- | :--- |
| **LTX-2.5 MSR V2 (Luồng chính ⭐)** | [`ltx/LTX_2_5_MSR_V2_Colab.ipynb`](ltx/LTX_2_5_MSR_V2_Colab.ipynb) | Cell 1 (Cài + tải Distilled int8 & MSR V2) · Cell 2 (Gradio Studio Stage 1 Draft → Stage 2 Refine + AVref) · Cell 3 (RIFE FPS) |
| **MiniMax H3 R2V & I2V (Luồng phụ)** | [`minimax/MiniMax_H3_MSR_I2V_Colab.ipynb`](minimax/MiniMax_H3_MSR_I2V_Colab.ipynb) | Cell 1 (Chọn `int8`/`w6a8`, `fp4`/`int8`, Default Attention) · Cell 2 (Gradio Studio R2V/I2V + 6-section + Context-IR) · Cell 3 (RIFE FPS) |

---

### 🅰️ Khởi chạy LTX-2.5 MSR V2 từ script `.py` (khi clone repo)
Mô hình gốc LTX-2.5 và Refine Details IC-LoRA yêu cầu [Hugging Face Access Token](https://huggingface.co/settings/tokens) (`Read`) và nhấn *Agree* tại [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) + [LTX-2.5-22b-IC-LoRA-Refine-Details](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Refine-Details).

1. **Cell 1 — Cài ComfyUI & Tải Models (Distilled int8 + MSR V2):**
   ```python
   %run ltx/download.py
   ```
2. **Cell 2 — Mở LTX-2.5 MSR V2 Studio (Stage 1 Draft → Stage 2 Refine):**
   ```python
   %run ltx/ltx2_5_msr.py
   ```
3. **Cell 3 (Tùy chọn) — Làm mượt FPS bằng RIFE v4.26:**
   ```python
   %run ltx/rife_postprocess.py
   ```
- *(Chế độ Audio-to-Video riêng biệt)*: chạy `%run ltx/download_a2v.py` rồi `%run ltx/ltx2_5_a2v.py`.

### 🅱️ Khởi chạy MiniMax H3 (Luồng phụ)
Models từ `Comfy-Org/MiniMax-H3` là public (không cần HF token). Để tải bản 16GB `pruned_w6a8`, đặt `MINIMAX_CHECKPOINT_PRECISION = "w6a8"` (hoặc `"both"`) trước khi chạy Cell 1.

1. **Cell 1 — Cài ComfyUI (≥ 0.38.0) & Tải Models:**
   ```python
   %run minimax/download.py
   ```
2. **Cell 2 — Mở MiniMax H3 Studio (R2V / I2V / Context-IR):**
   ```python
   %run minimax/minimax.py
   ```
3. **Cell 3 (Tùy chọn) — Làm mượt video bằng RIFE (port 7861):**
   ```python
   %run minimax/rife_postprocess.py
   ```

---

## 💻 Yêu cầu phần cứng (Hardware Requirements)

| Cấu hình | LTX-2.5 Distilled int8 + MSR V2 | MiniMax H3 (`pruned_int8_convrot` / `pruned_w6a8`) |
| :--- | :--- | :--- |
| **GPU tối thiểu** | NVIDIA T4 16GB *(Gemma INT8 + Low VRAM)* | NVIDIA T4 / RTX 16GB *(`pruned_w6a8` + Qwen3-VL `fp4 AWQ` + Low VRAM)* |
| **GPU khuyến nghị** | **L4 24GB** hoặc **A100 40GB/80GB** | **L4 24GB** (`fp4`) hoặc **A100 40GB/80GB** (`int8`) |
| **Dung lượng ổ đĩa** | ~55GB trống | ~55–70GB trống |
| **ComfyUI tối thiểu** | Bản mới nhất + `ComfyUI-LTX2.5-MSR` v1.2+ | **ComfyUI ≥ 0.36.0** (VAE int8) / **≥ 0.38.0** (`pruned_w6a8`) |

---

## 📚 Tài liệu tham khảo chính thức

- **LTX-2.5 (MSR):**
  1. [ComfyUI: LTX-2.5](https://docs.comfy.org/tutorials/video/ltx/ltx-2-5)
  2. [ComfyUI-LTX2.5-MSR (README, README-AVref, workflow V2)](https://github.com/liconstudio/ComfyUI-LTX2.5-MSR)
  3. [Licon MSR V2 Model Card](https://huggingface.co/LiconStudio/LTX-2.5-Multiple-Subject-Reference)
  4. [Lightricks/LTX-2.5 Model Card](https://huggingface.co/Lightricks/LTX-2.5)
  5. [LTX-2.5 Prompt Guide](https://ltx.io/blog/ltx-2-5-prompt-guide)
- **MiniMax H3:**
  1. [ComfyUI: MiniMax H3 Overview](https://docs.comfy.org/tutorials/video/minimax/minimax-h3)
  2. [ComfyUI Native Workflows (R2V)](https://docs.comfy.org/tutorials/video/minimax/minimax-h3-native.md)
  3. [ComfyUI Prompt Guide](https://docs.comfy.org/tutorials/video/minimax/minimax-h3-prompt-guide.md) & [Official Ref Prompt Guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md)
  4. [MiniMaxAI/MiniMax-H3 Model Card & License Q&A](https://huggingface.co/MiniMaxAI/MiniMax-H3)
  5. [MiniMax API Docs (H3-Context-IR / H3-Max)](https://platform.minimax.io/docs/guides/video-generation)

---

## 📜 Giấy phép & Lưu ý Bản quyền Mô hình

- Mã nguồn dự án phát hành theo giấy phép **[MIT License](LICENSE)**; mọi đóng góp tuân theo **[CONTRIBUTING.md](CONTRIBUTING.md)**.
- **Lightricks LTX-2.5:** Tuân thủ giấy phép của [Lightricks Ltd.](https://huggingface.co/Lightricks/LTX-2.5).
- **MiniMax H3:** Tuân thủ [MiniMax-H3 License](https://huggingface.co/MiniMaxAI/MiniMax-H3) — miễn phí thương mại **ngoài Mỹ, EU, Anh và Hàn Quốc** với doanh thu dưới **20 triệu USD/năm** (quy tắc lãnh thổ áp dụng cho **cả nơi sử dụng output**), và bắt buộc ghi nhận **`"Powered by MiniMax H3"`**.
