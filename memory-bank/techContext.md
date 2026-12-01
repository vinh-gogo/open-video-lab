# Tech Context — Open Video Lab: LTX-2.5 (MSR V2) & MiniMax H3

> Công nghệ sử dụng, cấu hình môi trường, thư viện phụ thuộc và ràng buộc kỹ thuật chính thức.

## 1. Công nghệ & Nền tảng cốt lõi
- **Ngôn ngữ:** Python 3.10+
- **Framework & Giao diện:** `gradio >= 6.0`, `opencv-python`, `torch` & `torchvision`, `soundfile`, `edge-tts` (tùy chọn voiceover tiếng Việt)
- **Engine Backend:** [ComfyUI](https://github.com/comfyanonymous/ComfyUI) trên port `8188` (REST Queue API)
  - Yêu cầu **ComfyUI ≥ 0.36.0** cho MiniMax H3 Video VAE `int8_convrot`.
  - Yêu cầu **ComfyUI ≥ 0.38.0** cho checkpoint MiniMax H3 `pruned_w6a8` (16GB).

### A. Lightricks LTX-2.5 (Luồng chính — Distilled int8 + MSR V2)
- **UNet:** `ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors` (lịch cố định **8 bước, `CFG = 1.0`**)
- **Text Encoder:** Gemma 4 12B with Proj — `gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors` (~12GB, mặc định nhẹ VRAM) hoặc `bf16` (~24GB). **Tắt Prompt Enhancer** (`gemma4_e2b_it` ~5GB) để tiết kiệm VRAM & 1–2 phút/shot.
- **VAEs:** `ltx-2.5-video-vae-bf16.safetensors` & `ltx-2.5-audio-vae-bf16.safetensors`
- **Stage 2 Upscaler & Refiner:** `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` + `ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors`
- **Character & Voice Reference:** **Licon MSR V2** (`LTX-2.5-Licon-MSR-V2.safetensors`, ~2.22GB) + custom node `ComfyUI-LTX2.5-MSR` v1.2+ (`pic1..pic4`, `background`, `audio_ref1`, `audio_ref2`, `reference_frames`: `25` hoặc `33`).
- **Ràng buộc kích thước & frame:** Width/Height chia hết cho **`32`**; số frame theo công thức **`8k + 1`** (`1 + floor(fps * duration / 8) * 8`).

### B. MiniMax H3 (Luồng phụ — Local R2V / I2V)
- **Diffusion Checkpoints (`ref2va` cho R2V/MSR, `fl2va` cho I2V/FLF):**
  - `pruned_int8_convrot` (**21GB**, mặc định)
  - `pruned_w6a8` (**16GB**, nhỏ nhất, cần ComfyUI ≥ 0.38.0)
- **Text Encoder:** Qwen3-VL 32B — `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (~16GB cho GPU ≤24GB) hoặc `int8_convrot` (~27GB cho GPU ≥40GB).
- **VAEs:** Video VAE `minimax_h3_video_vae_int8_convrot.safetensors` (~2× nhanh hơn fp16) + Audio VAE `minimax_h3_audio_vae_fp32.safetensors`.
- **Steps & Turbo LoRA:** Mặc định **20–25 bước (Tắt Turbo)** khi cần khóa nhân vật R2V hoặc có giọng nói (giọng nói cần **≥ 12 bước**; Turbo 4-step R2V làm yếu tham chiếu). Chỉ bật Turbo 8-step/4-step để chạy nháp.
- **Độ phân giải & Lưới frame:** Bản mở nhắm ~1MP — Draft **`0.4MP` (`864×480`)**, Final **`0.98MP` (`1344×768`)** (vượt `768×1344` chỉ chậm hơn, không thêm chi tiết). Số frame bắt buộc theo lưới **`17k + 5`** (`max(5, round(dur*24)) + (5 - (max(5, round(dur*24)) % 17)) % 17`).
- **Attention:** Dùng **attention mặc định của ComfyUI**. Không dùng SageAttention với `int8_convrot` vì có thể gây méo ở cuối clip.
- **Context-IR API:** `POST https://api.minimax.io/v2/h3_context_ir` + poll `GET https://api.minimax.io/v2/query/video_generation/{task_id}` để lấy prompt đã làm giàu (`content.prompt`) mà không tạo video cloud.

### C. RIFE Post-Processor & Media
- Practical-RIFE v4.26 (`flownet.pkl`) + `ffmpeg` / `ffprobe` (remux audio gốc bằng `-c:a copy`, fallback AAC 192k chỉ khi codec không tương thích MP4).

## 2. Môi trường triển khai & Ràng buộc
- **Colab / Linux / Windows WSL2:** GPU tối thiểu 16GB VRAM (T4/RTX), khuyến nghị L4 24GB hoặc A100 40/80GB.
- **VRAM Allocation:** `PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"`.
- **Port Conflict:** Kiểm tra `/system_stats` + socket fallback trên port `8188`; dọn bằng `fuser -k 8188/tcp` trước khi khởi động lại.
- **Gradio 6.0+:** Chỉ truyền `theme`, `css`, `js` vào `.launch()`, không truyền vào `gr.Blocks()`.
- **MiniMax H3 License:** Miễn phí thương mại ngoài Mỹ, EU, Anh, Hàn Quốc và doanh thu < 20 triệu USD/năm (quy tắc lãnh thổ áp dụng cả nơi sử dụng output); bắt buộc ghi `"Powered by MiniMax H3"`.
