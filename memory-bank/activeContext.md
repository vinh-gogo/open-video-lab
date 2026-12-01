# Active Context — Open Video Lab: LTX-2.5 (MSR V2) & MiniMax H3

> Trạng thái hiện tại của dự án, các thay đổi vừa hoàn thiện và bước tiếp theo.

## 1. Trọng tâm hiện tại (Current Focus)
- **Chiến lược 2 luồng sản xuất:** Giữ **LTX-2.5 Distilled int8 + Licon MSR V2** làm luồng chính (tốc độ cao, 8 bước cố định, CFG 1.0, quy trình Draft Stage 1 → Refine Stage 2) và dùng **MiniMax H3 (`ref2va`)** làm luồng phụ cho các shot hero cần tương tác phức tạp / audio stereo 1-pass.
- Đã hoàn tất nâng cấp đồng bộ cả `ltx/` và `minimax/` theo bộ tài liệu chính thức của ComfyUI, Lightricks, LiconStudio và MiniMax H3, đồng thời xây dựng bộ **A/B Benchmark 3 shot** để kiểm nghiệm thực tế.

## 2. Các thay đổi gần nhất (Recent Changes)
- **Nâng cấp LTX-2.5 lên MSR V2 + AVref & quy trình 2 bước Draft → Refine:**
  - [ltx/download.py](../ltx/download.py): Chuyển mặc định sang `LTX-2.5-Licon-MSR-V2.safetensors`, bổ sung `soundfile` & `edge-tts`, giữ tắt Prompt Enhancer (~5GB), sửa lỗi typo `os.path.exists(_clip_dir, _fname)`.
  - [ltx/ltx2_5_msr.py](../ltx/ltx2_5_msr.py):
    - Nâng lên **Licon MSR V2** + hỗ trợ **AVref (`audio_ref1`, `audio_ref2`)** qua introspection `/object_info/ComfyUILTX25MSRMultiReferenceGuide`.
    - Chuẩn hóa Distilled int8: mặc định `CFG = 1.0`, sửa công thức frame về `1 + floor(a*b/8)*8` (`8k+1`), `reference_frames` chọn `25`/`33`, tắt mặc định `use_quality_wrap` & `auto_speech_tts` (chỉ trích xuất TTS khi có khối `Speech:`/`[00:00-00:04]` rõ ràng).
    - Bổ sung quy trình **Nháp Stage 1 (`SaveLatent`) → Duyệt shot → Stage 2 Refine (`LoadLatent` + Upscaler x2 + áp lại cùng bộ ref)**.
    - Sửa routing `mode_select` cho cả 3 chế độ (MSR V2, Cinema Two-Stage, Ingredients IC-LoRA) và chuẩn hóa Gradio 6.0+ (`theme/css/js` chỉ trong `.launch()`).
  - [ltx/ltx2_5_a2v.py](../ltx/ltx2_5_a2v.py) & [ltx/rife_postprocess.py](../ltx/rife_postprocess.py): Chuẩn hóa Gradio 6.0+, thêm `fuser -k 8188/tcp` & `expandable_segments:True`, và ưu tiên remux audio `-c:a copy`.
- **Nâng cấp MiniMax H3 theo chuẩn ComfyUI Native R2V:**
  - [minimax/download.py](../minimax/download.py): Bổ sung tùy chọn checkpoint **`pruned_w6a8` (16GB, ComfyUI ≥ 0.38.0)** song song `pruned_int8_convrot` (21GB), auto `git pull` ComfyUI, và **bỏ cài tự động SageAttention** (tránh méo cuối clip với `int8_convrot`).
  - [minimax/minimax.py](../minimax/minimax.py):
    - Sửa bug lưới frame từ `4n+1` sang đúng chuẩn **`17k + 5`**.
    - Thêm Preset nhanh (**Draft `0.4MP` 864×480** vs **Final R2V/Speech `0.98MP` 1344×768, tắt Turbo 20–25 bước**), chọn checkpoint `int8_convrot`/`w6a8`, sửa lỗi double FFmpeg post-process và unreachable socket fallback.
    - Hỗ trợ `split_prompts` thông minh cho cấu trúc R2V 6 phần (`<d>...</d>`), nút chèn khung 6 phần, nút gọi **MiniMax H3-Context-IR API** (`POST /v2/h3_context_ir`), và hiển thị thông báo điều khoản license `"Powered by MiniMax H3"`.
  - [minimax/rife_postprocess.py](../minimax/rife_postprocess.py): Bổ sung kiểm tra & remux bảo toàn audio gốc `-c:a copy` + `if __name__ == "__main__":`.
- **Tạo bộ A/B Benchmark 3 Shot:** [scripts/ab_benchmark_ltx_vs_minimax.md](../scripts/ab_benchmark_ltx_vs_minimax.md) dùng ảnh ref sẵn có trong `scripts/psychology/` và `scripts/cuu_menh_chien_vuong_eldoria/`.
- **Đóng gói 2 Notebook Google Colab độc lập (1 file duy nhất / pipeline):**
  - [ltx/LTX_2_5_MSR_V2_Colab.ipynb](../ltx/LTX_2_5_MSR_V2_Colab.ipynb): Gộp đầy đủ Cell 1 (`ltx/download.py` + form `#@param`), Cell 2 (`ltx/ltx2_5_msr.py`), Cell 3 (`ltx/rife_postprocess.py`).
  - [minimax/MiniMax_H3_MSR_I2V_Colab.ipynb](../minimax/MiniMax_H3_MSR_I2V_Colab.ipynb): Cập nhật đồng bộ 100% với Cell 1 (`minimax/download.py` + form chọn `int8`/`w6a8`, `fp4`/`int8`, `DOWNLOAD_I2V_CHECKPOINT`), Cell 2 (`minimax/minimax.py`), Cell 3 (`minimax/rife_postprocess.py`).

## 3. Kế hoạch tiếp theo (Immediate Next Steps)
1. **Chạy thực tế bộ A/B Benchmark 3 shot** trên GPU (Colab L4/A100 hoặc local) bằng [ab_benchmark_ltx_vs_minimax.md](../scripts/ab_benchmark_ltx_vs_minimax.md) và điền số đo vào bảng Scorecard.
2. **Kiểm chứng `ComfyUI-LTX2.5-MSR` v1.2+ AVref** với file giọng mẫu thực tế (3–5s có nhẹ room tone) trên Shot 2.
