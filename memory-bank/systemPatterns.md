# System Patterns — Open Video Lab: LTX-2.5 (MSR V2) & MiniMax H3

> Kiến trúc hệ thống, luồng dữ liệu hai bước (Draft → Refine) và các quy tắc thiết kế cốt lõi.

## 1. Kiến trúc tổng thể (Architecture Overview)

```mermaid
flowchart TD
    subgraph UI ["Gradio WebUI Layer (gradio >= 6.0)"]
        UI_LTX["LTX-2.5 MSR V2 Studio (Primary)"]
        UI_A2V["LTX-2.5 A2V Studio"]
        UI_MM["MiniMax H3 R2V / I2V Studio (Secondary)"]
        UI_RIFE["RIFE v4.26 Post-Processor"]
    end

    subgraph LTX_Flow ["LTX-2.5 Draft-to-Refine Pattern"]
        S1["Stage 1 Draft (8 steps, CFG 1.0, 1/2 res)"]
        SaveLat["SaveLatent (video + audio .latent + JSON manifest)"]
        Approve["User Review & Shot Selection"]
        S2["Stage 2 Refine (LoadLatent -> Upscaler x2 -> Re-apply MSR V2 Refs -> Refine 4 steps)"]
    end

    subgraph MM_Flow ["MiniMax H3 Native R2V Pattern"]
        CtxIR["Optional H3-Context-IR API (/v2/h3_context_ir)"]
        Grid17["17k+5 Frame Grid & 6-Section <d> Prompt"]
        R2V["MiniMaxH3ReferenceToVideo (pruned_int8_convrot / w6a8, Default Attention)"]
    end

    subgraph Backend ["ComfyUI Backend (Port 8188)"]
        REST["REST Queue API (/prompt, /history, /object_info)"]
    end

    UI_LTX --> S1 --> SaveLat --> Approve --> S2
    S1 --> REST
    S2 --> REST
    UI_A2V --> REST
    UI_MM --> CtxIR --> Grid17 --> R2V --> REST
    UI_RIFE -.->|"Standalone FFmpeg -c:a copy"| UI_RIFE
```

## 2. Các mẫu thiết kế chính (Key Patterns)

### A. Cell Isolation & Modular Execution
- **Cell 1 (`download.py` / `download_a2v.py`):** Cài ComfyUI, custom nodes, đồng bộ symlink và tải model weights.
- **Cell 2 (`ltx2_5_msr.py` / `ltx2_5_a2v.py` / `minimax.py`):** Quản lý ComfyUI background server (port `8188`, `expandable_segments:True`) và khởi chạy Gradio 6.0+ UI.
- **Cell 3 (`ltx/rife_postprocess.py` / `minimax/rife_postprocess.py`):** 100% độc lập, không cần ComfyUI chạy, bảo toàn audio gốc bằng `-c:a copy`.

### B. Stage 1 Draft → Stage 2 Refine với Latent Serialization (LTX-2.5 MSR V2)
- Thay vì render lại Stage 1 khi người dùng duyệt xong shot nháp, Stage 1 xuất video preview kèm 2 file `.latent` (`S1_crop_guides[2]` và `S1_sep_av[1]`) vào `output/msr_drafts/` cùng JSON manifest lưu nguyên vẹn bộ ảnh ref (`pic1..pic4`, `background`), `audio_ref1/2`, seed và prompt.
- Khi bấm **Refine các Shot đã duyệt (Stage 2)**, hệ thống copy `.latent` sang `ComfyUI/input/`, nạp bằng `LoadLatent`, nâng phân giải qua `LTXVLatentUpsampler`, **áp lại `ComfyUILTX25MSRMultiReferenceGuide` với cùng bộ ref**, gắn tùy chọn Refine Details IC-LoRA, chạy 4 bước refine (`CFG = 1.0`) rồi giải mã `VAEDecodeTiled`.

### C. Runtime Schema Introspection (`/object_info`)
- `ltx2_5_msr.py` truy vấn `/object_info/ComfyUILTX25MSRMultiReferenceGuide`, `/object_info/ComfyUILTX25MSRICLoRALoader` và `/object_info/CLIPLoader` để tự khớp tên LoRA/CLIP và tự nhận diện các cổng AVref mới (`audio_ref1`, `audio_ref2`) trên `ComfyUI-LTX2.5-MSR` v1.2+ mà không gây lỗi validation trên phiên bản cũ.

### D. Native Prompting Alignment (Không dùng Prompt Enhancer trên LTX; Hỗ trợ 6 phần & Context-IR trên H3)
- **LTX-2.5 MSR V2:** Prompt 1 đoạn văn liền mạch thì hiện tại (không tag phẩy), nhãn mô tả slot ref ngắn gọn, lặp chủ ngữ ở từng mệnh đề hành động để tránh sinh bản sao (twin/clone); tắt `use_quality_wrap` và `auto_speech_tts` mặc định.
- **MiniMax H3 R2V:** `split_prompts()` tự nhận diện prompt cấu trúc 6 phần (`subject_definitions:`, `retention_analysis:`, `shot_descriptions:` với `[0s-Xs]` và `<d>...</d>`, `overall_soundscape:`, `non_diegetic_music:`) để không cắt nhầm giữa các phần bằng `\n\n` (chỉ tách nhiều cảnh khi có dòng `---` hoặc khối `subject_definitions:` mới). Tùy chọn gọi API `POST https://api.minimax.io/v2/h3_context_ir` để làm giàu prompt mà không tạo video trên cloud.
