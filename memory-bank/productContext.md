# Product Context — AI Video Studio: LTX-2.5 & MiniMax H3

> Bối cảnh sản phẩm, vấn đề cần giải quyết, đối tượng người dùng và trải nghiệm tương tác.

## 1. Vấn đề thực tế (Problem Statement)
- **Thiếu tính nhất quán giữa các cảnh quay:** Trong các công cụ tạo video AI truyền thống, việc giữ nguyên khuôn mặt, trang phục, hoặc kiểu dáng nhân vật qua từng đoạn cắt (shot) rất khó khăn. Mỗi prompt sinh ra một nhân vật hoàn toàn khác.
- **Tạo âm thanh rời rạc, lệch pha:** Hầu hết mô hình AI video chỉ sinh hình ảnh câm. Người sáng tạo phải dùng các công cụ TTS và sound effect riêng rồi ghép nối thủ công, dẫn tới khẩu hình không khớp và âm thanh môi trường thiếu tự nhiên.
- **Tiêu tốn tài nguyên và thời gian render lâu:** Các mô hình diffusion video cỡ lớn (22B+) đòi hỏi phần cứng cực mạnh và mất hàng chục phút cho vài giây video nếu không được tối ưu hóa VRAM và số bước lấy mẫu (sampling steps).
- **Phức tạp khi sử dụng ComfyUI:** Giao diện node ComfyUI tuy mạnh mẽ nhưng phức tạp, khó tiếp cận với người sáng tạo nội dung không chuyên về kỹ thuật.

## 2. Giải pháp của hệ thống (Solution)
- **Đường chính — LTX-2.5 Distilled `int8` + Licon MSR V2 (+ AVref):**
  - Khóa từ 1 đến 4 ảnh tham chiếu (`pic1`..`pic4`, `background`) kèm tùy chọn tham chiếu giọng nói (`audio_ref1`, `audio_ref2`) để giữ nhất quán ngoại hình và chất giọng xuyên suốt cảnh quay.
  - Lịch cố định 8 bước (`CFG = 1.0`), tắt Prompt Enhancer (~5GB / +1–2 phút), tốc độ điều khiển qua độ phân giải và số frame (`8k + 1`).
  - Quy trình **2 giai đoạn (Draft → Refine)**: nháp nhanh bằng Stage 1 (lưu latent), chọn các shot đạt yêu cầu rồi chạy Stage 2 (upscale latent 2x, áp lại guide với cùng bộ ref rồi refine 4 bước).
- **Đường phụ — MiniMax H3 (33B Audio-Visual chạy local):**
  - Dùng checkpoint pruned `pruned_int8_convrot` (21GB mặc định) hoặc `pruned_w6a8` (16GB, ComfyUI `>= 0.38.0`), chế độ `ref2va` (R2V) cho khóa nhân vật.
  - Khung độ phân giải thực tế: nháp **0.4MP (`864×480`)**, final **0.98MP (`1344×768`)** (vượt quá không tăng chi tiết).
  - Bật mặc định **20–25 bước (tắt Turbo)** khi cần khớp nhân vật và thoại (`>= 12` bước cho giọng nói); Video VAE `int8_convrot` tăng tốc giải mã ~2×; dùng **Default Attention** (không bật SageAttention với `int8_convrot` để tránh méo cuối clip).
  - Hỗ trợ mẫu prompt 6 phần chính thức (kèm thẻ thoại `<d>...</d>`) và gọi **H3-Context-IR API** để làm giàu prompt mà không tạo video.
  - Tuân thủ điều khoản bản quyền MiniMax H3: ghi `"Powered by MiniMax H3"`, miễn phí thương mại ngoài Mỹ/EU/Anh/Hàn và doanh thu < 20 triệu USD/năm (áp dụng cả nơi dùng output).
- **Bộ A/B Benchmark:** So sánh trực tiếp cùng 3 shot mẫu giữa LTX-2.5 MSR V2 và MiniMax H3 R2V để chọn pipeline tốt nhất theo kết quả thực tế.
- **Giao diện Gradio WebUI hiện đại (Gradio 6.0+):** Ẩn độ phức tạp của ComfyUI backend, tách biệt 3 Cell (Tải model → Chạy Studio → RIFE 48fps/96fps) kèm bảo toàn âm thanh (`-c:a copy`).

## 3. Đối tượng sử dụng (User Personas)
- **Content Creators / YouTubers / TikTokers:** Cần sản xuất video ngắn, phim tài liệu, hoặc video hoạt hình với nhân vật cố định.
- **Storytellers & Biên kịch:** Cần chuyển đổi kịch bản chữ (scripts) thành các đoạn phim mẫu (pre-visualization).
- **AI Researchers & Prompt Engineers:** Thử nghiệm các kỹ thuật prompting điện ảnh, MSR và tối ưu hóa diffusion pipeline.
