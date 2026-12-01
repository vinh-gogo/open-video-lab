# ⚖️ Bộ A/B Benchmark 3 Shot: LTX-2.5 (MSR V2) vs. MiniMax H3 (R2V Local)

> **Mục tiêu:** Chạy song song **3 phân cảnh kiểm thử chuẩn hóa** trên cùng bộ ảnh tham chiếu có sẵn trong repo để đo tốc độ, VRAM, độ khóa nhân vật, khẩu hình thoại và độ ổn định thực tế trước khi chốt phân công **LTX-2.5 MSR V2 (luồng chính)** và **MiniMax H3 R2V (luồng phụ)**.
>
> **Nguyên tắc so sánh công bằng:** Mỗi mô hình được cấp **đúng cú pháp prompt bản địa** theo tài liệu chính thức của riêng nó (không dùng 1 prompt thô ép chạy chung cả hai).

---

## ⚙️ 1. Thiết Lập Tham Số Chuẩn Cho Cuộc Thử Nghiệm

| Tiêu chí | LTX-2.5 MSR V2 (`ltx/ltx2_5_msr.py`) | MiniMax H3 R2V (`minimax/minimax.py`) |
| :--- | :--- | :--- |
| **Checkpoint** | `ltx-2.5-22b-distilled-transformer-comfy-int8-convrot` + `LTX-2.5-Licon-MSR-V2` | `minimax_h3_ref2va_pruned_int8_convrot` (21GB) hoặc `pruned_w6a8` (16GB, ComfyUI ≥0.38.0) |
| **Attention & VAE** | Attention mặc định · Video/Audio VAE bf16 | **Attention mặc định** (KHÔNG dùng SageAttention với `int8_convrot`) · Video VAE `int8_convrot` |
| **Lịch bước & CFG** | Cố định **8 bước**, **`CFG = 1.0`** · **Tắt Prompt Enhancer** | **Nháp:** Turbo 8-step (`0.4MP`) · **Final / Có thoại:** **Tắt Turbo, 20–25 bước** (thoại cần ≥12 bước) |
| **Độ phân giải Nháp → Final** | **Stage 1 Draft** (½ res, lưu latent) → duyệt → **Stage 2 Refine** (`1280×720` / `720×1280`, áp lại cùng bộ ref) | **Draft:** `864×480` / `480×864` (0.4MP) → **Final:** `1344×768` / `768×1344` (0.98MP, không cần vượt mức này) |
| **Lưới số Frame @ 24fps** | `8k + 1` → 5s = **121 frames**, 8s = **193 frames** | `17k + 5` → 5s = **124 frames**, 8s = **192 frames** |
| **Wrapper & Enhancer** | `use_quality_wrap = False`, `auto_speech_tts = False` | Viết chuẩn **6 phần + `<d>...</d>`** (hoặc chạy nút **H3-Context-IR API** để làm giàu trước khi render local) |

---

## 🧪 SHOT 1: Khóa Danh Tính 1 Nhân Vật + Ánh Sáng Lounge + Không Thoại (5 Giây)

- **Mục tiêu kiểm tra:** Độ khóa khuôn mặt 1 chủ thể (`alone` — tránh lỗi sinh nhân vật thừa/clone), chuyển động camera chậm, chất liệu ánh sáng tối, và kiểm tra hiện tượng méo khung hình ở giây cuối.
- **Bộ ảnh tham chiếu có sẵn trong repo:**
  - `Pic 1`: `scripts/psychology/pic1_the_manipulator_3_angles_16x9.jpg`
  - `Background` *(LTX)* / `Pic 2` *(MiniMax)*: `scripts/psychology/background_lounge_9x16.jpg`
- **Khung hình khuyến nghị:** Dọc `9:16` (`720×1280` trên LTX Stage 2 | `480×864` nháp → `768×1344` final trên MiniMax) · Thời lượng: **5 giây**.

### 🅰️ Prompt bản địa cho LTX-2.5 MSR V2
**① Ô Mô tả Slot Ref (`prompt_relay_in` — giữ ngắn gọn theo mẹo Licon MSR V2):**
```text
Image 1: The man from Pic 1.

Background: The dimly lit cocktail lounge from Background.
```

**② Ô Kịch bản chính (`prompt_main_in` — 1 đoạn văn hiện tại, 6 yếu tố, lặp rõ chủ ngữ, không tag phẩy):**
```text
A medium close-up shot on a 50mm cinema lens inside the dimly lit cocktail lounge from Background, where warm amber light glows softly behind glass shelves and reflects across a polished marble table. Image 1 sits alone at the marble table with composed stillness, resting one hand beside a crystal rocks glass. Image 1 slowly lifts his eyes toward the camera, lets a subtle controlled smirk form at the corner of his mouth, and blinks once with calm calculation while Image 1 gently turns the glass a quarter circle on the table. The camera executes a smooth slow dolly-in toward Image 1's face as shallow bokeh deepens around the lounge lights. Quiet cocktail lounge room tone hums softly beneath the subtle clink of ice settling inside the crystal glass and faint distant muted jazz.
```

### 🅱️ Prompt bản địa cho MiniMax H3 R2V (`ref2va` — chuẩn 6 phần)
*(Dán nguyên khối bên dưới vào `mm_prompt`, `minimax.py` tự nhận diện cấu trúc 6 phần và giữ thành 1 cảnh duy nhất)*:
```text
subject_definitions:
<Subject 1> is the impeccably groomed man in <Picture 1>, wearing a tailored charcoal-grey blazer over a black turtleneck, with neatly combed dark hair and sharp facial features.
<Subject 2> is the upscale dimly lit cocktail lounge environment in <Picture 2>, featuring mahogany accents, warm amber backlighting, and polished marble tables.

summary:
A calm, moody single-subject portrait inside <Subject 2> where <Subject 1> sits alone at a marble table, subtly turning a cocktail glass as the camera pushes in slowly.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - exact facial structure, hair, charcoal blazer, and black turtleneck from <Picture 1> are strictly retained.
<Subject 2> (appears in [Shot 1]): fully_preserved - warm amber bar backlighting, haze, and marble surface reflections from <Picture 2> are preserved.

shot_descriptions:
[0s-5s] [Shot 1] Medium close-up shot with a slow, steady dolly-in. <Subject 1> sits completely alone at the polished marble table inside <Subject 2>, resting his hand beside a low crystal glass of amber liquid with ice. <Subject 1> slowly raises his gaze toward the lens, gives a faint calculated smirk, and smoothly rotates the glass a quarter turn across the stone surface while warm amber rim light highlights his cheekbone.

overall_soundscape:
Low, intimate cocktail lounge room tone, a soft single clink of an ice cube settling against crystal glass, and faint distant muffled glassware ambiance.

non_diegetic_music:
A sparse, deep low cello drone sustaining quietly to create subtle psychological suspense.
```

---

## 🧪 SHOT 2: Hai Nhân Vật Tương Tác + Thoại Native & Khẩu Hình (8 Giây)

- **Mục tiêu kiểm tra:** Độ tách bạch 2 nhân vật trong cùng khung hình (không lẫn mặt/áo), đồng bộ khẩu hình & chất lượng lời thoại native (LTX MSR V2 + tùy chọn `audio_ref1` vs MiniMax H3 R2V Full 20–25 steps với `<d>...</d>`).
- **Bộ ảnh tham chiếu có sẵn trong repo:**
  - `Pic 1`: `scripts/psychology/pic1_the_manipulator_3_angles_16x9.jpg`
  - `Pic 2`: `scripts/psychology/pic2_the_target_3_angles_16x9.jpg`
  - `Background` *(LTX)* / `Pic 3` *(MiniMax)*: `scripts/psychology/background_lounge_9x16.jpg`
  - *(Tuỳ chọn AVref trên LTX MSR V2)*: Nạp file giọng mẫu ngắn (3–5s, có nhẹ room tone) của nam vào `audio_ref1` để kiểm thử khóa giọng cho `Pic 1`.
- **Khung hình khuyến nghị:** Dọc `9:16` · Thời lượng: **8 giây** (`193 frames` trên LTX | `192 frames` chuẩn `17k+5` trên MiniMax).

### 🅰️ Prompt bản địa cho LTX-2.5 MSR V2
**① Ô Mô tả Slot Ref (`prompt_relay_in`):**
```text
Image 1: The man from Pic 1.

Image 2: The woman from Pic 2.

Background: The dimly lit cocktail lounge from Background.
```

**② Ô Kịch bản chính (`prompt_main_in`):**
```text
An over-the-shoulder medium two-shot in the warm amber cocktail lounge from Background, framed with Image 1 seated on the left and Image 2 seated across the marble table on the right. Image 1 leans forward slightly, mirrors Image 2's gentle head tilt, and speaks in a smooth low baritone voice, "That emerald blouse looks wonderful on you, even if green can wash out your complexion a little." Image 2 stops smiling as her expression tightens with sudden self-doubt, and Image 2 nervously raises her right hand to touch her gold necklace while looking down at her cup. The camera holds steady for the first four seconds and then smoothly pans slightly right into a closer framing on Image 2's hesitant reaction. Soft lounge room tone, faint fabric rustle as Image 2 shifts, and clear natural spoken voice fill the audio without background music overpowering the dialogue.
```

### 🅱️ Prompt bản địa cho MiniMax H3 R2V (`ref2va` — chuẩn 6 phần + `<d>`)
```text
subject_definitions:
<Subject 1> is the man in <Picture 1>, wearing a charcoal-grey blazer over a black turtleneck.
<Subject 2> is the woman in <Picture 2>, with wavy auburn hair, expressive amber eyes, an emerald green silk blouse, and a delicate gold necklace.
<Subject 3> is the dimly lit urban cocktail lounge in <Picture 3> with amber backlighting and a polished marble table.

summary:
A tense two-person psychological exchange at a lounge table where <Subject 1> delivers a backhanded compliment and <Subject 2> visibly loses confidence.

retention_analysis:
<Subject 1> (appears in [Shot 1], [Shot 2]): fully_preserved - face, dark hair, charcoal blazer, and black turtleneck from <Picture 1> remain consistent.
<Subject 2> (appears in [Shot 1], [Shot 2]): fully_preserved - face, wavy auburn hair, emerald green silk blouse, and gold necklace from <Picture 2> remain consistent.
<Subject 3> (appears in [Shot 1], [Shot 2]): fully_preserved - warm amber backlighting and marble table from <Picture 3> are maintained.

shot_descriptions:
[0s-4s] [Shot 1] Medium two-shot across the marble table inside <Subject 3>, with <Subject 1> on the left and <Subject 2> on the right. <Subject 1> leans in smoothly, tilting his head with a faint condescending smirk, and speaks in a calm velvet baritone voice: <d>That emerald blouse looks wonderful on you, even if green can wash out your complexion a little.</d> Static camera with subtle shallow depth of field.
[4s-8s] [Shot 2] Smooth slow pan right into a medium close-up on <Subject 2>. <Subject 2>'s warm smile freezes into quiet insecurity as <Subject 2> nervously raises her fingers to touch her gold necklace and glances down toward the marble table.

overall_soundscape:
Intimate upscale lounge room tone, clear close-mic vocal acoustics for <Subject 1>'s spoken line, subtle silk fabric rustle and soft nervous exhale from <Subject 2>.

non_diegetic_music:
Minimal moody piano note fading gently underneath the final four seconds without masking the voice.
```

---

## 🧪 SHOT 3: Hành Động Anime Động Vật 4 Chân + Chuyển Cảnh Tại Giây Thứ 4 (8 Giây)

- **Mục tiêu kiểm tra:** Giữ chuẩn cấu trúc giải phẫu động vật 4 chân (không biến thành người thú 2 chân), tốc độ chuyển động nhanh, hiệu ứng lửa/ma pháp, và khả năng xử lý **multi-shot cut** ngay trong 1 clip 8s.
- **Bộ ảnh tham chiếu có sẵn trong repo:**
  - `Pic 1`: `scripts/cuu_menh_chien_vuong_eldoria/pic1_kuro_master_reference_sheet_16x9.jpg`
  - `Pic 2`: `scripts/cuu_menh_chien_vuong_eldoria/pic2_aria_fox_princess_turnaround_16x9.jpg`
- **Khung hình khuyến nghị:** Ngang `16:9` (`1280×720` trên LTX Stage 2 | `864×480` nháp → `1344×768` final trên MiniMax) · Thời lượng: **8 giây**.

### 🅰️ Prompt bản địa cho LTX-2.5 MSR V2
**① Ô Mô tả Slot Ref (`prompt_relay_in`):**
```text
Image 1: The four-legged one-eyed black tomcat Kuro from Pic 1.

Image 2: The four-legged nine-tailed white fox Aria from Pic 2.
```

**② Ô Kịch bản chính (`prompt_main_in` — hỗ trợ multishot tự nhiên theo LTX-2.5 Prompt Guide):**
```text
A dynamic anime action low-angle shot in a burning nocturnal forest clearing lit by drifting orange embers and swirling smoke. Image 2, the four-legged white nine-tailed fox, crouches wounded beside a mossy fallen log while glowing silver foxfire flickers dimly along her tail tips. Image 1, the four-legged one-eyed black cat, bursts out from behind the log at full sprint on all four paws and leaps forward through the drifting sparks with his single amber eye blazing fiercely. At four seconds, a sharp hard cut switches to a sweeping side tracking close-up as Image 1 lands cleanly on all four paws in front of Image 2 to shield her, and Image 2 fans all nine snowy tails wide around both animals in a sudden burst of silver light. Crackling forest flames, rapid paw impacts on damp moss, sharp rushing wind, and rising orchestral war drums build dramatically into a bright magical chime.
```

### 🅱️ Prompt bản địa cho MiniMax H3 R2V (`ref2va` — chuẩn 6 phần)
```text
subject_definitions:
<Subject 1> is the rugged four-legged one-eyed black stray tomcat Kuro in <Picture 1>, strictly a quadruped animal cat with a scarred closed left eye and a bright glowing amber right eye.
<Subject 2> is the pure-white four-legged nine-tailed arctic fox Aria in <Picture 2>, strictly a quadruped animal fox with emerald eyes, a spirit-wood vine collar, and nine fluffy tails tipped with silver fire.

summary:
A fast-paced high-budget anime fantasy rescue in a burning forest clearing where <Subject 1> leaps on four paws to defend <Subject 2>, followed by a dramatic hard cut as <Subject 2> fans her nine tails in silver foxfire.

retention_analysis:
<Subject 1> (appears in [Shot 1], [Shot 2]): fully_preserved - quadruped black cat anatomy, scarred left eye, glowing amber right eye, and notched ears from <Picture 1> are strictly preserved with zero humanoid posture.
<Subject 2> (appears in [Shot 1], [Shot 2]): fully_preserved - quadruped white nine-tailed fox anatomy, emerald eyes, and silver-tipped tails from <Picture 2> are strictly preserved.

shot_descriptions:
[0s-4s] [Shot 1] Low-angle dynamic anime tracking shot inside a smoky, ember-lit nocturnal forest clearing. <Subject 2> crouches exhausted on four paws beside a mossy log as orange flames crackle behind her. <Subject 1> sprints out on all four paws from the shadows and launches in a swift mid-air leap through swirling sparks toward the foreground.
[4s-8s] [Shot 2] Hard cut to a sweeping side-angle medium shot. <Subject 1> lands firmly on all four paws in front of <Subject 2> in a protective stance, while <Subject 2> lifts her head and fans all nine glowing white tails outward, unleashing a bright ring of ethereal silver foxfire that pushes the smoke back.

overall_soundscape:
Intense crackling forest fire, swift rushing wind as <Subject 1> leaps, crisp paw landing on damp forest soil, and a resonant shimmering whoosh of magical silver flame.

non_diegetic_music:
Driving epic anime orchestral strings and pounding taiko war drums swelling to a heroic crescendo at the four-second cut.
```

---

## 📊 2. Bảng Chấm Điểm So Sánh Thực Tế (A/B Scorecard)

Điền số đo thực tế sau khi chạy 3 shot trên cùng phần cứng GPU để chốt tỷ lệ phân công:

| Shot | Mô hình & Cấu hình | Thời gian chạy (s) | VRAM đỉnh (GB) | Khóa nhân vật (1–5) | Chuyển động & Vật lý (1–5) | Thoại / Âm thanh (1–5) | Ổn định cuối clip (1–5) | Ghi chú lỗi (clone, méo cuối clip, sai lip-sync...) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | LTX-2.5 MSR V2 (Stage 1 Draft → Stage 2) | | | | | | | |
| **1** | MiniMax H3 R2V (0.98MP, 20–25 steps, No Turbo) | | | | | | | |
| **2** | LTX-2.5 MSR V2 (Stage 1 Draft → Stage 2 + AVref) | | | | | | | |
| **2** | MiniMax H3 R2V (0.98MP, 20–25 steps, `<d>` speech) | | | | | | | |
| **3** | LTX-2.5 MSR V2 (Stage 1 Draft → Stage 2) | | | | | | | |
| **3** | MiniMax H3 R2V (0.98MP, 20–25 steps, No Turbo) | | | | | | | |

### 💡 Gợi ý quyết định sau khi chấm điểm
- **Giữ LTX-2.5 MSR V2 làm luồng chính** nếu tốc độ Stage 1 Draft + Stage 2 Refine vượt trội (8 bước cố định), nhân vật ổn định sau khi áp lại ref ở Stage 2, và bạn cần sản xuất nhiều shot/ngày hoặc dùng thêm **AVref** khóa giọng.
- **Đẩy sang MiniMax H3 R2V (luồng phụ)** cho các shot hero cần **nhiều tương tác phức tạp / hội thoại stereo tự nhiên 1-pass** mà không cần ghép hậu kỳ — nhưng nhớ lưu ý giới hạn **license thương mại theo lãnh thổ** (ngoài US/EU/UK/KR, doanh thu < $20M/năm, áp dụng cả nơi sử dụng output, và ghi `"Powered by MiniMax H3"`).
