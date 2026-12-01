# ⚖️ BỘ PROMPT SO SÁNH A/B (6 SHOT ĐẠI DIỆN): LTX-2.5 MSR V2 vs. MINIMAX H3 R2V
## Dự án 20 Phút: *"Giang Hồ Đời Thường Việt Nam — Tâm Lý Học Hành Vi qua Tây Du Ký, Tam Quốc & Thủy Hử"*

> **Mục tiêu:** Dùng đúng **6 ảnh đầu vào Việt Nam** vừa tạo trong `scripts/tam_ly_doi_thuong_vn/images/` để chạy so sánh trực tiếp trên **2 file Colab duy nhất**:
> - **File Colab LTX-2.5 (Luồng chính):** `ltx/LTX_2_5_MSR_V2_Colab.ipynb`
> - **File Colab MiniMax H3 (Luồng phụ):** `minimax/MiniMax_H3_MSR_I2V_Colab.ipynb`
> - **Kịch bản Master 20 phút:** [`kich_ban_20p_tam_ly_doi_thuong_vn.md`](./kich_ban_20p_tam_ly_doi_thuong_vn.md)

---

## ⚙️ 1. CẤU HÌNH CHUẨN TRÊN GOOGLE COLAB TRƯỚC KHI CHẠY

| Thông số | LTX-2.5 MSR V2 (`LTX_2_5_MSR_V2_Colab.ipynb`) | MiniMax H3 R2V (`MiniMax_H3_MSR_I2V_Colab.ipynb`) |
| :--- | :--- | :--- |
| **Chế độ** | `🎭 MSR V2 (Licon MSR V2 + AVref)` | `MSR (Tham chiếu đa bối cảnh)` (`ref2va`) |
| **Tỉ lệ & Độ phân giải** | `16:9` — Nháp Stage 1 (½ res) → Duyệt → Refine Stage 2 (`1280×720`) | `16:9` — Nháp `0.4MP` (`864×480`) → Final `0.98MP` (`1344×768`) |
| **Thời lượng & FPS** | **8 giây · 24fps** (`193 frames`, lưới `8k + 1`) | **8 giây · 24fps** (`192 frames`, lưới `17k + 5`) |
| **Steps & CFG** | Cố định **8 bước · `CFG = 1.0`** · Tắt Prompt Enhancer | **Tắt Turbo · 20–25 bước** *(đặc biệt Shot 2, 3, 5 có thoại/3 nhân vật)* |
| **Attention & VAE** | Attention mặc định · Gemma 4 `int8` | **Attention mặc định** (KHÔNG SageAttention) · Video VAE `int8_convrot` |
| **Tùy chọn sạch** | `use_quality_wrap = False` · `auto_speech_tts = False` | `ref_image_size = match` (hoặc `max` cho Final) |

> **🔊 Lưu ý quan trọng về Ngôn ngữ Thoại khi A/B test:**
> - **Khi quay thật trọn bộ 20 phút:** Các cảnh nhân vật đóng kịch câm giàu vi biểu cảm + SFX môi trường (tiếng rót trà, tiếng xe máy phố cổ, tiếng gõ bút phòng họp) rồi ghép **Voiceover tiếng Việt 20 phút** ở hậu kỳ sẽ cho chất lượng tự nhiên nhất 100%.
> - **Khi A/B test khả năng thoại & lip-sync (Shot 2, Shot 3, Shot 5 bên dưới):** Các câu thoại thử nghiệm trong prompt được viết bằng **tiếng Anh chuẩn** (bản dịch sát nghĩa lời thoại Việt) vì cả LTX-2.5 và MiniMax H3 phát âm tiếng Anh chuẩn hơn tiếng Việt rất nhiều (tránh sai dấu thanh). Khi làm phim thật, bạn chỉ cần bỏ câu thoại trong ngoặc / thẻ `<d>...</d>` nếu muốn dùng hoàn toàn Voiceover tiếng Việt.

---

## 🖼️ 2. DANH SÁCH 6 ẢNH ĐẦU VÀO SẴN SÀNG UPLOAD

1. `scripts/tam_ly_doi_thuong_vn/images/pic1_anh_tuan_quan_su.jpg` — **Anh Tuấn** (Trưởng phòng — Tống Giang / Gia Cát Lượng đời thường)
2. `scripts/tam_ly_doi_thuong_vn/images/pic2_minh_ngo_khong.jpg` — **Minh** (Chuyên viên thẳng tính — Tôn Ngộ Không / Lâm Xung đời thường)
3. `scripts/tam_ly_doi_thuong_vn/images/pic3_chi_lan_my_nhan_ke.jpg` — **Chị Lan** (Đồng nghiệp khéo léo — Bạch Cốt Tinh / Khổ nhục kế)
4. `scripts/tam_ly_doi_thuong_vn/images/pic4_chu_hai_nguoi_quan_sat.jpg` — **Chú Hải** (Chủ quán trà đá phố cổ — Người dẫn chuyện)
5. `scripts/tam_ly_doi_thuong_vn/images/bg1_quan_tra_pho_co_vn.jpg` — **Bối cảnh 1:** Quán trà đá vỉa hè phố cổ Việt Nam nắng hoàng hôn
6. `scripts/tam_ly_doi_thuong_vn/images/bg2_van_phong_vn.jpg` — **Bối cảnh 2:** Phòng họp văn phòng Việt Nam buổi tối ánh đèn ấm

---

## 🧪 SHOT 1 (MỞ ĐẦU — 00:00): QUÁN TRÀ ĐÁ PHỐ CỔ VIỆT NAM (1 Nhân vật · Không thoại · Kiểm tra khóa mặt & không khí VN)

- **Bài kiểm tra:** Giữ chuẩn gương mặt trung niên Việt Nam (Chú Hải), tay rót trà tự nhiên (kiểm tra vật lý chất lỏng & bàn tay), ánh nắng hoàng hôn phố cổ, độ ổn định cuối clip.
- **Upload ảnh:**
  - **LTX MSR V2:** `Pic 1` = `pic4_chu_hai_nguoi_quan_sat.jpg` · `Background` = `bg1_quan_tra_pho_co_vn.jpg`
  - **MiniMax H3 R2V:** `Pic 1` = `pic4_chu_hai_nguoi_quan_sat.jpg` · `Pic 2` = `bg1_quan_tra_pho_co_vn.jpg`

### 🅰️ Copy-Paste vào LTX-2.5 MSR V2
**Ô ① Mô tả Slot (`prompt_relay_in`):**
```text
Image 1: The wise 52-year-old Vietnamese man Chu Hai from Pic 1.

Background: The golden-hour Hanoi Old Quarter sidewalk tea stall from Background.
```

**Ô ② Kịch bản chính (`prompt_main_in`):**
```text
A warm 35mm medium shot at the Hanoi Old Quarter sidewalk iced-tea stall from Background during golden sunset light filtering through overhanging banyan leaves onto the ochre-yellow wall. Image 1 sits alone on a low wooden stool beside the weathered wooden table, wearing his light stone-grey linen shirt. Image 1 lifts the rustic ceramic teapot calmly and pours a steady thin stream of golden green tea into a small ceramic cup as delicate wisps of steam rise into the sunlit air. After setting the teapot down gently, Image 1 raises his warm perceptive gaze directly toward the camera and offers a knowing, unhurried half-smile while resting one hand beside the cup. The camera glides in on a very slow, steady dolly-in with shallow depth of field as distant scooters pass softly blurred in the street behind him. Gentle pouring tea trickle, clink of ceramic lid, soft rustling tree leaves, and faint distant Hanoi afternoon street ambiance with occasional muted scooter hum fill the soundscape.
```

### 🅱️ Copy-Paste vào MiniMax H3 R2V (`mm_prompt`)
```text
subject_definitions:
<Subject 1> is the 52-year-old Vietnamese man Chu Hai in <Picture 1>, with salt-and-pepper short hair, kind weathered laugh lines, wearing a light stone-grey open-collar linen shirt.
<Subject 2> is the Hanoi Old Quarter sidewalk iced-tea stall environment in <Picture 2>, featuring an ochre-yellow colonial wall, overhanging banyan leaves, low wooden stools, weathered wooden table, ceramic teapot, iced-tea glasses with lime, and blurred afternoon Vietnamese street traffic.

summary:
A serene golden-hour opening shot at <Subject 2> where <Subject 1> sits alone pouring hot tea and calmly turns his perceptive gaze toward the camera.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - facial structure, salt-and-pepper hair, and light grey linen shirt from <Picture 1> remain strictly consistent.
<Subject 2> (appears in [Shot 1]): fully_preserved - yellow colonial wall, banyan leaves, ceramic teapot, and Hanoi sidewalk tea stall details from <Picture 2> are preserved.

shot_descriptions:
[0s-4s] [Shot 1] Warm 35mm medium shot at <Subject 2> in soft golden sunset light. <Subject 1> sits alone on a low wooden stool by the table, calmly lifting the ceramic teapot to pour a gentle stream of golden tea into a small cup as light steam curls upward.
[4s-8s] [Shot 1 continuous] The camera executes a smooth, slow dolly-in as <Subject 1> sets the teapot down neatly, looks directly into the camera lens with quiet wisdom, and gives a subtle composed half-smile while warm late-afternoon light catches his face.

overall_soundscape:
Clear crisp sound of hot tea pouring into a small ceramic cup, gentle clink of porcelain, soft breeze through leaves, and authentic subtle Hanoi Old Quarter late-afternoon street ambiance in the distance.

non_diegetic_music:
A soft, contemplative solo Vietnamese bamboo flute and sparse warm acoustic guitar chord sustaining quietly beneath the street ambiance.
```

---

## 🧪 SHOT 2 (HỒI 1 — TÂY DU KÝ): "VÒNG KIM CÔ CÔNG SỞ" (3 Nhân vật + Thoại & Vi biểu cảm · Test độ tách bạch 3 người)

- **Bài kiểm tra:** Giữ chuẩn **3 gương mặt Việt Nam cùng lúc** trong phòng họp (không trộn mặt/áo giữa Anh Tuấn, Minh và Chị Lan), cắt cảnh 4s sang phản ứng bị cô lập, và kiểm tra giọng thoại + khẩu hình.
- **Upload ảnh:**
  - **LTX MSR V2:** `Pic 1` = `pic1_anh_tuan_quan_su.jpg` · `Pic 2` = `pic2_minh_ngo_khong.jpg` · `Pic 3` = `pic3_chi_lan_my_nhan_ke.jpg` · `Background` = `bg2_van_phong_vn.jpg`
  - **MiniMax H3 R2V:** `Pic 1` = `pic1_anh_tuan_quan_su.jpg` · `Pic 2` = `pic2_minh_ngo_khong.jpg` · `Pic 3` = `pic3_chi_lan_my_nhan_ke.jpg` · `Pic 4` = `bg2_van_phong_vn.jpg`

### 🅰️ Copy-Paste vào LTX-2.5 MSR V2
**Ô ① Mô tả Slot (`prompt_relay_in`):**
```text
Image 1: The Vietnamese manager Anh Tuan in glasses and a white shirt from Pic 1.

Image 2: The young Vietnamese man Minh in a navy polo shirt from Pic 2.

Image 3: The Vietnamese woman Chi Lan in a cream silk blouse from Pic 3.

Background: The evening Vietnamese corporate meeting room from Background.
```

**Ô ② Kịch bản chính (`prompt_main_in`):**
```text
A cinematic medium three-shot inside the evening Vietnamese corporate meeting room from Background under warm overhead pendant lamps with city lights glowing outside the glass windows. Seated around the walnut conference table, Image 2 leans forward pointing firmly at a printed financial report with earnest frustration, while Image 3 seated across from him lowers her gaze delicately and touches her chest with a quiet apologetic expression. At the head of the table, Image 1 raises one calm hand toward Image 2 and speaks in a smooth paternalistic baritone voice, "Minh, your numbers may be right, but we are a family here—don't hurt your colleague over a spreadsheet." At four seconds, the camera cuts smoothly to a tighter medium close-up on Image 2 as Image 2 freezes in stunned disbelief, his jaw tightening while his fingers grip the edge of the paper report as everyone stops looking at the numbers. Quiet office air-conditioning hum, crisp paper rustle, clear natural spoken voice, and tense silent pause fill the room.
```

### 🅱️ Copy-Paste vào MiniMax H3 R2V (`mm_prompt`)
```text
subject_definitions:
<Subject 1> is the 38-year-old Vietnamese corporate manager Anh Tuan in <Picture 1>, wearing thin metallic glasses, a rolled-sleeve white dress shirt, and a brown leather wristwatch.
<Subject 2> is the 27-year-old Vietnamese specialist Minh in <Picture 2>, wearing a navy-blue polo shirt and a white office ID lanyard.
<Subject 3> is the 31-year-old Vietnamese woman Chi Lan in <Picture 3>, with wavy shoulder-length dark brown hair and a cream-beige silk blouse.
<Subject 4> is the modern Vietnamese corporate meeting room at dusk in <Picture 4>, with a polished walnut conference table, warm amber overhead pendant lights, and glass windows overlooking evening city lights.

summary:
Inside <Subject 4>, <Subject 2> points out an error in a report, <Subject 3> looks gently hurt, and <Subject 1> uses calm moral guilt-tripping to silence <Subject 2>.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - face, glasses, white rolled-sleeve shirt, and leather watch from <Picture 1>.
<Subject 2> (appears in [Shot 1], [Shot 2]): fully_preserved - face, short dark hair, navy polo shirt, and white ID lanyard from <Picture 2>.
<Subject 3> (appears in [Shot 1]): fully_preserved - face, wavy hair, and cream-beige silk blouse from <Picture 3>.
<Subject 4> (appears in [Shot 1], [Shot 2]): fully_preserved - walnut table, warm evening office lights, and city view from <Picture 4>.

shot_descriptions:
[0s-4s] [Shot 1] Cinematic medium three-shot across the walnut conference table in <Subject 4>. <Subject 2> leans forward pointing earnestly at a printed spreadsheet while <Subject 3> lowers her eyes sadly with one hand resting lightly on her chest. At the head of the table, <Subject 1> lifts one composed hand and speaks in a calm, gently reprimanding baritone voice: <d>Minh, your numbers may be right, but we are a family here—don't hurt your colleague over a spreadsheet.</d>
[4s-8s] [Shot 2] Clean cut to a tight medium close-up on <Subject 2>. <Subject 2> freezes in stunned frustration, staring down at the ignored report as his jaw clenches and his fingers tighten on the edge of the paper.

overall_soundscape:
Subtle modern office room tone and quiet air-conditioning hum, crisp rustle of printed paper, clear close-mic spoken dialogue from <Subject 1>, followed by heavy awkward silence.

non_diegetic_music:
A single low moody cello sustain entering softly at the four-second cut to underline psychological pressure.
```

---

## 🧪 SHOT 3 (HỒI 2 — TAM QUỐC): "KHÍCH TƯỚNG PHÁP BÊN BÀN TRÀ ĐÁ" (2 Nhân vật + Thoại & Chuyển biến tâm lý nhanh)

- **Bài kiểm tra:** Tương tác tay đôi ngoài trời Việt Nam, kiểm tra **chuyển sắc thái cơ mặt** từ điềm tĩnh sang tự ái sập bẫy trong cùng 8 giây, cùng chất lượng giọng nói tự nhiên ngoài trời.
- **Upload ảnh:**
  - **LTX MSR V2:** `Pic 1` = `pic1_anh_tuan_quan_su.jpg` · `Pic 2` = `pic2_minh_ngo_khong.jpg` · `Background` = `bg1_quan_tra_pho_co_vn.jpg`
  - **MiniMax H3 R2V:** `Pic 1` = `pic1_anh_tuan_quan_su.jpg` · `Pic 2` = `pic2_minh_ngo_khong.jpg` · `Pic 3` = `bg1_quan_tra_pho_co_vn.jpg`

### 🅰️ Copy-Paste vào LTX-2.5 MSR V2
**Ô ① Mô tả Slot (`prompt_relay_in`):**
```text
Image 1: The Vietnamese manager Anh Tuan in glasses and a white shirt from Pic 1.

Image 2: The young Vietnamese man Minh in a navy polo shirt from Pic 2.

Background: The golden-hour Hanoi sidewalk iced-tea stall from Background.
```

**Ô ② Kịch bản chính (`prompt_main_in`):**
```text
An over-the-shoulder medium two-shot at the sunlit Hanoi sidewalk iced-tea stall from Background, where Image 1 and Image 2 sit opposite each other on low wooden stools beside two glasses of iced lime tea. Image 1 taps his glass casually with a subtle knowing half-smile and says in a smooth relaxed voice, "Take the weekend off, Minh—honestly, this client crisis is probably above your level anyway." Immediately, Image 2 straightens his posture sharply as competitive pride flashes across his eyes, sets his glass down firmly on the wooden table, and replies intensely, "Send me the files right now. You will have it finished Monday morning." The camera pans gently from Image 1's amused calm smirk to Image 2's fired-up expression as warm late-afternoon light glows along the yellow street wall behind them. Clinking ice cubes in glass, soft wooden table thump, natural clear voices, and lively faint Hanoi afternoon street sounds fill the audio.
```

### 🅱️ Copy-Paste vào MiniMax H3 R2V (`mm_prompt`)
```text
subject_definitions:
<Subject 1> is the 38-year-old Vietnamese manager Anh Tuan in <Picture 1>, wearing thin glasses, a crisp white rolled-sleeve dress shirt, and a brown leather watch.
<Subject 2> is the 27-year-old Vietnamese specialist Minh in <Picture 2>, wearing a navy-blue polo shirt and white office ID lanyard.
<Subject 3> is the golden-hour Hanoi Old Quarter sidewalk iced-tea stall in <Picture 3>, with ochre-yellow walls, low wooden stools, iced-tea glasses, and softly blurred street background.

summary:
At <Subject 3>, <Subject 1> casually baits <Subject 2>'s ego using reverse psychology, and <Subject 2> immediately falls into the trap by volunteering to work all weekend.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - glasses, white rolled-sleeve shirt, watch, and calm calculating smile from <Picture 1>.
<Subject 2> (appears in [Shot 1], [Shot 2]): fully_preserved - navy polo shirt, white lanyard, and earnest face from <Picture 2>.
<Subject 3> (appears in [Shot 1], [Shot 2]): fully_preserved - sidewalk tea stall, wooden table, iced tea glasses, and yellow Hanoi wall from <Picture 3>.

shot_descriptions:
[0s-4s] [Shot 1] Medium two-shot at <Subject 3> in warm golden-hour sunlight. <Subject 1> taps his iced-tea glass with a relaxed, subtly provoking half-smile and speaks smoothly: <d>Take the weekend off, Minh—honestly, this crisis is probably above your level anyway.</d>
[4s-8s] [Shot 2] Smooth pan onto <Subject 2> leaning forward sharply with stung pride. <Subject 2> sets his glass down briskly on the wooden table and responds with earnest intensity: <d>Send me the files right now. You'll have it finished Monday morning.</d>

overall_soundscape:
Crisp clink of ice cubes in glass, wooden thump as the cup hits the table, clear outdoor dialogue, and authentic soft Hanoi street breeze and distant scooter hum.

non_diegetic_music:
Subtle rhythmic plucked string pulse rising lightly during the second half to signal the psychological trap snapping shut.
```

---

## 🧪 SHOT 4 (HỒI 3 — THỦY HỬ 108 ANH HÙNG): "BẪY ANH EM MỘT NHÀ" (3 Nhân vật ngoài trời · Áp lực đồng thuận đám đông · Không thoại)

- **Bài kiểm tra:** Diễn xuất hình thể **không lời thoại** (tối ưu để ghép Voiceover tiếng Việt 20p) với 3 nhân vật quanh bàn trà vỉa hè: Anh Tuấn nâng ly thân tình, Chị Lan gật đầu nhanh gây áp lực, Minh ngập ngừng gượng gật theo.
- **Upload ảnh:**
  - **LTX MSR V2:** `Pic 1` = `pic1_anh_tuan_quan_su.jpg` · `Pic 2` = `pic2_minh_ngo_khong.jpg` · `Pic 3` = `pic3_chi_lan_my_nhan_ke.jpg` · `Background` = `bg1_quan_tra_pho_co_vn.jpg`
  - **MiniMax H3 R2V:** `Pic 1` = `pic1_anh_tuan_quan_su.jpg` · `Pic 2` = `pic2_minh_ngo_khong.jpg` · `Pic 3` = `pic3_chi_lan_my_nhan_ke.jpg` · `Pic 4` = `bg1_quan_tra_pho_co_vn.jpg`

### 🅰️ Copy-Paste vào LTX-2.5 MSR V2
**Ô ① Mô tả Slot (`prompt_relay_in`):**
```text
Image 1: The Vietnamese manager Anh Tuan in glasses and a white shirt from Pic 1.

Image 2: The young Vietnamese man Minh in a navy polo shirt from Pic 2.

Image 3: The Vietnamese woman Chi Lan in a cream silk blouse from Pic 3.

Background: The golden-hour Hanoi sidewalk iced-tea stall from Background.
```

**Ô ② Kịch bản chính (`prompt_main_in`):**
```text
A realistic handheld documentary medium shot at the Hanoi sidewalk tea stall from Background as late sunset light casts long warm shadows across the wooden table. Image 1 rests a friendly hand warmly on Image 2's shoulder and raises his glass of iced tea in a charismatic toast, while Image 3 nods enthusiastically with a bright approving smile and turns her expectant gaze directly onto Image 2. Image 2 starts to speak in hesitation, glances uncomfortably between Image 1's smiling eyes and Image 3's encouraging nod, then slowly suppresses his objection, forces a tight reluctant smile, and lifts his glass to clink quietly with theirs. The camera pushes slowly toward Image 2's uneasy expression as the cheerful group toast contrasts sharply with his inner discomfort. Gentle clink of three tea glasses, soft rustling tree leaves, distant warm Hanoi evening traffic, and quiet subtle atmospheric silence carry the scene without spoken words.
```

### 🅱️ Copy-Paste vào MiniMax H3 R2V (`mm_prompt`)
```text
subject_definitions:
<Subject 1> is the 38-year-old Vietnamese manager Anh Tuan in <Picture 1>, wearing thin glasses, white rolled-sleeve shirt, and brown leather watch.
<Subject 2> is the 27-year-old Vietnamese specialist Minh in <Picture 2>, wearing a navy-blue polo shirt and white office ID lanyard.
<Subject 3> is the 31-year-old Vietnamese woman Chi Lan in <Picture 3>, with wavy dark brown hair and a cream-beige silk blouse.
<Subject 4> is the Hanoi Old Quarter sidewalk iced-tea stall in <Picture 4>, with ochre-yellow walls, low wooden table, iced-tea glasses, and warm sunset bokeh.

summary:
A silent visual drama of social conformity at <Subject 4> where <Subject 1> and <Subject 3> toast enthusiastically as "one family," pressuring a reluctant <Subject 2> to nod along against his will.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - glasses, white rolled-sleeve shirt, and warm charismatic demeanor from <Picture 1>.
<Subject 2> (appears in [Shot 1], [Shot 2]): fully_preserved - navy polo shirt, white lanyard, and candid face from <Picture 2>.
<Subject 3> (appears in [Shot 1]): fully_preserved - wavy hair, cream silk blouse, and bright agreeable smile from <Picture 3>.
<Subject 4> (appears in [Shot 1], [Shot 2]): fully_preserved - Hanoi tea stall table, tea glasses, and golden-hour street backdrop from <Picture 4>.

shot_descriptions:
[0s-4s] [Shot 1] Documentary medium three-shot at <Subject 4> in late golden-hour light. <Subject 1> places a warm brotherly hand on <Subject 2>'s shoulder while raising his glass of iced tea in a friendly toast, and <Subject 3> nods eagerly with a radiant smile while looking expectantly at <Subject 2>.
[4s-8s] [Shot 2] Slow push-in onto <Subject 2>. <Subject 2> hesitates with visible discomfort, glances briefly between <Subject 1> and <Subject 3>, swallows his objection, forces a reluctant smile, and slowly raises his glass to clink softly with theirs.

overall_soundscape:
No spoken dialogue. Authentic crisp clink of three glass cups with ice, faint rustling leaves overhead, and warm distant Hanoi evening street ambiance.

non_diegetic_music:
Warm gentle acoustic guitar transitioning into a slightly dissonant low piano chord as <Subject 2> reluctantly nods.
```

---

## 🧪 SHOT 5 (HỒI 4 — KHỔ NHỤC KẾ / DARVO): "GIỌT NƯỚC MẮT ĐẢO NGƯỢC THỦ PHẠM" (3 Nhân vật + Thoại cảm xúc mạnh)

- **Bài kiểm tra:** Khó nhất về diễn xuất cảm xúc: Chị Lan rưng rưng bật khóc đóng vai nạn nhân, Anh Tuấn lập tức đẩy hộp khăn giấy an ủi và liếc trách Minh, Minh sững sờ tay cầm điện thoại bằng chứng. Kiểm tra độ mượt biểu cảm khóc không bị méo mặt!
- **Upload ảnh:**
  - **LTX MSR V2:** `Pic 1` = `pic3_chi_lan_my_nhan_ke.jpg` · `Pic 2` = `pic2_minh_ngo_khong.jpg` · `Pic 3` = `pic1_anh_tuan_quan_su.jpg` · `Background` = `bg2_van_phong_vn.jpg`
  - **MiniMax H3 R2V:** `Pic 1` = `pic3_chi_lan_my_nhan_ke.jpg` · `Pic 2` = `pic2_minh_ngo_khong.jpg` · `Pic 3` = `pic1_anh_tuan_quan_su.jpg` · `Pic 4` = `bg2_van_phong_vn.jpg`

### 🅰️ Copy-Paste vào LTX-2.5 MSR V2
**Ô ① Mô tả Slot (`prompt_relay_in`):**
```text
Image 1: The Vietnamese woman Chi Lan in a cream silk blouse from Pic 1.

Image 2: The young Vietnamese man Minh in a navy polo shirt from Pic 2.

Image 3: The Vietnamese manager Anh Tuan in glasses and a white shirt from Pic 3.

Background: The evening Vietnamese corporate meeting room from Background.
```

**Ô ② Kịch bản chính (`prompt_main_in`):**
```text
A dramatic 35mm medium shot inside the evening corporate meeting room from Background illuminated by warm pools of pendant light. Image 1 presses her trembling fingertips near her glistening eyes as her voice breaks softly, speaking in a fragile tearful tone, "I worked until two in the morning all week—I didn't think you were collecting screenshots just to blame me." Immediately, Image 3 slides a tissue box sympathetically across the walnut table toward Image 1 and turns a cold disappointed glance toward Image 2. At four seconds, a sharp cut reveals a medium close-up of Image 2 holding his smartphone mid-air, completely dumbfounded as the proof on his screen suddenly makes him look like the villain. Soft trembling breath, quiet slide of the tissue box across polished wood, clear emotional spoken voice, and heavy office silence fill the audio.
```

### 🅱️ Copy-Paste vào MiniMax H3 R2V (`mm_prompt`)
```text
subject_definitions:
<Subject 1> is the 31-year-old Vietnamese woman Chi Lan in <Picture 1>, with wavy shoulder-length dark brown hair and a cream-beige silk blouse.
<Subject 2> is the 27-year-old Vietnamese specialist Minh in <Picture 2>, wearing a navy-blue polo shirt and white office ID lanyard.
<Subject 3> is the 38-year-old Vietnamese manager Anh Tuan in <Picture 3>, wearing thin glasses, a white rolled-sleeve dress shirt, and a brown leather wristwatch.
<Subject 4> is the evening Vietnamese corporate meeting room in <Picture 4>, with a dark walnut conference table, warm amber overhead lamps, and glass windows overlooking twilight city lights.

summary:
Inside <Subject 4>, <Subject 1> reverses victim and offender by tearing up first, causing <Subject 3> to comfort her and glare disapprovingly at a stunned <Subject 2>.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - face, wavy hair, and cream silk blouse from <Picture 1> stay natural without distortion while tearing up.
<Subject 2> (appears in [Shot 2]): fully_preserved - face, navy polo shirt, and white lanyard from <Picture 2>.
<Subject 3> (appears in [Shot 1]): fully_preserved - glasses, white shirt, and brown watch from <Picture 3>.
<Subject 4> (appears in [Shot 1], [Shot 2]): fully_preserved - walnut table, warm office pendant lights, and evening window backdrop from <Picture 4>.

shot_descriptions:
[0s-4s] [Shot 1] Dramatic medium two-shot in <Subject 4>. <Subject 1>'s eyes well up subtly as she lifts trembling fingertips toward her cheek and speaks in a fragile, tear-choked voice: <d>I worked until two in the morning all week—I didn't think you were collecting screenshots just to blame me.</d> Beside her, <Subject 3> smoothly slides a tissue box toward <Subject 1> and shoots a cold disappointed glare off-frame.
[4s-8s] [Shot 2] Hard cut to a medium close-up of <Subject 2> sitting frozen with his smartphone held slightly above the table, blinking in disbelief as his expression shifts from shock to quiet helplessness.

overall_soundscape:
Intimate meeting room acoustics, fragile emotional voice with a soft sniffle from <Subject 1>, crisp wooden slide of a tissue box, and dead tense room silence after the cut.

non_diegetic_music:
Tense high violin harmonic fading slowly underneath the four-second cut to amplify emotional reversal.
```

---

## 🧪 SHOT 6 (HỒI 5 — LÂM XUNG TỈNH THỨC): "ĐÊM PHỐ CỔ & CHÉN TRÀ ĐẶT LẠI RANH GIỚI" (2 Nhân vật · Khói trà & Ánh sáng đêm)

- **Bài kiểm tra:** Ánh sáng ấm buổi chiều muộn/tối, khói trà bốc lên tự nhiên, chuyển biến tâm trạng của Minh từ mệt mỏi buông xuôi sang tỉnh táo dứt khoát đặt thẻ nhân viên xuống bàn — chốt cảm xúc trọn vẹn 20 phút.
- **Upload ảnh:**
  - **LTX MSR V2:** `Pic 1` = `pic2_minh_ngo_khong.jpg` · `Pic 2` = `pic4_chu_hai_nguoi_quan_sat.jpg` · `Background` = `bg1_quan_tra_pho_co_vn.jpg`
  - **MiniMax H3 R2V:** `Pic 1` = `pic2_minh_ngo_khong.jpg` · `Pic 2` = `pic4_chu_hai_nguoi_quan_sat.jpg` · `Pic 3` = `bg1_quan_tra_pho_co_vn.jpg`

### 🅰️ Copy-Paste vào LTX-2.5 MSR V2
**Ô ① Mô tả Slot (`prompt_relay_in`):**
```text
Image 1: The young Vietnamese man Minh in a navy polo shirt from Pic 1.

Image 2: The wise 52-year-old Vietnamese man Chu Hai in a grey linen shirt from Pic 2.

Background: The Hanoi sidewalk tea stall from Background.
```

**Ô ② Kịch bản chính (`prompt_main_in`):**
```text
An atmospheric 35mm cinematic medium two-shot at the quiet Hanoi sidewalk tea stall from Background bathed in warm amber dusk lantern glow along the old ochre wall. Image 1 sits hunched forward with weary shoulders staring quietly at his cooled teacup, fingers slowly turning his white office ID badge lanyard. Image 2 reaches across calmly to refill Image 1's cup with fresh steaming hot tea from the ceramic teapot and gives a gentle reassuring nod. Slowly, Image 1 removes his office ID lanyard, lays it neatly onto the wooden table, straightens his back, and lifts his eyes with newfound clarity and quiet resolve as steam rises gently between them. The camera performs a slow subtle crane-in from a quiet two-shot to a composed frame of Image 1's steady gaze. Soft pouring hot tea, gentle click of the plastic badge landing on wood, faint distant evening crickets and quiet Hanoi alleyway ambiance fill the audio with no spoken words.
```

### 🅱️ Copy-Paste vào MiniMax H3 R2V (`mm_prompt`)
```text
subject_definitions:
<Subject 1> is the 27-year-old Vietnamese specialist Minh in <Picture 1>, wearing a navy-blue polo shirt and a white office ID badge on a dark lanyard.
<Subject 2> is the 52-year-old Vietnamese tea-stall owner Chu Hai in <Picture 2>, with salt-and-pepper hair and a light stone-grey linen shirt.
<Subject 3> is the Hanoi Old Quarter sidewalk tea stall in <Picture 3>, bathed in warm amber dusk lighting with low wooden stools, weathered table, ceramic teapot, and quiet street bokeh.

summary:
A quiet, cathartic turning point at <Subject 3> where <Subject 2> pours fresh hot tea for an exhausted <Subject 1>, who calmly lays his office lanyard on the table and regains clarity and self-respect.

retention_analysis:
<Subject 1> (appears in [Shot 1], [Shot 2]): fully_preserved - face, navy polo shirt, and white ID lanyard from <Picture 1>.
<Subject 2> (appears in [Shot 1]): fully_preserved - salt-and-pepper hair, warm kind face, and stone-grey linen shirt from <Picture 2>.
<Subject 3> (appears in [Shot 1], [Shot 2]): fully_preserved - Hanoi tea stall table, ceramic teapot, and ochre wall atmosphere from <Picture 3>.

shot_descriptions:
[0s-4s] [Shot 1] Quiet atmospheric medium two-shot at <Subject 3> in warm amber dusk light. <Subject 1> sits with tired slumped shoulders fingering his office lanyard while <Subject 2> leans in gently to pour fresh steaming hot tea into <Subject 1>'s cup and offers a calm encouraging nod.
[4s-8s] [Shot 2] Slow steady push-in on <Subject 1>. <Subject 1> takes a deep breath, calmly sets his white office ID badge down neatly onto the wooden table, straightens his posture, and raises his eyes with serene determination as light tea steam drifts upward.

overall_soundscape:
No spoken dialogue. Gentle trickle of hot tea refilling a ceramic cup, soft crisp click of the ID badge placed onto weathered wood, and peaceful quiet Hanoi twilight alleyway ambiance.

non_diegetic_music:
A warm, hopeful acoustic guitar arpeggio accompanied by soft cello strings swelling gently into calm resolution.
```

---

## 📊 3. BẢNG CHẤM ĐIỂM SO SÁNH THỰC TẾ (A/B SCORECARD 6 SHOT)

Sau khi chạy đủ 6 shot trên cả 2 file Colab (`LTX_2_5_MSR_V2_Colab.ipynb` vs `MiniMax_H3_MSR_I2V_Colab.ipynb`), điền số đo để chốt tỉ lệ dựng phim cho toàn bộ 20 phút (~150 shots):

| Shot | Hồi / Bài test | Mô hình | Thời gian chạy (s) | VRAM đỉnh (GB) | Khóa mặt người Việt (1–5) | Bối cảnh VN chân thực (1–5) | Diễn xuất & Lip-sync (1–5) | Ổn định cuối clip (1–5) | Ghi chú thực tế |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | Mở đầu: Chú Hải rót trà phố cổ | LTX-2.5 MSR V2 | | | | | | | |
| **1** | Mở đầu: Chú Hải rót trà phố cổ | MiniMax H3 R2V | | | | | | | |
| **2** | Hồi 1: Vòng Kim Cô (3 người + thoại) | LTX-2.5 MSR V2 | | | | | | | |
| **2** | Hồi 1: Vòng Kim Cô (3 người + thoại) | MiniMax H3 R2V | | | | | | | |
| **3** | Hồi 2: Khích Tướng (2 người + thoại) | LTX-2.5 MSR V2 | | | | | | | |
| **3** | Hồi 2: Khích Tướng (2 người + thoại) | MiniMax H3 R2V | | | | | | | |
| **4** | Hồi 3: Anh em một nhà (3 người câm) | LTX-2.5 MSR V2 | | | | | | | |
| **4** | Hồi 3: Anh em một nhà (3 người câm) | MiniMax H3 R2V | | | | | | | |
| **5** | Hồi 4: Khổ nhục kế / DARVO (khóc + thoại) | LTX-2.5 MSR V2 | | | | | | | |
| **5** | Hồi 4: Khổ nhục kế / DARVO (khóc + thoại) | MiniMax H3 R2V | | | | | | | |
| **6** | Hồi 5: Lâm Xung tỉnh thức (chén trà tối) | LTX-2.5 MSR V2 | | | | | | | |
| **6** | Hồi 5: Lâm Xung tỉnh thức (chén trà tối) | MiniMax H3 R2V | | | | | | | |
