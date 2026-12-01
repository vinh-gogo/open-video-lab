#@title 🎬 Cell 2: LTX-2.5 MSR V2 Studio — Multi-Subject Reference (+ AVref), Stage 1 Draft → Stage 2 Refine
# ==============================================================================
# Cell 2: Giao diện Gradio Live tạo video chất lượng điện ảnh với Lightricks LTX-2.5.
# Chuẩn kiến trúc Distilled int8 (8 bước cố định, CFG = 1.0, tắt Prompt Enhancer):
#  1. 🎭 MSR V2 (Licon MSR V2 + AVref Audio Reference: tới 5 Act động -> 4 slot + BG + 2 Audio Ref)
#     - Hỗ trợ quy trình 2 bước chuẩn: Nháp Stage 1 (lưu latent) -> Duyệt shot -> Refine Stage 2 (cùng bộ ref)
#     - Hoặc chạy Full 2-Stage liền mạch
#  2. 🎥 Cinema Two-Stage I2V/T2V (x2 Spatial Upscaler + Refine Details LoRA)
#  3. 🧪 Ingredients IC-LoRA (Reference Sheet chính thức)
#
# Yêu cầu: Cell 1 (ltx/download.py) đã chạy thành công trước đó.
# ==============================================================================

import glob
import json
import math
import os
import random
import re
import shutil
import socket
import subprocess
import time
import urllib.request
import cv2
import gradio as gr

# ==============================================================================
# CẤU HÌNH HỆ THỐNG
# ==============================================================================
INPUT_DIR  = "/content/ComfyUI/input/"
OUTPUT_DIR = "/content/ComfyUI/output/"
DRAFTS_DIR = os.path.join(OUTPUT_DIR, "msr_drafts")
COMFYUI_DIR = "/content/ComfyUI"
COMFYUI_LOG_PATH = "/content/comfyui.log"

UNET_FILENAME             = globals().get("UNET_FILENAME",             "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors")
TEXT_ENCODER_BF16_FILENAME = "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
TEXT_ENCODER_BF16_URL      = "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
TEXT_ENCODER_INT8_FILENAME = "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"
TEXT_ENCODER_INT8_URL      = "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"
TEXT_ENCODER_FILENAME     = globals().get("TEXT_ENCODER_FILENAME",     TEXT_ENCODER_INT8_FILENAME)
VIDEO_VAE_FILENAME        = globals().get("VIDEO_VAE_FILENAME",        "ltx-2.5-video-vae-bf16.safetensors")
AUDIO_VAE_FILENAME        = globals().get("AUDIO_VAE_FILENAME",        "ltx-2.5-audio-vae-bf16.safetensors")
SPATIAL_UPSCALER_FILENAME = globals().get("SPATIAL_UPSCALER_FILENAME", "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors")
SPATIAL_UPSCALER_URL      = "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
MSR_V2_LORA_FILENAME      = "LTX-2.5-Licon-MSR-V2.safetensors"
MSR_V2_LORA_URL           = "https://huggingface.co/LiconStudio/LTX-2.5-Multiple-Subject-Reference/resolve/main/LTX-2.5-Licon-MSR-V2.safetensors"
MSR_V1_LORA_FILENAME      = "LTX-2.5-Licon-MSR-V1.safetensors"
MSR_LORA_FILENAME         = globals().get("MSR_LORA_FILENAME",         f"ltx2.5/{MSR_V2_LORA_FILENAME}")
INGREDIENTS_LORA_FILENAME = globals().get("INGREDIENTS_LORA_FILENAME", "ltx-2.3-22b-ic-lora-ingredients-0.9.safetensors")
DISTILLED_LORA_FILENAME   = globals().get("DISTILLED_LORA_FILENAME",   "ltx-2.5-22b-distilled-lora-450-bf16.safetensors")
DISTILLED_LORA_URL        = "https://huggingface.co/Lightricks/LTX-2.5/resolve/main/loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors"
REFINE_DETAILS_LORA_FILENAME = globals().get("REFINE_DETAILS_LORA_FILENAME", "ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors")
REFINE_DETAILS_LORA_URL      = "https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Refine-Details/resolve/main/ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors"


LATENT_GROUP_FRAMES = 8

# Chuẩn Sigmas chính thức của LTX-2.5 Distilled (lịch cố định 8 bước, CFG=1.0) và Stage 2 Refinement (4 bước)
SIGMAS_PASS1 = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"
SIGMAS_PASS2 = "0.85, 0.7250, 0.4219, 0.0"

# Lưu ý LTX-2.5 Prompt Guide: mặc định KHÔNG tự chèn tag phẩy (use_quality_wrap=False).
# Nếu người dùng chủ động bật wrapper, chỉ thêm câu văn tự nhiên ngắn gọn theo thì hiện tại.
QUALITY_PREFIX = "Captured on 35mm cinema film with soft natural lighting and subtle organic grain. "
QUALITY_SUFFIX = " Natural motion, coherent physics, and synchronized environmental acoustics flow smoothly throughout the shot."

NEGATIVE_PROMPT_DEFAULT = (
    "talking head, webcam, facecam, streamer box, reaction video, presenter in corner, "
    "corner portrait, speaker window, narrator box, PIP, picture-in-picture, floating avatar, "
    "news anchor, screen-in-screen, corner camera, inset box, selfie frame, "
    "oily skin, greasy skin, plastic skin, waxy skin, glossy surface, shiny forehead, "
    "specular reflection, specular bloom, overexposed, blown out highlights, oversharpened, "
    "split screen, collage, grid, multiple panels, photo frame, triple view, character sheet, "
    "lineup, side by side, border, letterbox, white bars, inset image, "
    "blurry, oversaturated, pixelated, low resolution, grainy, distorted, noise, "
    "compression artifacts, glitches, watermark, text, logo, subtitles, "
    "static frame, frozen image, lack of motion, deformed limbs, extra paws, duplicate limbs, "
    "distorted face, character switching, wrong character, inconsistent character identity, "
    "temporal inconsistency, jittery motion, flickering texture, strobing, bad anatomy"
)

# ==============================================================================
# HÀM QUẢN LÝ COMFYUI SERVER & GPU
# ==============================================================================
_SERVER_STATE = {"running_low_vram": None, "custom_nodes_mtime": None}


def is_server_running(port=8188):
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/system_stats")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            return resp.status == 200
    except Exception:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(1.0)
            return s.connect_ex(("127.0.0.1", port)) == 0
    except Exception:
        return False


def _get_custom_nodes_mtime():
    cn_dir = os.path.join(COMFYUI_DIR, "custom_nodes")
    try:
        mtimes = []
        for entry in os.scandir(cn_dir):
            mtimes.append(entry.stat().st_mtime)
            if entry.is_dir():
                try:
                    for sub in os.scandir(entry.path):
                        if sub.name.endswith(".py"):
                            mtimes.append(sub.stat().st_mtime)
                except OSError:
                    pass
        return max(mtimes) if mtimes else 0.0
    except OSError:
        return 0.0


def ensure_server(low_vram=True, boot_timeout=120):
    """Khởi động hoặc khôi phục ComfyUI server nếu chưa chạy."""
    ensure_lora_symlinks()
    current_mtime = _get_custom_nodes_mtime()
    if is_server_running():
        if (_SERVER_STATE["running_low_vram"] == low_vram and
            _SERVER_STATE["custom_nodes_mtime"] == current_mtime):
            return

    os.system("fuser -k 8188/tcp 2>/dev/null || true")
    os.system("pkill -9 -f 'python.*main.py' 2>/dev/null || true")
    time.sleep(2)

    os.chdir(COMFYUI_DIR)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = (
        "expandable_segments:True,"
        "max_split_size_mb:512,"
        "garbage_collection_threshold:0.8"
    )
    log_out = open(COMFYUI_LOG_PATH, "w", encoding="utf-8", errors="ignore")

    cmd = ["python", "-u", "main.py", "--listen", "127.0.0.1", "--port", "8188", "--fast"]
    if low_vram:
        cmd += ["--lowvram", "--cache-none"]

    proc = subprocess.Popen(cmd, cwd=COMFYUI_DIR, stdout=log_out, stderr=subprocess.STDOUT)

    waited = 0
    while not is_server_running():
        time.sleep(2)
        waited += 2
        ret = proc.poll()
        if ret is not None:
            log_out.flush(); log_out.close()
            tail = ""
            try:
                with open(COMFYUI_LOG_PATH, "r", encoding="utf-8", errors="ignore") as f:
                    tail = "".join(f.readlines()[-35:])
            except Exception:
                tail = "Không đọc được log."
            raise RuntimeError(f"❌ ComfyUI crash khi khởi động (Exit: {ret}):\n{tail}")
        if waited > boot_timeout:
            log_out.flush(); log_out.close()
            raise RuntimeError(f"⏰ Server ComfyUI không phản hồi sau {boot_timeout}s!")

    _SERVER_STATE["running_low_vram"] = low_vram
    _SERVER_STATE["custom_nodes_mtime"] = current_mtime


def free_comfyui_memory():
    """Hủy queue hiện tại và giải phóng GPU VRAM."""
    for endpoint, payload in [
        ("interrupt", b"{}"),
        ("queue", json.dumps({"clear": True}).encode()),
        ("free", json.dumps({"unload_models": True, "free_memory": True}).encode()),
    ]:
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:8188/{endpoint}", data=payload,
                headers={"Content-Type": "application/json"}
            )
            urllib.request.urlopen(req, timeout=5)
        except Exception:
            pass
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass
    return "🟢 Đã dọn dẹp hàng đợi và giải phóng GPU VRAM!"


def read_server_log():
    if not os.path.exists(COMFYUI_LOG_PATH):
        return "ℹ️ Chưa có file log."
    try:
        with open(COMFYUI_LOG_PATH, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
        return "".join(lines[-40:]) if lines else "ℹ️ Log rỗng."
    except Exception as e:
        return f"⚠️ Lỗi đọc log: {e}"


# ==============================================================================
# HÀM XỬ LÝ VIDEO & HẬU KỲ
# ==============================================================================
def snap_fps_safe(fps):
    try:
        fps = float(fps)
    except (TypeError, ValueError):
        fps = 24.0
    return 24.0 if abs(fps - 24.0) < 1.0 else max(8.0, round(fps))


def half_dims(width, height):
    def snap_half_up(v):
        return max(32, int(math.ceil(int(v) / 2.0 / 32.0)) * 32)
    return snap_half_up(width), snap_half_up(height)


def safe_dims(width, height):
    def snap_up(v):
        return max(256, int(math.ceil(int(v) / 32.0)) * 32)
    return snap_up(width), snap_up(height)


def parse_aspect_ratio(ratio_str):
    if "9:16" in ratio_str:
        return 720, 1280
    if "1:1" in ratio_str:
        return 720, 720
    if "832x480" in ratio_str:
        return 832, 480
    if "480x832" in ratio_str:
        return 480, 832
    if "1536x864" in ratio_str:
        return 1536, 864
    if "864x1536" in ratio_str:
        return 864, 1536
    return 1280, 720


def get_seed(v_seed):
    try:
        if v_seed is None:
            return 0
        s = int(v_seed)
        return s if s >= 0 else random.randint(1, 999_999_999)
    except (TypeError, ValueError):
        return 0


def apply_quality_wrapping(prompt, use_wrap=True):
    if not use_wrap or not prompt or not prompt.strip():
        return prompt
    p = prompt.strip()
    return f"{QUALITY_PREFIX}{p}{QUALITY_SUFFIX}"


def clean_visual_prompt_for_relay(prompt):
    """
    1. Cắt bỏ các khối metadata Audio / Sound / Speech / Voiceover rời rạc ở đuôi prompt.
    2. Giữ lại các câu thoại diễn xuất trong ngoặc kép ở Shot 1 và Shot 2 để Text Encoder điều hướng khẩu hình và cử động nói của nhân vật.
    3. Chuyển đổi các cú máy 2 shot (vd: First 4 seconds ... At precisely 4 seconds ...) thành cú pháp nhịp 'Shot 1 | Shot 2' cho PromptRelayEncode.
    """
    if not prompt or not prompt.strip():
        return ""
    p = prompt.strip()

    # Cắt bỏ thẻ phân cảnh độc lập nếu còn sót: [Scene 1], [Phân cảnh 1]
    p = re.sub(r"\[(?:Scene|Phân\s*cảnh|Cảnh)\s*\d+[^\]]*\]\s*", "", p, flags=re.IGNORECASE).strip()

    # Cắt bỏ phần Audio/Speech metadata block ở cuối (nếu có nhãn Audio: hoặc Speech: đứng riêng ở đuôi)
    p = re.split(r"(?i)\b(?:Audio|Sound effects|SFX)\s*[:：]|(?:音频|音效)\s*[:：]", p)[0].strip()
    p = re.split(r"(?i)\b(?:Speech|Voiceover|Narration|Lời thoại|Thuyết minh|Dialogue)\s*(?:\([^)]*\))?\s*[:：]", p)[0].strip()

    # Nhận diện điểm chuyển cảnh (Giây thứ 4 hoặc giữa 2 shot)
    split_pattern = r"(?i)(?:[,\.，。\s]+)(?:At precisely (?:4 seconds|00:04)|At 4 seconds|Chuyển cảnh (?:tại |ở |\(|\:)?00:04\)?|后4秒[：:]?|第4秒[：:]?)[,\s:：]*"
    parts = re.split(split_pattern, p, maxsplit=1)

    if len(parts) == 2:
        shot1 = parts[0].strip()
        shot2 = parts[1].strip()
        shot1 = re.sub(r"(?i)\b(?:First 4 seconds|前4秒)\s*[:：]\s*", "", shot1).strip()
        return f"{shot1} | {shot2}"

    return p


def parse_actor_descriptions(text):
    """
    Tách các khối mô tả cho Act 1 -> Act 5 và Background.
    Nhận diện qua nhãn 'Image X:', 'Act X:', 'Pic X:' hoặc theo thứ tự khối.
    """
    if not text or not text.strip():
        return {}
    blocks = [b.strip() for b in re.split(r"\n[ \t]*\n+", text.strip()) if b.strip()]
    desc_map = {}
    default_order = ["act1", "act2", "act3", "act4", "act5", "bg"]

    for i, b in enumerate(blocks):
        m = re.match(r"^(?:Image|Pic|Act)\s*([1-5])[\s*:\-]\s*(.*)$", b, re.IGNORECASE | re.DOTALL)
        if m:
            act_num = m.group(1)
            desc_content = m.group(2).strip()
            desc_map[f"act{act_num}"] = desc_content
            continue

        m_bg = re.match(r"^(?:Background|BG|Bối cảnh)[\s*:\-]\s*(.*)$", b, re.IGNORECASE | re.DOTALL)
        if m_bg:
            desc_map["bg"] = m_bg.group(1).strip()
            continue

        if i < len(default_order):
            key = default_order[i]
            if key not in desc_map:
                desc_map[key] = b
    return desc_map


def format_msr_actor_descriptions_dynamic(text, active_present, cur_bg):
    """
    Chuẩn hóa mô tả nhân vật cho PromptRelayEncode:
    - active_present: list tuple [ (act_key, file_name, label), ... ]
    - Đánh số Image 1:, Image 2:, Image 3:... tương ứng với các slot nạp vào ComfyUI
    - Thêm Background: nếu có bối cảnh
    """
    if not text or not text.strip():
        return ""
    desc_map = parse_actor_descriptions(text)
    relay_lines = []

    for idx, (key, _, _) in enumerate(active_present, 1):
        desc = desc_map.get(key, "")
        if desc:
            clean_desc = re.sub(r"^(?:Image|Pic|Act)\s*\d+[\s*:\-]\s*", "", desc).strip()
            relay_lines.append(f"Image {idx}: {clean_desc}")
        else:
            relay_lines.append(f"Image {idx}: Character {key}")

    if cur_bg and desc_map.get("bg"):
        clean_bg = re.sub(r"^(?:Background|BG|Bối cảnh)[\s*:\-]\s*", "", desc_map["bg"]).strip()
        relay_lines.append(f"Background: {clean_bg}")

    return "\n\n".join(relay_lines)


def extract_cast_tag(prompt):
    """
    Trích xuất thẻ chỉ định nhân vật và phân cảnh trong prompt, ví dụ:
    [Scene 1 | Cast: Act 1], [Scene 2, Cast: 1, 3], [Cast: Act 1, Act 3, Act 5],
    [Act: 1, 2], [Actors: 1, 4], [Nhân vật: 1, 3, 5]
    Trả về: (dict_active_actors, prompt_sau_khi_xoa_the)
    """
    if not prompt or not prompt.strip():
        return None, prompt

    # Bắt các dạng kết hợp phân cảnh và cast: [Scene 1 | Cast: Act 1], [Phân cảnh 1 | Cast: 1, 3]
    tag_pattern = r"\[(?:(?:Scene|Phân\s*cảnh|Cảnh)\s*\d+\s*[\|\,\;]\s*)?(?:Cast|Actors?|Acts?|Nhân\s*vật|Slots?)\s*[:=]\s*([^\]]+)\]"
    match = re.search(tag_pattern, prompt, re.IGNORECASE)
    cleaned_prompt = prompt
    tag_content = ""
    if match:
        tag_content = match.group(1).lower().strip()
        cleaned_prompt = re.sub(tag_pattern, "", cleaned_prompt, count=1, flags=re.IGNORECASE).strip()
    else:
        simple_pattern = r"\[(?:Cast|Actors?|Acts?|Nhân\s*vật|Slots?)\s*[:=]\s*([^\]]+)\]"
        m_simple = re.search(simple_pattern, prompt, re.IGNORECASE)
        if m_simple:
            tag_content = m_simple.group(1).lower().strip()
            cleaned_prompt = re.sub(simple_pattern, "", cleaned_prompt, count=1, flags=re.IGNORECASE).strip()

    # Xóa cả thẻ [Scene X] đứng độc lập nếu còn sót
    cleaned_prompt = re.sub(r"\[(?:Scene|Phân\s*cảnh|Cảnh)\s*\d+[^\]]*\]\s*", "", cleaned_prompt, flags=re.IGNORECASE).strip()

    if not tag_content:
        return None, cleaned_prompt

    active = {f"act{i}": False for i in range(1, 6)}
    active["bg"] = True

    # 1. Kiểm tra số 1 -> 5
    for i in range(1, 6):
        if re.search(rf"\b(?:act|pic|image|số)?\s*{i}\b", tag_content):
            active[f"act{i}"] = True

    # 2. Kiểm tra tên nhân vật
    if any(k in tag_content for k in ["kuro", "lạc phong", "mèo", "cat"]):
        active["act1"] = True
    if any(k in tag_content for k in ["aria", "cáo", "fox", "cửu vĩ"]):
        active["act2"] = True
    if any(k in tag_content for k in ["fenris", "sói", "wolf"]):
        active["act3"] = True
    if any(k in tag_content for k in ["balthazar", "sư tử", "lion"]):
        active["act4"] = True
    if any(k in tag_content for k in ["malakor", "quạ", "raven"]):
        active["act5"] = True

    # Kiểm tra tắt bối cảnh nếu có yêu cầu
    if any(k in tag_content for k in ["no bg", "không bg", "không bối cảnh", "no background"]):
        active["bg"] = False

    return active, cleaned_prompt


def extract_scene_speech(prompt, scene_index=1):
    """
    Trích xuất lời thoại tiếng Việt chuẩn của phân cảnh X:
    - scene_idx: số thứ tự phân cảnh (ví dụ: 1 đến 10)
    - shot1_text: lời thoại shot 1 [00:00-00:04]
    - shot2_text: lời thoại shot 2 [00:04-00:08]
    - full_speech: toàn bộ câu thoại tiếng Việt gộp
    - has_speech: True nếu tìm thấy lời thoại
    """
    if not prompt or not prompt.strip():
        return {"scene_idx": scene_index, "shot1_text": "", "shot2_text": "", "full_speech": "", "has_speech": False}

    m_scene = re.search(r"\[(?:Scene|Phân\s*cảnh|Cảnh)\s*([0-9]+)", prompt, re.IGNORECASE)
    scene_idx = int(m_scene.group(1)) if m_scene else scene_index

    # 1. Bắt theo định dạng mốc thời gian chuẩn: [00:00-00:04] "..." [00:04-00:08] "..."
    m_s1 = re.search(r"\[00:00\s*-\s*00:04\]\s*[\"“]([^\"”]+)[\"”]", prompt)
    m_s2 = re.search(r"\[00:04\s*-\s*00:08\]\s*[\"“]([^\"”]+)[\"”]", prompt)

    shot1_text = m_s1.group(1).strip() if m_s1 else ""
    shot2_text = m_s2.group(1).strip() if m_s2 else ""

    # 2. Nếu không có timestamp, chỉ trích xuất khi có khối Speech/Voiceover/Lời thoại/Dialogue tường minh
    # (tránh cắt nhầm thoại native trong ngoặc kép của prompt tiếng Anh LTX-2.5)
    if not shot1_text and not shot2_text:
        speech_match = re.search(r"(?i)\b(?:Speech|Voiceover|Lời thoại|Dialogue)\b[^:\n]*[:=]\s*(.*)", prompt)
        if speech_match:
            quotes = re.findall(r"[\"“]([^\"”]{6,})[\"”]", speech_match.group(1))
            if len(quotes) >= 2:
                shot1_text = quotes[0].strip()
                shot2_text = quotes[1].strip()
            elif len(quotes) == 1:
                shot1_text = quotes[0].strip()

    full_speech = " ".join(filter(None, [shot1_text, shot2_text]))
    return {
        "scene_idx": scene_idx,
        "shot1_text": shot1_text,
        "shot2_text": shot2_text,
        "full_speech": full_speech,
        "has_speech": bool(full_speech),
    }


def detect_active_actors_for_scene(prompt, relay_desc=""):
    """
    Tự động nhận diện những Act nào xuất hiện trong phân cảnh dựa trên từ khóa kịch bản.
    Ngăn chặn việc các nhân vật khác bị ép vào sai phân cảnh.
    """
    p_lower = prompt.lower()
    patterns = {
        "act1": [r"\bimage\s*1\b", r"\bpic\s*1\b", r"\bact\s*1\b", r"kuro", r"mèo", r"cat", r"lạc phong", r"strategist", r"tom cat", r"tomcat", r"feline", r"黑猫", r"骆峰"],
        "act2": [r"\bimage\s*2\b", r"\bpic\s*2\b", r"\bact\s*2\b", r"aria", r"cáo", r"fox", r"hồ ly", r"nine-tailed", r"cửu vĩ", r"bạch hồ", r"狐狸", r"阿莉亚", r"九尾"],
        "act3": [r"\bimage\s*3\b", r"\bpic\s*3\b", r"\bact\s*3\b", r"fenris", r"sói", r"wolf", r"wolves", r"frost wolf", r"cự lang", r"狼", r"芬里斯"],
        "act4": [r"\bimage\s*4\b", r"\bpic\s*4\b", r"\bact\s*4\b", r"balthazar", r"sư tử", r"lion", r"iron lion", r"magitech lion", r"巴尔萨泽", r"狮子"],
        "act5": [r"\bimage\s*5\b", r"\bpic\s*5\b", r"\bact\s*5\b", r"malakor", r"quạ", r"raven", r"sorcerer", r"hắc quạ", r"cự quạ", r"noxis", r"乌鸦", r"马拉科尔"],
    }

    if relay_desc and relay_desc.strip():
        desc_map = parse_actor_descriptions(relay_desc)
        for act_key, desc in desc_map.items():
            if act_key in patterns:
                words = re.findall(r"[\w\u00C0-\u1EF9]+", desc)
                keywords = [w.lower() for w in words if len(w) >= 4 and w.lower() not in ["image", "bối", "cảnh", "nhân", "vật"]]
                patterns[act_key].extend([rf"\b{re.escape(k)}\b" for k in keywords[:5]])

    active = {}
    for slot, kws in patterns.items():
        active[slot] = any(re.search(kw, p_lower) for kw in kws)

    # Nếu không match slot nào, mặc định nạp Act 1 (nhân vật chính)
    if not any(active.values()):
        active["act1"] = True
    active["bg"] = True
    return active


def is_reference_sheet_prompt(text):
    lower = text.lower()
    ref_kw = [
        "master reference sheet", "master model sheet", "character model sheet",
        "turnaround view", "3 turnaround views", "front view, three-quarter",
        "inset callout", "model sheet of", "nạp vào pic", "msr slot: pic",
        "角色设定图", "三视图", "主参考设定图", "三视角", "角色主模型表",
    ]
    if any(k in lower for k in ref_kw):
        if not any(k in lower for k in ["first 4 seconds", "at precisely", "chuyển cảnh", "前4秒", "00:00", "shot 1"]):
            return True
        if lower.startswith(("complete anime character", "anime character master", "动漫角色终极主参考设定图", "角色设定图")):
            return True
    return False


def split_prompts(text):
    """
    Tách các phân cảnh thông minh:
    - Tự động bỏ qua các đoạn Character Reference Sheet / Model Sheet (nếu người dùng copy nhầm cả mô tả tạo ảnh nhân vật).
    - Bỏ qua các vạch chia '---' hoặc '===' và bóc các khối ```text ... ```.
    - Loại bỏ tiêu đề phân cảnh (vd: '### Phân cảnh 1: ...') chỉ giữ lại prompt quay phim thực tế.
    - Làm sạch các tham số Midjourney như '--ar 16:9'.
    """
    if not text or not text.strip():
        return []
    norm = text.replace("\r\n", "\n").replace("\r", "\n")
    norm = re.sub(r"```[a-zA-Z0-9_-]*", "", norm)

    raw_blocks = re.split(r"\n[ \t]*\n+", norm.strip())
    all_cleaned = []
    video_prompts = []

    for b in raw_blocks:
        b = b.strip()
        if not b or re.match(r"^[-=*]{3,}$", b):
            continue

        lines = b.split("\n")
        if lines[0].strip().startswith(("#", "**Cảnh", "**Scene", "**Phân cảnh", "**Prompt", "**第")) and len(lines) > 1:
            rest = "\n".join(lines[1:]).strip()
            if len(rest) > 20:
                b = rest

        if b.startswith(("#", ">", "|", "Dùng các prompt", "Để đạt tính", "edge-tts", "Bạn có thể", "*")) or "edge-tts" in b:
            continue

        b_clean = re.sub(r"--(?:ar|v|stylize|s|weird|c|no)\s+[^\s]+", "", b).strip()
        if not b_clean:
            continue

        all_cleaned.append(b_clean)
        if not is_reference_sheet_prompt(b_clean):
            video_prompts.append(b_clean)

    return video_prompts if video_prompts else all_cleaned


def ensure_lora_symlinks():
    """Tự động đồng bộ LoRA giữa models/loras/ và models/loras/ltx2.5/ để ComfyUI nhận diện cả 2 vị trí."""
    try:
        lora_dir = os.path.join(COMFYUI_DIR, "models", "loras")
        sub_dir = os.path.join(lora_dir, "ltx2.5")
        os.makedirs(sub_dir, exist_ok=True)
        sync_files = [
            "LTX-2.5-Licon-MSR-V2.safetensors",
            "LTX-2.5-Licon-MSR-V1.safetensors",
            "ltx-2.5-22b-distilled-lora-450-bf16.safetensors",
            "ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors",
        ]
        for f_name in sync_files:
            src_sub = os.path.join(sub_dir, f_name)
            dst_root = os.path.join(lora_dir, f_name)
            if os.path.exists(src_sub) and not os.path.exists(dst_root):
                try:
                    os.symlink(src_sub, dst_root)
                except Exception:
                    shutil.copy2(src_sub, dst_root)
            elif os.path.exists(dst_root) and not os.path.exists(src_sub):
                try:
                    os.symlink(dst_root, src_sub)
                except Exception:
                    shutil.copy2(dst_root, src_sub)
    except Exception:
        pass


def _get_hf_token():
    """Lấy HF_TOKEN từ biến môi trường hoặc Colab Secrets."""
    tok = os.environ.get("HF_TOKEN", "")
    if not tok:
        try:
            from google.colab import userdata
            tok = userdata.get("HF_TOKEN") or ""
        except Exception:
            pass
    return tok


def ensure_upscaler_symlinks():
    """Đồng bộ symlink giữa models/latent_upscale_models/ và models/upscale_models/."""
    try:
        lu_dir = os.path.join(COMFYUI_DIR, "models", "latent_upscale_models")
        u_dir = os.path.join(COMFYUI_DIR, "models", "upscale_models")
        os.makedirs(lu_dir, exist_ok=True)
        os.makedirs(u_dir, exist_ok=True)
        src = os.path.join(lu_dir, SPATIAL_UPSCALER_FILENAME)
        dst = os.path.join(u_dir, SPATIAL_UPSCALER_FILENAME)
        if os.path.exists(src) and not os.path.exists(dst):
            try: os.symlink(src, dst)
            except Exception: shutil.copy2(src, dst)
        elif os.path.exists(dst) and not os.path.exists(src):
            try: os.symlink(dst, src)
            except Exception: shutil.copy2(dst, src)
    except Exception:
        pass


def ensure_spatial_upscaler():
    """Tự động kiểm tra và tải Spatial Upscaler x2 (ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors) nếu chưa có."""
    upscale_dir = os.path.join(COMFYUI_DIR, "models", "latent_upscale_models")
    os.makedirs(upscale_dir, exist_ok=True)
    target = os.path.join(upscale_dir, SPATIAL_UPSCALER_FILENAME)
    if os.path.exists(target) and os.path.getsize(target) > 1024 * 1024 * 5:
        ensure_upscaler_symlinks()
        return True

    hf_token = _get_hf_token()
    header = ["--header", f"Authorization: Bearer {hf_token}"] if hf_token else []
    cmd = [
        "aria2c", "--console-log-level=warn", "-c",
        "-x", "8", "-s", "8", "-k", "1M",
        "-d", upscale_dir, "-o", SPATIAL_UPSCALER_FILENAME,
    ] + header + [SPATIAL_UPSCALER_URL]
    try:
        subprocess.run(cmd, capture_output=True, text=True)
    except Exception:
        pass

    if not (os.path.exists(target) and os.path.getsize(target) > 1024 * 1024 * 5):
        try:
            from huggingface_hub import hf_hub_download
            hf_hub_download(
                repo_id="Lightricks/LTX-2.5",
                filename=f"latent_upscale_models/{SPATIAL_UPSCALER_FILENAME}",
                local_dir=upscale_dir,
                token=hf_token or None,
            )
            downloaded = os.path.join(upscale_dir, "latent_upscale_models", SPATIAL_UPSCALER_FILENAME)
            if os.path.exists(downloaded) and not os.path.exists(target):
                shutil.move(downloaded, target)
        except Exception:
            try:
                import urllib.request
                req = urllib.request.Request(SPATIAL_UPSCALER_URL, headers={"User-Agent": "Mozilla/5.0"})
                if hf_token:
                    req.add_header("Authorization", f"Bearer {hf_token}")
                with urllib.request.urlopen(req, timeout=120) as resp, open(target, "wb") as f:
                    shutil.copyfileobj(resp, f)
            except Exception:
                pass

    ensure_upscaler_symlinks()
    ok = os.path.exists(target) and os.path.getsize(target) > 1024 * 1024 * 5
    if not ok:
        print("⚠️ Chú ý: Chưa tải được Spatial Upscaler x2. Vui lòng cấp quyền HuggingFace token!")
    return ok


def ensure_distilled_lora():
    """Tự động tải ltx-2.5-22b-distilled-lora-450-bf16.safetensors nếu chưa có."""
    lora_dir = os.path.join(COMFYUI_DIR, "models", "loras")
    os.makedirs(lora_dir, exist_ok=True)
    target = os.path.join(lora_dir, DISTILLED_LORA_FILENAME)
    if os.path.exists(target) and os.path.getsize(target) > 1024 * 1024 * 10:
        return True

    hf_token = _get_hf_token()
    header = ["--header", f"Authorization: Bearer {hf_token}"] if hf_token else []
    cmd = [
        "aria2c", "--console-log-level=warn", "-c",
        "-x", "8", "-s", "8", "-k", "1M",
        "-d", lora_dir, "-o", DISTILLED_LORA_FILENAME,
    ] + header + [DISTILLED_LORA_URL]
    try:
        subprocess.run(cmd, capture_output=True, text=True)
    except Exception:
        pass

    if not (os.path.exists(target) and os.path.getsize(target) > 1024 * 1024 * 10):
        try:
            from huggingface_hub import hf_hub_download
            hf_hub_download(
                repo_id="Lightricks/LTX-2.5",
                filename=f"loras/{DISTILLED_LORA_FILENAME}",
                local_dir=lora_dir,
                token=hf_token or None,
            )
            downloaded = os.path.join(lora_dir, "loras", DISTILLED_LORA_FILENAME)
            if os.path.exists(downloaded) and not os.path.exists(target):
                shutil.move(downloaded, target)
        except Exception:
            try:
                import urllib.request
                req = urllib.request.Request(DISTILLED_LORA_URL, headers={"User-Agent": "Mozilla/5.0"})
                if hf_token:
                    req.add_header("Authorization", f"Bearer {hf_token}")
                with urllib.request.urlopen(req, timeout=120) as resp, open(target, "wb") as f:
                    shutil.copyfileobj(resp, f)
            except Exception:
                pass

    ensure_lora_symlinks()
    return os.path.exists(target) and os.path.getsize(target) > 1024 * 1024 * 10


def ensure_refine_details_lora():
    """Tự động tải ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors nếu chưa có."""
    lora_dir = os.path.join(COMFYUI_DIR, "models", "loras")
    os.makedirs(lora_dir, exist_ok=True)
    target = os.path.join(lora_dir, REFINE_DETAILS_LORA_FILENAME)
    if os.path.exists(target) and os.path.getsize(target) > 1024 * 1024 * 10:
        ensure_lora_symlinks()
        return True

    hf_token = _get_hf_token()
    header = ["--header", f"Authorization: Bearer {hf_token}"] if hf_token else []
    cmd = [
        "aria2c", "--console-log-level=warn", "-c",
        "-x", "8", "-s", "8", "-k", "1M",
        "-d", lora_dir, "-o", REFINE_DETAILS_LORA_FILENAME,
    ] + header + [REFINE_DETAILS_LORA_URL]
    try:
        subprocess.run(cmd, capture_output=True, text=True)
    except Exception:
        pass

    if not (os.path.exists(target) and os.path.getsize(target) > 1024 * 1024 * 10):
        try:
            from huggingface_hub import hf_hub_download
            hf_hub_download(
                repo_id="Lightricks/LTX-2.5-22b-IC-LoRA-Refine-Details",
                filename=REFINE_DETAILS_LORA_FILENAME,
                local_dir=lora_dir,
                token=hf_token or None,
            )
            downloaded = os.path.join(lora_dir, REFINE_DETAILS_LORA_FILENAME)
            if os.path.exists(downloaded) and not os.path.exists(target):
                shutil.move(downloaded, target)
        except Exception:
            try:
                import urllib.request
                req = urllib.request.Request(REFINE_DETAILS_LORA_URL, headers={"User-Agent": "Mozilla/5.0"})
                if hf_token:
                    req.add_header("Authorization", f"Bearer {hf_token}")
                with urllib.request.urlopen(req, timeout=120) as resp, open(target, "wb") as f:
                    shutil.copyfileobj(resp, f)
            except Exception:
                pass

    ensure_lora_symlinks()
    ok = os.path.exists(target) and os.path.getsize(target) > 1024 * 1024 * 10
    if not ok:
        print("⚠️ Chú ý: Chưa tải được Refine Details LoRA. Đảm bảo đã bấm 'Agree' tại https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Refine-Details và cấp quyền HF_TOKEN!")
    return ok


def ensure_msr_lora_v2():
    """Tự động tải LTX-2.5-Licon-MSR-V2.safetensors (~2.22GB, public) nếu chưa có."""
    sub_dir = os.path.join(COMFYUI_DIR, "models", "loras", "ltx2.5")
    root_dir = os.path.join(COMFYUI_DIR, "models", "loras")
    os.makedirs(sub_dir, exist_ok=True)
    target = os.path.join(sub_dir, MSR_V2_LORA_FILENAME)
    alt = os.path.join(root_dir, MSR_V2_LORA_FILENAME)
    if (os.path.exists(target) and os.path.getsize(target) > 1024 * 1024 * 50) or \
       (os.path.exists(alt) and os.path.getsize(alt) > 1024 * 1024 * 50):
        ensure_lora_symlinks()
        return True

    cmd = [
        "aria2c", "--console-log-level=warn", "-c",
        "-x", "8", "-s", "8", "-k", "1M",
        "-d", sub_dir, "-o", MSR_V2_LORA_FILENAME, MSR_V2_LORA_URL,
    ]
    try:
        subprocess.run(cmd, capture_output=True, text=True)
    except Exception:
        pass

    if not (os.path.exists(target) and os.path.getsize(target) > 1024 * 1024 * 50):
        try:
            req = urllib.request.Request(MSR_V2_LORA_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=300) as resp, open(target, "wb") as f:
                shutil.copyfileobj(resp, f)
        except Exception:
            pass

    ensure_lora_symlinks()
    return os.path.exists(target) and os.path.getsize(target) > 1024 * 1024 * 50


def inspect_msr_guide_schema():
    """
    Truy vấn /object_info/ComfyUILTX25MSRMultiReferenceGuide để kiểm tra các cổng mở rộng của MSR V2
    (như audio_ref1, audio_ref2, audio_latent) nhằm tương thích 100% giữa bản cũ và v1.2.0+.
    """
    schema = {"inputs": set(), "outputs": ["positive", "negative", "latent"]}
    try:
        url = "http://127.0.0.1:8188/object_info/ComfyUILTX25MSRMultiReferenceGuide"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode())
        node_info = data.get("ComfyUILTX25MSRMultiReferenceGuide", {})
        inp = node_info.get("input", {})
        for group in ("required", "optional"):
            if isinstance(inp.get(group), dict):
                schema["inputs"].update(inp[group].keys())
        out_names = node_info.get("output_name") or node_info.get("output")
        if isinstance(out_names, list) and out_names:
            schema["outputs"] = [str(x).lower() for x in out_names]
    except Exception:
        # Mặc định cho phép audio_ref1/audio_ref2 theo chuẩn ComfyUI-LTX2.5-MSR v1.2.0+
        schema["inputs"] = {
            "positive", "negative", "vae", "latent", "msr_parameters",
            "pic1", "pic2", "pic3", "pic4", "background",
            "audio_ref1", "audio_ref2",
        }
    return schema


def _attach_msr_audio_refs(wf, msr_inputs, prefix, avae_ref, audio_ref1_name, audio_ref2_name, schema, audio_latent_ref=None, guide_node_id=None):
    """
    Gắn audio_ref1 / audio_ref2 (AVref ghép với pic1 / pic2) qua LTXVAudioVAEEncode nếu node hỗ trợ.
    Đồng thời tự nhận diện cổng audio_latent (input/output thứ 4) từ /object_info để tương thích mọi bản v1.2+.
    Trả về reference cho audio_latent để nối vào LTXVConcatAVLatent.
    """
    supported = schema.get("inputs", set())
    attached_any = False
    for idx, aud_name in ((1, audio_ref1_name), (2, audio_ref2_name)):
        key = f"audio_ref{idx}"
        if aud_name and (not supported or key in supported):
            load_id = f"{prefix}_load_audref{idx}"
            enc_id = f"{prefix}_enc_audref{idx}"
            if load_id not in wf:
                wf[load_id] = {"class_type": "LoadAudio", "inputs": {"audio": aud_name}}
            if enc_id not in wf:
                wf[enc_id] = {
                    "class_type": "LTXVAudioVAEEncode",
                    "inputs": {"audio": [load_id, 0], "audio_vae": avae_ref},
                }
            msr_inputs[key] = [enc_id, 0]
            attached_any = True

    if audio_latent_ref is not None and "audio_latent" in supported:
        msr_inputs["audio_latent"] = audio_latent_ref
        outs = schema.get("outputs", [])
        if guide_node_id and len(outs) >= 4 and "audio" in outs[3]:
            return [guide_node_id, 3]
    return audio_latent_ref


def resolve_comfy_lora_name(target_name, class_type="ComfyUILTX25MSRICLoRALoader"):
    """
    Tự động truy vấn ComfyUI /object_info để lấy chính xác tên file LoRA
    (khắc phục lỗi Validation khi file nằm trong subfolder 'ltx2.5/' hoặc thư mục gốc).
    """
    if not target_name:
        return target_name
    ensure_lora_symlinks()
    base_target = os.path.basename(target_name)
    try:
        url = f"http://127.0.0.1:8188/object_info/{class_type}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode())
        opts = data.get(class_type, {}).get("input", {}).get("required", {}).get("lora_name", [[]])[0]
        if isinstance(opts, list) and opts:
            # 1. Khớp chính xác
            if target_name in opts:
                return target_name
            # 2. Khớp theo base filename (vd: 'ltx2.5/LTX-2.5-Licon-MSR-V1.safetensors')
            for opt in opts:
                if opt == base_target or os.path.basename(opt) == base_target or opt.endswith("/" + base_target) or opt.endswith("\\" + base_target):
                    return opt
            # 3. Khớp không phân biệt hoa thường
            for opt in opts:
                if base_target.lower() in opt.lower():
                    return opt
            # 4. Tìm kiếm từ khóa MSR / Licon
            for opt in opts:
                if "msr" in opt.lower() or "licon" in opt.lower():
                    return opt
    except Exception:
        pass

    # Fallback kiểm tra file system thực tế trên Colab
    lora_dir = os.path.join(COMFYUI_DIR, "models", "loras")
    if os.path.exists(os.path.join(lora_dir, "ltx2.5", base_target)):
        return f"ltx2.5/{base_target}"
    if os.path.exists(os.path.join(lora_dir, base_target)):
        return base_target
    return target_name


def ensure_clip_symlinks():
    """Đồng bộ symlink giữa models/text_encoders/ và models/clip/ để CLIPLoader luôn nhận diện được."""
    try:
        te_dir = os.path.join(COMFYUI_DIR, "models", "text_encoders")
        clip_dir = os.path.join(COMFYUI_DIR, "models", "clip")
        os.makedirs(te_dir, exist_ok=True)
        os.makedirs(clip_dir, exist_ok=True)
        sync_files = [
            TEXT_ENCODER_BF16_FILENAME,
            TEXT_ENCODER_INT8_FILENAME,
        ]
        for f_name in sync_files:
            te_path = os.path.join(te_dir, f_name)
            clip_path = os.path.join(clip_dir, f_name)
            if os.path.exists(te_path) and not os.path.exists(clip_path):
                try:
                    os.symlink(te_path, clip_path)
                except Exception:
                    shutil.copy2(te_path, clip_path)
            elif os.path.exists(clip_path) and not os.path.exists(te_path):
                try:
                    os.symlink(clip_path, te_path)
                except Exception:
                    shutil.copy2(clip_path, te_path)
    except Exception:
        pass


def ensure_text_encoder(filename=None):
    """Kiểm tra và tự động tải Text Encoder (gemma4 bf16 hoặc int8) nếu chưa có."""
    if not filename:
        filename = TEXT_ENCODER_FILENAME

    clean_filename = (
        TEXT_ENCODER_INT8_FILENAME
        if "int8" in str(filename).lower()
        else TEXT_ENCODER_BF16_FILENAME
    )

    te_dir = os.path.join(COMFYUI_DIR, "models", "text_encoders")
    clip_dir = os.path.join(COMFYUI_DIR, "models", "clip")
    os.makedirs(te_dir, exist_ok=True)
    os.makedirs(clip_dir, exist_ok=True)

    target_te = os.path.join(te_dir, clean_filename)
    target_clip = os.path.join(clip_dir, clean_filename)

    if (os.path.exists(target_te) and os.path.getsize(target_te) > 1024 * 1024 * 10) or \
       (os.path.exists(target_clip) and os.path.getsize(target_clip) > 1024 * 1024 * 10):
        ensure_clip_symlinks()
        return clean_filename

    url = (
        TEXT_ENCODER_BF16_URL
        if clean_filename == TEXT_ENCODER_BF16_FILENAME
        else TEXT_ENCODER_INT8_URL
    )

    hf_token = _get_hf_token()
    header = ["--header", f"Authorization: Bearer {hf_token}"] if hf_token else []
    cmd = [
        "aria2c", "--console-log-level=warn", "-c",
        "-x", "8", "-s", "8", "-k", "1M",
        "-d", te_dir, "-o", clean_filename,
    ] + header + [url]
    try:
        subprocess.run(cmd, capture_output=True, text=True)
    except Exception:
        pass

    if not (os.path.exists(target_te) and os.path.getsize(target_te) > 1024 * 1024 * 10):
        try:
            from huggingface_hub import hf_hub_download
            hf_hub_download(
                repo_id="Lightricks/LTX-2.5",
                filename=f"text_encoders/{clean_filename}",
                local_dir=te_dir,
                token=hf_token or None,
            )
            downloaded = os.path.join(te_dir, "text_encoders", clean_filename)
            if os.path.exists(downloaded) and not os.path.exists(target_te):
                shutil.move(downloaded, target_te)
        except Exception:
            try:
                import urllib.request
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                if hf_token:
                    req.add_header("Authorization", f"Bearer {hf_token}")
                with urllib.request.urlopen(req, timeout=300) as resp, open(target_te, "wb") as f:
                    shutil.copyfileobj(resp, f)
            except Exception:
                pass

    ensure_clip_symlinks()
    return clean_filename


def resolve_comfy_clip_name(target_name=None):
    """
    Tự động truy vấn ComfyUI /object_info/CLIPLoader để lấy chính xác tên file CLIP/Text Encoder
    (khắc phục lỗi Validation khi file nằm trong text_encoders/ hoặc clip/).
    """
    if not target_name:
        target_name = TEXT_ENCODER_FILENAME

    clean_target = (
        TEXT_ENCODER_INT8_FILENAME
        if "int8" in str(target_name).lower()
        else TEXT_ENCODER_BF16_FILENAME
    )
    base_target = os.path.basename(clean_target)
    ensure_clip_symlinks()

    try:
        url = "http://127.0.0.1:8188/object_info/CLIPLoader"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode())
        opts = data.get("CLIPLoader", {}).get("input", {}).get("required", {}).get("clip_name", [[]])[0]
        if isinstance(opts, list) and opts:
            if clean_target in opts:
                return clean_target
            for opt in opts:
                if opt == base_target or os.path.basename(opt) == base_target:
                    return opt
            for opt in opts:
                if base_target.lower() in opt.lower():
                    return opt
    except Exception:
        pass

    for d in [os.path.join(COMFYUI_DIR, "models", "text_encoders"), os.path.join(COMFYUI_DIR, "models", "clip")]:
        if os.path.exists(os.path.join(d, base_target)):
            return base_target
    return clean_target


def find_latest_video(preferred_prefix=None):
    if preferred_prefix:
        mp4_files = glob.glob(f"{OUTPUT_DIR}**/*{preferred_prefix}*.mp4", recursive=True)
        if mp4_files:
            return max(mp4_files, key=os.path.getmtime)
    mp4_files = glob.glob(f"{OUTPUT_DIR}**/*.mp4", recursive=True)
    if not mp4_files:
        return None
    return max(mp4_files, key=os.path.getmtime)


def find_latest_latent(prefix_substring):
    """Tìm file .latent mới nhất do SaveLatent xuất ra trong ComfyUI/output/."""
    candidates = glob.glob(f"{OUTPUT_DIR}**/*{prefix_substring}*.latent", recursive=True)
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


def trim_ref_frames(video_path, target_duration_s, fps):
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
           "-show_entries", "format=duration", "-of", "csv=p=0", video_path]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        actual = float(res.stdout.strip())
    except Exception:
        return video_path
    if actual <= target_duration_s + 0.1:
        return video_path
    trim_start = actual - target_duration_s
    trimmed_path = video_path.rsplit(".", 1)[0] + "_trimmed.mp4"
    cmd_trim = ["ffmpeg", "-y", "-ss", f"{trim_start:.4f}", "-i", video_path,
                "-c:v", "libx264", "-c:a", "aac", "-pix_fmt", "yuv420p", trimmed_path]
    if subprocess.run(cmd_trim, capture_output=True).returncode == 0 and os.path.exists(trimmed_path):
        return trimmed_path
    return video_path


def concat_videos(video_list, out_name):
    concat_file = os.path.join(OUTPUT_DIR, f"concat_{out_name}.txt")
    with open(concat_file, "w") as f:
        for vid in video_list:
            f.write(f"file '{os.path.abspath(vid)}'\n")
    final_output = os.path.join(OUTPUT_DIR, f"{out_name}_{int(time.time())}.mp4")
    cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_file,
           "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", final_output]
    subprocess.run(cmd, capture_output=True)
    if os.path.exists(final_output):
        try: os.remove(concat_file)
        except OSError: pass
        return final_output
    return video_list[-1]


def generate_speech_audio_edge_tts(text, voice="vi-VN-NamMinhNeural", rate="+15%", out_path=None):
    """Tạo file âm thanh thuyết minh tiếng Việt tự động bằng edge-tts."""
    if not text or not text.strip():
        return None
    if not out_path:
        out_path = os.path.join(OUTPUT_DIR, f"speech_{int(time.time())}_{random.randint(100,999)}.mp3")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    try:
        import asyncio
        import edge_tts
        async def _gen():
            comm = edge_tts.Communicate(text.strip(), voice=voice, rate=rate)
            await comm.save(out_path)
        asyncio.run(_gen())
        if os.path.exists(out_path) and os.path.getsize(out_path) > 100:
            return out_path
    except Exception as e:
        print(f"⚠️ Lỗi Edge-TTS: {e}")
    return None


def mux_speech_to_video(video_path, audio_path, out_path=None):
    """Ghép hoặc hòa trộn audio thuyết minh vào video bằng ffmpeg (đồng bộ độ dài video)."""
    if not audio_path or not os.path.exists(audio_path):
        return video_path
    if not out_path:
        out_path = video_path.rsplit(".", 1)[0] + "_voiced.mp4"
    try:
        probe_cmd = ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type", "-of", "csv=p=0", video_path]
        probe_res = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=10)
        has_orig_audio = bool(probe_res.stdout.strip())

        if has_orig_audio:
            # Hòa trộn: Voiceover (volume 1.3), âm thanh môi trường gốc LTX-2.5 (volume 0.3)
            filter_complex = "[0:a]volume=0.3[a0];[1:a]volume=1.3[a1];[a0][a1]amix=inputs=2:duration=first:dropout_transition=2[aout]"
            cmd = [
                "ffmpeg", "-y", "-i", video_path, "-i", audio_path,
                "-filter_complex", filter_complex,
                "-map", "0:v:0", "-map", "[aout]",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-shortest", out_path
            ]
        else:
            cmd = [
                "ffmpeg", "-y", "-i", video_path, "-i", audio_path,
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-shortest", out_path
            ]
        run_res = subprocess.run(cmd, capture_output=True, timeout=60)
        if run_res.returncode == 0 and os.path.exists(out_path):
            return out_path
    except Exception as e:
        print(f"⚠️ Lỗi mux speech audio: {e}")
    return video_path


# ==============================================================================
# HÀM GỬI PROMPT & THEO DÕI TIẾN TRÌNH COMFYUI
# ==============================================================================
def submit_and_wait_gen(workflow, scene_label="", max_wait_seconds=1800, poll_interval=2):
    data = json.dumps({"prompt": workflow}).encode("utf-8")
    req  = urllib.request.Request("http://127.0.0.1:8188/prompt", data=data)
    try:
        response  = urllib.request.urlopen(req, timeout=30)
        prompt_id = json.loads(response.read())["prompt_id"]
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        free_comfyui_memory()
        raise RuntimeError(f"❌ ComfyUI từ chối workflow: {body[:600]}")
    except Exception as e:
        free_comfyui_memory()
        raise RuntimeError(f"❌ Lỗi gửi API tới ComfyUI: {e}")

    waited = 0
    while waited < max_wait_seconds:
        try:
            req_history = urllib.request.Request(f"http://127.0.0.1:8188/history/{prompt_id}")
            with urllib.request.urlopen(req_history, timeout=10) as resp:
                hist_data = json.loads(resp.read().decode("utf-8"))
            if prompt_id in hist_data:
                free_comfyui_memory()
                yield True, prompt_id, "Hoàn tất!"
                return

            # Đọc log tiến trình
            prog_text = "Đang chạy sampling..."
            if os.path.exists(COMFYUI_LOG_PATH):
                with open(COMFYUI_LOG_PATH, "r", encoding="utf-8", errors="ignore") as f:
                    for line in reversed(f.readlines()[-20:]):
                        s = line.strip()
                        if "%" in s or "it/s" in s or "Executing node" in s:
                            prog_text = re.sub(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])', '', s)[:100]
                            break
            yield False, prompt_id, prog_text
        except Exception:
            pass
        time.sleep(poll_interval)
        waited += poll_interval

    free_comfyui_memory()
    raise RuntimeError(f"⏰ Timeout {scene_label} quá {max_wait_seconds // 60} phút!")


# ==============================================================================
# WORKFLOW BUILDER 1: MSR V2 (+ AVref) — HỖ TRỢ NHÁP STAGE 1 (LƯU LATENT) & 2-STAGE
# ==============================================================================
def build_msr_workflow(
    *,
    prompt_relay_desc,
    prompt_main,
    negative_text=None,
    width=1280,
    height=720,
    fps=24,
    duration=10,
    seed=0,
    video_cfg=1.0,
    audio_cfg=1.0,
    msr_lora_name=None,
    msr_lora_strength=1.0,
    pic1_name=None,
    pic2_name=None,
    pic3_name=None,
    pic4_name=None,
    background_name=None,
    audio_ref1_name=None,
    audio_ref2_name=None,
    start_frame_name=None,
    msr_strength=0.7,
    reference_frames="33",
    run_stage2=True,
    save_draft_latents=False,
    draft_tag=None,
    use_distilled_lora=False,
    distilled_lora_strength=1.0,
    text_encoder_name=None,
    use_refine_lora=True,
    refine_lora_strength=0.6,
):
    if negative_text is None:
        negative_text = NEGATIVE_PROMPT_DEFAULT
    target_lora = msr_lora_name or MSR_LORA_FILENAME or MSR_V2_LORA_FILENAME
    actual_msr_lora = resolve_comfy_lora_name(target_lora, "ComfyUILTX25MSRICLoRALoader")
    actual_clip_name = resolve_comfy_clip_name(text_encoder_name or TEXT_ENCODER_FILENAME)
    guide_schema = inspect_msr_guide_schema()
    if seed is None:
        seed = 0

    safe_fps = snap_fps_safe(fps)
    half_w, half_h = half_dims(width, height)

    pic_slot_map = [
        ("pic1", pic1_name),
        ("pic2", pic2_name),
        ("pic3", pic3_name),
        ("pic4", pic4_name),
        ("background", background_name),
    ]

    # ---- Stage 1: Half Resolution (Distilled int8 cố định 8 bước, CFG=1.0) ----
    wf = {
        "S1_unet":  {"class_type": "UNETLoader",  "inputs": {"unet_name": UNET_FILENAME, "weight_dtype": "default"}},
        "S1_clip":  {"class_type": "CLIPLoader",  "inputs": {"clip_name": actual_clip_name, "type": "ltxv", "device": "default"}},
        "S1_vvae":  {"class_type": "VAELoader",   "inputs": {"vae_name": VIDEO_VAE_FILENAME}},
        "S1_avae":  {"class_type": "VAELoader",   "inputs": {"vae_name": AUDIO_VAE_FILENAME}},
    }

    model_s1_ref = ["S1_unet", 0]
    if use_distilled_lora:
        actual_distilled = resolve_comfy_lora_name(DISTILLED_LORA_FILENAME, "LoraLoaderModelOnly")
        wf["S1_distilled_lora"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["S1_unet", 0], "lora_name": actual_distilled, "strength_model": float(distilled_lora_strength)},
        }
        model_s1_ref = ["S1_distilled_lora", 0]

    wf.update({
        "S1_msr_loader": {
            "class_type": "ComfyUILTX25MSRICLoRALoader",
            "inputs": {"model": model_s1_ref, "lora_name": actual_msr_lora, "strength_model": float(msr_lora_strength)},
        },
        "S1_neg_enc":     {"class_type": "CLIPTextEncode", "inputs": {"clip": ["S1_clip", 0], "text": negative_text}},
        "S1_width":       {"class_type": "INTConstant",    "inputs": {"value": half_w}},
        "S1_height":      {"class_type": "INTConstant",    "inputs": {"value": half_h}},
        "S1_fps":         {"class_type": "FloatConstant",  "inputs": {"value": float(safe_fps)}},
        # Chuẩn LTX-2.5: số frame bắt buộc tuân thủ 8k + 1 ở mọi mức FPS (24/25/30)
        "S1_frames_expr": {"class_type": "ComfyMathExpression", "inputs": {"expression": "1 + floor(a*b/8)*8", "values.a": ["S1_fps", 0], "values.b": int(duration)}},
        "S1_empty_vid":   {"class_type": "EmptyLTXVLatentVideo", "inputs": {"width": ["S1_width", 0], "height": ["S1_height", 0], "length": ["S1_frames_expr", 1], "batch_size": 1}},
        "S1_empty_aud":   {"class_type": "LTXVEmptyLatentAudio", "inputs": {"audio_vae": ["S1_avae", 0], "frames_number": ["S1_frames_expr", 1], "frame_rate": ["S1_fps", 0], "batch_size": 1}},
        "S1_relay": {
            "class_type": "PromptRelayEncode",
            "inputs": {
                "model": ["S1_msr_loader", 0], "clip": ["S1_clip", 0], "latent": ["S1_empty_vid", 0],
                "global_prompt": prompt_relay_desc or "", "local_prompts": prompt_main,
                "segment_lengths": "", "epsilon": 0.001,
            },
        },
        "S1_ltxv_cond": {"class_type": "LTXVConditioning", "inputs": {"positive": ["S1_relay", 1], "negative": ["S1_neg_enc", 0], "frame_rate": ["S1_fps", 0]}},
    })

    # MSR V2 Guide Node (+ tùy chọn AVref audio_ref1/audio_ref2 ghép với pic1/pic2)
    msr_s1 = {
        "positive": ["S1_ltxv_cond", 0], "negative": ["S1_ltxv_cond", 1],
        "vae": ["S1_vvae", 0], "latent": ["S1_empty_vid", 0],
        "msr_parameters": ["S1_msr_loader", 1],
        "strength": float(msr_strength), "reference_frames": str(reference_frames),
        "use_tiled_encode": False, "tile_size": 256, "tile_overlap": 0,
    }
    for slot, img in pic_slot_map:
        if img:
            wf[f"S1_load_{slot}"] = {"class_type": "LoadImage", "inputs": {"image": img}}
            msr_s1[slot] = [f"S1_load_{slot}", 0]
    s1_aud_for_concat = _attach_msr_audio_refs(
        wf, msr_s1, "S1", ["S1_avae", 0], audio_ref1_name, audio_ref2_name, guide_schema,
        audio_latent_ref=["S1_empty_aud", 0], guide_node_id="S1_msr_guide",
    )
    wf["S1_msr_guide"] = {"class_type": "ComfyUILTX25MSRMultiReferenceGuide", "inputs": msr_s1}

    # Sampler & Stage 1 Decode
    wf.update({
        "S1_guider":      {"class_type": "LTXVDualCFGGuider",  "inputs": {"model": ["S1_relay", 0], "positive": ["S1_msr_guide", 0], "negative": ["S1_msr_guide", 1], "video_cfg": float(video_cfg), "audio_cfg": float(audio_cfg)}},
        "S1_noise":       {"class_type": "RandomNoise",         "inputs": {"noise_seed": int(seed)}},
        "S1_sampler_sel": {"class_type": "KSamplerSelect",      "inputs": {"sampler_name": "euler_ancestral"}},
        "S1_sigmas":      {"class_type": "ManualSigmas",        "inputs": {"sigmas": SIGMAS_PASS1}},
        "S1_concat_av":   {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": ["S1_msr_guide", 2], "audio_latent": s1_aud_for_concat}},
        "S1_sample":      {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["S1_noise", 0], "guider": ["S1_guider", 0], "sampler": ["S1_sampler_sel", 0], "sigmas": ["S1_sigmas", 0], "latent_image": ["S1_concat_av", 0]}},
        "S1_sep_av":      {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["S1_sample", 0]}},
        "S1_crop_guides": {"class_type": "LTXVCropGuides",      "inputs": {"positive": ["S1_msr_guide", 0], "negative": ["S1_msr_guide", 1], "latent": ["S1_sep_av", 0]}},
        "S1_vae_decode":  {"class_type": "VAEDecode",           "inputs": {"samples": ["S1_crop_guides", 2], "vae": ["S1_vvae", 0]}},
        "S1_aud_decode":  {"class_type": "LTXVAudioVAEDecode",  "inputs": {"samples": ["S1_sep_av", 1], "audio_vae": ["S1_avae", 0]}},
        "S1_create_vid":  {"class_type": "CreateVideo",         "inputs": {"images": ["S1_vae_decode", 0], "audio": ["S1_aud_decode", 0], "fps": float(safe_fps)}},
        "S1_save":        {"class_type": "SaveVideo",           "inputs": {"video": ["S1_create_vid", 0], "filename_prefix": "output/LTX25_MSR_Stage1", "format": "auto", "codec": "auto"}},
    })

    if save_draft_latents:
        tag = draft_tag or f"shot_{int(time.time())}"
        wf["S1_save_vid_latent"] = {
            "class_type": "SaveLatent",
            "inputs": {"samples": ["S1_crop_guides", 2], "filename_prefix": f"msr_drafts/{tag}_vid"},
        }
        wf["S1_save_aud_latent"] = {
            "class_type": "SaveLatent",
            "inputs": {"samples": ["S1_sep_av", 1], "filename_prefix": f"msr_drafts/{tag}_aud"},
        }

    if not run_stage2:
        return wf

    # ---- Stage 2: Spatial Upscale x2 + Áp lại MSR V2 Guide với cùng bộ ref + Refine ----
    s2_model = ["S1_msr_loader", 0]
    if use_refine_lora:
        actual_refine = resolve_comfy_lora_name(REFINE_DETAILS_LORA_FILENAME, "LoraLoaderModelOnly")
        wf["S2_refine_lora"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["S1_msr_loader", 0], "lora_name": actual_refine, "strength_model": float(refine_lora_strength)},
        }
        s2_model = ["S2_refine_lora", 0]

    wf.update({
        "S2_upscale_loader": {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": SPATIAL_UPSCALER_FILENAME}},
        "S2_upsampler":      {"class_type": "LTXVLatentUpsampler",       "inputs": {"samples": ["S1_crop_guides", 2], "upscale_model": ["S2_upscale_loader", 0], "vae": ["S1_vvae", 0]}},
        "S2_relay": {
            "class_type": "PromptRelayEncode",
            "inputs": {
                "model": s2_model, "clip": ["S1_clip", 0], "latent": ["S2_upsampler", 0],
                "global_prompt": prompt_relay_desc or "", "local_prompts": prompt_main,
                "segment_lengths": "", "epsilon": 0.001,
            },
        },
        "S2_ltxv_cond": {
            "class_type": "LTXVConditioning",
            "inputs": {"positive": ["S2_relay", 1], "negative": ["S1_neg_enc", 0], "frame_rate": ["S1_fps", 0]},
        },
    })

    msr_s2 = {
        "positive": ["S2_ltxv_cond", 0], "negative": ["S2_ltxv_cond", 1],
        "vae": ["S1_vvae", 0], "latent": ["S2_upsampler", 0],
        "msr_parameters": ["S1_msr_loader", 1],
        "strength": float(msr_strength), "reference_frames": str(reference_frames),
        "use_tiled_encode": False, "tile_size": 256, "tile_overlap": 0,
    }
    for slot, img in pic_slot_map:
        if img:
            msr_s2[slot] = [f"S1_load_{slot}", 0]
    s2_aud_for_concat = _attach_msr_audio_refs(
        wf, msr_s2, "S1", ["S1_avae", 0], audio_ref1_name, audio_ref2_name, guide_schema,
        audio_latent_ref=["S1_sep_av", 1], guide_node_id="S2_msr_guide",
    )
    wf["S2_msr_guide"] = {"class_type": "ComfyUILTX25MSRMultiReferenceGuide", "inputs": msr_s2}

    # Stage 2 Sampling & Decode: S2_crop_guides nhận trực tiếp conditioning từ S2_msr_guide để cắt sạch reference frames
    wf.update({
        "S2_concat_av":   {"class_type": "LTXVConcatAVLatent",   "inputs": {"video_latent": ["S2_msr_guide", 2], "audio_latent": s2_aud_for_concat}},
        "S2_dual_guider": {"class_type": "LTXVDualCFGGuider",    "inputs": {"model": ["S2_relay", 0], "positive": ["S2_msr_guide", 0], "negative": ["S2_msr_guide", 1], "video_cfg": float(video_cfg), "audio_cfg": float(audio_cfg)}},
        "S2_noise":       {"class_type": "RandomNoise",           "inputs": {"noise_seed": int(seed)}},
        "S2_sampler_sel": {"class_type": "KSamplerSelect",        "inputs": {"sampler_name": "euler"}},
        "S2_sigmas":      {"class_type": "ManualSigmas",          "inputs": {"sigmas": SIGMAS_PASS2}},
        "S2_sample":      {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["S2_noise", 0], "guider": ["S2_dual_guider", 0], "sampler": ["S2_sampler_sel", 0], "sigmas": ["S2_sigmas", 0], "latent_image": ["S2_concat_av", 0]}},
        "S2_sep_av":      {"class_type": "LTXVSeparateAVLatent",  "inputs": {"av_latent": ["S2_sample", 0]}},
        "S2_crop_guides": {"class_type": "LTXVCropGuides",        "inputs": {"positive": ["S2_msr_guide", 0], "negative": ["S2_msr_guide", 1], "latent": ["S2_sep_av", 0]}},
        "S2_vae_tiled":   {"class_type": "VAEDecodeTiled",        "inputs": {"samples": ["S2_crop_guides", 2], "vae": ["S1_vvae", 0], "tile_size": 512, "overlap": 64, "temporal_size": 64, "temporal_overlap": 16}},
        "S2_aud_decode":  {"class_type": "LTXVAudioVAEDecode",   "inputs": {"samples": ["S2_sep_av", 1], "audio_vae": ["S1_avae", 0]}},
        "S2_create_vid":  {"class_type": "CreateVideo",           "inputs": {"images": ["S2_vae_tiled", 0], "audio": ["S2_aud_decode", 0], "fps": float(safe_fps)}},
        "S2_save":        {"class_type": "SaveVideo",             "inputs": {"video": ["S2_create_vid", 0], "filename_prefix": "output/LTX25_MSR_DualStage", "format": "auto", "codec": "auto"}},
    })

    return wf


# ==============================================================================
# WORKFLOW BUILDER 1B: MSR V2 STAGE 2 REFINE ĐỘC LẬP (TỪ LATENT STAGE 1 ĐÃ DUYỆT)
# ==============================================================================
def build_msr_stage2_refine_workflow(
    *,
    vid_latent_filename,
    aud_latent_filename,
    prompt_relay_desc,
    prompt_main,
    negative_text=None,
    fps=24,
    seed=0,
    video_cfg=1.0,
    audio_cfg=1.0,
    msr_lora_name=None,
    msr_lora_strength=1.0,
    pic1_name=None,
    pic2_name=None,
    pic3_name=None,
    pic4_name=None,
    background_name=None,
    audio_ref1_name=None,
    audio_ref2_name=None,
    msr_strength=0.7,
    reference_frames="33",
    use_distilled_lora=False,
    distilled_lora_strength=1.0,
    text_encoder_name=None,
    use_refine_lora=True,
    refine_lora_strength=0.6,
):
    """
    Chạy RIÊNG Stage 2 cho shot đã duyệt ở Stage 1:
    LoadLatent (video + audio) -> LTXVLatentUpsampler x2 -> Áp lại MSR V2 Guide với CÙNG bộ ref -> Refine 4 bước.
    """
    if negative_text is None:
        negative_text = NEGATIVE_PROMPT_DEFAULT
    target_lora = msr_lora_name or MSR_LORA_FILENAME or MSR_V2_LORA_FILENAME
    actual_msr_lora = resolve_comfy_lora_name(target_lora, "ComfyUILTX25MSRICLoRALoader")
    actual_clip_name = resolve_comfy_clip_name(text_encoder_name or TEXT_ENCODER_FILENAME)
    guide_schema = inspect_msr_guide_schema()
    safe_fps = snap_fps_safe(fps)

    pic_slot_map = [
        ("pic1", pic1_name),
        ("pic2", pic2_name),
        ("pic3", pic3_name),
        ("pic4", pic4_name),
        ("background", background_name),
    ]

    wf = {
        "S2_unet": {"class_type": "UNETLoader", "inputs": {"unet_name": UNET_FILENAME, "weight_dtype": "default"}},
        "S2_clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": actual_clip_name, "type": "ltxv", "device": "default"}},
        "S2_vvae": {"class_type": "VAELoader",  "inputs": {"vae_name": VIDEO_VAE_FILENAME}},
        "S2_avae": {"class_type": "VAELoader",  "inputs": {"vae_name": AUDIO_VAE_FILENAME}},
        "S2_load_vid_latent": {"class_type": "LoadLatent", "inputs": {"latent": vid_latent_filename}},
        "S2_load_aud_latent": {"class_type": "LoadLatent", "inputs": {"latent": aud_latent_filename}},
    }

    base_model = ["S2_unet", 0]
    if use_distilled_lora:
        actual_distilled = resolve_comfy_lora_name(DISTILLED_LORA_FILENAME, "LoraLoaderModelOnly")
        wf["S2_distilled_lora"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["S2_unet", 0], "lora_name": actual_distilled, "strength_model": float(distilled_lora_strength)},
        }
        base_model = ["S2_distilled_lora", 0]

    wf["S2_msr_loader"] = {
        "class_type": "ComfyUILTX25MSRICLoRALoader",
        "inputs": {"model": base_model, "lora_name": actual_msr_lora, "strength_model": float(msr_lora_strength)},
    }

    s2_model = ["S2_msr_loader", 0]
    if use_refine_lora:
        actual_refine = resolve_comfy_lora_name(REFINE_DETAILS_LORA_FILENAME, "LoraLoaderModelOnly")
        wf["S2_refine_lora"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["S2_msr_loader", 0], "lora_name": actual_refine, "strength_model": float(refine_lora_strength)},
        }
        s2_model = ["S2_refine_lora", 0]

    wf.update({
        "S2_neg_enc":        {"class_type": "CLIPTextEncode", "inputs": {"clip": ["S2_clip", 0], "text": negative_text}},
        "S2_fps":            {"class_type": "FloatConstant",  "inputs": {"value": float(safe_fps)}},
        "S2_upscale_loader": {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": SPATIAL_UPSCALER_FILENAME}},
        "S2_upsampler":      {"class_type": "LTXVLatentUpsampler", "inputs": {"samples": ["S2_load_vid_latent", 0], "upscale_model": ["S2_upscale_loader", 0], "vae": ["S2_vvae", 0]}},
        "S2_relay": {
            "class_type": "PromptRelayEncode",
            "inputs": {
                "model": s2_model, "clip": ["S2_clip", 0], "latent": ["S2_upsampler", 0],
                "global_prompt": prompt_relay_desc or "", "local_prompts": prompt_main,
                "segment_lengths": "", "epsilon": 0.001,
            },
        },
        "S2_ltxv_cond": {
            "class_type": "LTXVConditioning",
            "inputs": {"positive": ["S2_relay", 1], "negative": ["S2_neg_enc", 0], "frame_rate": ["S2_fps", 0]},
        },
    })

    msr_s2 = {
        "positive": ["S2_ltxv_cond", 0], "negative": ["S2_ltxv_cond", 1],
        "vae": ["S2_vvae", 0], "latent": ["S2_upsampler", 0],
        "msr_parameters": ["S2_msr_loader", 1],
        "strength": float(msr_strength), "reference_frames": str(reference_frames),
        "use_tiled_encode": False, "tile_size": 256, "tile_overlap": 0,
    }
    for slot, img in pic_slot_map:
        if img:
            wf[f"S2_load_{slot}"] = {"class_type": "LoadImage", "inputs": {"image": img}}
            msr_s2[slot] = [f"S2_load_{slot}", 0]
    s2_aud_for_concat = _attach_msr_audio_refs(
        wf, msr_s2, "S2", ["S2_avae", 0], audio_ref1_name, audio_ref2_name, guide_schema,
        audio_latent_ref=["S2_load_aud_latent", 0], guide_node_id="S2_msr_guide",
    )
    wf["S2_msr_guide"] = {"class_type": "ComfyUILTX25MSRMultiReferenceGuide", "inputs": msr_s2}

    wf.update({
        "S2_concat_av":   {"class_type": "LTXVConcatAVLatent",   "inputs": {"video_latent": ["S2_msr_guide", 2], "audio_latent": s2_aud_for_concat}},
        "S2_dual_guider": {"class_type": "LTXVDualCFGGuider",    "inputs": {"model": ["S2_relay", 0], "positive": ["S2_msr_guide", 0], "negative": ["S2_msr_guide", 1], "video_cfg": float(video_cfg), "audio_cfg": float(audio_cfg)}},
        "S2_noise":       {"class_type": "RandomNoise",           "inputs": {"noise_seed": int(seed)}},
        "S2_sampler_sel": {"class_type": "KSamplerSelect",        "inputs": {"sampler_name": "euler"}},
        "S2_sigmas":      {"class_type": "ManualSigmas",          "inputs": {"sigmas": SIGMAS_PASS2}},
        "S2_sample":      {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["S2_noise", 0], "guider": ["S2_dual_guider", 0], "sampler": ["S2_sampler_sel", 0], "sigmas": ["S2_sigmas", 0], "latent_image": ["S2_concat_av", 0]}},
        "S2_sep_av":      {"class_type": "LTXVSeparateAVLatent",  "inputs": {"av_latent": ["S2_sample", 0]}},
        "S2_crop_guides": {"class_type": "LTXVCropGuides",        "inputs": {"positive": ["S2_msr_guide", 0], "negative": ["S2_msr_guide", 1], "latent": ["S2_sep_av", 0]}},
        "S2_vae_tiled":   {"class_type": "VAEDecodeTiled",        "inputs": {"samples": ["S2_crop_guides", 2], "vae": ["S2_vvae", 0], "tile_size": 512, "overlap": 64, "temporal_size": 64, "temporal_overlap": 16}},
        "S2_aud_decode":  {"class_type": "LTXVAudioVAEDecode",   "inputs": {"samples": ["S2_sep_av", 1], "audio_vae": ["S2_avae", 0]}},
        "S2_create_vid":  {"class_type": "CreateVideo",           "inputs": {"images": ["S2_vae_tiled", 0], "audio": ["S2_aud_decode", 0], "fps": float(safe_fps)}},
        "S2_save":        {"class_type": "SaveVideo",             "inputs": {"video": ["S2_create_vid", 0], "filename_prefix": "output/LTX25_MSR_Stage2_Refine", "format": "auto", "codec": "auto"}},
    })
    return wf


# ==============================================================================
# WORKFLOW BUILDER 2: INGREDIENTS IC-LORA (OFFICIAL REFERENCE SHEET)
# ==============================================================================
def build_ingredients_workflow(
    *,
    sheet_image_name,
    positive_prompt,
    negative_prompt=None,
    width=960,
    height=544,
    fps=24,
    duration=5,
    seed=0,
    video_cfg=1.0,
    use_distilled_lora=False,
    distilled_lora_strength=1.0,
    text_encoder_name=None,
):
    if negative_prompt is None:
        negative_prompt = NEGATIVE_PROMPT_DEFAULT
    if seed is None:
        seed = 0

    safe_fps = snap_fps_safe(fps)
    w, h = safe_dims(width, height)
    actual_ing_lora = resolve_comfy_lora_name(INGREDIENTS_LORA_FILENAME, "LTXICLoRALoaderModelOnly")
    actual_clip_name = resolve_comfy_clip_name(text_encoder_name or TEXT_ENCODER_FILENAME)

    wf = {
        "unet":   {"class_type": "UNETLoader",  "inputs": {"unet_name": UNET_FILENAME, "weight_dtype": "default"}},
        "clip":   {"class_type": "CLIPLoader",  "inputs": {"clip_name": actual_clip_name, "type": "ltxv", "device": "default"}},
        "vvae":   {"class_type": "VAELoader",   "inputs": {"vae_name": VIDEO_VAE_FILENAME}},
        "avae":   {"class_type": "VAELoader",   "inputs": {"vae_name": AUDIO_VAE_FILENAME}},
    }

    ing_model = ["unet", 0]
    if use_distilled_lora:
        actual_distilled = resolve_comfy_lora_name(DISTILLED_LORA_FILENAME, "LoraLoaderModelOnly")
        wf["distilled_lora"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["unet", 0], "lora_name": actual_distilled, "strength_model": float(distilled_lora_strength)},
        }
        ing_model = ["distilled_lora", 0]

    wf.update({
        "ic_lora": {
            "class_type": "LTXICLoRALoaderModelOnly",
            "inputs": {"model": ing_model, "lora_name": actual_ing_lora, "strength_model": 1.0},
        },
        "pos_enc": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": positive_prompt}},
        "neg_enc": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": negative_prompt}},
        "cond":    {"class_type": "LTXVConditioning", "inputs": {"positive": ["pos_enc", 0], "negative": ["neg_enc", 0], "frame_rate": float(safe_fps)}},
        "load_sheet": {"class_type": "LoadImage", "inputs": {"image": sheet_image_name}},
        "fps_const":   {"class_type": "FloatConstant", "inputs": {"value": float(safe_fps)}},
        "frames_expr": {"class_type": "ComfyMathExpression", "inputs": {"expression": "1 + floor(a*b/8)*8", "values.a": ["fps_const", 0], "values.b": int(duration)}},
        "empty_vid":   {"class_type": "EmptyLTXVLatentVideo", "inputs": {"width": w, "height": h, "length": ["frames_expr", 1], "batch_size": 1}},
        "empty_aud":   {"class_type": "LTXVEmptyLatentAudio", "inputs": {"audio_vae": ["avae", 0], "frames_number": ["frames_expr", 1], "frame_rate": ["fps_const", 0], "batch_size": 1}},
        "repeat_sheet": {"class_type": "RepeatImageBatch", "inputs": {"image": ["load_sheet", 0], "amount": ["frames_expr", 1]}},
        "ic_guide": {
            "class_type": "LTXAddVideoICLoRAGuide",
            "inputs": {
                "positive": ["cond", 0], "negative": ["cond", 1], "vae": ["vvae", 0],
                "latent": ["empty_vid", 0], "images": ["repeat_sheet", 0],
                "lora_strength": 1.0, "img_compression": 0.0, "bypass": True,
            },
        },
        "concat_av": {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": ["ic_guide", 2], "audio_latent": ["empty_aud", 0]}},
        "guider":    {"class_type": "CFGGuider", "inputs": {"model": ["ic_lora", 0], "positive": ["ic_guide", 0], "negative": ["ic_guide", 1], "cfg": float(video_cfg)}},
        "noise":     {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "sampler_sel": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler_ancestral"}},
        "sigmas":    {"class_type": "ManualSigmas", "inputs": {"sigmas": SIGMAS_PASS1}},
        "sample":    {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["sampler_sel", 0], "sigmas": ["sigmas", 0], "latent_image": ["concat_av", 0]}},
        "sep_av":    {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["sample", 0]}},
        "crop":      {"class_type": "LTXVCropGuides", "inputs": {"positive": ["ic_guide", 0], "negative": ["ic_guide", 1], "latent": ["sep_av", 0]}},
        "vdecode":   {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["crop", 2], "vae": ["vvae", 0], "tile_size": 512, "overlap": 64, "temporal_size": 64, "temporal_overlap": 8}},
        "adecode":   {"class_type": "LTXVAudioVAEDecode", "inputs": {"samples": ["sep_av", 1], "audio_vae": ["avae", 0]}},
        "make_vid":  {"class_type": "CreateVideo", "inputs": {"images": ["vdecode", 0], "audio": ["adecode", 0], "fps": float(safe_fps)}},
        "save":      {"class_type": "SaveVideo", "inputs": {"video": ["make_vid", 0], "filename_prefix": "output/LTX25_Ingredients", "format": "auto", "codec": "auto"}},
    })
    return wf


# ==============================================================================
# WORKFLOW BUILDER 3: CINEMA TWO-STAGE I2V / T2V
# ==============================================================================
def build_cinema_workflow(
    *,
    start_frame_name=None,
    positive_prompt,
    negative_prompt=None,
    width=1280,
    height=720,
    fps=24,
    duration=5,
    seed=0,
    video_cfg=1.0,
    run_stage2=True,
    use_distilled_lora=False,
    distilled_lora_strength=1.0,
    text_encoder_name=None,
    use_refine_lora=True,
    refine_lora_strength=0.6,
):
    if negative_prompt is None:
        negative_prompt = NEGATIVE_PROMPT_DEFAULT
    if seed is None:
        seed = 0

    safe_fps = snap_fps_safe(fps)
    half_w, half_h = half_dims(width, height)
    actual_clip_name = resolve_comfy_clip_name(text_encoder_name or TEXT_ENCODER_FILENAME)

    wf = {
        "unet":   {"class_type": "UNETLoader",  "inputs": {"unet_name": UNET_FILENAME, "weight_dtype": "default"}},
        "clip":   {"class_type": "CLIPLoader",  "inputs": {"clip_name": actual_clip_name, "type": "ltxv", "device": "default"}},
        "vvae":   {"class_type": "VAELoader",   "inputs": {"vae_name": VIDEO_VAE_FILENAME}},
        "avae":   {"class_type": "VAELoader",   "inputs": {"vae_name": AUDIO_VAE_FILENAME}},
        "pos_enc": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": positive_prompt}},
        "neg_enc": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text": negative_prompt}},
        "fps_c":  {"class_type": "FloatConstant",  "inputs": {"value": float(safe_fps)}},
        "frames_expr": {"class_type": "ComfyMathExpression", "inputs": {"expression": "1 + floor(a*b/8)*8", "values.a": ["fps_c", 0], "values.b": int(duration)}},
        "cond":   {"class_type": "LTXVConditioning", "inputs": {"positive": ["pos_enc", 0], "negative": ["neg_enc", 0], "frame_rate": ["fps_c", 0]}},
        "empty_vid": {"class_type": "EmptyLTXVLatentVideo", "inputs": {"width": half_w, "height": half_h, "length": ["frames_expr", 1], "batch_size": 1}},
        "empty_aud": {"class_type": "LTXVEmptyLatentAudio", "inputs": {"audio_vae": ["avae", 0], "frames_number": ["frames_expr", 1], "frame_rate": ["fps_c", 0], "batch_size": 1}},
    }

    cinema_model = ["unet", 0]
    if use_distilled_lora:
        actual_distilled = resolve_comfy_lora_name(DISTILLED_LORA_FILENAME, "LoraLoaderModelOnly")
        wf["distilled_lora"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["unet", 0], "lora_name": actual_distilled, "strength_model": float(distilled_lora_strength)},
        }
        cinema_model = ["distilled_lora", 0]

    # Start Frame (I2V)
    vid_latent_node = ["empty_vid", 0]
    if start_frame_name:
        wf["start_img"] = {"class_type": "LoadImage", "inputs": {"image": start_frame_name}}
        wf["i2v_inject"] = {"class_type": "LTXVImgToVideoInplace", "inputs": {"latent": ["empty_vid", 0], "image": ["start_img", 0], "vae": ["vvae", 0], "strength": 0.7, "bypass": False}}
        vid_latent_node = ["i2v_inject", 0]

    wf.update({
        "concat_av":   {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": vid_latent_node, "audio_latent": ["empty_aud", 0]}},
        "guider":      {"class_type": "CFGGuider", "inputs": {"model": cinema_model, "positive": ["cond", 0], "negative": ["cond", 1], "cfg": float(video_cfg)}},
        "noise":       {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "sampler_sel": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler_ancestral"}},
        "sigmas":      {"class_type": "ManualSigmas", "inputs": {"sigmas": SIGMAS_PASS1}},
        "sample":      {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["sampler_sel", 0], "sigmas": ["sigmas", 0], "latent_image": ["concat_av", 0]}},
        "sep_av":      {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["sample", 0]}},
    })

    if not run_stage2:
        wf.update({
            "vdecode":  {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["sep_av", 0], "vae": ["vvae", 0], "tile_size": 512, "overlap": 64, "temporal_size": 64, "temporal_overlap": 16}},
            "adecode":  {"class_type": "LTXVAudioVAEDecode", "inputs": {"samples": ["sep_av", 1], "audio_vae": ["avae", 0]}},
            "make_vid": {"class_type": "CreateVideo", "inputs": {"images": ["vdecode", 0], "audio": ["adecode", 0], "fps": float(safe_fps)}},
            "save":     {"class_type": "SaveVideo", "inputs": {"video": ["make_vid", 0], "filename_prefix": "output/LTX25_CinemaStage1", "format": "auto", "codec": "auto"}},
        })
        return wf

    s2_guider = ["guider", 0]
    if use_refine_lora:
        actual_refine = resolve_comfy_lora_name(REFINE_DETAILS_LORA_FILENAME, "LoraLoaderModelOnly")
        wf["s2_refine_lora"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": cinema_model, "lora_name": actual_refine, "strength_model": float(refine_lora_strength)},
        }
        wf["s2_guider"] = {
            "class_type": "CFGGuider",
            "inputs": {"model": ["s2_refine_lora", 0], "positive": ["cond", 0], "negative": ["cond", 1], "cfg": float(video_cfg)},
        }
        s2_guider = ["s2_guider", 0]

    wf.update({
        # Stage 2: Spatial Upscale x2
        "upscale_loader": {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": SPATIAL_UPSCALER_FILENAME}},
        "upsampler":      {"class_type": "LTXVLatentUpsampler", "inputs": {"samples": ["sep_av", 0], "upscale_model": ["upscale_loader", 0], "vae": ["vvae", 0]}},
        "s2_concat_av":   {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": ["upsampler", 0], "audio_latent": ["sep_av", 1]}},
        "s2_noise":       {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "s2_sampler_sel": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "s2_sigmas":      {"class_type": "ManualSigmas", "inputs": {"sigmas": SIGMAS_PASS2}},
        "s2_sample":      {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["s2_noise", 0], "guider": s2_guider, "sampler": ["s2_sampler_sel", 0], "sigmas": ["s2_sigmas", 0], "latent_image": ["s2_concat_av", 0]}},
        "s2_sep_av":      {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["s2_sample", 0]}},
        "vdecode":        {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["s2_sep_av", 0], "vae": ["vvae", 0], "tile_size": 512, "overlap": 64, "temporal_size": 64, "temporal_overlap": 16}},
        "adecode":        {"class_type": "LTXVAudioVAEDecode", "inputs": {"samples": ["s2_sep_av", 1], "audio_vae": ["avae", 0]}},
        "make_vid":       {"class_type": "CreateVideo", "inputs": {"images": ["vdecode", 0], "audio": ["adecode", 0], "fps": float(safe_fps)}},
        "save":           {"class_type": "SaveVideo", "inputs": {"video": ["make_vid", 0], "filename_prefix": "output/LTX25_Cinema2Stage", "format": "auto", "codec": "auto"}},
    })
    return wf


# ==============================================================================
# HÀM ĐIỀU PHỐI GENERATE (GRADIO DISPATCHER — MSR V2 + AVref + STAGE 1→2 REFINE)
# ==============================================================================
def _draft_checkbox_update(drafts):
    labels = [d["label"] for d in drafts]
    return gr.update(choices=labels, value=labels)


def studio_generate_gradio(
    studio_mode,
    act1_path, act2_path, act3_path, act4_path, act5_path, bg_path,
    audio_ref1_path, audio_ref2_path,
    actor_assignment_mode, manual_actors_selected,
    prompt_relay_desc, prompt_main, negative_text,
    aspect_ratio, v_length, v_fps, v_seed=0, num_segments=1, fixed_seed=True,
    stage_workflow_mode="⚡ Nháp Stage 1 (Lưu latent để duyệt → Refine sau)",
    video_cfg=1.0, msr_strength=0.7, reference_frames="33", low_vram=True, use_quality_wrap=False,
    use_distilled_lora=False, distilled_lora_strength=1.0,
    text_encoder_choice="gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors (INT8 Tiết kiệm VRAM)",
    use_refine_lora=True, refine_lora_strength=0.6,
    smart_actor_filter=True,
    auto_speech_tts=False,
    tts_voice="vi-VN-NamMinhNeural (Nam - Trầm ấm, điện ảnh, chiến lược)",
    tts_rate=15,
):
    prompts = split_prompts(prompt_main)
    if not prompts:
        yield None, None, "⚠️ Vui lòng nhập ít nhất một dòng kịch bản / prompt!", [], gr.update(choices=[], value=[])
        return

    is_msr_mode = "MSR" in (studio_mode or "")
    is_ingredients_mode = "Ingredients" in (studio_mode or "")
    is_cinema_mode = not is_msr_mode and not is_ingredients_mode
    run_stage2 = "Full 2-Stage" in (stage_workflow_mode or "")
    save_draft_latents = is_msr_mode and (not run_stage2)

    if is_ingredients_mode and not act1_path:
        yield None, None, "⚠️ Chế độ Ingredients IC-LoRA yêu cầu nạp ảnh Reference Sheet vào ô Act 1 (Pic 1)!", [], gr.update(choices=[], value=[])
        return

    v_width, v_height = parse_aspect_ratio(aspect_ratio)
    safe_width, safe_height = safe_dims(v_width, v_height)

    yield None, None, f"⬇️ Đang kiểm tra / nạp Text Encoder ({text_encoder_choice.split()[0]})...", [], gr.update()
    active_clip = ensure_text_encoder(text_encoder_choice)

    if is_msr_mode:
        yield None, None, f"⬇️ Đang kiểm tra / nạp Licon MSR V2 LoRA ({MSR_V2_LORA_FILENAME})...", [], gr.update()
        ensure_msr_lora_v2()

    if run_stage2 and not is_ingredients_mode:
        yield None, None, "⬇️ Đang kiểm tra / nạp Spatial Upscaler x2 (ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0)...", [], gr.update()
        ensure_spatial_upscaler()
        if use_refine_lora:
            yield None, None, "⬇️ Đang kiểm tra / nạp Refine Details LoRA (ltx-2.5-22b-ic-lora-refine-details-1.0)...", [], gr.update()
            ensure_refine_details_lora()

    if use_distilled_lora:
        yield None, None, "⬇️ Đang kiểm tra / tải Official Distilled LoRA 450 (ltx-2.5-22b-distilled-lora-450-bf16)...", [], gr.update()
        ensure_distilled_lora()

    yield None, None, "🔄 Đang kiểm tra / đánh thức ComfyUI server...", [], gr.update()
    try:
        ensure_server(low_vram)
    except Exception as e:
        yield None, None, f"❌ {e}", [], gr.update()
        return

    base_seed = get_seed(v_seed)
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(DRAFTS_DIR, exist_ok=True)

    def _copy_in(path, prefix, default_ext=".png"):
        if not path:
            return None
        ext = os.path.splitext(path)[1].lower() or default_ext
        fname = f"{prefix}_{int(time.time())}_{random.randint(100, 999)}{ext}"
        shutil.copy(path, os.path.join(INPUT_DIR, fname))
        return fname

    pic1_name = _copy_in(act1_path, "act1")
    pic2_name = _copy_in(act2_path, "act2")
    pic3_name = _copy_in(act3_path, "act3")
    pic4_name = _copy_in(act4_path, "act4")
    pic5_name = _copy_in(act5_path, "act5")
    bg_name   = _copy_in(bg_path,   "bg")
    aud1_name = _copy_in(audio_ref1_path, "audref1", default_ext=".wav")
    aud2_name = _copy_in(audio_ref2_path, "audref2", default_ext=".wav")

    scene_prompts = prompts if len(prompts) > 1 else [prompts[0]] * max(1, int(num_segments))
    total_scenes  = len(scene_prompts)
    total_secs    = total_scenes * int(v_length)

    if run_stage2 and not is_ingredients_mode:
        stage_desc = f"Full 2-Stage (x2 Upscale{' + Refine Details LoRA ' + str(refine_lora_strength) if use_refine_lora else ''})"
    elif save_draft_latents:
        stage_desc = "Nháp Stage 1 (Lưu latent để duyệt → Refine Stage 2)"
    else:
        stage_desc = "Single Stage (Distilled 8 bước, CFG 1.0)"

    avref_desc = ", ".join(x for x in [
        "audio_ref1 (Pic1)" if aud1_name else "",
        "audio_ref2 (Pic2)" if aud2_name else "",
    ] if x) or "Tắt"

    yield None, None, (
        f"✅ Server sẵn sàng. Bắt đầu sản xuất {total_scenes} phân cảnh ({total_secs}s tổng).\n"
        f"🎬 Chế độ: {studio_mode}\n"
        f"⚙️ Quy trình: {stage_desc} · CFG: {video_cfg} · Prompt Enhancer: Tắt\n"
        f"🔤 Text Encoder: {active_clip} · 🎙️ AVref: {avref_desc}\n"
        f"🗣️ Edge-TTS Voiceover: {'Bật (' + tts_voice.split()[0] + ')' if auto_speech_tts else 'Tắt (Dùng audio native)'}"
    ), [], gr.update(choices=[], value=[])

    generated_videos = []
    draft_records = []

    for i, p in enumerate(scene_prompts):
        label  = f"phân cảnh {i + 1}/{total_scenes}"
        seed_i = base_seed if fixed_seed else (base_seed + i)

        # 1. Trích xuất thẻ [Cast: ...] và thẻ [Scene X], bóc tách lời thoại (nếu có khối Speech/timestamp)
        tag_active, p_after_tag = extract_cast_tag(p)
        scene_speech = extract_scene_speech(p, i + 1)
        p_clean = clean_visual_prompt_for_relay(p_after_tag)
        p_wrap  = apply_quality_wrapping(p_clean, use_wrap=bool(use_quality_wrap))

        speech_display = ""
        if auto_speech_tts and scene_speech["has_speech"]:
            s1 = f'   • [00:00-00:04] "{scene_speech["shot1_text"]}"\n' if scene_speech["shot1_text"] else ""
            s2 = f'   • [00:04-00:08] "{scene_speech["shot2_text"]}"\n' if scene_speech["shot2_text"] else ""
            speech_display = f"🎙️ Lời thoại Tiếng Việt (Phân cảnh {scene_speech['scene_idx']}):\n{s1}{s2}"

        draft_tag = f"shot{i + 1:02d}_{int(time.time())}_{seed_i}"
        cur_pic1 = cur_pic2 = cur_pic3 = cur_pic4 = cur_bg = None
        scene_relay_desc = ""

        if is_msr_mode:
            # 2. Xác định các Act tham gia vào phân cảnh này
            if actor_assignment_mode and "Thủ công" in actor_assignment_mode:
                active_map = {
                    "act1": any("Act 1" in s for s in (manual_actors_selected or [])),
                    "act2": any("Act 2" in s for s in (manual_actors_selected or [])),
                    "act3": any("Act 3" in s for s in (manual_actors_selected or [])),
                    "act4": any("Act 4" in s for s in (manual_actors_selected or [])),
                    "act5": any("Act 5" in s for s in (manual_actors_selected or [])),
                    "bg":   any("Background" in s for s in (manual_actors_selected or [])),
                }
            elif tag_active is not None:
                active_map = tag_active
            elif smart_actor_filter and (pic2_name or pic3_name or pic4_name or pic5_name):
                active_map = detect_active_actors_for_scene(p, prompt_relay_desc or "")
            else:
                active_map = {"act1": True, "act2": True, "act3": True, "act4": True, "act5": True, "bg": True}

            candidate_acts = [
                ("act1", pic1_name, "Act 1"),
                ("act2", pic2_name, "Act 2"),
                ("act3", pic3_name, "Act 3"),
                ("act4", pic4_name, "Act 4"),
                ("act5", pic5_name, "Act 5"),
            ]

            active_present = [
                (key, fname, act_label)
                for key, fname, act_label in candidate_acts
                if active_map.get(key, False) and fname
            ]
            if not active_present and pic1_name:
                active_present = [("act1", pic1_name, "Act 1")]

            warning_note = ""
            if len(active_present) > 4:
                warning_note = " (⚠️ MSR giới hạn tối đa 4 slot nhân vật + 1 BG nên chỉ nạp 4 nhân vật đầu)"
                active_present = active_present[:4]

            cur_pic1 = active_present[0][1] if len(active_present) > 0 else None
            cur_pic2 = active_present[1][1] if len(active_present) > 1 else None
            cur_pic3 = active_present[2][1] if len(active_present) > 2 else None
            cur_pic4 = active_present[3][1] if len(active_present) > 3 else None
            cur_bg   = bg_name if active_map.get("bg", True) else None
            scene_relay_desc = format_msr_actor_descriptions_dynamic(prompt_relay_desc, active_present, cur_bg)

            active_tags = [item[2] for item in active_present]
            if cur_bg:
                active_tags.append("BG")
            if aud1_name:
                active_tags.append("AudioRef1")
            if aud2_name:
                active_tags.append("AudioRef2")
            active_str = ", ".join(active_tags) if active_tags else "Prompt-only"

            yield generated_videos, None, (
                f"🔄 Đang thực hiện {label}... (Seed: {seed_i})\n"
                f"👥 Ref trong cảnh: [{active_str}]{warning_note}\n"
                f"{speech_display}"
                f"🎬 Visual Prompt: {p_clean[:140]}..."
            ), draft_records, _draft_checkbox_update(draft_records)

            wf = build_msr_workflow(
                prompt_relay_desc = scene_relay_desc,
                prompt_main       = p_wrap,
                negative_text     = negative_text or NEGATIVE_PROMPT_DEFAULT,
                width             = safe_width,
                height            = safe_height,
                fps               = v_fps,
                duration          = v_length,
                seed              = seed_i,
                video_cfg         = float(video_cfg if video_cfg is not None else 1.0),
                audio_cfg         = 1.0,
                pic1_name         = cur_pic1,
                pic2_name         = cur_pic2,
                pic3_name         = cur_pic3,
                pic4_name         = cur_pic4,
                background_name   = cur_bg,
                audio_ref1_name   = aud1_name,
                audio_ref2_name   = aud2_name,
                start_frame_name  = None,
                msr_strength      = msr_strength,
                reference_frames  = str(reference_frames),
                run_stage2        = bool(run_stage2),
                save_draft_latents = bool(save_draft_latents),
                draft_tag         = draft_tag,
                use_distilled_lora = bool(use_distilled_lora),
                distilled_lora_strength = float(distilled_lora_strength or 1.0),
                text_encoder_name = active_clip,
                use_refine_lora   = bool(use_refine_lora),
                refine_lora_strength = float(refine_lora_strength or 0.6),
            )
            pref = "LTX25_MSR_DualStage" if run_stage2 else "LTX25_MSR_Stage1"

        elif is_ingredients_mode:
            yield generated_videos, None, (
                f"🔄 [Ingredients IC-LoRA] Đang quay {label}... (Seed: {seed_i})\n"
                f"🎬 Prompt: {p_clean[:140]}..."
            ), draft_records, _draft_checkbox_update(draft_records)

            wf = build_ingredients_workflow(
                sheet_image_name  = pic1_name,
                positive_prompt   = p_wrap,
                negative_prompt   = negative_text or NEGATIVE_PROMPT_DEFAULT,
                width             = safe_width,
                height            = safe_height,
                fps               = v_fps,
                duration          = v_length,
                seed              = seed_i,
                video_cfg         = float(video_cfg if video_cfg is not None else 1.0),
                use_distilled_lora = bool(use_distilled_lora),
                distilled_lora_strength = float(distilled_lora_strength or 1.0),
                text_encoder_name = active_clip,
            )
            pref = "LTX25_Ingredients"

        else:
            # Cinema T2V / I2V (nếu có nạp Act 1 thì dùng làm Start Frame I2V)
            yield generated_videos, None, (
                f"🔄 [Cinema {'2-Stage' if run_stage2 else 'Stage 1'}] Đang quay {label}... (Seed: {seed_i})\n"
                f"🎬 Prompt: {p_clean[:140]}..."
            ), draft_records, _draft_checkbox_update(draft_records)

            wf = build_cinema_workflow(
                start_frame_name  = pic1_name,
                positive_prompt   = p_wrap,
                negative_prompt   = negative_text or NEGATIVE_PROMPT_DEFAULT,
                width             = safe_width,
                height            = safe_height,
                fps               = v_fps,
                duration          = v_length,
                seed              = seed_i,
                video_cfg         = float(video_cfg if video_cfg is not None else 1.0),
                run_stage2        = bool(run_stage2),
                use_distilled_lora = bool(use_distilled_lora),
                distilled_lora_strength = float(distilled_lora_strength or 1.0),
                text_encoder_name = active_clip,
                use_refine_lora   = bool(use_refine_lora),
                refine_lora_strength = float(refine_lora_strength or 0.6),
            )
            pref = "LTX25_Cinema2Stage" if run_stage2 else "LTX25_CinemaStage1"

        timeout = max(600, int(v_length) * 200)
        try:
            for is_done, p_id, prog_msg in submit_and_wait_gen(wf, scene_label=label, max_wait_seconds=timeout):
                if not is_done:
                    yield generated_videos, None, (
                        f"🔄 Đang quay {label} ({i + 1}/{total_scenes})...\n"
                        f"⏳ Tiến độ: {prog_msg}\n"
                        f"{speech_display}"
                        f"📝 Prompt: {p_clean[:120]}..."
                    ), draft_records, _draft_checkbox_update(draft_records)
                else:
                    break
        except Exception as e:
            yield generated_videos, None, f"❌ {e}", draft_records, _draft_checkbox_update(draft_records)
            return

        latest = find_latest_video(preferred_prefix=pref)
        if not latest:
            yield generated_videos, None, f"⚠️ Không tìm thấy file video đầu ra ở {label}!", draft_records, _draft_checkbox_update(draft_records)
            return

        latest = trim_ref_frames(latest, target_duration_s=int(v_length), fps=v_fps)

        # Lưu thông tin draft latent Stage 1 để có thể chọn & chạy Stage 2 Refine với CÙNG bộ ref
        if save_draft_latents:
            vid_lat = find_latest_latent(f"{draft_tag}_vid")
            aud_lat = find_latest_latent(f"{draft_tag}_aud")
            shot_label = f"Shot {i + 1} (Seed {seed_i}) — {p_clean[:45]}..."
            rec = {
                "label": shot_label,
                "shot_idx": i + 1,
                "draft_tag": draft_tag,
                "preview_mp4": latest,
                "vid_latent_path": vid_lat,
                "aud_latent_path": aud_lat,
                "prompt_relay_desc": scene_relay_desc,
                "prompt_main": p_wrap,
                "negative_text": negative_text or NEGATIVE_PROMPT_DEFAULT,
                "fps": v_fps,
                "duration": int(v_length),
                "seed": seed_i,
                "video_cfg": float(video_cfg if video_cfg is not None else 1.0),
                "pic1_name": cur_pic1,
                "pic2_name": cur_pic2,
                "pic3_name": cur_pic3,
                "pic4_name": cur_pic4,
                "background_name": cur_bg,
                "audio_ref1_name": aud1_name,
                "audio_ref2_name": aud2_name,
                "msr_strength": float(msr_strength),
                "reference_frames": str(reference_frames),
                "use_distilled_lora": bool(use_distilled_lora),
                "distilled_lora_strength": float(distilled_lora_strength or 1.0),
                "text_encoder_name": active_clip,
                "scene_speech": scene_speech,
            }
            draft_records.append(rec)
            try:
                with open(os.path.join(DRAFTS_DIR, f"{draft_tag}.json"), "w", encoding="utf-8") as mf:
                    json.dump(rec, mf, ensure_ascii=False, indent=2)
            except Exception:
                pass

        # Tự động lồng tiếng thuyết minh tiếng Việt cho phân cảnh X nếu người dùng bật Edge-TTS
        if auto_speech_tts and scene_speech["has_speech"]:
            yield generated_videos, None, f"🎙️ Đang tạo giọng đọc thuyết minh tiếng Việt cho {label}...", draft_records, _draft_checkbox_update(draft_records)
            clean_voice = tts_voice.split()[0].strip() if tts_voice else "vi-VN-NamMinhNeural"
            tts_file = os.path.join(OUTPUT_DIR, f"scene_{scene_speech['scene_idx']:02d}_speech.mp3")
            rate_val = int(tts_rate) if tts_rate is not None else 15
            rate_str = f"+{rate_val}%" if rate_val >= 0 else f"{rate_val}%"
            gen_audio = generate_speech_audio_edge_tts(scene_speech["full_speech"], voice=clean_voice, rate=rate_str, out_path=tts_file)
            if gen_audio:
                latest = mux_speech_to_video(latest, gen_audio)

        generated_videos.append(latest)
        yield generated_videos, None, f"🔔 [DING] ✅ Đã hoàn tất {label}!", draft_records, _draft_checkbox_update(draft_records)

    suffix_hint = (
        "\n👉 Kiểm tra các shot nháp ở Gallery, tick chọn những shot đạt rồi bấm '🚀 Refine các Shot đã duyệt (Stage 2)'!"
        if save_draft_latents else ""
    )
    if len(generated_videos) > 1:
        yield generated_videos, None, "🔄 Đang tự động ghép nối các phân cảnh...", draft_records, _draft_checkbox_update(draft_records)
        final_mp4 = concat_videos(generated_videos, "LTX_Studio_Draft" if save_draft_latents else "LTX_Studio_Movie")
        yield generated_videos, final_mp4, f"🔔 [DING] 🎉 Hoàn tất ({total_scenes} cảnh, {total_secs}s)! Base Seed: {base_seed}{suffix_hint}", draft_records, _draft_checkbox_update(draft_records)
    else:
        yield generated_videos, generated_videos[0], f"🔔 [DING] 🎉 Video hoàn tất ({v_length}s)! Seed: {base_seed}{suffix_hint}", draft_records, _draft_checkbox_update(draft_records)


def refine_approved_shots_gradio(
    selected_labels,
    draft_records,
    use_refine_lora=True,
    refine_lora_strength=0.6,
    low_vram=True,
    auto_speech_tts=False,
    tts_voice="vi-VN-NamMinhNeural (Nam - Trầm ấm, điện ảnh, chiến lược)",
    tts_rate=15,
):
    """
    Chạy Stage 2 Refine (x2 Spatial Upscale + áp lại MSR V2 Guide với CÙNG bộ ref)
    CHỈ trên các shot nháp Stage 1 đã được người dùng duyệt.
    """
    if not draft_records or not selected_labels:
        yield None, None, "⚠️ Chưa có shot Stage 1 nào được chọn để chạy Stage 2 Refine!"
        return

    approved = [d for d in draft_records if d["label"] in selected_labels]
    if not approved:
        yield None, None, "⚠️ Không tìm thấy bản ghi latent tương ứng với các shot đã chọn."
        return

    yield None, None, "⬇️ Đang kiểm tra Spatial Upscaler x2 & Refine Details LoRA cho Stage 2..."
    ensure_spatial_upscaler()
    if use_refine_lora:
        ensure_refine_details_lora()

    try:
        ensure_server(low_vram)
    except Exception as e:
        yield None, None, f"❌ {e}"
        return

    os.makedirs(INPUT_DIR, exist_ok=True)
    refined_videos = []
    total = len(approved)

    for idx, rec in enumerate(approved, 1):
        vid_lat_path = rec.get("vid_latent_path")
        aud_lat_path = rec.get("aud_latent_path")
        if not vid_lat_path or not os.path.exists(vid_lat_path) or not aud_lat_path or not os.path.exists(aud_lat_path):
            yield refined_videos, None, f"⚠️ Thiếu file .latent Stage 1 cho {rec['label']}. Hãy chạy lại Stage 1 Draft!"
            return

        # Copy .latent từ output/msr_drafts/ vào input/ để ComfyUI LoadLatent đọc được
        vid_lat_in = f"s2_in_{rec['draft_tag']}_vid.latent"
        aud_lat_in = f"s2_in_{rec['draft_tag']}_aud.latent"
        shutil.copy2(vid_lat_path, os.path.join(INPUT_DIR, vid_lat_in))
        shutil.copy2(aud_lat_path, os.path.join(INPUT_DIR, aud_lat_in))

        yield refined_videos, None, (
            f"✨ [Stage 2 Refine {idx}/{total}] Upscale latent x2 + Áp lại MSR V2 Guide với cùng bộ ref...\n"
            f"🎯 {rec['label']}"
        )

        wf = build_msr_stage2_refine_workflow(
            vid_latent_filename     = vid_lat_in,
            aud_latent_filename     = aud_lat_in,
            prompt_relay_desc       = rec["prompt_relay_desc"],
            prompt_main             = rec["prompt_main"],
            negative_text           = rec["negative_text"],
            fps                     = rec["fps"],
            seed                    = rec["seed"],
            video_cfg               = rec["video_cfg"],
            audio_cfg               = 1.0,
            pic1_name               = rec["pic1_name"],
            pic2_name               = rec["pic2_name"],
            pic3_name               = rec["pic3_name"],
            pic4_name               = rec["pic4_name"],
            background_name         = rec["background_name"],
            audio_ref1_name         = rec.get("audio_ref1_name"),
            audio_ref2_name         = rec.get("audio_ref2_name"),
            msr_strength            = rec["msr_strength"],
            reference_frames        = rec["reference_frames"],
            use_distilled_lora      = rec["use_distilled_lora"],
            distilled_lora_strength = rec["distilled_lora_strength"],
            text_encoder_name       = rec["text_encoder_name"],
            use_refine_lora         = bool(use_refine_lora),
            refine_lora_strength    = float(refine_lora_strength or 0.6),
        )

        timeout = max(600, int(rec["duration"]) * 200)
        try:
            for is_done, _, prog_msg in submit_and_wait_gen(wf, scene_label=f"Stage2 {idx}/{total}", max_wait_seconds=timeout):
                if not is_done:
                    yield refined_videos, None, f"✨ [Stage 2 Refine {idx}/{total}] ⏳ {prog_msg}\n🎯 {rec['label']}"
                else:
                    break
        except Exception as e:
            yield refined_videos, None, f"❌ {e}"
            return

        latest = find_latest_video(preferred_prefix="LTX25_MSR_Stage2_Refine")
        if not latest:
            yield refined_videos, None, f"⚠️ Không tìm thấy video Stage 2 ở shot {idx}/{total}!"
            return

        latest = trim_ref_frames(latest, target_duration_s=int(rec["duration"]), fps=rec["fps"])
        scene_speech = rec.get("scene_speech") or {}
        if auto_speech_tts and scene_speech.get("has_speech"):
            clean_voice = tts_voice.split()[0].strip() if tts_voice else "vi-VN-NamMinhNeural"
            tts_file = os.path.join(OUTPUT_DIR, f"scene_{scene_speech.get('scene_idx', idx):02d}_speech_s2.mp3")
            rate_val = int(tts_rate) if tts_rate is not None else 15
            rate_str = f"+{rate_val}%" if rate_val >= 0 else f"{rate_val}%"
            gen_audio = generate_speech_audio_edge_tts(scene_speech["full_speech"], voice=clean_voice, rate=rate_str, out_path=tts_file)
            if gen_audio:
                latest = mux_speech_to_video(latest, gen_audio)

        refined_videos.append(latest)
        yield refined_videos, None, f"🔔 [DING] ✅ Hoàn tất Stage 2 Refine ({idx}/{total})!"

    if len(refined_videos) > 1:
        final_mp4 = concat_videos(refined_videos, "LTX_Studio_Refined_Master")
        yield refined_videos, final_mp4, f"🔔 [DING] 🎉 Đã xuất phim Master Stage 2 ({total} shot đã duyệt)!"
    else:
        yield refined_videos, refined_videos[0], "🔔 [DING] 🎉 Đã hoàn tất Stage 2 Refine cho shot đã duyệt!"


# ==============================================================================
# GRADIO INTERFACE (GRADIO 6.0+ COMPATIBLE — THEME/CSS/JS TRONG LAUNCH())
# ==============================================================================
custom_css = """
.gradio-container { max-width: 1560px !important; margin: 0 auto !important; font-family: 'Inter', sans-serif !important; }
#ltx-header { background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
              border-radius:16px; padding:22px 28px; margin-bottom:14px; color:#fff;
              box-shadow: 0 6px 20px rgba(99,102,241,0.25); }
#ltx-header h1, #ltx-header p { margin:0 !important; color:#fff !important; }
.status-box textarea { font-family: monospace !important; font-size: 0.85rem !important; }
.scene-counter { display: inline-block; background: rgba(99, 102, 241, 0.12); padding: 4px 12px; border-radius: 999px; font-weight: 600 !important; font-size: 0.85rem !important; margin: 2px 0 6px 0 !important; }
.scene-counter p { margin: 0 !important; color: #4f46e5 !important; }
"""

notification_js = """
function(){
    let last="";
    function ding(){
        try{
            let c=new(window.AudioContext||window.webkitAudioContext)();
            let o=c.createOscillator(),g=c.createGain();
            o.type='sine'; o.frequency.setValueAtTime(880,c.currentTime);
            o.frequency.exponentialRampToValueAtTime(1760,c.currentTime+.15);
            g.gain.setValueAtTime(.3,c.currentTime);
            g.gain.exponentialRampToValueAtTime(.01,c.currentTime+.4);
            o.connect(g);g.connect(c.destination);o.start();o.stop(c.currentTime+.4);
        }catch(e){}
    }
    new MutationObserver(()=>{
        document.querySelectorAll('.status-box textarea').forEach(tb=>{
            let t=tb.value||"";
            if(t.includes('[DING]')&&t!==last){last=t;ding();}
        });
    }).observe(document.body,{childList:true,subtree:true,characterData:true});
}
"""

with gr.Blocks(title="LTX-2.5 MSR V2 Studio") as demo:
    draft_state = gr.State([])

    with gr.Row(elem_id="ltx-header"):
        gr.Markdown(
            "# 🎬 LTX-2.5 MSR V2 Studio — Distilled int8 + Licon MSR V2 (+ AVref)\n"
            "Lịch cố định **8 bước · CFG 1.0 · Tắt Prompt Enhancer** · Quy trình **Nháp Stage 1 (lưu latent) → Duyệt shot → Stage 2 Refine với cùng bộ ref**."
        )

    with gr.Row():
        # --- CỘT ĐIỀU KHIỂN BÊN TRÁI ---
        with gr.Column(scale=6):
            mode_select = gr.Dropdown(
                choices=[
                    "🎭 MSR V2 Multi-Subject Reference (5 Act + 1 BG + AVref)",
                    "🎥 Cinema Two-Stage (T2V / I2V không dùng MSR ref)",
                    "🧪 Ingredients IC-LoRA (Reference Sheet từ Act 1)",
                ],
                value="🎭 MSR V2 Multi-Subject Reference (5 Act + 1 BG + AVref)",
                label="🎬 Chế độ Pipeline (Workflow Mode)",
                interactive=True
            )

            # KHỐI 5 ACT & 1 BACKGROUND
            with gr.Group() as msr_img_group:
                gr.Markdown("#### 👥 5 Act Nhân vật & 1 Bối cảnh (MSR V2 Reference Slots)")
                with gr.Row():
                    act1_in = gr.Image(label="🎭 Act 1 (Pic 1 - Bắt buộc / Start Frame / Sheet)", type="filepath")
                    act2_in = gr.Image(label="🎭 Act 2 (Pic 2 - Tuỳ chọn)", type="filepath")
                    act3_in = gr.Image(label="🎭 Act 3 (Pic 3 - Tuỳ chọn)", type="filepath")
                with gr.Row():
                    act4_in = gr.Image(label="🎭 Act 4 (Pic 4 - Tuỳ chọn)", type="filepath")
                    act5_in = gr.Image(label="🎭 Act 5 (Pic 5 - Tuỳ chọn)", type="filepath")
                    bg_in   = gr.Image(label="🏞️ Background: Bối cảnh không gian (Tuỳ chọn)", type="filepath")

            with gr.Accordion("🎙️ Audio Reference — MSR V2 AVref (Tuỳ chọn: Khóa giọng nói Pic 1 & Pic 2)", open=False):
                gr.Markdown(
                    "Ghép trực tiếp mẫu giọng vào `audio_ref1` (khớp `Pic 1`) và `audio_ref2` (khớp `Pic 2`) "
                    "qua `LTXVAudioVAEEncode`. Mẹo V2: mẫu giọng nên có nhẹ nền môi trường nếu muốn giữ ambient sound."
                )
                with gr.Row():
                    audio_ref1_in = gr.Audio(label="🔊 Audio Ref 1 (Ghép với Pic 1)", type="filepath")
                    audio_ref2_in = gr.Audio(label="🔊 Audio Ref 2 (Ghép với Pic 2)", type="filepath")

            # KHỐI ĐIỀU KHIỂN CHỈ ĐỊNH NHÂN VẬT CHO PHÂN CẢNH
            with gr.Accordion("🎯 Chỉ định Nhân vật cho Phân cảnh (Scene Actor Assignment)", open=False):
                actor_assignment_mode_in = gr.Radio(
                    choices=[
                        "🎯 Tự động theo Kịch bản & Thẻ [Cast: 1, 3, 5] (Khuyên dùng khi chạy nhiều cảnh)",
                        "✋ Thủ công cố định theo lựa chọn Checkbox bên dưới (Áp dụng cho mọi cảnh)",
                    ],
                    value="🎯 Tự động theo Kịch bản & Thẻ [Cast: 1, 3, 5] (Khuyên dùng khi chạy nhiều cảnh)",
                    label="Cơ chế phân bổ nhân vật"
                )
                manual_actors_in = gr.CheckboxGroup(
                    choices=[
                        "Act 1 (Mèo Kuro)",
                        "Act 2 (Cáo Aria)",
                        "Act 3 (Sói Fenris)",
                        "Act 4 (Sư tử Balthazar)",
                        "Act 5 (Quạ Malakor)",
                        "Background (Bối cảnh)",
                    ],
                    value=["Act 1 (Mèo Kuro)", "Background (Bối cảnh)"],
                    label="☑️ Chọn nhân vật tham gia (Chỉ có tác dụng khi chọn 'Thủ công cố định')",
                )

            # KHỐI PROMPT (CHUẨN LTX-2.5 PROMPT GUIDE + LICON MSR V2)
            with gr.Group():
                prompt_relay_in = gr.Textbox(
                    label="📋 Mô tả ngắn gọn từng Slot Ref (Giữ ngắn để ảnh ref lo chi tiết, tránh lỗi nhân bản twin)",
                    lines=4,
                    placeholder=(
                        "Image 1: Protagonist character from Pic 1.\n\n"
                        "Image 2: Companion character from Pic 2.\n\n"
                        "Background: Quiet studio room from Background image."
                    )
                )
                scene_counter = gr.Markdown("🔹 **Số phân cảnh:** 0", elem_classes="scene-counter")
                prompt_main_in = gr.Textbox(
                    label="📝 Kịch bản phân cảnh (1 đoạn văn hiện tại liền mạch / cảnh, cách nhau 1 dòng trống)",
                    lines=6,
                    placeholder=(
                        "Chuẩn LTX-2.5 Prompt Guide + MSR V2:\n"
                        "• Viết 1 đoạn văn liền mạch thì hiện tại (4-8 câu): Framing → Bối cảnh/ánh sáng → Hành động theo trình tự → Biểu cảm vật lý → Chuyển động camera → Âm thanh/thoại trong \"...\".\n"
                        "• Lặp rõ chủ ngữ (Image 1 / Figure 1) ở mỗi mệnh đề hành động để tránh AI sinh nhân vật phụ thừa.\n"
                        "• Tránh danh sách tag phẩy kiểu '4k, masterpiece'."
                    )
                )
                neg_prompt_in = gr.Textbox(
                    label="🚫 Negative Prompt (Chỉ có tác dụng khi CFG > 1.0)",
                    lines=2,
                    value=NEGATIVE_PROMPT_DEFAULT
                )

            # KHỐI QUY TRÌNH STAGE 1 DRAFT -> STAGE 2 REFINE
            with gr.Group():
                gr.Markdown("#### 🚀 Quy trình Render Distilled int8 (8 bước · CFG 1.0 · Không dùng Prompt Enhancer)")
                stage_workflow_mode_in = gr.Radio(
                    choices=[
                        "⚡ Nháp Stage 1 (Lưu latent để duyệt → Refine sau)",
                        "🎬 Full 2-Stage (Stage 1 + Stage 2 liền mạch)",
                    ],
                    value="⚡ Nháp Stage 1 (Lưu latent để duyệt → Refine sau)",
                    label="Chế độ Stage 1 / Stage 2",
                    info="Khuyên dùng: Nháp bằng Stage 1 để chọn shot đẹp nhanh, sau đó Refine Stage 2 trên các shot đã duyệt."
                )
                with gr.Row():
                    aspect_in = gr.Dropdown(
                        choices=[
                            "16:9 (1280x720) · HD 720p Ngang ⭐",
                            "9:16 (720x1280) · HD 720p Dọc",
                            "1:1 (720x720) · HD Vuông",
                            "16:9 (832x480) · Nháp siêu nhanh / Nhẹ VRAM",
                            "16:9 (1536x864) · 1.5K Cinema (Cần GPU L4/A100)"
                        ],
                        value="16:9 (1280x720) · HD 720p Ngang ⭐",
                        label="Tỷ lệ khung hình (Chỉnh tốc độ qua độ phân giải)"
                    )
                    duration_in = gr.Slider(minimum=3, maximum=15, value=5, step=1, label="Thời lượng/cảnh (giây — tự khớp lưới 8k+1)")
                    fps_in      = gr.Slider(minimum=24, maximum=30, value=24, step=6, label="FPS (24fps chuẩn)")

                with gr.Row():
                    seed_in     = gr.Number(value=0, label="Seed (0 cố định, -1 ngẫu nhiên)", precision=0)
                    segments_in = gr.Slider(minimum=1, maximum=10, value=1, step=1, label="Số phân cảnh lặp (1 prompt)")
                    fixed_seed_in = gr.Checkbox(label="Cố định Seed mọi cảnh", value=False)

            # KHỐI CẤU HÌNH STAGE 2 & TEXT ENCODER
            with gr.Group():
                gr.Markdown("#### ✨ Cấu hình Stage 2 Refiner & Text Encoder")
                with gr.Row():
                    text_encoder_in = gr.Dropdown(
                        choices=[
                            "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors (INT8 Tiết kiệm VRAM)",
                            "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors (BF16 Chuẩn cao cấp)",
                        ],
                        value="gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors (INT8 Tiết kiệm VRAM)",
                        label="🔤 Text Encoder (Gemma 4 12B — Prompt Enhancer luôn TẮT)",
                        info="INT8 (~12GB) nhẹ VRAM cho T4/L4 | BF16 (~24GB) cho A100/GPU lớn."
                    )
                    refine_lora_in = gr.Checkbox(
                        label="✨ Refine Details LoRA ở Stage 2",
                        value=True,
                        info="ltx-2.5-22b-ic-lora-refine-details-1.0"
                    )
                    refine_lora_str_in = gr.Slider(
                        minimum=0.1, maximum=1.0, value=0.6, step=0.05,
                        label="Độ mạnh Refine LoRA"
                    )

            with gr.Accordion("🎙️ Lồng tiếng Edge-TTS Tiếng Việt (Tuỳ chọn ghi đè hậu kỳ)", open=False):
                with gr.Row():
                    auto_speech_tts_in = gr.Checkbox(
                        label="🎙️ Tự động lồng tiếng Speech Tiếng Việt (Edge-TTS)",
                        value=False,
                        info="Tắt mặc định để giữ trọn vẹn audio/thoại native của LTX-2.5 + AVref."
                    )
                    tts_voice_in = gr.Dropdown(
                        choices=[
                            "vi-VN-NamMinhNeural (Nam - Trầm ấm, điện ảnh, chiến lược)",
                            "vi-VN-HoaiMyNeural (Nữ - Truyền cảm, hào sảng, sử thi)",
                        ],
                        value="vi-VN-NamMinhNeural (Nam - Trầm ấm, điện ảnh, chiến lược)",
                        label="Chất giọng Edge-TTS"
                    )
                    tts_rate_in = gr.Slider(minimum=-20, maximum=50, value=15, step=5, label="Tốc độ đọc (+% rate)")

            with gr.Accordion("⚙️ Tùy chỉnh nâng cao & Bộ nhớ", open=False):
                with gr.Row():
                    cfg_in = gr.Slider(minimum=1.0, maximum=3.0, value=1.0, step=0.1, label="Video CFG Scale", info="Distilled int8 cố định chuẩn CFG = 1.0")
                    msr_str_in = gr.Slider(minimum=0.1, maximum=1.0, value=0.7, step=0.05, label="MSR Reference Strength")
                    ref_frames_in = gr.Dropdown(choices=["25", "33"], value="33", label="MSR V2 Reference Frames (25 / 33)")
                with gr.Row():
                    lowvram_in = gr.Checkbox(label="Low VRAM Mode (--lowvram --cache-none)", value=True)
                    wrap_in    = gr.Checkbox(label="Bọc câu mô tả Cinema 35mm (Khuyên TẮT khi viết prompt chuẩn LTX-2.5)", value=False)
                with gr.Row():
                    distilled_lora_in = gr.Checkbox(
                        label="⚡ Dùng Official Distilled LoRA 450 (Chỉ bật khi dùng base dev model, TẮT với distilled int8)",
                        value=False,
                    )
                    distilled_lora_str_in = gr.Slider(
                        minimum=0.1, maximum=1.0, value=1.0, step=0.05,
                        label="Độ mạnh Distilled LoRA"
                    )
                smart_filter_in = gr.Checkbox(
                    label="🎯 Tự động phân bổ Act theo phân cảnh (Smart Scene Actor Mapping)",
                    value=True,
                )

            with gr.Row():
                generate_btn = gr.Button("🎬 Bắt đầu Render (Stage 1 / Full)", variant="primary", scale=3, size="lg")
                clr_btn = gr.Button("🗑️ Xóa & Dọn VRAM", scale=1)

        # --- CỘT HIỂN THỊ KẾT QUẢ & DUYỆT STAGE 2 BÊN PHẢI ---
        with gr.Column(scale=5):
            status_box = gr.Textbox(label="📊 Tiến độ sản xuất", lines=5, interactive=False, elem_classes=["status-box"])
            final_video_out = gr.Video(label="🎥 Video Thành Phẩm", interactive=False)
            gallery_out = gr.Gallery(label="🎞️ Các phân cảnh riêng lẻ (Draft / Refined)", columns=2, height="auto")

            with gr.Group():
                gr.Markdown("#### ✨ Bước 2: Duyệt Shot Stage 1 → Refine Stage 2 (Upscale latent x2 + cùng bộ Ref)")
                approved_shots_in = gr.CheckboxGroup(
                    choices=[],
                    value=[],
                    label="☑️ Chọn các shot nháp Stage 1 đã đạt để Refine lên Stage 2",
                )
                refine_btn = gr.Button("🚀 Refine các Shot đã duyệt (Stage 2)", variant="secondary", size="lg")

            with gr.Accordion("📜 Server Logs & Quản lý", open=False):
                log_box = gr.Textbox(label="ComfyUI Log", lines=12, interactive=False)
                refresh_log_btn = gr.Button("🔄 Cập nhật log", size="sm")
                refresh_log_btn.click(read_server_log, outputs=log_box)

    # Sự kiện đếm phân cảnh thời gian thực
    def _update_scene_count(txt):
        return f"🔹 **Số phân cảnh:** {len(split_prompts(txt))}"
    prompt_main_in.change(_update_scene_count, inputs=prompt_main_in, outputs=scene_counter)

    # Sự kiện tạo video (Stage 1 Draft hoặc Full 2-Stage)
    generate_btn.click(
        studio_generate_gradio,
        inputs=[
            mode_select,
            act1_in, act2_in, act3_in, act4_in, act5_in, bg_in,
            audio_ref1_in, audio_ref2_in,
            actor_assignment_mode_in, manual_actors_in,
            prompt_relay_in, prompt_main_in, neg_prompt_in,
            aspect_in, duration_in, fps_in, seed_in, segments_in, fixed_seed_in,
            stage_workflow_mode_in,
            cfg_in, msr_str_in, ref_frames_in, lowvram_in, wrap_in,
            distilled_lora_in, distilled_lora_str_in,
            text_encoder_in,
            refine_lora_in, refine_lora_str_in,
            smart_filter_in,
            auto_speech_tts_in,
            tts_voice_in,
            tts_rate_in,
        ],
        outputs=[gallery_out, final_video_out, status_box, draft_state, approved_shots_in]
    )

    # Sự kiện Refine Stage 2 cho các shot đã duyệt
    refine_btn.click(
        refine_approved_shots_gradio,
        inputs=[
            approved_shots_in,
            draft_state,
            refine_lora_in,
            refine_lora_str_in,
            lowvram_in,
            auto_speech_tts_in,
            tts_voice_in,
            tts_rate_in,
        ],
        outputs=[gallery_out, final_video_out, status_box]
    )

    # Sự kiện Clear
    def on_clear():
        free_comfyui_memory()
        return None, None, "🟢 Đã dọn dẹp hàng đợi và giải phóng GPU VRAM!", "🔹 **Số phân cảnh:** 0", [], gr.update(choices=[], value=[])
    clr_btn.click(fn=on_clear, outputs=[gallery_out, final_video_out, status_box, scene_counter, draft_state, approved_shots_in])

# ==============================================================================
# KHỞI CHẠY LIVE (TỰ ĐỘNG KẾT NỐI VÀ MỞ LINK GRADIO.LIVE)
# ==============================================================================
if __name__ == "__main__":
    import sys
    if sys.platform.startswith("win"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    print("🔄 Khởi động ComfyUI server (LTX-2.5 MSR V2 Studio)...")
    try:
        ensure_server(low_vram=True)
        print("🟢 ComfyUI server sẵn sàng!")
    except Exception as e:
        print(f"⚠️ {e}")

    demo.queue()
    demo.launch(
        share=True,
        inline=False,
        debug=True,
        theme=gr.themes.Soft(primary_hue="violet", secondary_hue="purple", neutral_hue="slate"),
        css=custom_css,
        js=notification_js,
    )

