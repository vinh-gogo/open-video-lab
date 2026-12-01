#@title 📦 Cell 1: Install ComfyUI + Tải Model MiniMax H3 (R2V/MSR & I2V) — UPGRADED
import os

COMFYUI_ROOT = "/content/ComfyUI"

# Chọn checkpoint diffusion muốn tải:
# - "int8" (mặc định): pruned_int8_convrot (~21GB) — chuẩn cân bằng chất lượng/tốc độ
# - "w6a8": pruned_w6a8 (~16GB) — nhỏ nhất cho GPU 16GB VRAM (yêu cầu ComfyUI >= 0.38.0)
# - "both": tải cả int8_convrot và w6a8
MINIMAX_CHECKPOINT_PRECISION = globals().get("MINIMAX_CHECKPOINT_PRECISION", "int8")

# Chọn Text Encoder (Qwen3-VL 32B):
# - "fp4" (mặc định): nvfp4 AWQ (~16GB) — gọn nhẹ cho Colab/GPU <= 24-40GB
# - "int8": int8_convrot (~27GB) — cho GPU >= 40GB và đĩa trống lớn
# - "both": tải cả hai
MINIMAX_TEXT_ENCODER = globals().get("MINIMAX_TEXT_ENCODER", "fp4")

# Tắt nếu chỉ cần chạy R2V/MSR (khóa nhân vật) để tiết kiệm ~16-21GB dung lượng đĩa
DOWNLOAD_I2V_CHECKPOINT = globals().get("DOWNLOAD_I2V_CHECKPOINT", True)

# Lưu ý: KHÔNG cài mặc định SageAttention vì khi kết hợp với checkpoint int8_convrot
# có thể gây méo ở cuối clip. Chỉ bật True nếu bạn muốn tự thử nghiệm riêng.
INSTALL_SAGE_ATTENTION = globals().get("INSTALL_SAGE_ATTENTION", False)

MINIMAX_MODELS = [
    # ---- 1. Shared VAE Models ----
    # Video VAE — int8_convrot (⭐ KHUYÊN DÙNG: giải mã nhanh ~2x, cần ComfyUI >= 0.36.0)
    ("https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_int8_convrot.safetensors", f"{COMFYUI_ROOT}/models/vae/minimax_h3_video_vae_int8_convrot.safetensors"),
    # Video VAE — fp16 (fallback tương thích)
    ("https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors", f"{COMFYUI_ROOT}/models/vae/minimax_h3_video_vae_fp16.safetensors"),

    # Audio VAE
    ("https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors", f"{COMFYUI_ROOT}/models/vae/minimax_h3_audio_vae_fp32.safetensors"),

    # ---- 2. Turbo LoRAs (lưu ý: chỉ dùng để nháp nhanh; khóa nhân vật / thoại >= 12 bước nên TẮT Turbo) ----
    ("https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors", f"{COMFYUI_ROOT}/models/loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"),
    ("https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors", f"{COMFYUI_ROOT}/models/loras/minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"),
    ("https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors", f"{COMFYUI_ROOT}/models/loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"),
    ("https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors", f"{COMFYUI_ROOT}/models/loras/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"),
    ("https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_bf16.safetensors", f"{COMFYUI_ROOT}/models/loras/minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_bf16.safetensors"),

    # ---- 3. Upscaler Model (Real-ESRGAN x4 — Video Post-Processing) ----
    ("https://huggingface.co/ai-forever/Real-ESRGAN/resolve/main/RealESRGAN_x4.pth", f"{COMFYUI_ROOT}/models/upscale_models/RealESRGAN_x4.pth"),
]

if MINIMAX_TEXT_ENCODER in ("fp4", "both"):
    MINIMAX_MODELS.append(
        ("https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", f"{COMFYUI_ROOT}/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    )
if MINIMAX_TEXT_ENCODER in ("int8", "both"):
    MINIMAX_MODELS.append(
        ("https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", f"{COMFYUI_ROOT}/models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
    )

if MINIMAX_CHECKPOINT_PRECISION in ("int8", "both"):
    # R2V / MSR — pruned_int8_convrot (~21GB, mặc định)
    MINIMAX_MODELS.append(
        ("https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors", f"{COMFYUI_ROOT}/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors")
    )
    if DOWNLOAD_I2V_CHECKPOINT:
        MINIMAX_MODELS.append(
            ("https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors", f"{COMFYUI_ROOT}/models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors")
        )

if MINIMAX_CHECKPOINT_PRECISION in ("w6a8", "both"):
    # R2V / MSR — pruned_w6a8 (~16GB, nhỏ nhất, yêu cầu ComfyUI >= 0.38.0)
    MINIMAX_MODELS.append(
        ("https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_w6a8.safetensors", f"{COMFYUI_ROOT}/models/diffusion_models/minimax_h3_ref2va_pruned_w6a8.safetensors")
    )
    if DOWNLOAD_I2V_CHECKPOINT:
        MINIMAX_MODELS.append(
            ("https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors", f"{COMFYUI_ROOT}/models/diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors")
        )

def download_models(models):
    has_aria2 = os.system("which aria2c > /dev/null 2>&1") == 0
    for url, dest in models:
        if os.path.exists(dest) and os.path.getsize(dest) > 1024 * 1024 * 50:
            print(f"✅ Đã có: {os.path.basename(dest)}")
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        print(f"⬇️ Đang tải: {os.path.basename(dest)} ...")
        cmd = f'aria2c -c -x 16 -s 16 -k 1M -d "{os.path.dirname(dest)}" -o "{os.path.basename(dest)}" "{url}"' if has_aria2 else f'wget -q --show-progress -c "{url}" -O "{dest}"'
        if os.system(cmd) == 0:
            print(f"✅ Xong: {os.path.basename(dest)}")

def setup_comfyui():
    if not os.path.exists(f"{COMFYUI_ROOT}/main.py"):
        os.system(f"git clone https://github.com/comfyanonymous/ComfyUI {COMFYUI_ROOT}")
    else:
        print("🔄 Cập nhật ComfyUI lên bản mới nhất (cần >= 0.36.0 cho VAE int8, >= 0.38.0 cho w6a8)...")
        os.system(f"cd {COMFYUI_ROOT} && git pull -q")
    if os.path.exists(f"{COMFYUI_ROOT}/requirements.txt"):
        os.system(f"pip install -q -r {COMFYUI_ROOT}/requirements.txt")

def install_custom_nodes():
    """Cài đặt custom nodes nâng cao cho chất lượng video tốt hơn."""
    cn_dir = os.path.join(COMFYUI_ROOT, "custom_nodes")
    os.makedirs(cn_dir, exist_ok=True)

    nodes_to_install = [
        # KJNodes — tiện ích xử lý tensor/image trong ComfyUI
        ("https://github.com/kijai/ComfyUI-KJNodes.git", "ComfyUI-KJNodes"),
        # Video Helper Suite — quản lý frame sequences tốt hơn
        ("https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git", "ComfyUI-VideoHelperSuite"),
    ]

    for repo_url, folder_name in nodes_to_install:
        target = os.path.join(cn_dir, folder_name)
        if os.path.exists(target):
            print(f"✅ Custom node đã có: {folder_name}")
        else:
            print(f"⬇️ Cài đặt custom node: {folder_name} ...")
            ret = os.system(f'git clone {repo_url} "{target}"')
            if ret == 0:
                req_file = os.path.join(target, "requirements.txt")
                if os.path.exists(req_file):
                    os.system(f"pip install -q -r {req_file}")
                print(f"✅ Xong: {folder_name}")
            else:
                print(f"⚠️ Không cài được: {folder_name}")

print("="*60)
print("  MiniMax H3 — Setup & Download (MSR + I2V) — UPGRADED")
print("="*60)
os.system("apt-get -y install -qq aria2 > /dev/null 2>&1 || true")
setup_comfyui()
os.system("pip install -q uv")
os.system("uv pip install -q --system gradio opencv-python accelerate diffusers einops sentencepiece av spandrel aiohttp")

# Lưu ý: Mặc định dùng attention gốc của ComfyUI để tránh méo cuối clip khi dùng int8_convrot.
if INSTALL_SAGE_ATTENTION:
    print("\n🔧 Cài đặt SageAttention (opt-in — cảnh báo: có thể gây méo cuối clip với int8_convrot)...")
    os.system("pip install -q sageattention 2>/dev/null || true")
else:
    print("\n✅ Bỏ qua SageAttention (dùng attention mặc định của ComfyUI để đảm bảo ổn định với int8_convrot).")

download_models(MINIMAX_MODELS)
install_custom_nodes()
print(f"\n🎉 HOÀN TẤT CELL 1! (Checkpoint: {MINIMAX_CHECKPOINT_PRECISION} · Video VAE int8_convrot · Default Attention)")
