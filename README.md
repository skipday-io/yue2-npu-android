<p align="center">
  <img width="100%" src="assets/banner.jpg" alt="Alunan — On-Device Android NPU Music Studio" />
</p>

<p align="center">
  <a href="https://github.com/skipday-io/yue2-npu-android-alunan/releases"><img title="Release" src="https://img.shields.io/github/v/release/skipday-io/yue2-npu-android-alunan?style=for-the-badge&color=E84515&label=Release" /></a>
  <a href="LICENSE"><img title="App License" src="https://img.shields.io/badge/License-MIT-1B7F4C?style=for-the-badge&logo=opensourceinitiative&logoColor=white" /></a>
  <a href="THIRD_PARTY_NOTICES.md"><img title="Weights License" src="https://img.shields.io/badge/Weights-CC%20BY--NC%204.0-555555?style=for-the-badge&logo=creativecommons&logoColor=white" /></a>
  <a href="#building-from-source"><img title="Android" src="https://img.shields.io/badge/Android-ARM64--v8a-3DDC84?style=for-the-badge&logo=android&logoColor=white" /></a>
</p>
<p align="center">
  <a href="#measured-performance-galaxy-s24-ultra-snapdragon-8-gen-3"><img title="Hexagon NPU" src="https://img.shields.io/badge/Hexagon_NPU-HTP_v73--v81-E84515?style=for-the-badge&logo=qualcomm&logoColor=white" /></a>
  <a href="https://huggingface.co/skipday/YuE2-3B-GGUF"><img title="Hugging Face Weights" src="https://img.shields.io/badge/Hugging_Face-YuE2--3B--GGUF-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" /></a>
  <a href="https://github.com/skipday-io/yue2-npu-android-alunan/releases"><img title="Downloads" src="https://img.shields.io/github/downloads/skipday-io/yue2-npu-android-alunan/total?style=for-the-badge&color=161614&logo=github" /></a>
  <a href="https://github.com/skipday-io"><img title="Author" src="https://img.shields.io/badge/Author-skipday--io-161614?style=for-the-badge&logo=github&logoColor=white" /></a>
</p>

<p align="center">
  • <a href="#screenshots">Screenshots</a>
  • <a href="#app-highlights">Highlights</a>
  • <a href="#measured-performance-galaxy-s24-ultra-snapdragon-8-gen-3">Benchmarks</a>
  • <a href="https://github.com/skipday-io/yue2-npu-android-alunan/releases">Releases</a>
  • <a href="https://huggingface.co/skipday/YuE2-3B-GGUF">Models</a>
  • <a href="#building-from-source">Build</a>
  • <a href="LICENSE">License</a>
  • <a href="https://github.com/skipday-io/yue2-npu-android-alunan/issues">Issues</a> •
</p>

> **Alunan (`io.skipday.yue2`)**: On-device Android **Text-to-Music** studio and inference engine generating 48 kHz stereo songs up to 4 minutes long — powered by **YuE2-3B** (optional ABC score planning: `Off` / `Melody` / `Full`) and **GGML / llama.cpp** ([`skipday-io/llama.cpp`](https://github.com/skipday-io/llama.cpp) branch `yue2-htp-sin`, adding `HTP_OP_UNARY_SIN` for full Hexagon NPU Audio VAE decode).

---

## Supported Backends

<p align="left">
  <img src="https://img.shields.io/badge/Hexagon_NPU-HTP_v73--v81-E84515?style=for-the-badge&logo=qualcomm&logoColor=white" alt="Qualcomm Hexagon NPU" />
  <img src="https://img.shields.io/badge/Vulkan_GPU-Adreno_%7C_Mali_%7C_Xclipse-161614?style=for-the-badge&logo=vulkan&logoColor=white" alt="Vulkan GPU" />
  <img src="https://img.shields.io/badge/ARM64_CPU-NEON_%2B_dotprod-555555?style=for-the-badge&logo=arm&logoColor=white" alt="ARM64 CPU" />
</p>

- **Qualcomm Hexagon NPU** (`ggml-hexagon` + HTP v73/v75/v79/v81) — runs AR, Cond KV, NAR, and Audio VAE end-to-end on NPU (`splits = 1` across every stage)
- **Android GPU** (`ggml-vulkan`: Adreno, Mali, Immortalis, Xclipse, PowerVR)
- **Universal ARM64 CPU** (`ggml-cpu`: NEON + FP16 + dotprod)

## Tested On

<p align="left">
  <img src="https://img.shields.io/badge/Galaxy_S24_Ultra-Snapdragon_8_Gen_3-1B7F4C?style=for-the-badge&logo=samsung&logoColor=white" alt="Galaxy S24 Ultra" />
  <img src="https://img.shields.io/badge/Android-17_(min_API_28)-161614?style=for-the-badge&logo=android&logoColor=white" alt="Android 17" />
</p>

Model weights repository: [`skipday/YuE2-3B-GGUF`](https://huggingface.co/skipday/YuE2-3B-GGUF) (CC BY-NC 4.0, derived from [`m-a-p/YuE2-3B`](https://huggingface.co/m-a-p/YuE2-3B) and [`m-a-p/YuE2-Vae`](https://huggingface.co/m-a-p/YuE2-Vae)).

## Download

- **GitHub Releases**: Download the latest signed `arm64-v8a` APK and `SHA256SUMS.txt` from [GitHub Releases](https://github.com/skipday-io/yue2-npu-android-alunan/releases).
- **Obtainium** *(automatic updates directly from GitHub Releases)*:

<p align="left">
  <a href="https://apps.obtainium.imranr.dev/redirect?r=obtainium://app/%7B%22id%22%3A%22io.skipday.yue2%22%2C%22url%22%3A%22https%3A%2F%2Fgithub.com%2Fskipday-io%2Fyue2-npu-android-alunan%22%2C%22author%22%3A%22skipday-io%22%2C%22name%22%3A%22Alunan%22%7D"><img src="assets/badge_obtainium.png" alt="Get it on Obtainium" height="48" /></a>
</p>

---

## Screenshots

<p align="center">
  <img src="https://github.com/user-attachments/assets/0db9a31c-a976-4f74-bb67-d08a8b28c5f5" width="172" alt="Studio Deck" />
  <img src="https://github.com/user-attachments/assets/99100a47-7360-47c3-bbdf-14639eea8e20" width="172" alt="Models & Resumable Downloads" />
  <img src="https://github.com/user-attachments/assets/5b2cbd48-0cc1-49bb-acf7-6641f6fccae1" width="172" alt="Tape Library" />
  <img src="https://github.com/user-attachments/assets/3a2c9c03-2fb9-4e96-ba0f-ae2b50a7f157" width="172" alt="Full Tape Deck Player" />
  <img src="https://github.com/user-attachments/assets/09bac8be-8294-46fd-82ee-179ea4aa4f28" width="172" alt="System & Theme Settings" />
</p>

## App Highlights

- **Braun Atelier Industrial UI** with **System / Light (Aluminum) / Dark (Anodized)** themes.
- **Studio (`DECK 01`)**: Generate up to **4-minute (240 s)** 48 kHz stereo tracks with persistent draft state, **LLM Prompt Architect** (copies structured prompts for title, style, and lyrics and parses responses back automatically), **DPM2M** 2nd-order multistep diffusion presets (`FAST 12` / `BALANCED 16` / `QUALITY 24`), and live VFD telemetry (rolling `tok/s`, elapsed/ETA, and battery thermal readout).
- **Resumable Model Downloads (`DECK 02`)**: Foreground download service with live progress/speed/ETA notification, HTTP `Range` + `If-Range` resume, GGUF header validation, and automatic network-drop recovery.
- **Tape Library & Music Player (`DECK 03`)**: Foreground `MediaSession` playback service with native lockscreen/notification seekbar, animated dual-reel tape deck & LED equalizer, persistent bottom mini player, embedded **ID3v2.3 lyrics** in WAV (plus optional hardware **M4A/AAC** output), and WAV/M4A sharing.
- **System (`DECK 04`)**: Live backend detection (Hexagon NPU / Vulkan GPU / ARM64 CPU), backend routing, AR KV cache precision (**`AUTO` / `F16` / `Q8_0`** — `AUTO` switches to Hadamard-rotated `Q8_0` on >60 s or ABC runs, cutting NPU KV RAM by ~63%), CPU thread tuning, and audio format selection.

## Measured Performance (Galaxy S24 Ultra, Snapdragon 8 Gen 3)

| Config | AR (750 tok) | Cond KV | NAR (16 steps) | Audio VAE (30s stereo) | Total (30s song) | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| **`Q4_0` (`ggml-hexagon 2.0`, Direct KV + `DPM2M 16`, 100% NPU)** | **`22.76s` (`32.96 tok/s`)** | **`0.16s`** | `5.03s` | `4.16s` | **`39.03s`** | `1014 MiB` |
| **`Q4_K_M` (`ggml-hexagon 2.0`, Direct KV + `DPM2M 16`, 100% NPU)** | **`24.37s` (`30.77 tok/s`)** | **`0.14s`** | `5.26s` | `4.10s` | **`41.20s`** | **`829 MiB`** |
| `Q4_K_M` (`ggml-hexagon 2.0`, Euler 16, 100% NPU, prev) | `25.73s` (`29.15 tok/s`) | `3.45s` | `4.56s` | `4.08s` | `47.60s` | `1076 MiB` |
| `Q4_K_M` (`ggml-hexagon 1.x`, Euler 16, 100% NPU, app) | `30.36s` (`24.7 tok/s`) | `1.79s` | `8.63s` | `5.14s` | `50.71s` | `1284 MiB` |
| `Q4_K_M` (NPU AR/NAR + Vulkan VAE, prev) | `30.11s` (`24.9 tok/s`) | `1.83s` | `8.89s` | `57.40s` | `104.28s` | `1288 MiB` |

*(Burst AR speed on 10 s clips reaches `36.96 tok/s` on `Q4_0` and `35.74 tok/s` on `Q4_K_M`. `DPM2M 16` achieves `31.45 dB` latent SNR vs `DPM2 32` — `+10.9 dB` higher quality than `Euler 16` at equal speed.)*

## Repository Layout

- `engine/`
  - `third_party/llama.cpp` — Git submodule tracking `skipday-io/llama.cpp` (`yue2-htp-sin` branch: upstream `ggml-org/llama.cpp` `5e6424e` + `HTP_OP_UNARY_SIN` via `hvx_vec_sin_f32`).
  - `include/yue2/yue2_api.h` — Public C++ API.
  - `src/` — Sequential AR → NAR → VAE pipeline (`yue2_ar.cpp`, `yue2_nar.cpp`, `yue2_vae.cpp`, `yue2_pipeline.cpp`, `yue2_common.{h,cpp}`, `yue2_quantize.cpp`, `yue2_cli.cpp`, `yue2_jni.cpp`).
  - `cmake-stubs/` — Portable `SPIRV-HeadersConfig.cmake` wrapper pointing at the NDK's bundled headers.
- `scripts/build_android_native.sh` — Cross-compiles `llama.cpp`, `ggml-vulkan`, `ggml-cpu`, optionally `ggml-hexagon` (+ HTP v73/v75/v79/v81), `yue2-cli`, and `libyue2_jni.so` for `arm64-v8a`, staging `.so` files into `app/src/main/jniLibs/arm64-v8a/`.
- `tools/`
  - `convert_yue2_to_gguf.py` — Converts `yue2_3b_bf16.safetensors` into `yue2-ar-f16.gguf`, `yue2-nar-f16.gguf`, `yue2-vae-f16.gguf`, and `models/tokenizer.json`.
  - `verify_conversion.py` — Verifies exact `llama-tokenize` parity and folded Oobleck VAE parity vs PyTorch.
  - `verify_parity.py` — Verifies AR logits, conditioning KV cache, NAR velocity (`t=0.5`), and VAE waveform vs PyTorch BF16.
  - `quantize_all.sh` — Produces all 5 GGUF tiers (`q4_0`, `q4_k_m`, `q5_k_m`, `q6_k`, `q8_0`) into `models/gguf/`.
  - `benchmark_quants.py` — Benchmarks all 5 tiers against F16 (cosine sim, SNR, RMS/peak/clip WAV checks).
- `app/` — Jetpack Compose app (`io.skipday.yue2`) with **Studio**, **Models**, **Tape**, and **System** decks plus foreground generation, resumable download, and media playback services.

## Building From Source

### Prerequisites
- **Android NDK r29+** (`ANDROID_NDK_ROOT` or installed under `$ANDROID_HOME/ndk/`, e.g. `29.0.14206865`)
- **CMake 3.18+**, **Ninja**, **Git**, **JDK 17+**
- *(Optional, for Qualcomm Hexagon NPU)*: **Hexagon SDK `6.7.0.0`** (Tools `21.0.04`), publicly available from [`snapdragon-toolchain/hexagon-sdk`](https://github.com/snapdragon-toolchain/hexagon-sdk/releases/tag/v6.7.0.0) (no Qualcomm account required). Set `HEXAGON_SDK_ROOT` and `HEXAGON_TOOLS_ROOT` (or extract into `~/Qualcomm/opt/hexagon/6.7.0.0`). Without it, `build_android_native.sh` automatically builds **Vulkan GPU + CPU** only.

### 1. Clone (with submodule)
```bash
git clone --recursive https://github.com/skipday-io/yue2-npu-android-alunan.git
cd yue2-npu-android-alunan
# Or, if already cloned without --recursive:
# git submodule update --init --recursive
```

### 2. Build Android Native Libraries
```bash
# Auto-detects ANDROID_NDK_ROOT (and HEXAGON_SDK_ROOT if installed) and fetches Vulkan-Hpp v1.3.275
bash scripts/build_android_native.sh
```
Override paths with environment variables if needed:
```bash
ANDROID_NDK_ROOT=/path/to/ndk \
HEXAGON_SDK_ROOT=/path/to/hexagon/sdk \
HEXAGON_TOOLS_ROOT=/path/to/hexagon/sdk/tools/HEXAGON_Tools/<ver> \
bash scripts/build_android_native.sh
```

### 3. Build & Install the Android App
```bash
./gradlew :app:assembleDevDebug   # or :app:installDevDebug when a device is attached
```

### Optional: Convert & Quantize Models Locally
```bash
# 1. Convert BF16 checkpoint to F16 GGUFs (using a Python env with torch, safetensors, tokenizers, gguf)
python tools/convert_yue2_to_gguf.py

# 2. Build desktop C++ tools (yue2-cli, yue2-quantize)
cmake -S engine -B engine/build-host -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build-host -j$(nproc)

# 3. Quantize all 5 tiers + benchmark
bash tools/quantize_all.sh
python tools/benchmark_quants.py
```

## On-Device ADB Testing

```bash
adb shell "mkdir -p /data/local/tmp/yue2"
adb push engine/android-dist/. /data/local/tmp/yue2/
adb push models/gguf/yue2-ar-q4_k_m.gguf models/gguf/yue2-nar-q4_k_m.gguf models/gguf/yue2-vae-f16.gguf /sdcard/Download/skipday_yue2/

# Check detected backends (HTP0, Vulkan0, CPU)
adb shell "chmod +x /data/local/tmp/yue2/yue2-cli && LD_LIBRARY_PATH=/data/local/tmp/yue2 ADSP_LIBRARY_PATH=/data/local/tmp/yue2 GGML_HEXAGON_DEVICES=HTP0 /data/local/tmp/yue2/yue2-cli --list-devices"

# Run 30s generation on Hexagon NPU
adb shell "LD_LIBRARY_PATH=/data/local/tmp/yue2 ADSP_LIBRARY_PATH=/data/local/tmp/yue2 GGML_HEXAGON_DEVICES=HTP0 /data/local/tmp/yue2/yue2-cli \
  --ar /sdcard/Download/skipday_yue2/yue2-ar-q4_k_m.gguf \
  --nar /sdcard/Download/skipday_yue2/yue2-nar-q4_k_m.gguf \
  --vae /sdcard/Download/skipday_yue2/yue2-vae-f16.gguf \
  --style 'retro 80s synthwave, warm analog pads, punchy drums' \
  --cot off --duration 30 --steps 16 --sampler euler --cfg 1.0 --device npu \
  --out /data/local/tmp/yue2/out_npu.wav"
```

For the APK, sideload models into `/sdcard/Download/skipday_yue2/` or `/sdcard/Android/data/io.skipday.yue2/files/models/` and tap **Refresh** in the **Models** tab.

## License

- **Alunan application, C++ inference engine, scripts, and tools**: **MIT License** — see [`LICENSE`](LICENSE).
- **`llama.cpp` / `ggml`**: **MIT License** (copyright retained by the ggml authors).
- **Model weights (`m-a-p/YuE2-3B`, `m-a-p/YuE2-Vae`, and [`skipday/YuE2-3B-GGUF`](https://huggingface.co/skipday/YuE2-3B-GGUF))**: **CC BY-NC 4.0 (Non-Commercial)** — **not** covered by the app's MIT license. Weights are downloaded separately or sideloaded by the user.

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for full details, including Qualcomm Hexagon SDK and Vulkan-Hpp notices.
