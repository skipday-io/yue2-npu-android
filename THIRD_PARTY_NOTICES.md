# Third-Party Notices

The **Alunan** Android application, C++ inference engine (`engine/`), build scripts (`scripts/`), and conversion/quantization tools (`tools/`) are licensed under the **MIT License** — see [`LICENSE`](LICENSE).

This project uses or interoperates with the following third-party software and model weights, which remain under their own respective licenses:

## Software Dependencies

- **`llama.cpp` / `ggml`** (`engine/third_party/llama.cpp`, fork [`skipday-io/llama.cpp`](https://github.com/skipday-io/llama.cpp), branch `yue2-htp-sin`)
  - License: **MIT License** (`Copyright (c) 2023-2026 The ggml authors`)
  - Source license file: `engine/third_party/llama.cpp/LICENSE`

- **Vulkan-Hpp** (header-only C++ bindings, fetched during native build)
  - License: **Apache License 2.0**
  - Upstream: https://github.com/KhronosGroup/Vulkan-Hpp

- **Qualcomm Hexagon SDK `6.7.0.0`** *(optional build toolchain for compiling `libggml-htp-v*.so` DSP skeletons)*
  - License: **Qualcomm Hexagon SDK license terms** (applies to the SDK toolchain/runtime headers; the `ggml-hexagon` backend source itself inside `llama.cpp` is MIT-licensed).
  - Review the Qualcomm Hexagon SDK EULA before redistributing compiled Hexagon DSP skeleton binaries commercially.

## Model Weights (NOT Covered by MIT License)

Alunan does **not** bundle model weights in its source repository or APK. Weights are downloaded separately at runtime or sideloaded by the user.

- **`m-a-p/YuE2-3B`** & **`m-a-p/YuE2-Vae`** (and quantized GGUF derivatives at [`skipday/YuE2-3B-GGUF`](https://huggingface.co/skipday/YuE2-3B-GGUF))
  - License: **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**
  - Upstream: https://huggingface.co/m-a-p/YuE2-3B and https://huggingface.co/m-a-p/YuE2-Vae
  - Commercial use (including ad-supported, paid, or subscription apps relying on these weights) is **not permitted** under CC BY-NC 4.0 without separate authorization from the upstream authors.
