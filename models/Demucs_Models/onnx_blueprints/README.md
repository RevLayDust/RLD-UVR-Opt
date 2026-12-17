# Demucs v4 Weight-Less ONNX Blueprints (MIT)

This directory contains **weight-less ONNX graph blueprints** and deterministic parameter mapping manifests for Demucs v4 (`htdemucs` and `htdemucs_6s`):

- `htdemucs_skeleton.onnx.gz` + `htdemucs_weight_map.json`
- `htdemucs_6s_skeleton.onnx.gz` + `htdemucs_6s_weight_map.json`

## Licensing & Weight Provenance

- **Blueprints, DSP generators, and assembler code (`engine/demucs_assembler/`):** Licensed under the **MIT License**. These files contain **zero bytes** of Meta pretrained model weights; all `graph.initializer` payloads and large DSP `Constant` tables are stripped prior to committing.
- **Pretrained Demucs weights (`.th` checkpoints):** Not redistributed in this repository. When a user initiates a download via the UVR Download Center or `python -m uvr_cli download-demucs`, the official `.th` checkpoint is downloaded directly from Meta Research's official CDN (`https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/`), verified via SHA-256, and assembled locally on the user's machine into an ONNX Runtime model using pure Python (`numpy` + `onnx`, no PyTorch required). Pretrained weights remain subject to Meta Research's original terms and underlying training dataset licenses.

## Architecture Note

The ONNX graph implements a native-op-free STFT/ISTFT pipeline compatible with ONNX Runtime CPU, CUDA, DirectML, and TensorRT-RTX:

- **STFT (`/real_stft/`):** Two strided `Conv` ops (`kernel=4096`, `stride=1024`) using deterministic orthonormal periodic-Hann cosine and `-sin` kernels synthesized locally via `engine/demucs_assembler/dsp_generator.py`.
- **ISTFT (`/real_istft/`):** Fused `MatMul` (`[4098, 4096]` orthonormal IRFFT + periodic Hann window) followed by **4-way Overlap-Add** (`Reshape` to `[..., 4, 1024]`, 4 shifted `Pad` branches, 3 `Add` ops) and element-wise division by a **Precomputed Envelope** (`[347136]` squared periodic-Hann sum for `T=340` frames, center-trimmed by `2048`).
