# Ultimate Vocal Remover (UVR) - CLI & Performance Benchmark Suite

This package provides a **Command-Line Interface (CLI)** and a **Real Performance & Quality Benchmarking Suite** for **RLD UVR-Opt**. It connects directly to UVR's inference engine in `separate.py` without requiring the Tkinter GUI or desktop automation.

---

## Folder Structure

```text
uvr_cli/
├── __init__.py           # Lazy package exports and version
├── __main__.py           # Package runner for `python -m uvr_cli`
├── cli.py                # Command-line interface (`run`, `bench`, `list-models`, `smoke-test`)
├── model_resolver.py     # Backend-scoped headless model discovery & parameter builder
├── runner.py             # Direct execution bridge to separate.py (MDX-Net & Demucs ONNX)
├── telemetry.py          # Real-time resource sampler (CPU, RAM, GPU %, VRAM, Power)
├── quality_metrics.py    # Reference-free & full-reference audio quality metrics (SI-SDR/SDR/SIR/SAR)
├── engine.py             # Benchmark orchestrator (warmup, rounds, telemetry, quality evaluation)
├── exporter.py           # Machine-readable JSON & CSV exporters with schema migration & path sanitization
└── README.md             # This documentation
```

---

## How It Works

1. **Backend-Scoped Model Resolution (`model_resolver.py`)**:
   Requires an explicit `--backend` / `-b` (`mdx` or `demucs`), discovers installed ONNX models (`models/MDX_Net_Models` for MDX-Net; monolithic `.onnx` models in `models/Demucs_Models/v3_v4_repo` for Demucs while hiding orphan `.yaml` configs and legacy `.th` checkpoints), computes UVR MD5 hashes, and builds `HeadlessModelData` without Tkinter dependencies.
2. **Direct Core Separation (`runner.py`)**:
   Directly instantiates `SeperateMDX`, `SeperateMDXC`, `SeperateVR`, or `SeperateDemucs` from `separate.py` and runs `.seperate()` with support for both full multi-stem (`All Stems`) and single-stem Demucs extraction.
3. **Real-Time Telemetry (`telemetry.py`)**:
   Samples process CPU %, process RAM, GPU utilization %, and device/PyTorch peak VRAM during inference.
4. **Objective Audio Quality Evaluation (`quality_metrics.py`)**:
   Runs strictly **after** CUDA synchronization and telemetry stop so benchmark timings and VRAM stay uncontaminated. Computes reference-free mixture consistency SNR and per-stem signal health on every benchmark, plus full-reference `SI-SDR`, `SDR`, `SIR`, and `SAR` when `--reference-dir` is supplied.
5. **Machine-Readable Export (`exporter.py`)**:
   Writes structured JSON reports and appends rows to `benchmark_results/summary.csv` (automatically upgrading older CSV headers in place without shifting prior rows).

---

## CLI Commands

> [!IMPORTANT]
> **`--backend` / `-b` is mandatory across all subcommands** (`list-models`, `run`, `bench`, `smoke-test`). Valid values: `mdx` (aliases: `mdx-net`, `mdxnet`) and `demucs`.

### 1. List Available Models
Scan and display installed ONNX models for a specific backend:
```powershell
# List MDX-Net ONNX models
venv\Scripts\python.exe -m uvr_cli list-models -b mdx

# List Demucs monolithic ONNX models (e.g. htdemucs.onnx, htdemucs_6s.onnx)
venv\Scripts\python.exe -m uvr_cli list-models -b demucs
```

### 2. Direct Separation (CLI-Only)
Separate an audio file directly from the terminal without GUI:

#### MDX-Net separation (CUDA or TensorRT-RTX):
```powershell
venv\Scripts\python.exe -m uvr_cli run `
    --audio "path/to/song.wav" `
    -b mdx `
    --model "UVR-MDX-NET-Inst_HQ_4.onnx" `
    --precision fp16 `
    --device trt_rtx:0 `
    --output-dir "separated_outputs"
```

#### Demucs separation (all 4 stems or 6 stems):
```powershell
venv\Scripts\python.exe -m uvr_cli run `
    -a "track.wav" `
    -b demucs `
    -m "htdemucs.onnx" `
    --stems all `
    --device trt_rtx:0
```

#### Demucs vocal extraction only (`Vocals` + `Instrumental`):
```powershell
venv\Scripts\python.exe -m uvr_cli run `
    -a "track.wav" `
    -b demucs `
    -m "htdemucs.onnx" `
    --stems vocal `
    --device trt_rtx:0
```

#### Demucs with custom Pad-and-Crop segment length:
```powershell
venv\Scripts\python.exe -m uvr_cli run `
    -a "track.wav" `
    -b demucs `
    -m "htdemucs_6s.onnx" `
    --stems guitar `
    --segment-size 4 `
    --overlap 0.25 `
    --device cuda:0
```

#### Output format & bitrate examples (`--format` / `-f`, `--bitrate` / `-br`):
```powershell
# Default MP3 output (auto bitrate -> 320k)
venv\Scripts\python.exe -m uvr_cli run -a "track.wav" -b demucs -m "htdemucs.onnx" --device trt_rtx:0

# Export stems as M4A (AAC) at 256k
venv\Scripts\python.exe -m uvr_cli run -a "track.wav" -b demucs -m "htdemucs.onnx" -f m4a -br 256k --device trt_rtx:0

# Export vocal/instrumental stems as Opus at 192k
venv\Scripts\python.exe -m uvr_cli run -a "track.wav" -b demucs -m "htdemucs.onnx" -s vocal -f opus -br 192k --device trt_rtx:0

# Export lossless WAV or FLAC (--bitrate auto ignored)
venv\Scripts\python.exe -m uvr_cli run -a "track.wav" -b mdx -m "UVR-MDX-NET-Inst_HQ_4.onnx" -f flac --device cuda:0
```

#### Parameters (`uvr_cli run`)

| Option | Flag | Type | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `--audio` | `-a` | `Path` | *Required* | Path to the input audio file to separate (WAV, FLAC, MP3, etc.). |
| `--backend` | `-b` | `Choice` | *Required* | Target backend architecture: `mdx` (`mdx-net`, `mdxnet`) or `demucs`. |
| `--model` | `-m` | `String` | *Required* | Model filename (e.g. `htdemucs.onnx`, `UVR-MDX-NET-Inst_HQ_4.onnx`), stem name, or absolute path. |
| `--stems` | `-s` | `Choice` | `all` *(Demucs)* | Demucs stem selection (`demucs` backend only): `all`, `vocal`/`vocals`, `drums`/`drum`, `bass`, `other`/`others`, `guitar`, `piano`, `instrumental`/`inst`. |
| `--precision` | `-p` | `Choice` | `fp16` | Inference precision: `fp16` or `fp32`. Demucs ONNX automatically executes at `fp32`. `bf16` is temporarily disabled. |
| `--enable-experimental-bf16` | | `Flag` | `False` | Manual developer opt-in for experimental BF16 (requires interactive `I UNDERSTAND` confirmation or `--confirm-experimental-bf16`). |
| `--confirm-experimental-bf16` | | `Flag` | `False` | Non-interactive confirmation flag for experimental BF16 (only valid with `--enable-experimental-bf16`). |
| `--device` | `-d` | `String` | `cuda:0` | Target execution device: `cuda[:N]`, `trt_rtx[:N]`, or `cpu`. |
| `--output-dir` | `-o` | `Path` | `separated_outputs` | Output directory where separated stem files will be saved. |
| `--format` | `-f` | `Choice` | `mp3` | Output audio format/codec: `wav`, `flac`, `mp3`, `m4a` (alias: `aac`), or `opus`. Requires FFmpeg on `PATH` for non-WAV formats. |
| `--bitrate` | `-br` | `String` | `auto` | Target bitrate for lossy formats with `k` suffix (e.g. `192k`, `256k`, `320k`) or `auto`. Ignored for lossless `wav` and `flac`. |
| `--segment-size` | | `String` | *Model Default* | **MDX-Net:** positive integer chunk size (e.g. `256`, `4000`). **Demucs:** `'Default'` (native 7.8s), pad-and-crop float seconds (e.g. `2`, `4`, `7.8`), or sample count (`>= 1000`, e.g. `343980`). |
| `--overlap` | | `Float` | *Model Default* | Overlap ratio between adjacent chunks (e.g. `0.25`, `0.50`, `0.75`). |
| `--batch-size` | | `Integer` | `1` | Number of chunks processed concurrently per forward pass (MDX-Net). |
| `--overwrite` | `-y` | `Flag` | `False` | Automatically overwrite existing stem files in `--output-dir` without interactive prompt. |

#### Execution Device Selection & Fallback Behavior

| Device Argument | Provider Used | Requirements & Fallback |
| :--- | :--- | :--- |
| `cuda[:N]` | `CUDAExecutionProvider` | Requires NVIDIA GPU with CUDA (RTX 20+ / Turing and newer). Falls back to `CPUExecutionProvider` if CUDA is unavailable. |
| `trt_rtx[:N]` | `NvTensorRTRTXExecutionProvider` | Requires NVIDIA RTX 30-series (Ampere, CC >= 8.0) or newer with the TensorRT-RTX EP installed. Uses persistent EP Context engine caching. Falls back to `CUDAExecutionProvider` if unsupported. |
| `cpu` | `CPUExecutionProvider` | Universal multi-threaded CPU inference. |

> [!NOTE]
> **Output Format, `auto` Bitrate Resolution, & FFmpeg Requirements (`uvr_cli run`)**:
> - `uvr_cli run` defaults to `--format mp3 --bitrate auto`.
> - Deterministic `--bitrate auto` mapping: **`MP3 -> 320k`**, **`M4A (AAC) -> 256k`**, **`OPUS (libopus VBR) -> 192k`**, and **`WAV`/`FLAC -> lossless`**.
> - Valid codec bitrate ranges when specifying `-br <N>k`: `MP3` (`32k`–`320k`), `M4A` (`32k`–`512k`), `OPUS` (`16k`–`510k`).
> - Non-WAV output formats (`flac`, `mp3`, `m4a`, `opus`) require `ffmpeg` on `PATH` (checked immediately before model loading). Per RFC 7845, Opus operates internally at **48 kHz** and FFmpeg resamples automatically.
> - `uvr_cli bench` and `uvr_cli smoke-test` always export lossless `WAV` internally so inference timing and objective DSP quality metrics remain uncontaminated.

> [!WARNING]
> **BF16 Precision Is Temporarily Disabled**:  
> `bf16` is temporarily disabled in `uvr_cli` until full BF16 support is stable. Use `fp16` (for MDX-Net) or `fp32` (for MDX-Net and Demucs ONNX; Demucs ONNX automatically normalizes to `fp32` at runtime).  
> Developers who explicitly want to test experimental BF16 must pass `--enable-experimental-bf16` and type `I UNDERSTAND` at the confirmation prompt (or pass `--confirm-experimental-bf16` in non-interactive scripts).

If destination stem files already exist in `--output-dir`, the CLI prompts `Overwrite? [Y/N]:`. Pass `--overwrite` or `-y` to overwrite non-interactively.

---

### 3. Real Performance & Audio Quality Benchmark
Benchmark MDX-Net or Demucs models across multiple rounds with hardware telemetry and objective audio quality evaluation:

#### Benchmark MDX-Net with TensorRT-RTX:
```powershell
venv\Scripts\python.exe -m uvr_cli bench `
    -a "track.wav" `
    -b mdx `
    -m "UVR-MDX-NET-Inst_HQ_4.onnx" `
    --precision fp16 `
    --device trt_rtx:0 `
    --rounds 3 `
    --warmup 1 `
    --export-dir "benchmark_results"
```

#### Benchmark Demucs with ground-truth reference stems for SI-SDR / SDR / SIR / SAR:
```powershell
venv\Scripts\python.exe -m uvr_cli bench `
    -a "track.wav" `
    -b demucs `
    -m "htdemucs.onnx" `
    --stems all `
    --reference-dir "refs/track" `
    --device trt_rtx:0 `
    --rounds 3 `
    --warmup 1
```

#### Parameters (`uvr_cli bench`)

| Option | Flag | Type | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `--audio` | `-a` | `Path` | *Required* | Path to input audio file for benchmarking (uncompressed WAV recommended). |
| `--backend` | `-b` | `Choice` | *Required* | Target backend architecture: `mdx` or `demucs`. |
| `--model` | `-m` | `String` | *Required* | Model filename, stem name, or absolute path to benchmark. |
| `--stems` | `-s` | `Choice` | `all` *(Demucs)* | Demucs stem selection (`demucs` backend only): `all`, `vocal`, `drums`, `bass`, `other`, `guitar`, `piano`, `instrumental`. |
| `--precision` | `-p` | `Choice` | `fp16` | Inference precision: `fp16` or `fp32` (`bf16` is temporarily disabled; Demucs ONNX runs in `fp32`). |
| `--device` | `-d` | `String` | `cuda:0` | Target execution device: `cuda[:N]`, `trt_rtx[:N]`, or `cpu`. |
| `--rounds` | `-r` | `Integer` | `3` | Number of measured benchmark rounds to run after warmup. |
| `--warmup` | `-w` | `Integer` | `1` | Number of untimed warmup rounds to prime sessions and GPU allocations. |
| `--export-dir` | `-e` | `Path` | `benchmark_results` | Directory where JSON telemetry reports and `summary.csv` will be saved. |
| `--reference-dir` | | `Path` | `None` | Optional directory containing ground-truth reference stem WAV/FLAC files (e.g. `vocals.wav`, `drums.wav`, `bass.wav`, `other.wav`, or `track_(Vocals).wav`) for full-reference `SI-SDR`, `SDR`, `SIR`, and `SAR` calculation. |
| `--segment-size` | | `String` | *Model Default* | MDX integer chunk size or Demucs pad-and-crop seconds / `'Default'`. |
| `--overlap` | | `Float` | *Model Default* | Custom overlap ratio (e.g. `0.25`, `0.50`, `0.75`). |
| `--batch-size` | | `Integer` | `1` | Number of chunks evaluated per forward pass (MDX-Net). |

---

### 4. Automated Smoke Test
Run an end-to-end verification test using an automatically generated 2-second synthetic stereo audio clip (explicit `-b` required):
```powershell
# MDX-Net smoke test
venv\Scripts\python.exe -m uvr_cli smoke-test -b mdx --device cpu

# Demucs smoke test
venv\Scripts\python.exe -m uvr_cli smoke-test -b demucs --device cpu

# Demucs single-stem smoke test on TensorRT-RTX
venv\Scripts\python.exe -m uvr_cli smoke-test -b demucs --stems vocal --device trt_rtx:0
```

#### Parameters (`uvr_cli smoke-test`)

| Option | Flag | Type | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `--backend` | `-b` | `Choice` | *Required* | Target backend architecture: `mdx` or `demucs`. |
| `--model` | `-m` | `String` | *First Available* | Optional model name or absolute path (defaults to the first installed ONNX model for that backend). |
| `--stems` | `-s` | `Choice` | `all` *(Demucs)* | Optional Demucs stem selection (`demucs` backend only). |
| `--precision` | `-p` | `Choice` | `fp16` | Inference precision: `fp16` or `fp32` (`bf16` temporarily disabled; Demucs ONNX normalizes to `fp32`). |
| `--device` | `-d` | `String` | `cuda:0` | Target execution device: `cuda[:N]`, `trt_rtx[:N]`, or `cpu`. |
| `--export-dir` | `-e` | `Path` | `benchmark_results` | Directory where smoke test reports will be saved. |

---

## Output Data Format

### 1. Tabular CSV (`benchmark_results/summary.csv`)
Columns included in the CSV summary:
- `session_id`: Unique identifier for the benchmark session
- `timestamp_utc`: UTC timestamp of the run
- `gpu_name`, `cpu_name`: Hardware device names
- `model_name`, `model_hash`, `backend`, `precision`, `device`: Model & runtime metadata
- `segment_size`, `overlap`, `batch_size`: Separation parameters (`segment` for Demucs, `mdx_segment_size` for MDX-Net)
- `audio_file`, `audio_duration_sec`: Input audio metadata
- `round`, `total_time_sec`, `inference_time_sec`, `speed_factor_rt`: Timing & throughput metrics
- `peak_torch_vram_mb`, `peak_device_vram_mb`, `avg_gpu_util_percent`, `peak_gpu_util_percent`, `avg_cpu_util_percent`, `peak_process_ram_mb`: Hardware telemetry
- `mix_consistency_snr_db`: Reference-free SNR (dB) between input mixture and sum of generated complementary stems
- `mean_si_sdr_db`: Mean Scale-Invariant Signal-to-Distortion Ratio (dB) across matched reference stems (blank when `--reference-dir` is omitted)
- `mean_sdr_db`: Mean Signal-to-Distortion Ratio (dB) across matched reference stems
- `mean_sir_db`: Mean Signal-to-Interference Ratio (dB) across matched reference stems (computed when `>= 2` reference stems are present)
- `mean_sar_db`: Mean Signal-to-Artifact Ratio (dB) across matched reference stems
- `git_commit`, `python_version`, `input_hash`, `status`: Reproducibility metadata and completion status

### 2. Structured JSON (`benchmark_results/<session_id>.json`)
Contains the full hardware profile, audio metadata, backend-specific `model_info` (including `demucs_stems` for Demucs), per-round timing & telemetry, `summary` (including `quality_metrics` summary scalars), and a top-level `quality_metrics` block with per-stem signal health (`rms_dbfs`, `peak_dbfs`, `clipping_ratio`, `is_finite`) and full-reference scores (`si_sdr_db`, `sdr_db`, `sir_db`, `sar_db`) for each evaluated stem.

---

## License

The **Ultimate Vocal Remover CLI & Performance Benchmark Suite (`uvr_cli`)** is open-source and released under the [**GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)**](LICENSE).

```text
Copyright (C) 2026 RevLayDust
```
