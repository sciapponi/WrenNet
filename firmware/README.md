# WrenNet XIAO ESP32S3 Sense Firmware

ESP-IDF firmware for running WrenNet bird species classification on the **Seeed Studio XIAO ESP32S3 Sense** using its onboard PDM microphone (`CLK = GPIO42`, `DATA = GPIO41`) and `esp-dl`.

## 1. Export & Quantize the Model

From the repository root, run `export_espdl.py` using the `~/.venv` Python environment:

```bash
~/.venv/bin/python export_espdl.py
```

This script:
- Loads the trained checkpoint (`runs/distill_semi_12species_resume_20261201_134425/model.pt`), `classes.json`, and `filterbank.npy`.
- Fuses `BatchNorm1d` into `Conv1d` layers and exports the backbone (`[1, 64, 301]` → `[1, 13]`) to `firmware/main/model/wrennet.onnx`.
- Quantizes the model to INT8 (`firmware/main/model/wrennet.espdl`) using `esp_ppq` and calibration clips from `/run/media/ste/PortableSSD/bird_dataset_3s/bird_dataset_3s`.
- Generates `firmware/main/filterbank_data.h` and `firmware/main/class_names.h`.

## 2. Build, Flash, and Monitor

Activate ESP-IDF (`get_idf`), then build, flash, and open the USB Serial/JTAG monitor on `/dev/ttyACM0`:

```bash
get_idf
cd firmware
idf.py set-target esp32s3
idf.py -p /dev/ttyACM0 build flash monitor
```

## 3. Pipeline Overview

1. **Audio Capture**: Records 3.0 s of 32 kHz 16-bit mono audio (`96,000` samples) into PSRAM via `driver/i2s_pdm.h`.
2. **Preprocessing** (`wrennet_preprocessing.cpp`): Reflect-padded 512-point STFT (`hop_length = 320`, Hann window via `esp-dsp`), `filterbank.npy` projection (`64 × 257`), `10 * log10(x + 1e-10)`, and per-clip standardization.
3. **Inference** (`main.cpp`): Quantizes the `[1, 64, 301]` feature tensor, runs `dl::Model`, applies softmax to the 13 output logits, and logs the top predicted class and confidence to `/dev/ttyACM0`.
