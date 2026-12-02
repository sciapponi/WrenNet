#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "driver/i2s_pdm.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "dl_model_base.hpp"
#include "dl_tensor_base.hpp"

#include "class_names.h"
#include "wrennet_preprocessing.h"

static const char *TAG = "wrennet_app";

// XIAO ESP32S3 Sense onboard PDM microphone pins
static constexpr gpio_num_t PDM_CLK_GPIO = GPIO_NUM_42;
static constexpr gpio_num_t PDM_DATA_GPIO = GPIO_NUM_41;

extern const uint8_t wrennet_espdl_start[] asm("_binary_wrennet_espdl_start");
extern const uint8_t wrennet_espdl_end[] asm("_binary_wrennet_espdl_end");
extern const int16_t test_blackbird_pcm_start[] asm("_binary_test_blackbird_pcm_start");

static i2s_chan_handle_t s_rx_handle = nullptr;

static bool init_pdm_mic(void) {
    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    chan_cfg.dma_desc_num = 8;
    chan_cfg.dma_frame_num = 1024;
    ESP_ERROR_CHECK(i2s_new_channel(&chan_cfg, nullptr, &s_rx_handle));

    i2s_pdm_rx_config_t pdm_rx_cfg = {
        .clk_cfg = I2S_PDM_RX_CLK_DEFAULT_CONFIG(WRENNET_SAMPLE_RATE),
        .slot_cfg = I2S_PDM_RX_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {
            .clk = PDM_CLK_GPIO,
            .din = PDM_DATA_GPIO,
            .invert_flags = {
                .clk_inv = false,
            },
        },
    };
    ESP_ERROR_CHECK(i2s_channel_init_pdm_rx_mode(s_rx_handle, &pdm_rx_cfg));
    ESP_ERROR_CHECK(i2s_channel_enable(s_rx_handle));
    ESP_LOGI(TAG, "PDM microphone initialized (%d Hz, 16-bit mono, CLK=%d, DATA=%d)",
             WRENNET_SAMPLE_RATE, PDM_CLK_GPIO, PDM_DATA_GPIO);
    return true;
}

static bool record_audio_3s(int16_t *dst_pcm) {
    size_t total_bytes = WRENNET_CLIP_SAMPLES * sizeof(int16_t);
    size_t offset = 0;
    uint8_t *dst_bytes = reinterpret_cast<uint8_t *>(dst_pcm);

    while (offset < total_bytes) {
        size_t bytes_read = 0;
        esp_err_t ret = i2s_channel_read(s_rx_handle, dst_bytes + offset, total_bytes - offset, &bytes_read, pdMS_TO_TICKS(1000));
        if (ret != ESP_OK) {
            ESP_LOGE(TAG, "i2s_channel_read failed: %d", ret);
            return false;
        }
        offset += bytes_read;
    }
    return true;
}

static void softmax(const float *logits, float *probs, int n) {
    float max_val = logits[0];
    for (int i = 1; i < n; ++i) {
        if (logits[i] > max_val) {
            max_val = logits[i];
        }
    }
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        probs[i] = expf(logits[i] - max_val);
        sum += probs[i];
    }
    const float inv_sum = 1.0f / (sum + 1e-12f);
    for (int i = 0; i < n; ++i) {
        probs[i] *= inv_sum;
    }
}

extern "C" void app_main(void) {
    ESP_LOGI(TAG, "=== WrenNet XIAO ESP32S3 Sense ===");

    if (!wrennet_preprocess_init()) {
        ESP_LOGE(TAG, "Preprocessing init failed");
        return;
    }
    init_pdm_mic();

    // Allocate 3s PCM buffer and [64, 301] feature buffer in PSRAM
    int16_t *pcm_buf = static_cast<int16_t *>(
        heap_caps_malloc(WRENNET_CLIP_SAMPLES * sizeof(int16_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    float *feat_buf = static_cast<float *>(
        heap_caps_malloc(WRENNET_N_FILTERS * WRENNET_N_FRAMES * sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));

    if (!pcm_buf || !feat_buf) {
        ESP_LOGE(TAG, "Failed to allocate PSRAM buffers");
        return;
    }

    ESP_LOGI(TAG, "Loading ESP-DL model...");
    const size_t model_size = static_cast<size_t>(wrennet_espdl_end - wrennet_espdl_start);
    void *aligned_model = heap_caps_aligned_alloc(16, model_size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!aligned_model) {
        ESP_LOGE(TAG, "Failed to allocate 16-byte aligned PSRAM for model (%u bytes)", (unsigned)model_size);
        return;
    }
    memcpy(aligned_model, wrennet_espdl_start, model_size);
    dl::Model *model = new dl::Model(static_cast<const char *>(aligned_model), fbs::MODEL_LOCATION_IN_FLASH_RODATA);
    if (!model) {
        ESP_LOGE(TAG, "Failed to load WrenNet ESP-DL model");
        return;
    }

    auto inputs = model->get_inputs();
    auto outputs = model->get_outputs();
    dl::TensorBase *input_tensor = inputs.begin()->second;
    dl::TensorBase *output_tensor = outputs.begin()->second;

    ESP_LOGI(TAG, "Input shape: [%d, %d, %d], dtype=%d, exp=%d | Output dtype=%d, exp=%d",
             input_tensor->shape.size() > 0 ? input_tensor->shape[0] : -1,
             input_tensor->shape.size() > 1 ? input_tensor->shape[1] : -1,
             input_tensor->shape.size() > 2 ? input_tensor->shape[2] : -1,
             (int)input_tensor->dtype, input_tensor->exponent,
             (int)output_tensor->dtype, output_tensor->exponent);

    ESP_LOGI(TAG, "Model loaded. Running one-shot self-test on embedded Turdus_merula clip...");

    auto run_inference = [&](const int16_t *pcm, float *probs_out, int64_t &prep_us, int64_t &inf_us) {
        int64_t t1 = esp_timer_get_time();
        wrennet_preprocess(pcm, feat_buf);
        int64_t t2 = esp_timer_get_time();

        // Quantize float32 features [64, 301] -> NWC [1, 301, 64]
        const float in_scale = DL_SCALE(input_tensor->exponent);
        if (input_tensor->dtype == dl::DATA_TYPE_INT8) {
            int8_t *dst = static_cast<int8_t *>(input_tensor->data);
            const float inv_scale = 1.0f / in_scale;
            for (int t = 0; t < WRENNET_N_FRAMES; ++t) {
                for (int f = 0; f < WRENNET_N_FILTERS; ++f) {
                    int q = (int)lrintf(feat_buf[f * WRENNET_N_FRAMES + t] * inv_scale);
                    if (q > 127) q = 127;
                    if (q < -128) q = -128;
                    dst[t * WRENNET_N_FILTERS + f] = (int8_t)q;
                }
            }
        } else if (input_tensor->dtype == dl::DATA_TYPE_INT16) {
            int16_t *dst = static_cast<int16_t *>(input_tensor->data);
            const float inv_scale = 1.0f / in_scale;
            for (int t = 0; t < WRENNET_N_FRAMES; ++t) {
                for (int f = 0; f < WRENNET_N_FILTERS; ++f) {
                    int q = (int)lrintf(feat_buf[f * WRENNET_N_FRAMES + t] * inv_scale);
                    if (q > 32767) q = 32767;
                    if (q < -32768) q = -32768;
                    dst[t * WRENNET_N_FILTERS + f] = (int16_t)q;
                }
            }
        } else {
            float *dst = static_cast<float *>(input_tensor->data);
            for (int t = 0; t < WRENNET_N_FRAMES; ++t) {
                for (int f = 0; f < WRENNET_N_FILTERS; ++f) {
                    dst[t * WRENNET_N_FILTERS + f] = feat_buf[f * WRENNET_N_FRAMES + t];
                }
            }
        }

        model->run();
        int64_t t3 = esp_timer_get_time();

        float logits[WRENNET_NUM_CLASSES];
        const float out_scale = DL_SCALE(output_tensor->exponent);
        if (output_tensor->dtype == dl::DATA_TYPE_INT8) {
            const int8_t *src = static_cast<const int8_t *>(output_tensor->data);
            for (int i = 0; i < WRENNET_NUM_CLASSES; ++i) {
                logits[i] = (float)src[i] * out_scale;
            }
        } else if (output_tensor->dtype == dl::DATA_TYPE_INT16) {
            const int16_t *src = static_cast<const int16_t *>(output_tensor->data);
            for (int i = 0; i < WRENNET_NUM_CLASSES; ++i) {
                logits[i] = (float)src[i] * out_scale;
            }
        } else {
            memcpy(logits, output_tensor->data, WRENNET_NUM_CLASSES * sizeof(float));
        }
        softmax(logits, probs_out, WRENNET_NUM_CLASSES);
        prep_us = t2 - t1;
        inf_us = t3 - t2;
    };

    auto get_top3 = [](const float *probs, int top[3]) {
        top[0] = top[1] = top[2] = 0;
        for (int i = 0; i < WRENNET_NUM_CLASSES; ++i) {
            if (probs[i] > probs[top[0]]) {
                top[2] = top[1]; top[1] = top[0]; top[0] = i;
            } else if (i != top[0] && (top[1] == top[0] || probs[i] > probs[top[1]])) {
                top[2] = top[1]; top[1] = i;
            } else if (i != top[0] && i != top[1] && (top[2] == top[0] || top[2] == top[1] || probs[i] > probs[top[2]])) {
                top[2] = i;
            }
        }
    };

    float probs[WRENNET_NUM_CLASSES];
    int top[3];
    int64_t prep_us = 0, inf_us = 0;
    run_inference(test_blackbird_pcm_start, probs, prep_us, inf_us);
    get_top3(probs, top);
    ESP_LOGI(TAG, "SELF-TEST (0033.mp3) | Prep: %lld ms | Inf: %lld ms | Top3: %s (%.1f%%), %s (%.1f%%), %s (%.1f%%)",
             prep_us / 1000, inf_us / 1000,
             WRENNET_CLASS_NAMES[top[0]], probs[top[0]] * 100.0f,
             WRENNET_CLASS_NAMES[top[1]], probs[top[1]] * 100.0f,
             WRENNET_CLASS_NAMES[top[2]], probs[top[2]] * 100.0f);

    ESP_LOGI(TAG, "Starting 3s record -> preprocess -> inference loop.");

    while (true) {
        int64_t t0 = esp_timer_get_time();
        if (!record_audio_3s(pcm_buf)) {
            vTaskDelay(pdMS_TO_TICKS(500));
            continue;
        }
        int64_t t1 = esp_timer_get_time();

        // 30 ms short-window AC RMS with DC removal, ~1 kHz high-pass filter, and 4x gain
        static constexpr int WIN_SAMPLES = 960;  // 30 ms @ 32 kHz
        static constexpr float HP_ALPHA = 0.82f; // ~1 kHz 1st-order HPF @ 32 kHz
        static constexpr float SW_GAIN = 4.0f;
        static constexpr float AC_RMS_THRESHOLD = 50.0f;

        float max_win_ac_rms = 0.0f;
        float hp_y = 0.0f;
        float prev_x = 0.0f;

        for (int w_start = 0; w_start + WIN_SAMPLES <= WRENNET_CLIP_SAMPLES; w_start += WIN_SAMPLES) {
            double w_sum = 0.0;
            for (int i = 0; i < WIN_SAMPLES; ++i) {
                w_sum += (double)pcm_buf[w_start + i];
            }
            float w_dc = (float)(w_sum / WIN_SAMPLES);

            double w_sq = 0.0;
            for (int i = 0; i < WIN_SAMPLES; ++i) {
                float x = (float)pcm_buf[w_start + i] - w_dc;
                hp_y = HP_ALPHA * (hp_y + x - prev_x);
                prev_x = x;
                float g = hp_y * SW_GAIN;
                w_sq += (double)g * (double)g;
            }
            float win_rms = sqrtf((float)(w_sq / WIN_SAMPLES));
            if (win_rms > max_win_ac_rms) {
                max_win_ac_rms = win_rms;
            }
        }

        if (max_win_ac_rms < AC_RMS_THRESHOLD) {
            ESP_LOGI(TAG, "Silence (max_win_rms=%.1f < %.1f) | Rec: %lld ms | Skipped inference",
                     max_win_ac_rms, AC_RMS_THRESHOLD, (t1 - t0) / 1000);
            continue;
        }

        run_inference(pcm_buf, probs, prep_us, inf_us);
        get_top3(probs, top);

        ESP_LOGI(TAG, "Triggered (max_win_rms=%.1f) | Rec: %lld ms | Prep: %lld ms | Inf: %lld ms | Top3: %s (%.1f%%), %s (%.1f%%), %s (%.1f%%)",
                 max_win_ac_rms,
                 (t1 - t0) / 1000, prep_us / 1000, inf_us / 1000,
                 WRENNET_CLASS_NAMES[top[0]], probs[top[0]] * 100.0f,
                 WRENNET_CLASS_NAMES[top[1]], probs[top[1]] * 100.0f,
                 WRENNET_CLASS_NAMES[top[2]], probs[top[2]] * 100.0f);

        // 1 s cooldown after trigger
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}
