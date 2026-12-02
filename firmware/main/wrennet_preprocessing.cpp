#include "wrennet_preprocessing.h"
#include "filterbank_data.h"

#include <cmath>
#include <cstring>
#include "esp_dsp.h"
#include "esp_log.h"

static const char *TAG = "wrennet_prep";

static float s_hann_window[WRENNET_N_FFT];
static float s_fft_buf[WRENNET_N_FFT * 2];
static float s_power_buf[WRENNET_N_BINS];
static bool s_initialized = false;

bool wrennet_preprocess_init(void) {
    if (s_initialized) {
        return true;
    }
    esp_err_t ret = dsps_fft2r_init_fc32(nullptr, WRENNET_N_FFT);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "dsps_fft2r_init_fc32 failed: %d", ret);
        return false;
    }
    // Periodic Hann window matching torch.hann_window(N_FFT)
    for (int i = 0; i < WRENNET_N_FFT; ++i) {
        s_hann_window[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * (float)i / (float)WRENNET_N_FFT));
    }
    s_initialized = true;
    return true;
}

static inline float read_sample_reflect(const int16_t *pcm, int idx) {
    if (idx < 0) {
        idx = -idx;
    } else if (idx >= WRENNET_CLIP_SAMPLES) {
        idx = 2 * WRENNET_CLIP_SAMPLES - 2 - idx;
    }
    return (float)pcm[idx] * (1.0f / 32768.0f);
}

void wrennet_preprocess(const int16_t *pcm_in, float *features_out) {
    const int half_fft = WRENNET_N_FFT / 2;

    // Remove DC offset from PDM microphone
    double dc_sum = 0.0;
    for (int i = 0; i < WRENNET_CLIP_SAMPLES; ++i) {
        dc_sum += (double)pcm_in[i];
    }
    const float dc_offset = (float)(dc_sum / (double)WRENNET_CLIP_SAMPLES) * (1.0f / 32768.0f);

    for (int t = 0; t < WRENNET_N_FRAMES; ++t) {
        const int start = t * WRENNET_HOP_LENGTH - half_fft;
        for (int i = 0; i < WRENNET_N_FFT; ++i) {
            s_fft_buf[2 * i] = (read_sample_reflect(pcm_in, start + i) - dc_offset) * s_hann_window[i];
            s_fft_buf[2 * i + 1] = 0.0f;
        }

        dsps_fft2r_fc32(s_fft_buf, WRENNET_N_FFT);
        dsps_bit_rev2r_fc32(s_fft_buf, WRENNET_N_FFT);

        for (int k = 0; k < WRENNET_N_BINS; ++k) {
            const float re = s_fft_buf[2 * k];
            const float im = s_fft_buf[2 * k + 1];
            s_power_buf[k] = re * re + im * im;
        }

        for (int f = 0; f < WRENNET_N_FILTERS; ++f) {
            float acc = 0.0f;
            const float *fb_row = WRENNET_FILTERBANK[f];
            for (int k = 0; k < WRENNET_N_BINS; ++k) {
                acc += fb_row[k] * s_power_buf[k];
            }
            features_out[f * WRENNET_N_FRAMES + t] = 10.0f * log10f(acc + 1e-10f);
        }
    }

    // Per-clip standardization
    const int total = WRENNET_N_FILTERS * WRENNET_N_FRAMES;
    double sum = 0.0;
    for (int i = 0; i < total; ++i) {
        sum += (double)features_out[i];
    }
    const float mean = (float)(sum / (double)total);

    double var_sum = 0.0;
    for (int i = 0; i < total; ++i) {
        const double d = (double)features_out[i] - (double)mean;
        var_sum += d * d;
    }
    const float std = sqrtf((float)(var_sum / (double)total));
    const float inv_std = 1.0f / (std + 1e-5f);

    for (int i = 0; i < total; ++i) {
        features_out[i] = (features_out[i] - mean) * inv_std;
    }
}
