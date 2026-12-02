#pragma once

#include <cstdint>

#define WRENNET_SAMPLE_RATE 32000
#define WRENNET_CLIP_SAMPLES 96000
#define WRENNET_N_FFT 512
#define WRENNET_HOP_LENGTH 320
#define WRENNET_N_FRAMES 301
#define WRENNET_N_BINS 257
#define WRENNET_N_FILTERS 64

/**
 * Initialize FFT tables and Hann window for WrenNet preprocessing.
 * Must be called once before wrennet_preprocess().
 */
bool wrennet_preprocess_init(void);

/**
 * Run WrenNet preprocessing on 3.0s (96000 samples) of 16-bit PCM audio.
 *
 * @param pcm_in      Input int16_t audio buffer of length WRENNET_CLIP_SAMPLES.
 * @param features_out Output float32 buffer of shape [64, 301] (row-major, 19264 floats).
 */
void wrennet_preprocess(const int16_t *pcm_in, float *features_out);
