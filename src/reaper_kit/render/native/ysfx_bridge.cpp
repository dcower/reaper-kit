#include "ysfx.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

struct YsfxBridge {
    ysfx_config_t *cfg = nullptr;
    ysfx_t *fx = nullptr;
    double sr = 48000.0;
    uint32_t block_size = 512;
    std::string last_error;
    std::vector<std::vector<double>> in_bufs;
    std::vector<std::vector<double>> out_bufs;
    std::vector<const double *> in_ptrs;
    std::vector<double *> out_ptrs;
};

static void log_cb(intptr_t userdata, ysfx_log_level level, const char *message) {
    if (!userdata || !message) return;
    auto *b = reinterpret_cast<YsfxBridge *>(userdata);
    if (level == ysfx_log_error) {
        if (!b->last_error.empty()) b->last_error += "\n";
        b->last_error += message;
    }
}

extern "C" {

YSFX_API void *ysfx_bridge_create(double sr, uint32_t block_size) {
    auto *b = new YsfxBridge();
    b->sr = sr > 0.0 ? sr : 48000.0;
    b->block_size = block_size > 0 ? block_size : 512;
    b->cfg = ysfx_config_new();
    ysfx_register_builtin_audio_formats(b->cfg);
    ysfx_set_user_data(b->cfg, reinterpret_cast<intptr_t>(b));
    ysfx_set_log_reporter(b->cfg, &log_cb);
    b->fx = ysfx_new(b->cfg);
    ysfx_set_sample_rate(b->fx, b->sr);
    ysfx_set_block_size(b->fx, b->block_size);
    return b;
}

YSFX_API int32_t ysfx_bridge_load_file(void *handle, const char *path, const char *import_root) {
    if (!handle || !path) return 0;
    auto *b = reinterpret_cast<YsfxBridge *>(handle);
    b->last_error.clear();
    if (import_root && import_root[0] != '\0') {
        ysfx_set_import_root(b->cfg, import_root);
    } else {
        ysfx_guess_file_roots(b->cfg, path);
    }
    if (!ysfx_load_file(b->fx, path, 0)) {
        if (b->last_error.empty()) b->last_error = "ysfx_load_file failed";
        return 0;
    }
    if (!ysfx_compile(b->fx, ysfx_compile_no_gfx | ysfx_compile_no_serialize)) {
        if (b->last_error.empty()) b->last_error = "ysfx_compile failed";
        return 0;
    }
    ysfx_set_sample_rate(b->fx, b->sr);
    ysfx_set_block_size(b->fx, b->block_size);
    ysfx_init(b->fx);
    return 1;
}

YSFX_API void ysfx_bridge_set_slider(void *handle, uint32_t idx, double val) {
    if (!handle || idx >= ysfx_max_sliders) return;
    auto *b = reinterpret_cast<YsfxBridge *>(handle);
    ysfx_slider_set_value(b->fx, idx, val);
}

YSFX_API double ysfx_bridge_get_slider(void *handle, uint32_t idx) {
    if (!handle || idx >= ysfx_max_sliders) return 0.0;
    auto *b = reinterpret_cast<YsfxBridge *>(handle);
    return ysfx_slider_get_value(b->fx, idx);
}

YSFX_API int32_t ysfx_bridge_slider_exists(void *handle, uint32_t idx) {
    if (!handle || idx >= ysfx_max_sliders) return 0;
    auto *b = reinterpret_cast<YsfxBridge *>(handle);
    return ysfx_slider_exists(b->fx, idx) ? 1 : 0;
}

YSFX_API const char *ysfx_bridge_slider_name(void *handle, uint32_t idx) {
    if (!handle || idx >= ysfx_max_sliders) return "";
    auto *b = reinterpret_cast<YsfxBridge *>(handle);
    const char *n = ysfx_slider_get_name(b->fx, idx);
    return n ? n : "";
}

YSFX_API void ysfx_bridge_init(void *handle) {
    if (!handle) return;
    auto *b = reinterpret_cast<YsfxBridge *>(handle);
    ysfx_init(b->fx);
}

YSFX_API double ysfx_bridge_get_pdc_delay(void *handle) {
    if (!handle) return 0.0;
    auto *b = reinterpret_cast<YsfxBridge *>(handle);
    return ysfx_get_pdc_delay(b->fx);
}

YSFX_API const char *ysfx_bridge_get_last_error(void *handle) {
    if (!handle) return "null handle";
    auto *b = reinterpret_cast<YsfxBridge *>(handle);
    return b->last_error.c_str();
}

YSFX_API void ysfx_bridge_process_interleaved(
    void *handle,
    const double *in_ptr,
    double *out_ptr,
    uint32_t n_frames,
    uint32_t n_ch
) {
    if (!handle || !in_ptr || !out_ptr || n_frames == 0 || n_ch == 0) return;
    auto *b = reinterpret_cast<YsfxBridge *>(handle);
    const uint32_t ch = std::min<uint32_t>(n_ch, ysfx_max_channels);
    const uint32_t bs = b->block_size;

    if (b->in_bufs.size() < ch) {
        b->in_bufs.resize(ch);
        b->out_bufs.resize(ch);
        b->in_ptrs.resize(ch);
        b->out_ptrs.resize(ch);
    }
    for (uint32_t c = 0; c < ch; ++c) {
        if (b->in_bufs[c].size() < bs) b->in_bufs[c].resize(bs, 0.0);
        if (b->out_bufs[c].size() < bs) b->out_bufs[c].resize(bs, 0.0);
        b->in_ptrs[c] = b->in_bufs[c].data();
        b->out_ptrs[c] = b->out_bufs[c].data();
    }

    uint32_t offset = 0;
    while (offset < n_frames) {
        const uint32_t chunk = std::min<uint32_t>(bs, n_frames - offset);
        for (uint32_t i = 0; i < chunk; ++i) {
            const double *src = in_ptr + (size_t)(offset + i) * n_ch;
            for (uint32_t c = 0; c < ch; ++c) {
                b->in_bufs[c][i] = src[c];
            }
        }
        ysfx_process_double(b->fx, b->in_ptrs.data(), b->out_ptrs.data(), ch, ch, chunk);
        for (uint32_t i = 0; i < chunk; ++i) {
            double *dst = out_ptr + (size_t)(offset + i) * n_ch;
            for (uint32_t c = 0; c < ch; ++c) {
                dst[c] = b->out_bufs[c][i];
            }
        }
        offset += chunk;
    }
}

YSFX_API void ysfx_bridge_destroy(void *handle) {
    if (!handle) return;
    auto *b = reinterpret_cast<YsfxBridge *>(handle);
    if (b->fx) ysfx_free(b->fx);
    if (b->cfg) ysfx_config_free(b->cfg);
    delete b;
}

} // extern "C"
