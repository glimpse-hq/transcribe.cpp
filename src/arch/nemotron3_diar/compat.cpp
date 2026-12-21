// arch/nemotron3_diar/compat.cpp - see compat.h.

#include "compat.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "transcribe-log.h"

#include <algorithm>
#include <cstdio>
#include <vector>

namespace transcribe::nemotron3_diar {

namespace {

constexpr int k_taps = 3;

bool read_u32(const gguf_context * g, const char * key, int32_t & out) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "nemotron3_diar: missing KV %s", key);
        return false;
    }
    out = static_cast<int32_t>(gguf_get_val_u32(g, id));
    return true;
}

bool read_f32(const gguf_context * g, const char * key, float & out) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "nemotron3_diar: missing KV %s", key);
        return false;
    }
    out = gguf_get_val_f32(g, id);
    return true;
}

ggml_tensor * tap_tensor(ggml_context * ctx, int tap) {
    char name[64];
    std::snprintf(name, sizeof(name), "diar.upsample.tap%d.weight", tap);
    return ggml_get_tensor(ctx, name);
}

}  // namespace

bool is_transformers_layout(const gguf_context * g) {
    return g != nullptr && gguf_find_key(g, "stt.nemotron3_diar.encoder.rope_theta") >= 0;
}

transcribe_status read_transformers_hparams(const gguf_context * g, Nemotron3DiarHParams & hp) {
    const bool ok =
        read_u32(g, "stt.nemotron3_diar.max_speakers", hp.max_speakers) &&
        read_u32(g, "stt.nemotron3_diar.frame_hop", hp.output_hop) &&
        read_u32(g, "stt.nemotron3_diar.subsampling_factor", hp.enc_subsampling_factor) &&
        read_u32(g, "stt.nemotron3_diar.encoder.n_layers", hp.enc_n_layers) &&
        read_u32(g, "stt.nemotron3_diar.encoder.d_model", hp.enc_d_model) &&
        read_u32(g, "stt.nemotron3_diar.encoder.n_heads", hp.enc_n_heads) &&
        read_u32(g, "stt.nemotron3_diar.encoder.d_ff", hp.enc_d_ff) &&
        read_f32(g, "stt.nemotron3_diar.encoder.rope_theta", hp.enc_rope_base) &&
        read_u32(g, "stt.nemotron3_diar.head.d_model", hp.head_d_model) &&
        read_u32(g, "stt.nemotron3_diar.stream.sil_frames_per_spk", hp.spkcache_sil_frames_per_spk) &&
        read_f32(g, "stt.nemotron3_diar.stream.pred_score_threshold", hp.pred_score_threshold) &&
        read_f32(g, "stt.nemotron3_diar.stream.latest_frames_score_boost", hp.scores_boost_latest) &&
        read_f32(g, "stt.nemotron3_diar.stream.strong_boost_rate", hp.strong_boost_rate) &&
        read_f32(g, "stt.nemotron3_diar.stream.weak_boost_rate", hp.weak_boost_rate) &&
        read_f32(g, "stt.nemotron3_diar.stream.min_pos_scores_rate", hp.min_pos_scores_rate) &&
        read_u32(g, "stt.nemotron3_diar.stream.spkcache_len", hp.stream_spkcache_len) &&
        read_u32(g, "stt.nemotron3_diar.stream.offline.fifo_len", hp.stream_fifo_len) &&
        read_u32(g, "stt.nemotron3_diar.stream.offline.chunk_len", hp.stream_chunk_len) &&
        read_u32(g, "stt.nemotron3_diar.stream.offline.right_context", hp.stream_chunk_right_context) &&
        read_u32(g, "stt.nemotron3_diar.stream.offline.spkcache_update_period", hp.stream_spkcache_update_period) &&
        read_u32(g, "stt.frontend.num_mels", hp.fe_num_mels) &&
        read_u32(g, "stt.frontend.sample_rate", hp.fe_sample_rate) && read_u32(g, "stt.frontend.n_fft", hp.fe_n_fft) &&
        read_u32(g, "stt.frontend.win_length", hp.fe_win_length) &&
        read_u32(g, "stt.frontend.hop_length", hp.fe_hop_length) &&
        read_f32(g, "stt.frontend.pre_emphasis", hp.fe_pre_emphasis);
    if (!ok) {
        return TRANSCRIBE_ERR_GGUF;
    }
    hp.enc_feat_in     = hp.fe_num_mels;
    hp.upsample_factor = hp.enc_subsampling_factor;
    hp.frame_hop       = hp.output_hop * hp.upsample_factor;
    hp.fe_normalize    = "none";
    if (hp.enc_n_layers <= 0 || hp.enc_n_heads <= 0 || hp.enc_d_model % hp.enc_n_heads != 0 || hp.head_d_model <= 0 ||
        hp.max_speakers <= 0 || hp.enc_subsampling_factor <= 0 || hp.output_hop != hp.fe_hop_length ||
        hp.stream_spkcache_len < hp.max_speakers) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "nemotron3_diar: inconsistent hparams");
        return TRANSCRIBE_ERR_GGUF;
    }
    return TRANSCRIBE_OK;
}

transcribe_status build_transformers_weights(ggml_context *               ctx,
                                             const Nemotron3DiarHParams & hp,
                                             ggml_backend *               backend,
                                             Nemotron3DiarWeights &       w,
                                             ggml_context **              out_ctx,
                                             ggml_backend_buffer **       out_buffer) {
    const int64_t d  = hp.enc_d_model;
    const int64_t hd = hp.head_d_model;
    const int64_t up = hd * hp.upsample_factor;

    bool ok  = true;
    auto get = [&](const char * name, int64_t ne0, int64_t ne1 = 1) {
        ggml_tensor * t = ggml_get_tensor(ctx, name);
        if (t == nullptr || t->ne[0] != ne0 || t->ne[1] != ne1) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "nemotron3_diar: tensor %s is missing or has the wrong shape", name);
            ok = false;
        }
        return t;
    };

    w.pre_encode_proj_w = get("enc.embed.proj.weight", static_cast<int64_t>(hp.fe_num_mels) * hp.upsample_factor, d);
    w.embed_norm_w      = get("enc.norm_in.weight", d);
    w.embed_norm_b      = get("enc.norm_in.bias", d);
    w.final_norm_w      = get("enc.norm_out.weight", d);
    w.final_norm_b      = get("enc.norm_out.bias", d);
    w.enc_proj_w        = get("diar.proj.weight", d, hd);
    w.enc_proj_b        = get("diar.proj.bias", hd);
    w.upsample_b        = get("diar.upsample.bias", up);
    w.fc1_w             = get("diar.head.dense.weight", hd, hd);
    w.fc1_b             = get("diar.head.dense.bias", hd);
    w.spk_head_w        = get("diar.head.out.weight", hd, hp.max_speakers);
    w.spk_head_b        = get("diar.head.out.bias", hp.max_speakers);
    w.sil_emb           = get("diar.silence_emb", d);
    get("diar.upsample.tap0.weight", hd, up);
    get("diar.upsample.tap1.weight", hd, up);
    get("diar.upsample.tap2.weight", hd, up);

    const size_t               n_blocks = static_cast<size_t>(hp.enc_n_layers);
    std::vector<ggml_tensor *> qkv(n_blocks * 3);
    w.blocks.resize(n_blocks);
    for (size_t i = 0; i < n_blocks; ++i) {
        Nemotron3DiarBlock & b     = w.blocks[i];
        auto                 block = [&](const char * suffix, int64_t ne0, int64_t ne1 = 1) {
            char name[96];
            std::snprintf(name, sizeof(name), "enc.blocks.%zu.%s", i, suffix);
            return get(name, ne0, ne1);
        };
        b.norm1_w      = block("norm_attn.weight", d);
        b.norm1_b      = block("norm_attn.bias", d);
        qkv[3 * i]     = block("attn.q.weight", d, d);
        qkv[3 * i + 1] = block("attn.k.weight", d, d);
        qkv[3 * i + 2] = block("attn.v.weight", d, d);
        b.attn_out_w   = block("attn.out.weight", d, d);
        b.attn_out_b   = block("attn.out.bias", d);
        b.norm2_w      = block("norm_ff.weight", d);
        b.norm2_b      = block("norm_ff.bias", d);
        b.ff_in_w      = block("ff.in.weight", d, hp.enc_d_ff);
        b.ff_in_b      = block("ff.in.bias", hp.enc_d_ff);
        b.ff_out_w     = block("ff.out.weight", hp.enc_d_ff, d);
        b.ff_out_b     = block("ff.out.bias", d);
    }
    if (!ok || w.sil_emb->type != GGML_TYPE_F32) {
        return TRANSCRIBE_ERR_GGUF;
    }

    ggml_init_params ip{ (n_blocks + 1) * ggml_tensor_overhead(), nullptr, /*no_alloc=*/true };
    *out_ctx = ggml_init(ip);
    if (*out_ctx == nullptr) {
        return TRANSCRIBE_ERR_OOM;
    }
    for (size_t i = 0; i < n_blocks; ++i) {
        const ggml_type type = qkv[3 * i]->type;
        if (qkv[3 * i + 1]->type != type || qkv[3 * i + 2]->type != type) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "nemotron3_diar: block %zu mixes q/k/v types", i);
            return TRANSCRIBE_ERR_GGUF;
        }
        w.blocks[i].attn_qkv_w = ggml_new_tensor_2d(*out_ctx, type, d, 3 * d);
        ggml_format_name(w.blocks[i].attn_qkv_w, "enc.blocks.%zu.attn.qkv.weight", i);
    }
    w.upsample_w = ggml_new_tensor_3d(*out_ctx, GGML_TYPE_F32, k_taps, hd, up);
    ggml_set_name(w.upsample_w, "diar.upsample.conv.weight");

    *out_buffer = ggml_backend_alloc_ctx_tensors(*out_ctx, backend);
    if (*out_buffer == nullptr) {
        return TRANSCRIBE_ERR_OOM;
    }
    ggml_backend_buffer_set_usage(*out_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    for (size_t i = 0; i < qkv.size(); ++i) {
        qkv[i]->view_src  = w.blocks[i / 3].attn_qkv_w;
        qkv[i]->view_offs = (i % 3) * ggml_nbytes(qkv[i]);
    }
    return TRANSCRIBE_OK;
}

transcribe_status fill_transformers_upsample(ggml_context * ctx, Nemotron3DiarWeights & w) {
    const size_t         n = static_cast<size_t>(ggml_nelements(w.upsample_w)) / k_taps;
    std::vector<uint8_t> raw;
    std::vector<float>   tap(n);
    std::vector<float>   kernel(n * k_taps);
    for (int k = 0; k < k_taps; ++k) {
        const ggml_tensor * t = tap_tensor(ctx, k);
        raw.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        if (t->type == GGML_TYPE_F32) {
            std::copy_n(reinterpret_cast<const float *>(raw.data()), n, tap.data());
        } else if (const auto * traits = ggml_get_type_traits(t->type); traits->to_float != nullptr) {
            traits->to_float(raw.data(), tap.data(), static_cast<int64_t>(n));
        } else {
            return TRANSCRIBE_ERR_GGUF;
        }
        for (size_t i = 0; i < n; ++i) {
            kernel[i * k_taps + static_cast<size_t>(k)] = tap[i];
        }
    }
    ggml_backend_tensor_set(w.upsample_w, kernel.data(), 0, kernel.size() * sizeof(float));
    return TRANSCRIBE_OK;
}

}  // namespace transcribe::nemotron3_diar
