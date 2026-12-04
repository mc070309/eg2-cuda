#include "eg2/loader/model_loader.hpp"

#include "eg2/ops/fp8.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace eg2 {

LoadedModel::~LoadedModel() { clear(); }

LoadedModel::LoadedModel(LoadedModel&& other) noexcept
    : cfg(other.cfg),
      weights(std::move(other.weights)),
      gpu_allocs(std::move(other.gpu_allocs)),
      total_vram_bytes(other.total_vram_bytes) {
    other.gpu_allocs.clear();
    other.total_vram_bytes = 0;
}

LoadedModel& LoadedModel::operator=(LoadedModel&& other) noexcept {
    if (this != &other) {
        clear();
        cfg              = other.cfg;
        weights          = std::move(other.weights);
        gpu_allocs       = std::move(other.gpu_allocs);
        total_vram_bytes = other.total_vram_bytes;
        other.gpu_allocs.clear();
        other.total_vram_bytes = 0;
    }
    return *this;
}

void LoadedModel::clear() {
    for (void* p : gpu_allocs) {
        if (p) cudaFree(p);
    }
    gpu_allocs.clear();
    total_vram_bytes = 0;
}

namespace {

template <typename T>
T* alloc_gpu(LoadedModel& model, size_t count) {
    if (count == 0) return nullptr;
    T* ptr = nullptr;
    const size_t bytes = count * sizeof(T);
    EG2_CUDA_CHECK(cudaMalloc(&ptr, bytes));
    model.gpu_allocs.push_back(ptr);
    model.total_vram_bytes += bytes;
    return ptr;
}

bf16* upload_bf16_vec(LoadedModel& model, const std::vector<bf16>& host, cudaStream_t stream) {
    if (host.empty()) return nullptr;
    bf16* d = alloc_gpu<bf16>(model, host.size());
    EG2_CUDA_CHECK(cudaMemcpyAsync(d, host.data(), host.size() * sizeof(bf16), cudaMemcpyHostToDevice, stream));
    return d;
}

bf16* upload_optional_bf16(LoadedModel& model, const GgufFile& gguf, const std::string& name, cudaStream_t stream) {
    if (!gguf.has_tensor(name)) return nullptr;
    return upload_bf16_vec(model, gguf.read_tensor_bf16(name), stream);
}

bf16* upload_required_bf16(LoadedModel& model, const GgufFile& gguf, const std::string& name, cudaStream_t stream) {
    if (!gguf.has_tensor(name)) {
        throw std::runtime_error("Required tensor missing from GGUF: " + name);
    }
    return upload_bf16_vec(model, gguf.read_tensor_bf16(name), stream);
}

struct LinearUploadResult {
    const bf16* bf16_ptr = nullptr;
    Fp8Weight   fp8{};
    MxFp8Weight mxfp8{};
};

LinearUploadResult upload_linear_matrix(
    LoadedModel&             model,
    const std::vector<bf16>& host_bf16,
    int32_t                  rows,
    int32_t                  cols,
    const LoadOptions&       opts,
    bool                     allow_mxfp8,
    cudaStream_t             stream) {

    LinearUploadResult res;
    const size_t n = static_cast<size_t>(rows) * cols;
    if (host_bf16.size() != n) {
        throw std::runtime_error("Linear weight size mismatch: expected " + std::to_string(n) +
                                 ", got " + std::to_string(host_bf16.size()));
    }

    bf16* d_tmp_bf16 = nullptr;
    if (opts.build_bf16) {
        d_tmp_bf16 = alloc_gpu<bf16>(model, n);
        res.bf16_ptr = d_tmp_bf16;
    } else {
        EG2_CUDA_CHECK(cudaMalloc(&d_tmp_bf16, n * sizeof(bf16)));
    }
    EG2_CUDA_CHECK(cudaMemcpyAsync(d_tmp_bf16, host_bf16.data(), n * sizeof(bf16), cudaMemcpyHostToDevice, stream));
    EG2_CUDA_CHECK(cudaStreamSynchronize(stream));

    if (opts.build_fp8 && (rows % 16) == 0 && (cols % 16) == 0) {
        fp8_e4m3* d_q = alloc_gpu<fp8_e4m3>(model, n);
        float*    d_s = alloc_gpu<float>(model, 1);
        quantize_weight_bf16_to_fp8(d_tmp_bf16, d_q, d_s, rows, cols, stream);
        res.fp8 = Fp8Weight{d_q, d_s};
    }

    if (allow_mxfp8 && opts.build_mxfp8 && (rows % 16) == 0 && (cols % 32) == 0) {
        fp8_e4m3* d_q  = alloc_gpu<fp8_e4m3>(model, n);
        uint8_t*  d_sf = alloc_gpu<uint8_t>(model, mxfp8_sf_bytes(rows, cols));
        quantize_weight_bf16_to_mxfp8(d_tmp_bf16, d_q, d_sf, rows, cols, stream);
        res.mxfp8 = MxFp8Weight{d_q, d_sf};
    }

    if (!opts.build_bf16) {
        EG2_CUDA_CHECK(cudaStreamSynchronize(stream));
        EG2_CUDA_CHECK(cudaFree(d_tmp_bf16));
    }
    return res;
}

std::vector<bf16> concat_bf16(const std::vector<bf16>& a, const std::vector<bf16>& b) {
    std::vector<bf16> out;
    out.reserve(a.size() + b.size());
    out.insert(out.end(), a.begin(), a.end());
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

std::vector<bf16> concat3_bf16(const std::vector<bf16>& a, const std::vector<bf16>& b, const std::vector<bf16>& c) {
    std::vector<bf16> out;
    out.reserve(a.size() + b.size() + c.size());
    out.insert(out.end(), a.begin(), a.end());
    out.insert(out.end(), b.begin(), b.end());
    out.insert(out.end(), c.begin(), c.end());
    return out;
}

ClampRange read_clamp_range(const GgufFile& gguf, const std::string& weight_name, bool is_input) {
    const std::string suffix_min = is_input ? ".input_min" : ".output_min";
    const std::string suffix_max = is_input ? ".input_max" : ".output_max";
    std::string base = weight_name;
    const std::string w_suf = ".weight";
    if (base.size() >= w_suf.size() && base.compare(base.size() - w_suf.size(), w_suf.size(), w_suf) == 0) {
        base.erase(base.size() - w_suf.size());
    }
    const bool has_min = gguf.has_tensor(base + suffix_min);
    const bool has_max = gguf.has_tensor(base + suffix_max);
    if (!has_min && !has_max) return ClampRange::none();
    float lo = has_min ? gguf.read_scalar_f32(base + suffix_min, -1e30f) : -1e30f;
    float hi = has_max ? gguf.read_scalar_f32(base + suffix_max,  1e30f) :  1e30f;
    return ClampRange::make(lo, hi);
}

std::string fmt_blk(const char* prefix, int32_t i, const char* suffix) {
    char buf[128];
    if (prefix && prefix[0] != '\0') {
        std::snprintf(buf, sizeof(buf), "%s.blk.%d.%s", prefix, i, suffix);
    } else {
        std::snprintf(buf, sizeof(buf), "blk.%d.%s", i, suffix);
    }
    return std::string(buf);
}

} // namespace

LoadedModel load_backbone_gguf(const std::string& gguf_path, const LoadOptions& opts) {
    GgufFile gguf(gguf_path);
    const std::string arch = gguf.kv_str("general.architecture", "gemma-embedding2");

    LoadedModel model;
    auto& cfg = model.cfg;

    cfg.hidden_size      = gguf.kv_i32(arch + ".embedding_length", cfg.hidden_size);
    cfg.output_dim       = gguf.kv_i32(arch + ".embedding_length_out", cfg.output_dim);
    cfg.ple_dim          = gguf.kv_i32(arch + ".embedding_length_per_layer_input", cfg.ple_dim);
    cfg.num_layers       = gguf.kv_i32(arch + ".block_count", cfg.num_layers);
    cfg.intermediate_dim = gguf.kv_i32(arch + ".feed_forward_length", cfg.intermediate_dim);
    cfg.swa_num_heads    = gguf.kv_i32(arch + ".attention.head_count", cfg.swa_num_heads);
    cfg.global_num_heads = cfg.swa_num_heads;
    cfg.global_head_dim  = gguf.kv_i32(arch + ".attention.key_length", cfg.global_head_dim);
    cfg.swa_head_dim     = gguf.kv_i32(arch + ".attention.key_length_swa", cfg.swa_head_dim);
    cfg.rms_norm_eps     = gguf.kv_f32(arch + ".attention.layer_norm_rms_epsilon", cfg.rms_norm_eps);
    cfg.swa_window       = gguf.kv_i32(arch + ".attention.sliding_window", cfg.swa_window);
    cfg.rope_theta_global = gguf.kv_f32(arch + ".rope.freq_base", cfg.rope_theta_global);
    cfg.rope_theta_swa    = gguf.kv_f32(arch + ".rope.freq_base_swa", cfg.rope_theta_swa);

    auto kv_heads = gguf.kv_i32_vec(arch + ".attention.head_count_kv");
    if (!kv_heads.empty()) {
        cfg.swa_num_kv_heads = kv_heads[0];
        // Last layer (index 5, 11, 17, 23) is Global
        cfg.global_num_kv_heads = kv_heads.back();
    }

    if (gguf.has_tensor("token_embd.weight")) {
        const auto& ti = gguf.tensor_info("token_embd.weight");
        if (ti.dims.size() >= 2) {
            cfg.vocab_size = static_cast<int32_t>(ti.dims[1]);
        }
    }

    cudaStream_t stream = nullptr;
    EG2_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    try {
        // 1. Token embeddings & Global PLE / Output Head
        model.weights.tok_embd = upload_required_bf16(model, gguf, "token_embd.weight", stream);

        {
            auto ple_proj_h = gguf.read_tensor_bf16("per_layer_model_proj.weight");
            auto ple_res = upload_linear_matrix(
                model, ple_proj_h, cfg.num_layers * cfg.ple_dim, cfg.hidden_size, opts, true, stream);
            model.weights.backbone.per_layer_model_proj_w     = ple_res.bf16_ptr;
            model.weights.backbone.per_layer_model_proj_fp8   = ple_res.fp8;
            model.weights.backbone.per_layer_model_proj_mxfp8 = ple_res.mxfp8;
        }
        model.weights.backbone.per_layer_proj_norm_w = upload_required_bf16(model, gguf, "per_layer_proj_norm.weight", stream);
        model.weights.backbone.output_norm_w         = upload_required_bf16(model, gguf, "output_norm.weight", stream);
        // Keep output_proj in BF16 for maximal MRL retrieval fidelity
        model.weights.backbone.output_proj_w         = upload_required_bf16(model, gguf, "output.weight", stream);

        // 2. 24-Layer Backbone weights (with offline Q+K+V and Gate+Up fusion!)
        const int32_t D     = cfg.hidden_size;
        const int32_t D_ff  = cfg.intermediate_dim;
        const int32_t D_ple = cfg.ple_dim;

        model.weights.backbone.layers.resize(cfg.num_layers);
        for (int32_t i = 0; i < cfg.num_layers; ++i) {
            const bool is_swa = cfg.is_swa_layer(i);
            const int32_t Hq  = is_swa ? cfg.swa_num_heads    : cfg.global_num_heads;
            const int32_t Hkv = is_swa ? cfg.swa_num_kv_heads : cfg.global_num_kv_heads;
            const int32_t dh  = is_swa ? cfg.swa_head_dim     : cfg.global_head_dim;
            const int32_t qkv_rows = (Hq + 2 * Hkv) * dh;

            auto& lw = model.weights.backbone.layers[i];
            lw.attn_norm_w = upload_required_bf16(model, gguf, fmt_blk("", i, "attn_norm.weight"), stream);

            // Offline fuse Q + K + V into contiguous [qkv_rows, D]
            auto q_h = gguf.read_tensor_bf16(fmt_blk("", i, "attn_q.weight"));
            auto k_h = gguf.read_tensor_bf16(fmt_blk("", i, "attn_k.weight"));
            auto v_h = gguf.read_tensor_bf16(fmt_blk("", i, "attn_v.weight"));
            auto qkv_res = upload_linear_matrix(model, concat3_bf16(q_h, k_h, v_h), qkv_rows, D, opts, true, stream);
            lw.qkv_w     = qkv_res.bf16_ptr;
            lw.qkv_fp8   = qkv_res.fp8;
            lw.qkv_mxfp8 = qkv_res.mxfp8;

            lw.q_norm_w = upload_required_bf16(model, gguf, fmt_blk("", i, "attn_q_norm.weight"), stream);
            lw.k_norm_w = upload_required_bf16(model, gguf, fmt_blk("", i, "attn_k_norm.weight"), stream);

            auto o_res = upload_linear_matrix(
                model, gguf.read_tensor_bf16(fmt_blk("", i, "attn_output.weight")), D, Hq * dh, opts, true, stream);
            lw.o_w     = o_res.bf16_ptr;
            lw.o_fp8   = o_res.fp8;
            lw.o_mxfp8 = o_res.mxfp8;

            lw.attn_post_norm_w = upload_required_bf16(model, gguf, fmt_blk("", i, "post_attention_norm.weight"), stream);
            lw.ffn_norm_w       = upload_required_bf16(model, gguf, fmt_blk("", i, "ffn_norm.weight"), stream);

            // Offline fuse Gate + Up into contiguous [2 * D_ff, D]
            auto gate_h = gguf.read_tensor_bf16(fmt_blk("", i, "ffn_gate.weight"));
            auto up_h   = gguf.read_tensor_bf16(fmt_blk("", i, "ffn_up.weight"));
            auto gu_res = upload_linear_matrix(model, concat_bf16(gate_h, up_h), 2 * D_ff, D, opts, true, stream);
            lw.gate_up_w     = gu_res.bf16_ptr;
            lw.gate_up_fp8   = gu_res.fp8;
            lw.gate_up_mxfp8 = gu_res.mxfp8;

            auto dn_res = upload_linear_matrix(
                model, gguf.read_tensor_bf16(fmt_blk("", i, "ffn_down.weight")), D, D_ff, opts, true, stream);
            lw.down_w     = dn_res.bf16_ptr;
            lw.down_fp8   = dn_res.fp8;
            lw.down_mxfp8 = dn_res.mxfp8;

            lw.ffn_post_norm_w = upload_required_bf16(model, gguf, fmt_blk("", i, "post_ffw_norm.weight"), stream);

            auto pg_res = upload_linear_matrix(
                model, gguf.read_tensor_bf16(fmt_blk("", i, "inp_gate.weight")), D_ple, D, opts, true, stream);
            lw.ple_gate_w     = pg_res.bf16_ptr;
            lw.ple_gate_fp8   = pg_res.fp8;
            lw.ple_gate_mxfp8 = pg_res.mxfp8;

            auto pp_res = upload_linear_matrix(
                model, gguf.read_tensor_bf16(fmt_blk("", i, "proj.weight")), D, D_ple, opts, true, stream);
            lw.ple_proj_w     = pp_res.bf16_ptr;
            lw.ple_proj_fp8   = pp_res.fp8;
            lw.ple_proj_mxfp8 = pp_res.mxfp8;

            lw.ple_post_norm_w = upload_required_bf16(model, gguf, fmt_blk("", i, "post_norm.weight"), stream);
            lw.out_scale       = gguf.read_scalar_f32(fmt_blk("", i, "layer_output_scale.weight"), 1.0f);
        }

        EG2_CUDA_CHECK(cudaStreamSynchronize(stream));
    } catch (...) {
        cudaStreamDestroy(stream);
        throw;
    }

    cudaStreamDestroy(stream);
    return model;
}

void load_mmproj_gguf(const std::string& mmproj_path, LoadedModel& model, const LoadOptions& opts) {
    GgufFile gguf(mmproj_path);
    auto& cfg = model.cfg;

    cudaStream_t stream = nullptr;
    EG2_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    try {
        // 1. Vision Tower (`gemma4v`)
        if (gguf.kv_bool("clip.has_vision_encoder", false) || gguf.has_tensor("v.patch_embd.weight")) {
            cfg.vision_hidden_size      = gguf.kv_i32("clip.vision.embedding_length", cfg.vision_hidden_size);
            cfg.vision_intermediate_dim = gguf.kv_i32("clip.vision.feed_forward_length", cfg.vision_intermediate_dim);
            cfg.vision_num_layers       = gguf.kv_i32("clip.vision.block_count", cfg.vision_num_layers);
            cfg.vision_num_heads        = gguf.kv_i32("clip.vision.attention.head_count", cfg.vision_num_heads);
            cfg.vision_num_kv_heads     = gguf.kv_i32("clip.vision.attention.head_count_kv", cfg.vision_num_heads);
            cfg.vision_head_dim         = cfg.vision_hidden_size / cfg.vision_num_heads;
            cfg.vision_patch_size       = gguf.kv_i32("clip.vision.patch_size", cfg.vision_patch_size);
            cfg.vision_pool_kernel      = gguf.kv_i32("clip.vision.projector.scale_factor", cfg.vision_pool_kernel);
            cfg.vision_rms_norm_eps     = gguf.kv_f32("clip.vision.attention.layer_norm_epsilon", cfg.vision_rms_norm_eps);

            auto& vw = model.weights.vision;
            const int32_t P = cfg.vision_patch_size;
            const int32_t D = cfg.vision_hidden_size;
            const int32_t D_ff = cfg.vision_intermediate_dim;

            // Transpose v.patch_embd.weight from GGML [P, P, 3, D_vis] (C [D_vis, 3, P, P]) -> HWC [D_vis, P, P, 3]
            auto patch_raw = gguf.read_tensor_bf16("v.patch_embd.weight");
            std::vector<bf16> patch_hwc(static_cast<size_t>(D) * P * P * 3);
            for (int32_t d = 0; d < D; ++d) {
                for (int32_t c = 0; c < 3; ++c) {
                    for (int32_t ky = 0; ky < P; ++ky) {
                        for (int32_t kx = 0; kx < P; ++kx) {
                            const size_t src_idx = (((static_cast<size_t>(d) * 3 + c) * P + ky) * P) + kx;
                            const size_t dst_idx = (((static_cast<size_t>(d) * P + ky) * P + kx) * 3) + c;
                            patch_hwc[dst_idx] = patch_raw[src_idx];
                        }
                    }
                }
            }
            // Keep patch_embd stem (1.18 MB, <0.4% of ViT FLOPs) in BF16 to preserve Gabor filter cancellation fidelity.
            // For Vision transformer layers in production MXFP8 mode (!build_bf16 && build_mxfp8), skip duplicate scalar FP8.
            LoadOptions vis_opts = opts;
            if (!opts.build_bf16 && opts.build_mxfp8) {
                vis_opts.build_fp8 = false;
            }
            vw.patch_proj_w = upload_bf16_vec(model, patch_hwc, stream);

            // Split 2D lookup pos embeddings into pos_tbl_x and pos_tbl_y
            const auto& pos_info = gguf.tensor_info("v.position_embd.weight");
            const size_t pos_tbl_elems = static_cast<size_t>(pos_info.n_elems / 2);
            cfg.vision_pos_table_size = static_cast<int32_t>(pos_tbl_elems / D);
            auto pos_all = gguf.read_tensor_bf16("v.position_embd.weight");
            bf16* d_pos_all = upload_bf16_vec(model, pos_all, stream);
            vw.pos_tbl_x = d_pos_all;
            vw.pos_tbl_y = d_pos_all + pos_tbl_elems;

            vw.std_bias          = upload_optional_bf16(model, gguf, "v.std_bias", stream);
            vw.std_scale         = upload_optional_bf16(model, gguf, "v.std_scale", stream);
            vw.mm_input_proj_w   = upload_required_bf16(model, gguf, "mm.input_projection.weight", stream);
            vw.mm_proj_in_clamp  = read_clamp_range(gguf, "mm.input_projection.weight", true);
            vw.mm_proj_out_clamp = read_clamp_range(gguf, "mm.input_projection.weight", false);

            const int32_t qkv_rows = (cfg.vision_num_heads + 2 * cfg.vision_num_kv_heads) * cfg.vision_head_dim;
            vw.layers.resize(cfg.vision_num_layers);
            for (int32_t i = 0; i < cfg.vision_num_layers; ++i) {
                auto& lw = vw.layers[i];
                lw.ln_1_w = upload_required_bf16(model, gguf, fmt_blk("v", i, "ln1.weight"), stream);

                const std::string q_n = fmt_blk("v", i, "attn_q.weight");
                const std::string k_n = fmt_blk("v", i, "attn_k.weight");
                const std::string v_n = fmt_blk("v", i, "attn_v.weight");
                auto qkv_res = upload_linear_matrix(
                    model, concat3_bf16(gguf.read_tensor_bf16(q_n), gguf.read_tensor_bf16(k_n), gguf.read_tensor_bf16(v_n)),
                    qkv_rows, D, vis_opts, true, stream);
                lw.qkv_w     = qkv_res.bf16_ptr;
                lw.qkv_fp8   = qkv_res.fp8;
                lw.qkv_mxfp8 = qkv_res.mxfp8;
                lw.qkv_in_clamp = read_clamp_range(gguf, q_n, true);
                lw.q_out_clamp  = read_clamp_range(gguf, q_n, false);
                lw.k_out_clamp  = read_clamp_range(gguf, k_n, false);
                lw.v_out_clamp  = read_clamp_range(gguf, v_n, false);

                lw.q_norm = upload_optional_bf16(model, gguf, fmt_blk("v", i, "attn_q_norm.weight"), stream);
                lw.k_norm = upload_optional_bf16(model, gguf, fmt_blk("v", i, "attn_k_norm.weight"), stream);

                const std::string o_n = fmt_blk("v", i, "attn_out.weight");
                auto o_res = upload_linear_matrix(model, gguf.read_tensor_bf16(o_n), D, D, vis_opts, true, stream);
                lw.o_w         = o_res.bf16_ptr;
                lw.o_fp8       = o_res.fp8;
                lw.o_mxfp8     = o_res.mxfp8;
                lw.o_in_clamp  = read_clamp_range(gguf, o_n, true);
                lw.o_out_clamp = read_clamp_range(gguf, o_n, false);

                lw.attn_post_norm_w = upload_required_bf16(model, gguf, fmt_blk("v", i, "attn_post_norm.weight"), stream);
                lw.ln_2_w           = upload_required_bf16(model, gguf, fmt_blk("v", i, "ln2.weight"), stream);

                const std::string g_n = fmt_blk("v", i, "ffn_gate.weight");
                const std::string u_n = fmt_blk("v", i, "ffn_up.weight");
                auto gu_res = upload_linear_matrix(
                    model, concat_bf16(gguf.read_tensor_bf16(g_n), gguf.read_tensor_bf16(u_n)),
                    2 * D_ff, D, vis_opts, true, stream);
                lw.gate_up_w        = gu_res.bf16_ptr;
                lw.gate_up_fp8      = gu_res.fp8;
                lw.gate_up_mxfp8    = gu_res.mxfp8;
                lw.gate_up_in_clamp = read_clamp_range(gguf, g_n, true);
                lw.gate_out_clamp   = read_clamp_range(gguf, g_n, false);
                lw.up_out_clamp     = read_clamp_range(gguf, u_n, false);

                const std::string d_n = fmt_blk("v", i, "ffn_down.weight");
                auto dn_res = upload_linear_matrix(model, gguf.read_tensor_bf16(d_n), D, D_ff, vis_opts, true, stream);
                lw.down_w         = dn_res.bf16_ptr;
                lw.down_fp8       = dn_res.fp8;
                lw.down_mxfp8     = dn_res.mxfp8;
                lw.down_in_clamp  = read_clamp_range(gguf, d_n, true);
                lw.down_out_clamp = read_clamp_range(gguf, d_n, false);

                lw.ff_post_norm_w = upload_required_bf16(model, gguf, fmt_blk("v", i, "ffn_post_norm.weight"), stream);
            }
        }

        // 2. Audio Tower (`gemma4a` Conformer)
        if (gguf.kv_bool("clip.has_audio_encoder", false) || gguf.has_tensor("a.input_projection.weight")) {
            cfg.audio_hidden_size      = gguf.kv_i32("clip.audio.embedding_length", cfg.audio_hidden_size);
            cfg.audio_intermediate_dim = gguf.kv_i32("clip.audio.feed_forward_length", cfg.audio_intermediate_dim);
            cfg.audio_num_layers       = gguf.kv_i32("clip.audio.block_count", cfg.audio_num_layers);
            cfg.audio_num_heads        = gguf.kv_i32("clip.audio.attention.head_count", cfg.audio_num_heads);
            cfg.audio_head_dim         = cfg.audio_hidden_size / cfg.audio_num_heads;
            cfg.audio_mel_bins         = gguf.kv_i32("clip.audio.num_mel_bins", cfg.audio_mel_bins);
            cfg.audio_chunk_size       = gguf.kv_i32("clip.audio.chunk_size", cfg.audio_chunk_size);
            cfg.audio_conv_kernel      = gguf.kv_i32("clip.audio.conv_kernel_size", cfg.audio_conv_kernel);

            auto& aw = model.weights.audio;
            const int32_t D    = cfg.audio_hidden_size;
            const int32_t D_ff = cfg.audio_intermediate_dim;

            auto transpose_conv2d = [](const std::vector<bf16>& src, int32_t c_out, int32_t c_in) {
                // GGML [3, 3, c_in, c_out] (C [c_out, c_in, 3, 3]) -> channels-last [c_out, 3, 3, c_in]
                std::vector<bf16> dst(static_cast<size_t>(c_out) * 9 * c_in);
                for (int32_t co = 0; co < c_out; ++co)
                    for (int32_t ci = 0; ci < c_in; ++ci)
                        for (int32_t k = 0; k < 9; ++k)
                            dst[(static_cast<size_t>(co) * 9 + k) * c_in + ci] =
                                src[(static_cast<size_t>(co) * c_in + ci) * 9 + k];
                return dst;
            };

            aw.sscp_conv0_w = upload_bf16_vec(model, transpose_conv2d(gguf.read_tensor_bf16("a.conv1d.0.weight"), cfg.audio_conv_ch0, 1), stream);
            aw.sscp_conv0_b = upload_optional_bf16(model, gguf, "a.conv1d.0.bias", stream);
            aw.sscp_norm0_w = upload_optional_bf16(model, gguf, "a.conv1d.0.norm.weight", stream);

            aw.sscp_conv1_w = upload_bf16_vec(model, transpose_conv2d(gguf.read_tensor_bf16("a.conv1d.1.weight"), cfg.audio_conv_ch1, cfg.audio_conv_ch0), stream);
            aw.sscp_conv1_b = upload_optional_bf16(model, gguf, "a.conv1d.1.bias", stream);
            aw.sscp_norm1_w = upload_optional_bf16(model, gguf, "a.conv1d.1.norm.weight", stream);

            const int32_t sscp_flat = ((cfg.audio_mel_bins + 1) / 2 + 1) / 2 * cfg.audio_conv_ch1;
            auto inp_res = upload_linear_matrix(model, gguf.read_tensor_bf16("a.input_projection.weight"), D, sscp_flat, opts, false, stream);
            aw.sscp_inp_proj_w     = inp_res.bf16_ptr;
            aw.sscp_inp_proj_fp8   = inp_res.fp8;
            aw.sscp_inp_proj_b     = upload_optional_bf16(model, gguf, "a.input_projection.bias", stream);
            aw.sscp_proj_in_clamp  = read_clamp_range(gguf, "a.input_projection.weight", true);
            aw.sscp_proj_out_clamp = read_clamp_range(gguf, "a.input_projection.weight", false);

            if (gguf.has_tensor("a.pre_encode.out.weight")) {
                const auto& out_info = gguf.tensor_info("a.pre_encode.out.weight");
                if (out_info.dims.size() >= 2) cfg.audio_out_proj_dim = static_cast<int32_t>(out_info.dims[1]);
                auto out_res = upload_linear_matrix(model, gguf.read_tensor_bf16("a.pre_encode.out.weight"), cfg.audio_out_proj_dim, D, opts, false, stream);
                aw.audio_out_proj_w   = out_res.bf16_ptr;
                aw.audio_out_proj_fp8 = out_res.fp8;
                aw.audio_out_proj_b   = upload_optional_bf16(model, gguf, "a.pre_encode.out.bias", stream);
                aw.out_proj_in_clamp  = read_clamp_range(gguf, "a.pre_encode.out.weight", true);
                aw.out_proj_out_clamp = read_clamp_range(gguf, "a.pre_encode.out.weight", false);
            }
            aw.mm_soft_emb_norm_w = upload_optional_bf16(model, gguf, "mm.a.soft_emb_norm.weight", stream);
            aw.mm_input_proj_w    = upload_optional_bf16(model, gguf, "mm.a.input_projection.weight", stream);
            aw.mm_proj_in_clamp   = read_clamp_range(gguf, "mm.a.input_projection.weight", true);
            aw.mm_proj_out_clamp  = read_clamp_range(gguf, "mm.a.input_projection.weight", false);

            // Precompute sinusoidal RPE basis once for constant-folding W_k_rel
            const int32_t R = cfg.audio_context_left + 1;
            const std::vector<float> rpe_basis = build_gemma4_audio_rpe_basis(cfg.audio_context_left, D);

            aw.layers.resize(cfg.audio_num_layers);
            for (int32_t i = 0; i < cfg.audio_num_layers; ++i) {
                auto& lw = aw.layers[i];
                lw.ff1_norm_w = upload_required_bf16(model, gguf, fmt_blk("a", i, "ffn_norm.weight"), stream);

                const std::string f1u = fmt_blk("a", i, "ffn_up.weight");
                auto f1u_res = upload_linear_matrix(model, gguf.read_tensor_bf16(f1u), D_ff, D, opts, false, stream);
                lw.ff1_up_w = f1u_res.bf16_ptr; lw.ff1_up_fp8 = f1u_res.fp8;
                lw.ff1_up_in_clamp  = read_clamp_range(gguf, f1u, true);
                lw.ff1_up_out_clamp = read_clamp_range(gguf, f1u, false);

                const std::string f1d = fmt_blk("a", i, "ffn_down.weight");
                auto f1d_res = upload_linear_matrix(model, gguf.read_tensor_bf16(f1d), D, D_ff, opts, false, stream);
                lw.ff1_down_w = f1d_res.bf16_ptr; lw.ff1_down_fp8 = f1d_res.fp8;
                lw.ff1_down_in_clamp  = read_clamp_range(gguf, f1d, true);
                lw.ff1_down_out_clamp = read_clamp_range(gguf, f1d, false);
                lw.ff1_post_norm_w = upload_optional_bf16(model, gguf, fmt_blk("a", i, "ffn_post_norm.weight"), stream);

                lw.attn_pre_norm_w = upload_optional_bf16(model, gguf, fmt_blk("a", i, "attn_pre_norm.weight"), stream);
                const std::string q_n = fmt_blk("a", i, "attn_q.weight");
                const std::string k_n = fmt_blk("a", i, "attn_k.weight");
                const std::string v_n = fmt_blk("a", i, "attn_v.weight");
                auto qkv_res = upload_linear_matrix(
                    model, concat3_bf16(gguf.read_tensor_bf16(q_n), gguf.read_tensor_bf16(k_n), gguf.read_tensor_bf16(v_n)),
                    3 * D, D, opts, false, stream);
                lw.qkv_w = qkv_res.bf16_ptr; lw.qkv_fp8 = qkv_res.fp8;
                lw.qkv_in_clamp = read_clamp_range(gguf, q_n, true);
                lw.q_out_clamp  = read_clamp_range(gguf, q_n, false);
                lw.k_out_clamp  = read_clamp_range(gguf, k_n, false);
                lw.v_out_clamp  = read_clamp_range(gguf, v_n, false);

                lw.per_dim_q_scale = upload_optional_bf16(model, gguf, fmt_blk("a", i, "per_dim_scale.weight"), stream);
                lw.per_dim_k_scale = upload_optional_bf16(model, gguf, fmt_blk("a", i, "per_dim_k_scale.weight"), stream);

                // Offline constant-fold W_k_rel @ rpe_basis^T -> [H, R, head_dim]
                const std::string krel_n = fmt_blk("a", i, "attn_k_rel.weight");
                if (gguf.has_tensor(krel_n)) {
                    auto krel = gguf.read_tensor_f32(krel_n); // [D, D]
                    const int32_t H = cfg.audio_num_heads, dh = cfg.audio_head_dim;
                    std::vector<bf16> folded(static_cast<size_t>(H) * R * dh);
                    for (int32_t r = 0; r < R; ++r) {
                        for (int32_t h = 0; h < H; ++h) {
                            for (int32_t d = 0; d < dh; ++d) {
                                const int32_t row = h * dh + d;
                                double acc = 0.0;
                                for (int32_t k = 0; k < D; ++k) {
                                    acc += static_cast<double>(rpe_basis[static_cast<size_t>(r) * D + k]) *
                                           static_cast<double>(krel[static_cast<size_t>(row) * D + k]);
                                }
                                folded[(static_cast<size_t>(h) * R + r) * dh + d] = __float2bfloat16_rn(static_cast<float>(acc));
                            }
                        }
                    }
                    lw.rpe_proj_tbl = upload_bf16_vec(model, folded, stream);
                }

                const std::string o_n = fmt_blk("a", i, "attn_out.weight");
                auto o_res = upload_linear_matrix(model, gguf.read_tensor_bf16(o_n), D, D, opts, false, stream);
                lw.o_w = o_res.bf16_ptr; lw.o_fp8 = o_res.fp8;
                lw.o_b = upload_optional_bf16(model, gguf, fmt_blk("a", i, "attn_out.bias"), stream);
                lw.o_in_clamp  = read_clamp_range(gguf, o_n, true);
                lw.o_out_clamp = read_clamp_range(gguf, o_n, false);
                lw.attn_post_norm_w = upload_optional_bf16(model, gguf, fmt_blk("a", i, "attn_post_norm.weight"), stream);

                // Note: conv_norm / norm_conv are swapped in GGUF (matching llama.cpp mtmd-model.cpp)
                lw.conv_pre_norm_w = upload_optional_bf16(model, gguf, fmt_blk("a", i, "conv_norm.weight"), stream);
                const std::string pw1_n = fmt_blk("a", i, "conv_pw1.weight");
                auto pw1_res = upload_linear_matrix(model, gguf.read_tensor_bf16(pw1_n), 2 * D, D, opts, false, stream);
                lw.conv_pw1_w = pw1_res.bf16_ptr; lw.conv_pw1_fp8 = pw1_res.fp8;
                lw.pw1_in_clamp  = read_clamp_range(gguf, pw1_n, true);
                lw.pw1_out_clamp = read_clamp_range(gguf, pw1_n, false);

                // conv_dw: GGML [K, 1, D] is already contiguous [D, K] in C row-major!
                lw.conv_dw_w   = upload_required_bf16(model, gguf, fmt_blk("a", i, "conv_dw.weight"), stream);
                lw.conv_dw_b   = upload_optional_bf16(model, gguf, fmt_blk("a", i, "conv_dw.bias"), stream);
                lw.conv_norm_w = upload_optional_bf16(model, gguf, fmt_blk("a", i, "norm_conv.weight"), stream);

                const std::string pw2_n = fmt_blk("a", i, "conv_pw2.weight");
                auto pw2_res = upload_linear_matrix(model, gguf.read_tensor_bf16(pw2_n), D, D, opts, false, stream);
                lw.conv_pw2_w = pw2_res.bf16_ptr; lw.conv_pw2_fp8 = pw2_res.fp8;
                lw.pw2_in_clamp  = read_clamp_range(gguf, pw2_n, true);
                lw.pw2_out_clamp = read_clamp_range(gguf, pw2_n, false);

                lw.ff2_norm_w = upload_required_bf16(model, gguf, fmt_blk("a", i, "ffn_norm_1.weight"), stream);
                const std::string f2u = fmt_blk("a", i, "ffn_up_1.weight");
                auto f2u_res = upload_linear_matrix(model, gguf.read_tensor_bf16(f2u), D_ff, D, opts, false, stream);
                lw.ff2_up_w = f2u_res.bf16_ptr; lw.ff2_up_fp8 = f2u_res.fp8;
                lw.ff2_up_in_clamp  = read_clamp_range(gguf, f2u, true);
                lw.ff2_up_out_clamp = read_clamp_range(gguf, f2u, false);

                const std::string f2d = fmt_blk("a", i, "ffn_down_1.weight");
                auto f2d_res = upload_linear_matrix(model, gguf.read_tensor_bf16(f2d), D, D_ff, opts, false, stream);
                lw.ff2_down_w = f2d_res.bf16_ptr; lw.ff2_down_fp8 = f2d_res.fp8;
                lw.ff2_down_in_clamp  = read_clamp_range(gguf, f2d, true);
                lw.ff2_down_out_clamp = read_clamp_range(gguf, f2d, false);
                lw.ff2_post_norm_w = upload_optional_bf16(model, gguf, fmt_blk("a", i, "ffn_post_norm_1.weight"), stream);

                lw.layer_out_norm_w = upload_optional_bf16(model, gguf, fmt_blk("a", i, "ln2.weight"), stream);
            }
        }

        EG2_CUDA_CHECK(cudaStreamSynchronize(stream));
    } catch (...) {
        cudaStreamDestroy(stream);
        throw;
    }

    cudaStreamDestroy(stream);
}

} // namespace eg2
