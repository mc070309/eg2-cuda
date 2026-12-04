#include "eg2/loader/gguf.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace eg2 {

namespace {

enum class GgufKvType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

template <typename T>
T read_pod(std::ifstream& f) {
    T v{};
    if (!f.read(reinterpret_cast<char*>(&v), sizeof(T))) {
        throw std::runtime_error("Unexpected EOF while reading GGUF file");
    }
    return v;
}

std::string read_gguf_string(std::ifstream& f) {
    const uint64_t len = read_pod<uint64_t>(f);
    std::string s(static_cast<size_t>(len), '\0');
    if (len > 0 && !f.read(s.data(), static_cast<std::streamsize>(len))) {
        throw std::runtime_error("Unexpected EOF while reading GGUF string");
    }
    return s;
}

void skip_gguf_value(std::ifstream& f, GgufKvType type) {
    switch (type) {
        case GgufKvType::UINT8:
        case GgufKvType::INT8:
        case GgufKvType::BOOL:    f.seekg(1, std::ios::cur); break;
        case GgufKvType::UINT16:
        case GgufKvType::INT16:   f.seekg(2, std::ios::cur); break;
        case GgufKvType::UINT32:
        case GgufKvType::INT32:
        case GgufKvType::FLOAT32: f.seekg(4, std::ios::cur); break;
        case GgufKvType::UINT64:
        case GgufKvType::INT64:
        case GgufKvType::FLOAT64: f.seekg(8, std::ios::cur); break;
        case GgufKvType::STRING: {
            const uint64_t len = read_pod<uint64_t>(f);
            f.seekg(static_cast<std::streamoff>(len), std::ios::cur);
            break;
        }
        case GgufKvType::ARRAY: {
            const auto elem_type = static_cast<GgufKvType>(read_pod<uint32_t>(f));
            const uint64_t n = read_pod<uint64_t>(f);
            for (uint64_t i = 0; i < n; ++i) skip_gguf_value(f, elem_type);
            break;
        }
        default:
            throw std::runtime_error("Unknown GGUF KV type");
    }
}

GgufValue read_gguf_value(std::ifstream& f, GgufKvType type, bool skip_large_array) {
    GgufValue out;
    switch (type) {
        case GgufKvType::UINT8:   out.data = static_cast<uint64_t>(read_pod<uint8_t>(f)); break;
        case GgufKvType::INT8:    out.data = static_cast<int64_t>(read_pod<int8_t>(f)); break;
        case GgufKvType::UINT16:  out.data = static_cast<uint64_t>(read_pod<uint16_t>(f)); break;
        case GgufKvType::INT16:   out.data = static_cast<int64_t>(read_pod<int16_t>(f)); break;
        case GgufKvType::UINT32:  out.data = static_cast<uint64_t>(read_pod<uint32_t>(f)); break;
        case GgufKvType::INT32:   out.data = static_cast<int64_t>(read_pod<int32_t>(f)); break;
        case GgufKvType::FLOAT32: out.data = static_cast<double>(read_pod<float>(f)); break;
        case GgufKvType::BOOL:    out.data = (read_pod<uint8_t>(f) != 0); break;
        case GgufKvType::STRING:  out.data = read_gguf_string(f); break;
        case GgufKvType::UINT64:  out.data = read_pod<uint64_t>(f); break;
        case GgufKvType::INT64:   out.data = read_pod<int64_t>(f); break;
        case GgufKvType::FLOAT64: out.data = read_pod<double>(f); break;
        case GgufKvType::ARRAY: {
            const auto elem_type = static_cast<GgufKvType>(read_pod<uint32_t>(f));
            const uint64_t n = read_pod<uint64_t>(f);
            // Fast-skip massive tokenizer arrays (e.g. 262144 token strings/scores) we don't need for weights
            if (skip_large_array && n > 1024) {
                for (uint64_t i = 0; i < n; ++i) skip_gguf_value(f, elem_type);
                out.data = static_cast<uint64_t>(n); // store array length so e.g. vocab size is known!
                break;
            }
            if (elem_type == GgufKvType::STRING) {
                std::vector<std::string> v;
                v.reserve(static_cast<size_t>(n));
                for (uint64_t i = 0; i < n; ++i) v.push_back(read_gguf_string(f));
                out.data = std::move(v);
            } else if (elem_type == GgufKvType::FLOAT32 || elem_type == GgufKvType::FLOAT64) {
                std::vector<double> v(static_cast<size_t>(n));
                for (uint64_t i = 0; i < n; ++i) {
                    v[i] = (elem_type == GgufKvType::FLOAT32) ? static_cast<double>(read_pod<float>(f))
                                                              : read_pod<double>(f);
                }
                out.data = std::move(v);
            } else if (elem_type == GgufKvType::INT8 || elem_type == GgufKvType::INT16 ||
                       elem_type == GgufKvType::INT32 || elem_type == GgufKvType::INT64) {
                std::vector<int64_t> v(static_cast<size_t>(n));
                for (uint64_t i = 0; i < n; ++i) {
                    if (elem_type == GgufKvType::INT8)       v[i] = read_pod<int8_t>(f);
                    else if (elem_type == GgufKvType::INT16) v[i] = read_pod<int16_t>(f);
                    else if (elem_type == GgufKvType::INT32) v[i] = read_pod<int32_t>(f);
                    else                                     v[i] = read_pod<int64_t>(f);
                }
                out.data = std::move(v);
            } else {
                std::vector<uint64_t> v(static_cast<size_t>(n));
                for (uint64_t i = 0; i < n; ++i) {
                    if (elem_type == GgufKvType::UINT8 || elem_type == GgufKvType::BOOL) v[i] = read_pod<uint8_t>(f);
                    else if (elem_type == GgufKvType::UINT16) v[i] = read_pod<uint16_t>(f);
                    else if (elem_type == GgufKvType::UINT32) v[i] = read_pod<uint32_t>(f);
                    else                                      v[i] = read_pod<uint64_t>(f);
                }
                out.data = std::move(v);
            }
            break;
        }
        default:
            throw std::runtime_error("Unsupported GGUF KV value type");
    }
    return out;
}

// IEEE-754 binary16 -> float32 (exact software conversion, zero dependencies)
float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal
            float v = static_cast<float>(mant) * (1.0f / 16777216.0f); // 2^-24
            return (sign != 0) ? -v : v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

float bf16_u16_to_fp32(uint16_t b) noexcept {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

uint16_t fp32_to_bf16_u16_rn(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(float));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u); // quiet NaN
    }
    // Round-to-nearest-even
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

uint64_t tensor_byte_size(GgmlType type, uint64_t n_elems) {
    switch (type) {
        case GgmlType::F32:  return n_elems * 4;
        case GgmlType::F16:  return n_elems * 2;
        case GgmlType::BF16: return n_elems * 2;
        case GgmlType::Q8_0:
            if ((n_elems % 32) != 0) throw std::runtime_error("Q8_0 tensor n_elems not divisible by 32");
            return (n_elems / 32) * 34; // 2B f16 scale + 32 x int8
        default:
            throw std::runtime_error("Unsupported GGML tensor type " + std::to_string(static_cast<uint32_t>(type)));
    }
}

} // namespace

uint32_t GgufValue::as_u32(uint32_t def) const {
    if (auto* p = std::get_if<uint64_t>(&data)) return static_cast<uint32_t>(*p);
    if (auto* p = std::get_if<int64_t>(&data))  return static_cast<uint32_t>(*p);
    return def;
}

int32_t GgufValue::as_i32(int32_t def) const {
    if (auto* p = std::get_if<int64_t>(&data))  return static_cast<int32_t>(*p);
    if (auto* p = std::get_if<uint64_t>(&data)) return static_cast<int32_t>(*p);
    return def;
}

float GgufValue::as_f32(float def) const {
    if (auto* p = std::get_if<double>(&data))   return static_cast<float>(*p);
    if (auto* p = std::get_if<int64_t>(&data))  return static_cast<float>(*p);
    if (auto* p = std::get_if<uint64_t>(&data)) return static_cast<float>(*p);
    return def;
}

bool GgufValue::as_bool(bool def) const {
    if (auto* p = std::get_if<bool>(&data))     return *p;
    if (auto* p = std::get_if<uint64_t>(&data)) return *p != 0;
    return def;
}

std::string GgufValue::as_str(const std::string& def) const {
    if (auto* p = std::get_if<std::string>(&data)) return *p;
    return def;
}

std::vector<int32_t> GgufValue::as_i32_vec() const {
    std::vector<int32_t> out;
    if (auto* p = std::get_if<std::vector<int64_t>>(&data)) {
        out.reserve(p->size());
        for (auto v : *p) out.push_back(static_cast<int32_t>(v));
    } else if (auto* p2 = std::get_if<std::vector<uint64_t>>(&data)) {
        out.reserve(p2->size());
        for (auto v : *p2) out.push_back(static_cast<int32_t>(v));
    }
    return out;
}

std::vector<float> GgufValue::as_f32_vec() const {
    std::vector<float> out;
    if (auto* p = std::get_if<std::vector<double>>(&data)) {
        out.reserve(p->size());
        for (auto v : *p) out.push_back(static_cast<float>(v));
    }
    return out;
}

GgufFile::GgufFile(const std::string& path) : path_(path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("Failed to open GGUF file: " + path);
    }

    char magic[4]{};
    if (!f.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        throw std::runtime_error("Invalid GGUF magic header in: " + path);
    }

    version_ = read_pod<uint32_t>(f);
    if (version_ < 2 || version_ > 3) {
        throw std::runtime_error("Unsupported GGUF version " + std::to_string(version_));
    }

    const uint64_t n_tensors = read_pod<uint64_t>(f);
    const uint64_t n_kv      = read_pod<uint64_t>(f);

    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = read_gguf_string(f);
        const auto val_type   = static_cast<GgufKvType>(read_pod<uint32_t>(f));
        const bool skip_large = (key.rfind("tokenizer.ggml.", 0) == 0);
        GgufValue val = read_gguf_value(f, val_type, skip_large);
        if (key == "general.alignment") {
            alignment_ = std::max<uint64_t>(val.as_u32(32), 1);
        }
        kv_.emplace(key, std::move(val));
    }

    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorInfo info;
        info.name = read_gguf_string(f);
        const uint32_t n_dims = read_pod<uint32_t>(f);
        info.dims.resize(n_dims);
        info.n_elems = 1;
        for (uint32_t d = 0; d < n_dims; ++d) {
            info.dims[d] = static_cast<int64_t>(read_pod<uint64_t>(f));
            info.n_elems *= static_cast<uint64_t>(info.dims[d]);
        }
        info.type   = static_cast<GgmlType>(read_pod<uint32_t>(f));
        info.offset = read_pod<uint64_t>(f);
        info.n_bytes = tensor_byte_size(info.type, info.n_elems);
        tensors_.emplace(info.name, std::move(info));
    }

    const uint64_t cur_pos = static_cast<uint64_t>(f.tellg());
    data_base_ = ((cur_pos + alignment_ - 1) / alignment_) * alignment_;
}

bool GgufFile::has_kv(const std::string& key) const { return kv_.find(key) != kv_.end(); }
const GgufValue& GgufFile::get_kv(const std::string& key) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) throw std::runtime_error("Missing GGUF KV key: " + key);
    return it->second;
}
uint32_t GgufFile::kv_u32(const std::string& key, uint32_t def) const {
    auto it = kv_.find(key);
    return (it != kv_.end()) ? it->second.as_u32(def) : def;
}
int32_t GgufFile::kv_i32(const std::string& key, int32_t def) const {
    auto it = kv_.find(key);
    return (it != kv_.end()) ? it->second.as_i32(def) : def;
}
float GgufFile::kv_f32(const std::string& key, float def) const {
    auto it = kv_.find(key);
    return (it != kv_.end()) ? it->second.as_f32(def) : def;
}
bool GgufFile::kv_bool(const std::string& key, bool def) const {
    auto it = kv_.find(key);
    return (it != kv_.end()) ? it->second.as_bool(def) : def;
}
std::string GgufFile::kv_str(const std::string& key, const std::string& def) const {
    auto it = kv_.find(key);
    return (it != kv_.end()) ? it->second.as_str(def) : def;
}
std::vector<int32_t> GgufFile::kv_i32_vec(const std::string& key) const {
    auto it = kv_.find(key);
    return (it != kv_.end()) ? it->second.as_i32_vec() : std::vector<int32_t>{};
}
std::vector<float> GgufFile::kv_f32_vec(const std::string& key) const {
    auto it = kv_.find(key);
    return (it != kv_.end()) ? it->second.as_f32_vec() : std::vector<float>{};
}

bool GgufFile::has_tensor(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const GgufTensorInfo& GgufFile::tensor_info(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("Missing GGUF tensor: " + name);
    return it->second;
}

std::vector<float> GgufFile::read_tensor_f32(const std::string& name) const {
    const auto& info = tensor_info(name);
    std::ifstream f(path_, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to re-open GGUF file: " + path_);
    f.seekg(static_cast<std::streamoff>(data_base_ + info.offset), std::ios::beg);

    std::vector<float> out(static_cast<size_t>(info.n_elems));
    if (info.type == GgmlType::F32) {
        f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(info.n_bytes));
    } else if (info.type == GgmlType::BF16) {
        std::vector<uint16_t> raw(static_cast<size_t>(info.n_elems));
        f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(info.n_bytes));
        for (size_t i = 0; i < raw.size(); ++i) out[i] = bf16_u16_to_fp32(raw[i]);
    } else if (info.type == GgmlType::F16) {
        std::vector<uint16_t> raw(static_cast<size_t>(info.n_elems));
        f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(info.n_bytes));
        for (size_t i = 0; i < raw.size(); ++i) out[i] = fp16_to_fp32(raw[i]);
    } else if (info.type == GgmlType::Q8_0) {
        const size_t n_blks = static_cast<size_t>(info.n_elems / 32);
        std::vector<uint8_t> raw(static_cast<size_t>(info.n_bytes));
        f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(info.n_bytes));
        for (size_t b = 0; b < n_blks; ++b) {
            uint16_t d_h = 0;
            std::memcpy(&d_h, raw.data() + b * 34, 2);
            const float d = fp16_to_fp32(d_h);
            const int8_t* qs = reinterpret_cast<const int8_t*>(raw.data() + b * 34 + 2);
            for (int k = 0; k < 32; ++k) out[b * 32 + k] = d * static_cast<float>(qs[k]);
        }
    }
    return out;
}

std::vector<bf16> GgufFile::read_tensor_bf16(const std::string& name) const {
    const auto& info = tensor_info(name);
    std::ifstream f(path_, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to re-open GGUF file: " + path_);
    f.seekg(static_cast<std::streamoff>(data_base_ + info.offset), std::ios::beg);

    std::vector<bf16> out(static_cast<size_t>(info.n_elems));
    if (info.type == GgmlType::BF16) {
        // Direct zero-conversion read!
        f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(info.n_bytes));
        return out;
    }

    auto f32 = read_tensor_f32(name);
    uint16_t* dst = reinterpret_cast<uint16_t*>(out.data());
    for (size_t i = 0; i < f32.size(); ++i) {
        dst[i] = fp32_to_bf16_u16_rn(f32[i]);
    }
    return out;
}

float GgufFile::read_scalar_f32(const std::string& name, float default_val) const {
    if (!has_tensor(name)) return default_val;
    auto v = read_tensor_f32(name);
    return v.empty() ? default_val : v[0];
}

} // namespace eg2
