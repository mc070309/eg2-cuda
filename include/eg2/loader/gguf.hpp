#pragma once

#include "eg2/common.hpp"

#include <cstdint>
#include <fstream>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace eg2 {

enum class GgmlType : uint32_t {
    F32  = 0,
    F16  = 1,
    Q8_0 = 8,
    BF16 = 30,
};

struct GgufValue {
    using Storage = std::variant<
        uint64_t,
        int64_t,
        double,
        bool,
        std::string,
        std::vector<uint64_t>,
        std::vector<int64_t>,
        std::vector<double>,
        std::vector<std::string>>;

    Storage data;

    uint32_t as_u32(uint32_t def = 0) const;
    int32_t  as_i32(int32_t def = 0) const;
    float    as_f32(float def = 0.0f) const;
    bool     as_bool(bool def = false) const;
    std::string as_str(const std::string& def = "") const;
    std::vector<int32_t> as_i32_vec() const;
    std::vector<float>   as_f32_vec() const;
};

struct GgufTensorInfo {
    std::string          name;
    std::vector<int64_t> dims;        // GGML order: dims[0] is fastest-varying (cols in row-major 2D)
    GgmlType             type = GgmlType::F32;
    uint64_t             offset = 0;  // Relative to tensor data base
    uint64_t             n_elems = 0;
    uint64_t             n_bytes = 0;
};

// Lightweight zero-dependency GGUF v2/v3 reader (supports F32, F16, BF16, Q8_0).
class GgufFile {
public:
    explicit GgufFile(const std::string& path);

    bool has_kv(const std::string& key) const;
    const GgufValue& get_kv(const std::string& key) const;
    uint32_t kv_u32(const std::string& key, uint32_t def = 0) const;
    int32_t  kv_i32(const std::string& key, int32_t def = 0) const;
    float    kv_f32(const std::string& key, float def = 0.0f) const;
    bool     kv_bool(const std::string& key, bool def = false) const;
    std::string kv_str(const std::string& key, const std::string& def = "") const;
    std::vector<int32_t> kv_i32_vec(const std::string& key) const;
    std::vector<float>   kv_f32_vec(const std::string& key) const;

    bool has_tensor(const std::string& name) const;
    const GgufTensorInfo& tensor_info(const std::string& name) const;
    const std::unordered_map<std::string, GgufTensorInfo>& tensors() const noexcept { return tensors_; }

    // Read tensor data converted to FP32 or BF16 (supports F32, F16, BF16, Q8_0).
    std::vector<float> read_tensor_f32(const std::string& name) const;
    std::vector<bf16>  read_tensor_bf16(const std::string& name) const;
    float              read_scalar_f32(const std::string& name, float default_val) const;

    uint32_t version() const noexcept { return version_; }
    const std::string& path() const noexcept { return path_; }

private:
    std::string path_;
    uint32_t    version_   = 0;
    uint64_t    alignment_ = 32;
    uint64_t    data_base_ = 0;

    std::unordered_map<std::string, GgufValue>      kv_;
    std::unordered_map<std::string, GgufTensorInfo> tensors_;
};

} // namespace eg2
