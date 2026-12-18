#pragma once
#include <string>
#include <stdexcept>
#include <fstream>
#include <sstream>

struct ModelConfig {
    int vocab_size = 32000;
    int n_embd = 4096;
    int n_layer = 32;
    int n_head = 32;
    int n_kv_head = 8;
    int ffn_dim = 11008;
    int head_dim = 128;
    int max_seq_len = 4096;
    float rope_theta = 10000.0f;
    float rms_eps = 1e-6f;
    std::string quant = "f32"; // f32 | q4_0 | q8_0
    bool tie_embeddings = false;
    int bos_token_id = 1;
    int eos_token_id = 2;
    bool add_bos = true;

    void validate() const {
        if (vocab_size <= 0 || n_embd <= 0 || n_layer <= 0 || n_head <= 0 ||
            n_kv_head <= 0 || head_dim <= 0 || ffn_dim <= 0 || max_seq_len <= 0)
            throw std::runtime_error("invalid config dims");
        if (head_dim % 2 != 0 || rope_theta <= 0 || rms_eps <= 0)
            throw std::runtime_error("invalid RoPE or RMSNorm configuration");
        if (n_embd != static_cast<long long>(n_head) * head_dim)
            throw std::runtime_error("n_embd must == n_head * head_dim");
        if (n_head % n_kv_head != 0)
            throw std::runtime_error("n_head must be divisible by n_kv_head");
        if (vocab_size <= 0 || n_embd <= 0 || n_layer <= 0)
            throw std::runtime_error("invalid config dims");
    }
};

// Minimal flat-JSON parser for config.json (no external deps).
// Handles: {"key": value, ...} with int, float, string, bool.
inline std::string read_file_str(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open file: " + path);
    std::stringstream ss; ss << f.rdbuf();
    return ss.str();
}

inline std::string json_get_raw(const std::string& json, const std::string& key) {
    std::string pat = "\"" + key + "\"";
    size_t p = json.find(pat);
    if (p == std::string::npos) return "";
    p = json.find(':', p + pat.size());
    if (p == std::string::npos) return "";
    ++p;
    while (p < json.size() && (json[p]==' '||json[p]=='\t'||json[p]=='\n'||json[p]=='\r')) ++p;
    size_t e = p;
    if (e < json.size() && json[e] == '"') {
        ++e;
        while (e < json.size() && json[e] != '"') { if (json[e]=='\\') ++e; ++e; }
        return json.substr(p, e - p + 1);
    }
    while (e < json.size() && json[e]!=',' && json[e]!='}' && json[e]!='\n') ++e;
    // trim
    while (e > p && (json[e-1]==' '||json[e-1]=='\t'||json[e-1]=='\r')) --e;
    return json.substr(p, e - p);
}

inline int json_get_int(const std::string& json, const std::string& key, int def) {
    auto r = json_get_raw(json, key);
    if (r.empty()) return def;
    return std::stoi(r);
}
inline float json_get_float(const std::string& json, const std::string& key, float def) {
    auto r = json_get_raw(json, key);
    if (r.empty()) return def;
    return std::stof(r);
}
inline bool json_get_bool(const std::string& json, const std::string& key, bool def) {
    auto r = json_get_raw(json, key);
    if (r.empty()) return def;
    return (r == "true");
}
inline std::string json_get_string(const std::string& json, const std::string& key, const std::string& def) {
    auto r = json_get_raw(json, key);
    if (r.empty()) return def;
    if (r.size() >= 2 && r.front()=='"' && r.back()=='"') return r.substr(1, r.size()-2);
    return r;
}

inline ModelConfig load_config_json(const std::string& path) {
    std::string j = read_file_str(path);
    ModelConfig c;
    c.vocab_size = json_get_int(j, "vocab_size", c.vocab_size);
    c.n_embd = json_get_int(j, "n_embd", c.n_embd);
    c.n_layer = json_get_int(j, "n_layer", c.n_layer);
    c.n_head = json_get_int(j, "n_head", c.n_head);
    c.n_kv_head = json_get_int(j, "n_kv_head", c.n_kv_head);
    c.ffn_dim = json_get_int(j, "ffn_dim", c.ffn_dim);
    c.head_dim = json_get_int(j, "head_dim", c.n_embd / std::max(1, c.n_head));
    c.max_seq_len = json_get_int(j, "max_seq_len", c.max_seq_len);
    c.rope_theta = json_get_float(j, "rope_theta", c.rope_theta);
    c.rms_eps = json_get_float(j, "rms_eps", c.rms_eps);
    c.quant = json_get_string(j, "quant", c.quant);
    c.tie_embeddings = json_get_bool(j, "tie_embeddings", c.tie_embeddings);
    c.bos_token_id = json_get_int(j, "bos_token_id", c.bos_token_id);
    c.eos_token_id = json_get_int(j, "eos_token_id", c.eos_token_id);
    c.add_bos = json_get_bool(j, "add_bos", c.add_bos);
    c.validate();
    return c;
}
