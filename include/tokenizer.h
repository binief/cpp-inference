#pragma once
#include <string>
#include <vector>
#include <unordered_map>

class Tokenizer {
public:
    std::unordered_map<std::string, int> token_to_id;
    std::vector<std::string> id_to_token;
    int vocab_size = 0;
    int max_token_len = 1;

    // Load vocab.json (HF {"token": id}) or vocab.txt (one per line)
    void load(const std::string& path);
    std::vector<int> encode(const std::string& text, bool add_bos, int bos_id) const;
    std::string decode(const std::vector<int>& ids) const;
    std::string decode_token(int id) const;

private:
    static std::string hf_escape(const std::string& s);
    static std::string hf_unescape(const std::string& s);
};
