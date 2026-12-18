#include "tokenizer.h"
#include "config.h"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <stdexcept>

static std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b-a+1);
}

void Tokenizer::load(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open vocab: " + path);
    std::stringstream ss; ss << f.rdbuf();
    std::string content = ss.str();
    token_to_id.clear(); id_to_token.clear();

    // Detect JSON vs TXT
    size_t first = content.find_first_not_of(" \t\r\n");
    if (first != std::string::npos && content[first] == '{') {
        // Parse {"token": id, ...} - simple scan
        size_t pos = 0;
        while (true) {
            size_t q1 = content.find('"', pos);
            if (q1 == std::string::npos) break;
            size_t q2 = q1+1;
            std::string tok;
            while (q2 < content.size() && content[q2] != '"') {
                if (content[q2]=='\\' && q2+1<content.size()) {
                    ++q2;
                    char c = content[q2];
                    if (c=='n') tok+='\n';
                    else if (c=='t') tok+='\t';
                    else if (c=='r') tok+='\r';
                    else tok+=c;
                } else tok += content[q2];
                ++q2;
            }
            size_t colon = content.find(':', q2);
            if (colon == std::string::npos) break;
            size_t num_start = colon+1;
            while (num_start<content.size() && (content[num_start]==' '||content[num_start]=='\t')) ++num_start;
            size_t num_end = num_start;
            while (num_end<content.size() && (isdigit((unsigned char)content[num_end])||content[num_end]=='-')) ++num_end;
            if (num_end==num_start) { pos = q2+1; continue; }
            int id = std::stoi(content.substr(num_start, num_end-num_start));
            token_to_id[tok] = id;
            if ((int)id_to_token.size() <= id) id_to_token.resize(id+1);
            id_to_token[id] = tok;
            pos = num_end;
        }
    } else {
        // TXT: one token per line, id = line index
        std::istringstream iss(content);
        std::string line; int id = 0;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back()=='\r') line.pop_back();
            token_to_id[line] = id;
            id_to_token.push_back(line);
            ++id;
        }
    }
    vocab_size = (int)id_to_token.size();
    max_token_len = 1;
    for (auto &kv : token_to_id) max_token_len = std::max(max_token_len, (int)kv.first.size());
}

std::string Tokenizer::hf_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c==' ') out += "\xE2\x96\x81"; // Ġ U+2581
        else if (c=='\n') out += "\xC4\x8A"; // Ċ
        else if (c=='\t') out += "\xC4\x89"; // ĉ
        else out += c;
    }
    return out;
}
std::string Tokenizer::hf_unescape(const std::string& s) {
    std::string out;
    for (size_t i=0;i<s.size();) {
        if (s.compare(i,3,"\xE2\x96\x81")==0) { out+=' '; i+=3; }
        else if (s.compare(i,2,"\xC4\x8A")==0) { out+='\n'; i+=2; }
        else if (s.compare(i,2,"\xC4\x89")==0) { out+='\t'; i+=2; }
        else { out+=s[i]; ++i; }
    }
    return out;
}

std::vector<int> Tokenizer::encode(const std::string& text, bool add_bos, int bos_id) const {
    std::vector<int> ids;
    if (add_bos) ids.push_back(bos_id);
    std::string esc = hf_escape(text);
    size_t i = 0;
    while (i < esc.size()) {
        bool found = false;
        int max_try = std::min<int>(max_token_len, (int)(esc.size()-i));
        for (int len = max_try; len >= 1; --len) {
            std::string sub = esc.substr(i, len);
            auto it = token_to_id.find(sub);
            if (it != token_to_id.end()) {
                ids.push_back(it->second);
                i += len;
                found = true;
                break;
            }
        }
        if (!found) {
            // byte fallback: try <0xXX> token
            char c = esc[i];
            char buf[8]; snprintf(buf, sizeof(buf), "<0x%02X>", (unsigned char)c);
            auto it = token_to_id.find(buf);
            if (it != token_to_id.end()) ids.push_back(it->second);
            // else skip unknown byte
            ++i;
        }
    }
    return ids;
}

std::string Tokenizer::decode_token(int id) const {
    if (id < 0 || id >= (int)id_to_token.size()) return "";
    return hf_unescape(id_to_token[id]);
}
std::string Tokenizer::decode(const std::vector<int>& ids) const {
    std::string out;
    for (int id : ids) out += decode_token(id);
    return out;
}
