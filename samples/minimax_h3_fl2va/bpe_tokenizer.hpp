// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "unicode_tables.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <regex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace minimax_h3_sample {

// Standalone Qwen2/Qwen3-VL Byte-Level BPE tokenizer with zero dependency on
// openvino.genai or openvino_tokenizers. Supports loading directly from:
//   1. Pre-dumped OpenVINO tokenizer IR pair (openvino_tokenizer.xml + .bin)
//      inside a MiniMax-H3 unified IR bundle (<bundle>/tokenizer/fl2va/), or
//   2. HuggingFace tokenizer.json inside a raw checkpoint directory.
class StandaloneQwenBpeTokenizer {
public:
    static StandaloneQwenBpeTokenizer from_directory(const std::filesystem::path& dir) {
        const auto ov_xml = dir / "openvino_tokenizer.xml";
        const auto ov_bin = dir / "openvino_tokenizer.bin";
        if (std::filesystem::exists(ov_xml) && std::filesystem::exists(ov_bin)) {
            return from_ov_tokenizer_ir(ov_xml, ov_bin);
        }
        const auto hf_json = dir / "tokenizer.json";
        if (std::filesystem::exists(hf_json)) {
            return from_hf_tokenizer_json(hf_json);
        }
        throw std::runtime_error("No openvino_tokenizer.{xml,bin} or tokenizer.json found in: " + dir.string());
    }

    std::vector<int64_t> encode(const std::string& text) const {
        std::vector<int64_t> ids;
        size_t pos = 0;
        while (pos < text.size()) {
            size_t best_pos = text.size();
            size_t best_len = 0;
            int64_t best_id = -1;
            for (const auto& [tok_str, tok_id] : added_tokens_) {
                if (tok_str.empty()) {
                    continue;
                }
                const size_t found = text.find(tok_str, pos);
                if (found != std::string::npos &&
                    (found < best_pos || (found == best_pos && tok_str.size() > best_len))) {
                    best_pos = found;
                    best_len = tok_str.size();
                    best_id = tok_id;
                }
            }

            if (best_pos > pos) {
                const std::string chunk = text.substr(pos, best_pos - pos);
                for (const std::string& piece : pretokenize_qwen2(chunk)) {
                    encode_bpe_piece(piece, ids);
                }
            }
            if (best_id >= 0) {
                ids.push_back(best_id);
                pos = best_pos + best_len;
            } else {
                break;
            }
        }
        return ids;
    }

private:
    struct PairHash {
        size_t operator()(const std::pair<std::string, std::string>& p) const noexcept {
            const size_t h1 = std::hash<std::string>{}(p.first);
            const size_t h2 = std::hash<std::string>{}(p.second);
            return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
        }
    };

    std::unordered_map<std::string, int64_t> vocab_;
    std::unordered_map<std::pair<std::string, std::string>, int32_t, PairHash> merges_;
    std::vector<std::pair<std::string, int64_t>> added_tokens_;

    struct CodepointSpan {
        uint32_t cp = 0;
        size_t byte_offset = 0;
        size_t byte_len = 0;
    };

    static std::vector<CodepointSpan> decode_utf8(const std::string& s) {
        std::vector<CodepointSpan> out;
        out.reserve(s.size());
        size_t i = 0;
        const size_t n = s.size();
        while (i < n) {
            const unsigned char b0 = static_cast<unsigned char>(s[i]);
            if (b0 < 0x80u) {
                out.push_back({b0, i, 1});
                i += 1;
            } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < n) {
                const uint32_t cp = ((b0 & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
                out.push_back({cp, i, 2});
                i += 2;
            } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < n) {
                const uint32_t cp = ((b0 & 0x0Fu) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
                                    (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
                out.push_back({cp, i, 3});
                i += 3;
            } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < n) {
                const uint32_t cp = ((b0 & 0x07u) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
                                    ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
                                    (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
                out.push_back({cp, i, 4});
                i += 4;
            } else {
                out.push_back({0xFFFDu, i, 1});
                i += 1;
            }
        }
        return out;
    }

    static std::string encode_utf8_cp(uint32_t cp) {
        std::string out;
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
        return out;
    }

    // Implements Qwen2 pre-tokenization regex:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    static std::vector<std::string> pretokenize_qwen2(const std::string& text) {
        const auto cps = decode_utf8(text);
        const size_t n = cps.size();
        std::vector<std::string> pieces;
        auto slice_cps = [&](size_t a, size_t b) {
            const size_t byte_start = cps[a].byte_offset;
            const size_t byte_end = cps[b - 1].byte_offset + cps[b - 1].byte_len;
            return text.substr(byte_start, byte_end - byte_start);
        };
        auto to_lower_ascii = [](uint32_t c) -> uint32_t {
            return (c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c;
        };
        auto is_rn = [](uint32_t c) { return c == '\r' || c == '\n'; };
        auto is_other = [](uint32_t c) {
            return !unicode::is_whitespace(c) && !unicode::is_letter(c) && !unicode::is_number(c);
        };

        size_t i = 0;
        while (i < n) {
            const uint32_t c0 = cps[i].cp;

            // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (c0 == '\'' && i + 1 < n) {
                const uint32_t c1 = to_lower_ascii(cps[i + 1].cp);
                if (i + 2 < n) {
                    const uint32_t c2 = to_lower_ascii(cps[i + 2].cp);
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                        pieces.push_back(slice_cps(i, i + 3));
                        i += 3;
                        continue;
                    }
                }
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    pieces.push_back(slice_cps(i, i + 2));
                    i += 2;
                    continue;
                }
            }

            // 2. [^\r\n\p{L}\p{N}]?\p{L}+
            if (unicode::is_letter(c0)) {
                size_t j = i + 1;
                while (j < n && unicode::is_letter(cps[j].cp)) {
                    ++j;
                }
                pieces.push_back(slice_cps(i, j));
                i = j;
                continue;
            }
            if (!is_rn(c0) && !unicode::is_letter(c0) && !unicode::is_number(c0) && i + 1 < n &&
                unicode::is_letter(cps[i + 1].cp)) {
                size_t j = i + 2;
                while (j < n && unicode::is_letter(cps[j].cp)) {
                    ++j;
                }
                pieces.push_back(slice_cps(i, j));
                i = j;
                continue;
            }

            // 3. \p{N}
            if (unicode::is_number(c0)) {
                pieces.push_back(slice_cps(i, i + 1));
                i += 1;
                continue;
            }

            // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
            if ((c0 == ' ' && i + 1 < n && is_other(cps[i + 1].cp)) || is_other(c0)) {
                size_t j = i + (c0 == ' ' ? 2 : 1);
                while (j < n && is_other(cps[j].cp)) {
                    ++j;
                }
                while (j < n && is_rn(cps[j].cp)) {
                    ++j;
                }
                pieces.push_back(slice_cps(i, j));
                i = j;
                continue;
            }

            // 5, 6, 7. \s*[\r\n]+ | \s+(?!\S) | \s+
            if (unicode::is_whitespace(c0)) {
                size_t j = i;
                size_t last_rn = n;
                while (j < n && unicode::is_whitespace(cps[j].cp)) {
                    if (is_rn(cps[j].cp)) {
                        last_rn = j;
                    }
                    ++j;
                }
                if (last_rn != n) {
                    pieces.push_back(slice_cps(i, last_rn + 1));
                    i = last_rn + 1;
                    continue;
                }
                if (j < n && (j - i) > 1) {
                    pieces.push_back(slice_cps(i, j - 1));
                    i = j - 1;
                    continue;
                }
                pieces.push_back(slice_cps(i, j));
                i = j;
                continue;
            }

            pieces.push_back(slice_cps(i, i + 1));
            i += 1;
        }
        return pieces;
    }

    void encode_bpe_piece(const std::string& piece, std::vector<int64_t>& out_ids) const {
        if (piece.empty()) {
            return;
        }
        std::vector<std::string> parts;
        parts.reserve(piece.size());
        for (unsigned char b : piece) {
            parts.emplace_back(1, static_cast<char>(b));
        }

        while (parts.size() > 1) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t best_idx = parts.size();
            for (size_t k = 0; k + 1 < parts.size(); ++k) {
                auto it = merges_.find({parts[k], parts[k + 1]});
                if (it != merges_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = k;
                }
            }
            if (best_idx == parts.size()) {
                break;
            }
            const std::string left = parts[best_idx];
            const std::string right = parts[best_idx + 1];
            const std::string merged = left + right;
            std::vector<std::string> next_parts;
            next_parts.reserve(parts.size());
            size_t k = 0;
            while (k < parts.size()) {
                if (k + 1 < parts.size() && parts[k] == left && parts[k + 1] == right) {
                    next_parts.push_back(merged);
                    k += 2;
                } else {
                    next_parts.push_back(std::move(parts[k]));
                    k += 1;
                }
            }
            parts = std::move(next_parts);
        }

        for (const auto& p : parts) {
            auto it = vocab_.find(p);
            if (it == vocab_.end()) {
                throw std::runtime_error("BPE token missing from vocabulary (size=" + std::to_string(p.size()) + ")");
            }
            out_ids.push_back(it->second);
        }
    }

    static std::string extract_xml_attr(const std::string& tag, const std::string& attr_name) {
        const std::string key = attr_name + "=\"";
        const size_t p = tag.find(key);
        if (p == std::string::npos) {
            return "";
        }
        const size_t start = p + key.size();
        const size_t end = tag.find('"', start);
        if (end == std::string::npos) {
            return "";
        }
        return tag.substr(start, end - start);
    }

    static StandaloneQwenBpeTokenizer from_ov_tokenizer_ir(const std::filesystem::path& xml_path,
                                                           const std::filesystem::path& bin_path) {
        std::ifstream xml_in(xml_path);
        if (!xml_in) {
            throw std::runtime_error("Failed to open tokenizer XML: " + xml_path.string());
        }
        const std::string xml((std::istreambuf_iterator<char>(xml_in)), std::istreambuf_iterator<char>());

        std::ifstream bin_in(bin_path, std::ios::binary | std::ios::ate);
        if (!bin_in) {
            throw std::runtime_error("Failed to open tokenizer BIN: " + bin_path.string());
        }
        const size_t bin_size = static_cast<size_t>(bin_in.tellg());
        bin_in.seekg(0, std::ios::beg);
        std::vector<uint8_t> bin(bin_size);
        bin_in.read(reinterpret_cast<char*>(bin.data()), static_cast<std::streamsize>(bin_size));

        struct ConstSlice {
            size_t offset = 0;
            size_t size = 0;
        };
        std::unordered_map<std::string, ConstSlice> const_layers;
        std::string bpe_layer_id;

        // Parse <layer ...> blocks and <edge .../> tags from openvino_tokenizer.xml
        size_t pos = 0;
        while ((pos = xml.find("<layer ", pos)) != std::string::npos) {
            const size_t header_end = xml.find('>', pos);
            if (header_end == std::string::npos) {
                break;
            }
            const std::string header = xml.substr(pos, header_end - pos + 1);
            const std::string id = extract_xml_attr(header, "id");
            const std::string type = extract_xml_attr(header, "type");
            const size_t layer_end = xml.find("</layer>", header_end);
            if (type == "Const" && layer_end != std::string::npos) {
                const size_t data_pos = xml.find("<data ", header_end);
                if (data_pos != std::string::npos && data_pos < layer_end) {
                    const size_t data_end = xml.find('>', data_pos);
                    const std::string data_tag = xml.substr(data_pos, data_end - data_pos + 1);
                    const std::string off_s = extract_xml_attr(data_tag, "offset");
                    const std::string sz_s = extract_xml_attr(data_tag, "size");
                    if (!off_s.empty() && !sz_s.empty()) {
                        const_layers[id] = {static_cast<size_t>(std::stoull(off_s)),
                                            static_cast<size_t>(std::stoull(sz_s))};
                    }
                }
            } else if (type == "BPETokenizer") {
                bpe_layer_id = id;
            }
            pos = (layer_end == std::string::npos) ? (header_end + 1) : (layer_end + 8);
        }
        if (bpe_layer_id.empty()) {
            throw std::runtime_error("BPETokenizer layer not found in " + xml_path.string());
        }

        std::unordered_map<int, ConstSlice> bpe_port_consts;
        pos = 0;
        while ((pos = xml.find("<edge ", pos)) != std::string::npos) {
            const size_t edge_end = xml.find('>', pos);
            if (edge_end == std::string::npos) {
                break;
            }
            const std::string edge_tag = xml.substr(pos, edge_end - pos + 1);
            if (extract_xml_attr(edge_tag, "to-layer") == bpe_layer_id) {
                const std::string from_layer = extract_xml_attr(edge_tag, "from-layer");
                const std::string to_port_s = extract_xml_attr(edge_tag, "to-port");
                auto it = const_layers.find(from_layer);
                if (it != const_layers.end() && !to_port_s.empty()) {
                    bpe_port_consts[std::stoi(to_port_s)] = it->second;
                }
            }
            pos = edge_end + 1;
        }

        auto get_i32_vec = [&](int port) {
            auto it = bpe_port_consts.find(port);
            if (it == bpe_port_consts.end() || it->second.offset + it->second.size > bin.size() ||
                it->second.size % sizeof(int32_t) != 0) {
                throw std::runtime_error("Invalid i32 constant on BPETokenizer port " + std::to_string(port));
            }
            const size_t count = it->second.size / sizeof(int32_t);
            std::vector<int32_t> vals(count);
            std::memcpy(vals.data(), bin.data() + it->second.offset, it->second.size);
            return vals;
        };
        auto get_u8_span = [&](int port) -> const uint8_t* {
            auto it = bpe_port_consts.find(port);
            if (it == bpe_port_consts.end() || it->second.offset + it->second.size > bin.size()) {
                throw std::runtime_error("Invalid u8 constant on BPETokenizer port " + std::to_string(port));
            }
            return bin.data() + it->second.offset;
        };
        auto get_u8_size = [&](int port) -> size_t { return bpe_port_consts.at(port).size; };
        auto unpack_strings = [&](int p_beg, int p_end, int p_chars) {
            const auto begins = get_i32_vec(p_beg);
            const auto ends = get_i32_vec(p_end);
            const uint8_t* chars = get_u8_span(p_chars);
            const size_t chars_sz = get_u8_size(p_chars);
            if (begins.size() != ends.size()) {
                throw std::runtime_error("Ragged string begins/ends size mismatch");
            }
            std::vector<std::string> res;
            res.reserve(begins.size());
            for (size_t i = 0; i < begins.size(); ++i) {
                const size_t b = static_cast<size_t>(begins[i]);
                const size_t e = static_cast<size_t>(ends[i]);
                if (e < b || e > chars_sz) {
                    throw std::runtime_error("Ragged string slice out of bounds");
                }
                res.emplace_back(reinterpret_cast<const char*>(chars + b), e - b);
            }
            return res;
        };

        StandaloneQwenBpeTokenizer tok;
        const auto vocab_strs = unpack_strings(5, 6, 7);
        tok.vocab_.reserve(vocab_strs.size());
        for (size_t i = 0; i < vocab_strs.size(); ++i) {
            tok.vocab_.emplace(vocab_strs[i], static_cast<int64_t>(i));
        }

        const auto merges_left = unpack_strings(8, 9, 10);
        const auto merges_right = unpack_strings(11, 12, 13);
        if (merges_left.size() != merges_right.size()) {
            throw std::runtime_error("BPETokenizer merges left/right count mismatch");
        }
        tok.merges_.reserve(merges_left.size());
        for (size_t i = 0; i < merges_left.size(); ++i) {
            tok.merges_.emplace(std::make_pair(merges_left[i], merges_right[i]), static_cast<int32_t>(i));
        }

        if (bpe_port_consts.count(14) && bpe_port_consts.count(15) && bpe_port_consts.count(16) &&
            bpe_port_consts.count(17)) {
            const auto added_strs = unpack_strings(14, 15, 16);
            const auto added_ids = get_i32_vec(17);
            for (size_t i = 0; i < std::min(added_strs.size(), added_ids.size()); ++i) {
                tok.added_tokens_.emplace_back(added_strs[i], static_cast<int64_t>(added_ids[i]));
            }
        }
        return tok;
    }

    static std::unordered_map<uint32_t, uint8_t> build_gpt2_unicode_to_byte() {
        std::array<bool, 256> direct{};
        std::vector<int> bs;
        auto add_range = [&](int lo, int hi) {
            for (int b = lo; b <= hi; ++b) {
                direct[static_cast<size_t>(b)] = true;
                bs.push_back(b);
            }
        };
        add_range(33, 126);
        add_range(161, 172);
        add_range(174, 255);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (!direct[static_cast<size_t>(b)]) {
                bs.push_back(b);
                cs.push_back(256 + n);
                ++n;
            }
        }
        std::unordered_map<uint32_t, uint8_t> inv;
        for (size_t i = 0; i < bs.size(); ++i) {
            inv[static_cast<uint32_t>(cs[i])] = static_cast<uint8_t>(bs[i]);
        }
        return inv;
    }

    static std::string gpt2_token_to_raw_bytes(const std::string& token,
                                               const std::unordered_map<uint32_t, uint8_t>& u2b) {
        std::string raw;
        for (const auto& span : decode_utf8(token)) {
            auto it = u2b.find(span.cp);
            if (it == u2b.end()) {
                throw std::runtime_error("Unexpected codepoint in GPT-2 byte-level vocab token");
            }
            raw.push_back(static_cast<char>(it->second));
        }
        return raw;
    }

    static StandaloneQwenBpeTokenizer from_hf_tokenizer_json(const std::filesystem::path& json_path) {
        std::ifstream in(json_path);
        if (!in) {
            throw std::runtime_error("Failed to open tokenizer.json: " + json_path.string());
        }
        nlohmann::json j;
        in >> j;

        const auto u2b = build_gpt2_unicode_to_byte();
        StandaloneQwenBpeTokenizer tok;

        const auto& vocab_obj = j.at("model").at("vocab");
        tok.vocab_.reserve(vocab_obj.size());
        for (auto it = vocab_obj.begin(); it != vocab_obj.end(); ++it) {
            tok.vocab_.emplace(gpt2_token_to_raw_bytes(it.key(), u2b), it.value().get<int64_t>());
        }

        const auto& merges_arr = j.at("model").at("merges");
        tok.merges_.reserve(merges_arr.size());
        int32_t rank = 0;
        for (const auto& entry : merges_arr) {
            std::string left_s;
            std::string right_s;
            if (entry.is_array() && entry.size() == 2) {
                left_s = entry[0].get<std::string>();
                right_s = entry[1].get<std::string>();
            } else if (entry.is_string()) {
                const std::string s = entry.get<std::string>();
                const size_t sp = s.find(' ');
                if (sp == std::string::npos) {
                    continue;
                }
                left_s = s.substr(0, sp);
                right_s = s.substr(sp + 1);
            }
            tok.merges_.emplace(
                std::make_pair(gpt2_token_to_raw_bytes(left_s, u2b), gpt2_token_to_raw_bytes(right_s, u2b)), rank++);
        }

        if (j.contains("added_tokens") && j.at("added_tokens").is_array()) {
            for (const auto& item : j.at("added_tokens")) {
                if (item.contains("content") && item.contains("id")) {
                    tok.added_tokens_.emplace_back(item.at("content").get<std::string>(), item.at("id").get<int64_t>());
                }
            }
        }
        return tok;
    }
};

}  // namespace minimax_h3_sample
