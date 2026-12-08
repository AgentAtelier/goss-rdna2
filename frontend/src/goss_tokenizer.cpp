#include "goss_tokenizer.hpp"
#include "goss_format.h"

#include <nlohmann/json.hpp>

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace goss {
namespace {

constexpr const char * kDefaultQwenRegex =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

std::string encode_utf8_cp(uint32_t cp) {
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

bool decode_next_cp(const std::string & s, size_t & pos, uint32_t & cp) noexcept {
    if (pos >= s.size()) return false;
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        cp = b0;
        pos += 1;
        return true;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
        cp = (uint32_t(b0 & 0x1Fu) << 6) | uint32_t(static_cast<uint8_t>(s[pos + 1]) & 0x3Fu);
        pos += 2;
        return true;
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
        cp = (uint32_t(b0 & 0x0Fu) << 12) |
             (uint32_t(static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 6) |
             uint32_t(static_cast<uint8_t>(s[pos + 2]) & 0x3Fu);
        pos += 3;
        return true;
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
        cp = (uint32_t(b0 & 0x07u) << 18) |
             (uint32_t(static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 12) |
             (uint32_t(static_cast<uint8_t>(s[pos + 2]) & 0x3Fu) << 6) |
             uint32_t(static_cast<uint8_t>(s[pos + 3]) & 0x3Fu);
        pos += 4;
        return true;
    }
    cp = b0;
    pos += 1;
    return true;
}

void build_gpt2_byte_maps(std::array<std::string, 256> & b2u,
                          std::unordered_map<uint32_t, uint8_t> & u2b) {
    bool is_direct[256]{};
    for (int b = '!'; b <= '~'; ++b) is_direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) is_direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) is_direct[b] = true;

    u2b.clear();
    u2b.reserve(256);
    uint32_t extra = 0;
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : (256u + extra++);
        b2u[b] = encode_utf8_cp(cp);
        u2b[cp] = static_cast<uint8_t>(b);
    }
}

std::string decode_gpt2_bpe_token(const std::string & tok,
                                  const std::unordered_map<uint32_t, uint8_t> & u2b) {
    std::string out;
    out.reserve(tok.size());
    size_t pos = 0;
    uint32_t cp = 0;
    while (decode_next_cp(tok, pos, cp)) {
        auto it = u2b.find(cp);
        if (it != u2b.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out += encode_utf8_cp(cp);
        }
    }
    return out;
}

const std::string & empty_string() noexcept {
    static const std::string kEmpty;
    return kEmpty;
}

size_t utf8_char_len(const char * s, size_t len, size_t pos) noexcept {
    if (pos >= len) return 0;
    const uint8_t b = static_cast<uint8_t>(s[pos]);
    if (b < 0x80u) return 1;
    size_t n = 1;
    if ((b & 0xE0u) == 0xC0u) n = 2;
    else if ((b & 0xF0u) == 0xE0u) n = 3;
    else if ((b & 0xF8u) == 0xF0u) n = 4;
    return std::min(n, len - pos);
}

} // namespace

GossTokenizer::~GossTokenizer() {
    release();
}

GossTokenizer::GossTokenizer(GossTokenizer && other) noexcept {
    *this = std::move(other);
}

GossTokenizer & GossTokenizer::operator=(GossTokenizer && other) noexcept {
    if (this != &other) {
        release();
        id_to_bytes_   = std::move(other.id_to_bytes_);
        is_added_      = std::move(other.is_added_);
        is_special_    = std::move(other.is_special_);
        std::memcpy(byte_to_p1g_, other.byte_to_p1g_, sizeof(byte_to_p1g_));
        token_to_p1g_  = std::move(other.token_to_p1g_);
        bpe_merges_    = std::move(other.bpe_merges_);
        for (int i = 0; i < 256; ++i) {
            added_by_first_byte_[i] = std::move(other.added_by_first_byte_[i]);
        }
        eos_token_ids_ = std::move(other.eos_token_ids_);
        re_            = other.re_;
        jit_enabled_   = other.jit_enabled_;
        other.re_          = nullptr;
        other.jit_enabled_ = false;
    }
    return *this;
}

void GossTokenizer::release() noexcept {
    if (re_ != nullptr) {
        pcre2_code_free(re_);
        re_ = nullptr;
    }
    jit_enabled_ = false;
}

std::vector<uint32_t> GossTokenizer::read_goss_remap(const std::string & model_path) {
    std::ifstream ifs(model_path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Failed to open model file: " + model_path);
    }
    GossHeader hdr{};
    ifs.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (!ifs || !is_valid_magic(hdr.magic)) {
        throw std::runtime_error("Invalid .goss/.sf1 header in: " + model_path);
    }
    if (hdr.vocab_size == 0) {
        throw std::runtime_error("Invalid vocab_size=0 in: " + model_path);
    }
    std::vector<uint32_t> remap(hdr.vocab_size);
    ifs.seekg(static_cast<std::streamoff>(hdr.remap_offset), std::ios::beg);
    ifs.read(reinterpret_cast<char *>(remap.data()), static_cast<std::streamsize>(hdr.vocab_size * sizeof(uint32_t)));
    if (!ifs) {
        throw std::runtime_error("Failed to read token_remap from: " + model_path);
    }
    return remap;
}

void GossTokenizer::load(const std::string & tokenizer_json_path,
                         const std::vector<uint32_t> & token_remap) {
    release();

    std::ifstream ifs(tokenizer_json_path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Failed to open tokenizer.json: " + tokenizer_json_path);
    }
    nlohmann::json tj = nlohmann::json::parse(ifs, nullptr, false);
    if (tj.is_discarded() || !tj.is_object()) {
        throw std::runtime_error("Invalid JSON in tokenizer.json: " + tokenizer_json_path);
    }
    if (!tj.contains("model") || !tj["model"].contains("vocab") || !tj["model"].contains("merges")) {
        throw std::runtime_error("Missing model.vocab or model.merges in tokenizer.json");
    }

    const size_t vocab_size = token_remap.size();
    if (vocab_size == 0) {
        throw std::runtime_error("Empty token_remap passed to GossTokenizer::load");
    }

    std::unordered_map<uint32_t, int32_t> orig_to_p1g;
    orig_to_p1g.reserve(vocab_size * 2);
    for (size_t p1g = 0; p1g < vocab_size; ++p1g) {
        orig_to_p1g.emplace(token_remap[p1g], static_cast<int32_t>(p1g));
    }

    std::array<std::string, 256> b2u;
    std::unordered_map<uint32_t, uint8_t> u2b;
    build_gpt2_byte_maps(b2u, u2b);

    id_to_bytes_.assign(vocab_size, std::string{});
    is_added_.assign(vocab_size, 0);
    is_special_.assign(vocab_size, 0);
    token_to_p1g_.clear();
    token_to_p1g_.reserve(vocab_size);
    bpe_merges_.clear();
    eos_token_ids_.clear();
    for (int i = 0; i < 256; ++i) {
        added_by_first_byte_[i].clear();
        byte_to_p1g_[i] = -1;
    }

    // Build full orig_vocab map (model.vocab + added_tokens) matching goss_tok.py
    std::unordered_map<std::string, uint32_t> orig_vocab;
    const auto & j_vocab = tj["model"]["vocab"];
    orig_vocab.reserve(j_vocab.size() + 64);
    for (auto it = j_vocab.begin(); it != j_vocab.end(); ++it) {
        orig_vocab.emplace(it.key(), it.value().get<uint32_t>());
    }

    if (tj.contains("added_tokens") && tj["added_tokens"].is_array()) {
        for (const auto & at : tj["added_tokens"]) {
            const std::string content = at.value("content", "");
            const uint32_t orig_id = at.at("id").get<uint32_t>();
            const bool special = at.value("special", false);
            orig_vocab[content] = orig_id;

            auto pit = orig_to_p1g.find(orig_id);
            if (pit != orig_to_p1g.end() && !content.empty()) {
                const int32_t p1g = pit->second;
                id_to_bytes_[p1g] = content;
                is_added_[p1g] = 1;
                is_special_[p1g] = special ? 1 : 0;
                token_to_p1g_[content] = p1g;
                added_by_first_byte_[static_cast<uint8_t>(content[0])].push_back({content, p1g});
            }
        }
    }

    for (int i = 0; i < 256; ++i) {
        auto & vec = added_by_first_byte_[i];
        std::sort(vec.begin(), vec.end(), [](const AddedCandidate & a, const AddedCandidate & b) {
            return a.content.size() > b.content.size();
        });
    }

    // Populate decode bytes for all non-added tokens present in P1G-EU
    for (auto it = j_vocab.begin(); it != j_vocab.end(); ++it) {
        const uint32_t orig_id = it.value().get<uint32_t>();
        auto pit = orig_to_p1g.find(orig_id);
        if (pit == orig_to_p1g.end()) continue;
        const int32_t p1g = pit->second;
        if (!is_added_[p1g]) {
            id_to_bytes_[p1g] = decode_gpt2_bpe_token(it.key(), u2b);
            token_to_p1g_.emplace(it.key(), p1g);
        }
    }

    // Verify all 256 byte-fallback tokens exist in P1G-EU
    for (int b = 0; b < 256; ++b) {
        auto oit = orig_vocab.find(b2u[b]);
        if (oit == orig_vocab.end()) {
            throw std::runtime_error("Missing byte-level token in tokenizer.json");
        }
        auto pit = orig_to_p1g.find(oit->second);
        if (pit == orig_to_p1g.end()) {
            throw std::runtime_error("Missing byte-level token in model token_remap");
        }
        byte_to_p1g_[b] = pit->second;
    }

    // Populate BPE merges where left, right, and merged tokens all survive in P1G-EU
    const auto & j_merges = tj["model"]["merges"];
    bpe_merges_.reserve(j_merges.size());
    int32_t rank = 0;
    for (const auto & m : j_merges) {
        std::string left, right;
        if (m.is_string()) {
            const std::string ms = m.get<std::string>();
            const size_t sp = ms.find(' ');
            if (sp == std::string::npos) {
                ++rank;
                continue;
            }
            left = ms.substr(0, sp);
            right = ms.substr(sp + 1);
        } else if (m.is_array() && m.size() >= 2) {
            left = m[0].get<std::string>();
            right = m[1].get<std::string>();
        } else {
            ++rank;
            continue;
        }

        auto ol = orig_vocab.find(left);
        auto ori = orig_vocab.find(right);
        auto om = orig_vocab.find(left + right);
        if (ol != orig_vocab.end() && ori != orig_vocab.end() && om != orig_vocab.end()) {
            auto pl = orig_to_p1g.find(ol->second);
            auto pr = orig_to_p1g.find(ori->second);
            auto pm = orig_to_p1g.find(om->second);
            if (pl != orig_to_p1g.end() && pr != orig_to_p1g.end() && pm != orig_to_p1g.end()) {
                bpe_merges_.emplace(pair_key(pl->second, pr->second), MergeEntry{rank, pm->second});
            }
        }
        ++rank;
    }

    // Populate EOS token IDs dynamically (<|im_end|>, <|endoftext|>)
    for (const char * eos_name : {"<|im_end|>", "<|endoftext|>"}) {
        const int32_t eid = token_to_id(eos_name);
        if (eid >= 0) {
            eos_token_ids_.push_back(eid);
        }
    }

    // Extract pre-tokenizer regex pattern from tokenizer.json
    std::string pattern = kDefaultQwenRegex;
    if (tj.contains("pre_tokenizer") && tj["pre_tokenizer"].is_object()) {
        const auto & pt = tj["pre_tokenizer"];
        if (pt.value("type", "") == "Sequence" && pt.contains("pretokenizers") && pt["pretokenizers"].is_array()) {
            for (const auto & sub : pt["pretokenizers"]) {
                if (sub.value("type", "") == "Split" && sub.contains("pattern") &&
                    sub["pattern"].contains("Regex")) {
                    pattern = sub["pattern"]["Regex"].get<std::string>();
                    break;
                }
            }
        } else if (pt.value("type", "") == "Split" && pt.contains("pattern") && pt["pattern"].contains("Regex")) {
            pattern = pt["pattern"]["Regex"].get<std::string>();
        }
    }

    int errcode = 0;
    PCRE2_SIZE erroffset = 0;
    re_ = pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pattern.data()),
                        pattern.size(),
                        PCRE2_UTF | PCRE2_UCP,
                        &errcode,
                        &erroffset,
                        nullptr);
    if (re_ == nullptr) {
        PCRE2_UCHAR buf[256]{};
        pcre2_get_error_message(errcode, buf, sizeof(buf));
        throw std::runtime_error(std::string("PCRE2 compile failed: ") + reinterpret_cast<const char *>(buf));
    }
    jit_enabled_ = (pcre2_jit_compile(re_, PCRE2_JIT_COMPLETE) == 0);
}

void GossTokenizer::bpe_encode_piece(const uint8_t * bytes, size_t len, std::vector<int32_t> & out) const {
    if (len == 0) return;
    if (len == 1) {
        out.push_back(byte_to_p1g_[bytes[0]]);
        return;
    }

    std::vector<int32_t> word(len);
    for (size_t i = 0; i < len; ++i) {
        word[i] = byte_to_p1g_[bytes[i]];
    }

    std::vector<int32_t> next_word;
    next_word.reserve(len);

    while (word.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        int32_t best_a = -1;
        int32_t best_b = -1;
        int32_t best_merged = -1;

        for (size_t i = 0; i + 1 < word.size(); ++i) {
            auto it = bpe_merges_.find(pair_key(word[i], word[i + 1]));
            if (it != bpe_merges_.end() && it->second.rank < best_rank) {
                best_rank = it->second.rank;
                best_a = word[i];
                best_b = word[i + 1];
                best_merged = it->second.merged_id;
            }
        }
        if (best_merged < 0) break;

        next_word.clear();
        for (size_t i = 0; i < word.size();) {
            if (i + 1 < word.size() && word[i] == best_a && word[i + 1] == best_b) {
                next_word.push_back(best_merged);
                i += 2;
            } else {
                next_word.push_back(word[i]);
                ++i;
            }
        }
        word.swap(next_word);
    }

    out.insert(out.end(), word.begin(), word.end());
}

void GossTokenizer::encode_span(const char * data, size_t len, std::vector<int32_t> & out) const {
    if (len == 0) return;
    pcre2_match_data * md = pcre2_match_data_create_from_pattern(re_, nullptr);
    if (md == nullptr) {
        throw std::runtime_error("pcre2_match_data_create_from_pattern failed");
    }

    const PCRE2_SPTR subj = reinterpret_cast<PCRE2_SPTR>(data);
    size_t offset = 0;
    while (offset < len) {
        const int rc = jit_enabled_
            ? pcre2_jit_match(re_, subj, len, offset, 0, md, nullptr)
            : pcre2_match(re_, subj, len, offset, 0, md, nullptr);
        if (rc == PCRE2_ERROR_NOMATCH) {
            bpe_encode_piece(reinterpret_cast<const uint8_t *>(data + offset), len - offset, out);
            break;
        }
        if (rc < 0) {
            pcre2_match_data_free(md);
            throw std::runtime_error("pcre2_match failed with error " + std::to_string(rc));
        }

        const PCRE2_SIZE * ovec = pcre2_get_ovector_pointer(md);
        const size_t m_start = static_cast<size_t>(ovec[0]);
        const size_t m_end   = static_cast<size_t>(ovec[1]);

        if (m_start > offset) {
            bpe_encode_piece(reinterpret_cast<const uint8_t *>(data + offset), m_start - offset, out);
        }
        if (m_end > m_start) {
            bpe_encode_piece(reinterpret_cast<const uint8_t *>(data + m_start), m_end - m_start, out);
            offset = m_end;
        } else {
            const size_t step = utf8_char_len(data, len, offset);
            bpe_encode_piece(reinterpret_cast<const uint8_t *>(data + offset), step, out);
            offset += step;
        }
    }

    pcre2_match_data_free(md);
}

std::vector<int32_t> GossTokenizer::encode(const std::string & text) const {
    std::vector<int32_t> out;
    if (text.empty()) return out;
    out.reserve(text.size() / 3 + 4);

    size_t pos = 0;
    size_t span_start = 0;
    const size_t n = text.size();

    while (pos < n) {
        const auto & cands = added_by_first_byte_[static_cast<uint8_t>(text[pos])];
        int32_t matched_id = -1;
        size_t matched_len = 0;

        for (const auto & cand : cands) {
            if (pos + cand.content.size() <= n &&
                std::memcmp(text.data() + pos, cand.content.data(), cand.content.size()) == 0) {
                matched_id = cand.id;
                matched_len = cand.content.size();
                break; // sorted by descending length
            }
        }

        if (matched_id >= 0) {
            if (pos > span_start) {
                encode_span(text.data() + span_start, pos - span_start, out);
            }
            out.push_back(matched_id);
            pos += matched_len;
            span_start = pos;
        } else {
            ++pos;
        }
    }

    if (n > span_start) {
        encode_span(text.data() + span_start, n - span_start, out);
    }

    return out;
}

std::string GossTokenizer::decode(const std::vector<int32_t> & ids, bool skip_special) const {
    GossUtf8StreamDecoder dec;
    std::string out;
    out.reserve(ids.size() * 4);
    for (int32_t id : ids) {
        out += dec.push_token(*this, id, skip_special);
    }
    out += dec.flush();
    return out;
}

std::string GossTokenizer::format_chatml(const std::vector<GossChatMessage> & messages,
                                         const GossChatTemplateOptions & opts) const {
    // Verbatim parity with DaisyRose-27B-BF16/chat_template.jinja:
    //
    //   {%- if tools %}
    //       system turn = 'system\n' + [reasoning_instructions + '\n\n'] +
    //                     '# Tools...' + ['\n\n' + system_content]
    //   {%- elif messages[0].role == 'system' %}
    //       system turn = 'system\n' + (reasoning_instructions + '\n\n') + content
    //   {%- elif reasoning_instructions %}
    //       synthesised 'system\n' + reasoning_instructions before messages[0]
    //
    // medium injects nothing (byte-identical to the v1.0 bare ChatML prompt);
    // none is the enable_thinking=false form. Consecutive role=="tool" messages
    // are grouped into one `<|im_start|>user\n<tool_response>...` turn.
    const std::string instructions = goss_reasoning_instruction(opts.reasoning_effort);
    const bool disable_thinking = (opts.reasoning_effort == GossReasoningEffort::None);
    const std::vector<GossToolDef> eff_tools = opts.tools.effective_tools();
    const bool has_tools = !eff_tools.empty();

    std::string out;
    size_t start_idx = 0;

    if (has_tools) {
        out += "<|im_start|>system\n";
        if (!instructions.empty()) {
            out += instructions;
            out += "\n\n";
        }
        out += kGossToolsHeader;
        for (const auto & tool : eff_tools) {
            out.push_back('\n');
            out += goss_py_tojson(tool.raw_json);
        }
        out += kGossToolsFooter;
        if (!messages.empty()) {
            const std::string r0 = messages[0].role;
            if (r0 == "system" || r0 == "developer") {
                if (!messages[0].content.empty()) {
                    out += "\n\n";
                    out += messages[0].content;
                }
                start_idx = 1;
            }
        }
        if (opts.tools.choice.mode == GossToolChoiceMode::Required) {
            out += "\n\nYou MUST call at least one of the provided functions.";
        } else if (opts.tools.choice.mode == GossToolChoiceMode::Function) {
            out += "\n\nYou MUST call the function '";
            out += opts.tools.choice.function_name;
            out += "'.";
        }
        out += "<|im_end|>\n";
    }

    for (size_t i = start_idx; i < messages.size(); ++i) {
        const GossChatMessage & msg = messages[i];
        std::string role = msg.role;
        if (role == "developer") role = "system";

        if (!has_tools && role == "system" && i == 0) {
            out += "<|im_start|>system\n";
            if (!instructions.empty()) {
                out += instructions;
                if (!msg.content.empty()) {
                    out += "\n\n";
                    out += msg.content;
                }
            } else {
                // v1.0 form: the system content is rendered verbatim, empty or not.
                out += msg.content;
            }
            out += "<|im_end|>\n";
            continue;
        }
        if (!has_tools && i == 0 && !instructions.empty()) {
            // No system message in the request: synthesise the instruction turn
            // exactly where HF does, before messages[0].
            out += "<|im_start|>system\n";
            out += instructions;
            out += "<|im_end|>\n";
        }

        if (role == "tool") {
            const bool prev_is_tool = (i > start_idx && messages[i - 1].role == "tool");
            const bool next_is_tool = (i + 1 < messages.size() && messages[i + 1].role == "tool");
            if (!prev_is_tool) {
                out += "<|im_start|>user";
            }
            out += "\n";
            out += kGossToolRespOpenTag;
            out.push_back('\n');
            out += msg.content;
            out.push_back('\n');
            out += kGossToolRespCloseTag;
            if (!next_is_tool) {
                out += "<|im_end|>\n";
            }
            continue;
        }

        out += "<|im_start|>";
        out += role;
        out.push_back('\n');
        // A leading think-open tag in content already carries the reasoning
        // block; never wrap it twice. Otherwise reasoning_content becomes it.
        const bool content_has_think = msg.content.rfind(kGossThinkOpenTag, 0) == 0;
        if (role == "assistant" && !msg.reasoning.empty() && !content_has_think) {
            out += kGossThinkOpenTag;
            if (msg.reasoning.front() != '\n') out.push_back('\n');
            out += msg.reasoning;
            if (msg.reasoning.back() != '\n') out.push_back('\n');
            out += kGossThinkCloseTag;
            out += "\n\n";
        } else if (disable_thinking && role == "assistant" && !content_has_think) {
            // HF's preserve_thinking form for an empty historical turn.
            out += kGossEmptyThinkBlock;
        }
        if (role == "assistant" && !msg.tool_calls.empty()) {
            // Match chat_template.jinja (`content|trim` + `\n\n<tool_call>`):
            // streaming tool parsers often leave trailing `\n\n` on content
            // before `<tool_call>`, which would otherwise double to `\n\n\n\n`
            // on multi-turn replay and break prefix-cache reuse.
            const std::string_view trimmed_content = detail::trim_ascii_sv(msg.content);
            out.append(trimmed_content.data(), trimmed_content.size());
            const bool has_non_ws_content = !trimmed_content.empty();
            for (size_t tc_i = 0; tc_i < msg.tool_calls.size(); ++tc_i) {
                const auto & tc = msg.tool_calls[tc_i];
                if (tc_i == 0) {
                    if (has_non_ws_content) out += "\n\n";
                } else {
                    out.push_back('\n');
                }
                out += kGossToolCallOpenTag;
                out += "\n<function=";
                out += tc.name;
                out += ">\n";
                if (!tc.arguments.empty()) {
                    const auto parsed = nlohmann::ordered_json::parse(tc.arguments, nullptr, false);
                    if (!parsed.is_discarded() && parsed.is_object()) {
                        for (auto it = parsed.begin(); it != parsed.end(); ++it) {
                            out += "<parameter=";
                            out += it.key();
                            out += ">\n";
                            if (it.value().is_string()) {
                                out += it.value().get<std::string>();
                            } else {
                                out += goss_py_tojson(nlohmann::json::parse(it.value().dump()));
                            }
                            out += "\n</parameter>\n";
                        }
                    }
                }
                out += "</function>\n";
                out += kGossToolCallCloseTag;
            }
        } else {
            out += msg.content;
        }
        out += "<|im_end|>\n";
    }
    if (opts.add_generation_prompt) {
        out += "<|im_start|>assistant\n";
        // HF appends the think-open tag plus a newline when thinking is enabled;
        // Goss keeps the v1.0 'assistant\n' ending there because DaisyRose emits
        // both tags itself (300/300 live completions) and the 139/181-token
        // parity goldens are defined against that prompt. The no-think empty
        // block is emitted verbatim.
        if (disable_thinking) {
            out += kGossEmptyThinkBlock;
        }
    }
    return out;
}

const std::string & GossTokenizer::token_bytes(int32_t id) const noexcept {
    if (id < 0 || static_cast<size_t>(id) >= id_to_bytes_.size()) {
        return empty_string();
    }
    return id_to_bytes_[static_cast<size_t>(id)];
}

bool GossTokenizer::is_special_token(int32_t id) const noexcept {
    if (id < 0 || static_cast<size_t>(id) >= is_special_.size()) return false;
    return is_special_[static_cast<size_t>(id)] != 0;
}

bool GossTokenizer::is_added_token(int32_t id) const noexcept {
    if (id < 0 || static_cast<size_t>(id) >= is_added_.size()) return false;
    return is_added_[static_cast<size_t>(id)] != 0;
}

int32_t GossTokenizer::token_to_id(const std::string & content) const noexcept {
    auto it = token_to_p1g_.find(content);
    return (it != token_to_p1g_.end()) ? it->second : -1;
}

// -----------------------------------------------------------------------------
// GossUtf8StreamDecoder
// -----------------------------------------------------------------------------

std::string GossUtf8StreamDecoder::push_token(const GossTokenizer & tok, int32_t id, bool skip_special) {
    if (skip_special && tok.is_special_token(id)) {
        return flush();
    }
    if (tok.is_added_token(id) && !pending_.empty()) {
        std::string out = flush();
        out += push_bytes(tok.token_bytes(id));
        return out;
    }
    return push_bytes(tok.token_bytes(id));
}

std::string GossUtf8StreamDecoder::push_bytes(const std::string & bytes) {
    if (bytes.empty() && pending_.empty()) return {};
    pending_ += bytes;

    std::string out;
    size_t i = 0;
    const size_t n = pending_.size();
    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(pending_[i]);
        if (b0 < 0x80u) {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }

        auto is_cont = [](uint8_t b) noexcept -> bool { return (b & 0xC0u) == 0x80u; };

        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1 >= n) break;
            const uint8_t b1 = static_cast<uint8_t>(pending_[i + 1]);
            if (is_cont(b1)) {
                out.append(pending_, i, 2);
                i += 2;
            } else {
                out.append("\xEF\xBF\xBD");
                i += 1;
            }
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 1 >= n) break;
            const uint8_t b1 = static_cast<uint8_t>(pending_[i + 1]);
            const bool b1_ok = is_cont(b1) &&
                               !(b0 == 0xE0u && b1 < 0xA0u) &&
                               !(b0 == 0xEDu && b1 > 0x9Fu);
            if (!b1_ok) {
                out.append("\xEF\xBF\xBD");
                i += 1;
                continue;
            }
            if (i + 2 >= n) break;
            const uint8_t b2 = static_cast<uint8_t>(pending_[i + 2]);
            if (is_cont(b2)) {
                out.append(pending_, i, 3);
                i += 3;
            } else {
                out.append("\xEF\xBF\xBD");
                i += 1;
            }
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 1 >= n) break;
            const uint8_t b1 = static_cast<uint8_t>(pending_[i + 1]);
            const bool b1_ok = is_cont(b1) &&
                               !(b0 == 0xF0u && b1 < 0x90u) &&
                               !(b0 == 0xF4u && b1 > 0x8Fu);
            if (!b1_ok) {
                out.append("\xEF\xBF\xBD");
                i += 1;
                continue;
            }
            if (i + 2 >= n) break;
            const uint8_t b2 = static_cast<uint8_t>(pending_[i + 2]);
            if (!is_cont(b2)) {
                out.append("\xEF\xBF\xBD");
                i += 1;
                continue;
            }
            if (i + 3 >= n) break;
            const uint8_t b3 = static_cast<uint8_t>(pending_[i + 3]);
            if (is_cont(b3)) {
                out.append(pending_, i, 4);
                i += 4;
            } else {
                out.append("\xEF\xBF\xBD");
                i += 1;
            }
        } else {
            out.append("\xEF\xBF\xBD");
            i += 1;
        }
    }

    pending_.erase(0, i);
    return out;
}

std::string GossUtf8StreamDecoder::flush() {
    if (pending_.empty()) return {};
    pending_.clear();
    return "\xEF\xBF\xBD";
}

} // namespace goss
