#pragma once

#include "goss_reasoning.hpp"
#include "goss_tools.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct pcre2_real_code_8;

namespace goss {

struct GossChatMessage {
    std::string role;
    std::string content;
    // Assistant reasoning_content, rendered as a thinking block in the prompt
    // (P1 M5) exactly where chat_template.jinja puts it. Empty when the client
    // did not send it; never trimmed, so a re-sent turn renders identically.
    std::string reasoning;
    // Assistant tool_calls history (OpenAI format), rendered as Qwen3.5
    // <tool_call><function=...> XML blocks matching chat_template.jinja.
    std::vector<GossToolCall> tool_calls;
};

// `reasoning_effort` and `tools` for one render. Applied exactly the way
// DaisyRose-27B-BF16/chat_template.jinja applies them: the xhigh/low
// instruction text and `# Tools` block are rendered into the first system turn
// (synthesised when the request has no system message), medium injects nothing,
// and none pre-fills the closed thinking block. See format_chatml().
struct GossChatTemplateOptions {
    bool                add_generation_prompt = true;
    GossReasoningEffort reasoning_effort      = GossReasoningEffort::Xhigh;
    GossToolsParams     tools;
};

class GossTokenizer {
public:
    GossTokenizer() = default;
    ~GossTokenizer();

    GossTokenizer(const GossTokenizer &) = delete;
    GossTokenizer & operator=(const GossTokenizer &) = delete;

    GossTokenizer(GossTokenizer && other) noexcept;
    GossTokenizer & operator=(GossTokenizer && other) noexcept;

    /// Read token_remap[vocab_size] directly from a .goss (or legacy .sf1) file header without loading GPU weights.
    static std::vector<uint32_t> read_goss_remap(const std::string & model_path);

    /// Load HuggingFace tokenizer.json and map through .goss token_remap (P1G-EU vocab).
    void load(const std::string & tokenizer_json_path, const std::vector<uint32_t> & token_remap);

    /// Encode UTF-8 text (including added/special tokens) into P1G-EU token IDs.
    std::vector<int32_t> encode(const std::string & text) const;

    /// Decode P1G-EU token IDs into UTF-8 text.
    std::string decode(const std::vector<int32_t> & ids, bool skip_special = false) const;

    /// Format ChatML prompt for Qwen3.5 without trimming message contents
    /// (preserves prefix cache), applying `opts.reasoning_effort` exactly as the
    /// HF chat_template.jinja does for the system turn and generation prompt.
    std::string format_chatml(const std::vector<GossChatMessage> & messages,
                              const GossChatTemplateOptions & opts) const;

    /// v1.0-compatible overload: disable_thinking=true is effort `none`, and
    /// thinking enabled defaults to `xhigh` like the HF template.
    std::string format_chatml(const std::vector<GossChatMessage> & messages,
                              bool add_generation_prompt = true,
                              bool disable_thinking = false) const {
        GossChatTemplateOptions opts;
        opts.add_generation_prompt = add_generation_prompt;
        opts.reasoning_effort = disable_thinking ? GossReasoningEffort::None
                                                 : GossReasoningEffort::Xhigh;
        return format_chatml(messages, opts);
    }

    /// Raw UTF-8 / byte payload for a P1G-EU token ID (empty string if out of range).
    const std::string & token_bytes(int32_t id) const noexcept;

    bool is_special_token(int32_t id) const noexcept;
    bool is_added_token(int32_t id) const noexcept;

    /// Look up P1G-EU ID by exact token string (returns -1 if absent).
    int32_t token_to_id(const std::string & content) const noexcept;

    const std::vector<int32_t> & eos_token_ids() const noexcept { return eos_token_ids_; }
    uint32_t vocab_size() const noexcept { return static_cast<uint32_t>(id_to_bytes_.size()); }

private:
    struct MergeEntry {
        int32_t rank = 0;
        int32_t merged_id = -1;
    };

    void release() noexcept;
    void encode_span(const char * data, size_t len, std::vector<int32_t> & out) const;
    void bpe_encode_piece(const uint8_t * bytes, size_t len, std::vector<int32_t> & out) const;

    static inline uint64_t pair_key(int32_t a, int32_t b) noexcept {
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(b));
    }

    std::vector<std::string> id_to_bytes_;
    std::vector<uint8_t>     is_added_;
    std::vector<uint8_t>     is_special_;
    int32_t                  byte_to_p1g_[256]{};

    std::unordered_map<std::string, int32_t> token_to_p1g_;
    std::unordered_map<uint64_t, MergeEntry> bpe_merges_;

    struct AddedCandidate {
        std::string content;
        int32_t     id = -1;
    };
    std::vector<AddedCandidate> added_by_first_byte_[256];
    std::vector<int32_t>        eos_token_ids_;

    pcre2_real_code_8 * re_ = nullptr;
    bool                jit_enabled_ = false;
};

/// Incremental UTF-8 decoder that buffers incomplete multi-byte sequences across streamed tokens.
class GossUtf8StreamDecoder {
public:
    std::string push_token(const GossTokenizer & tok, int32_t id, bool skip_special = false);
    std::string push_bytes(const std::string & bytes);
    std::string flush();
    void reset() noexcept { pending_.clear(); }

private:
    std::string pending_;
};

} // namespace goss
