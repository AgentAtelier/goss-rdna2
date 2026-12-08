// SPDX-License-Identifier: MIT

#pragma once

// =============================================================================
// goss_reasoning.hpp — Goss v1.1 thinking vocabulary (HIP-free)
//
// Three pieces, all pure C++ so `make check` can exercise them with zero GPU:
//
//   1. GossReasoningEffort + the verbatim chat_template.jinja instruction
//      strings (xhigh / low). `high` is accepted as an alias of `xhigh`
//      because the reference template only defines xhigh / medium / low;
//      `none` is Goss' spelling of chat_template_kwargs.enable_thinking=false.
//   2. GossReasoningSplitter — the incremental reasoning_content / content
//      state machine used by the SSE stream and the non-streaming path.
//   3. GossThinkingBudget — the deterministic thinking-budget bookkeeping that
//      run_generation() uses to cap a speculative step at the exact boundary.
//
// Nothing here includes HIP, the tokenizer, or the engine.
// =============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace goss {

// -----------------------------------------------------------------------------
// Reasoning effort + verbatim HF instruction text
// -----------------------------------------------------------------------------

enum class GossReasoningEffort { Xhigh, High, Medium, Low, None };

// Verbatim strings from DaisyRose-27B-BF16/chat_template.jinja. They are
// injected into the first system turn; every byte (including the em dash free
// ASCII punctuation and the trailing period) matters for template parity.
inline constexpr char kGossXhighInstruction[] =
    "Reasoning effort is set to xhigh. Please think carefully through the task, "
    "validate key assumptions, consider plausible alternatives, and prioritize "
    "correctness, consistency, and clarity in the final answer.";

inline constexpr char kGossLowInstruction[] =
    "Reasoning effort is set to low. Keep your thinking brief and focused, "
    "moving directly to the conclusion without unnecessary elaboration.";

// Write-escaped so no tooling that rewrites angle-bracket tags can corrupt the
// delimiters: the open tag is \x3C + "think" + \x3E (U+003C/U+003E).
inline constexpr char kGossThinkOpenTag[]  = "\x3Cthink\x3E";
inline constexpr char kGossThinkCloseTag[] = "\x3C/think\x3E";

// `enable_thinking: false` generation prompt (and empty historical turn):
// an empty thinking block directly after the assistant delimiter.
inline constexpr char kGossEmptyThinkBlock[] =
    "\x3Cthink\x3E" "\n\n" "\x3C/think\x3E" "\n\n";

// Injected when thinking_budget is hit: closes the reasoning block and opens
// the answer with the same whitespace HF's template uses.
inline constexpr char kGossThinkCloseInjection[] =
    "\n" "\x3C/think\x3E" "\n\n";

inline const char * goss_reasoning_effort_name(GossReasoningEffort e) noexcept {
    switch (e) {
        case GossReasoningEffort::Xhigh:  return "xhigh";
        case GossReasoningEffort::High:   return "high";
        case GossReasoningEffort::Medium: return "medium";
        case GossReasoningEffort::Low:    return "low";
        case GossReasoningEffort::None:   return "none";
    }
    return "xhigh";
}

inline bool goss_parse_reasoning_effort(std::string_view s, GossReasoningEffort & out) noexcept {
    if (s == "xhigh")  { out = GossReasoningEffort::Xhigh;  return true; }
    if (s == "high")   { out = GossReasoningEffort::High;   return true; }
    if (s == "medium") { out = GossReasoningEffort::Medium; return true; }
    if (s == "low")    { out = GossReasoningEffort::Low;    return true; }
    if (s == "none")   { out = GossReasoningEffort::None;   return true; }
    return false;
}

inline bool goss_reasoning_enabled(GossReasoningEffort e) noexcept {
    return e != GossReasoningEffort::None;
}

/// System-turn instruction text for `effort`, or "" when the template injects
/// nothing (medium) or thinking is disabled (none). `high` maps to the xhigh
/// instruction: chat_template.jinja has no separate `high` wording.
inline const char * goss_reasoning_instruction(GossReasoningEffort e) noexcept {
    switch (e) {
        case GossReasoningEffort::Xhigh:
        case GossReasoningEffort::High:   return kGossXhighInstruction;
        case GossReasoningEffort::Low:    return kGossLowInstruction;
        case GossReasoningEffort::Medium:
        case GossReasoningEffort::None:   return "";
    }
    return "";
}

// -----------------------------------------------------------------------------
// GossReasoningSplitter
//
// Input: UTF-8 text already made scalar-complete by GossUtf8StreamDecoder
// (tokens are pushed one at a time, so delimiters can straddle pushes).
//
// Output: at most one reasoning piece and one content piece per push, in
// stream order. Delimiter tags themselves are never emitted.
//
//   * Undecided -> optionally consumes a leading `, otherwise assumes the
//     model started reasoning directly (DaisyRose does both depending on the
//     prompt), then behaves as Reasoning.
//   * Reasoning -> reasoning_content until `, which is swallowed.
//   * Answer    -> content. Whitespace (and a repeated close tag) immediately
//     after the delimiter is stripped so `content` never opens with the
//     template's `\n\n` padding.
//
// Truncation before ` leaves every byte in reasoning_content and content
// empty — never silently mislabelled as a final answer.
// -----------------------------------------------------------------------------

class GossReasoningSplitter {
public:
    struct Pieces {
        std::string reasoning;
        std::string content;
        bool empty() const noexcept { return reasoning.empty() && content.empty(); }
    };

    /// `reasoning_expected` is true unless enable_thinking=false / effort none,
    /// where the prompt already contains the empty thinking block.
    void reset(bool reasoning_expected) {
        phase_ = reasoning_expected ? Phase::Undecided : Phase::Answer;
        // With the block prefilled the answer follows the delimiter, so the
        // same leading-whitespace rule applies.
        strip_leading_ws_ = !reasoning_expected;
        pending_.clear();
    }

    Pieces push(const std::string & text) {
        Pieces out;
        if (!text.empty()) pending_ += text;
        drain(false, out);
        return out;
    }

    /// End of stream: emit whatever is still buffered. Text without a close tag
    /// is reasoning (truncated chain of thought), not an answer.
    Pieces flush() {
        Pieces out;
        drain(true, out);
        return out;
    }

    /// Close the reasoning phase now, returning any held-back text. Used when
    /// the server injects the close delimiter itself: the caller delivers the
    /// returned reasoning first so ordering is preserved, then pushes the
    /// injected delimiter (which is stripped as a repeated close tag).
    Pieces force_close() {
        Pieces out;
        if (phase_ == Phase::Answer) {
            // Already answering; nothing to flush.
            return out;
        }
        const std::string close = kGossThinkCloseTag;
        const size_t hold = delimiter_holdback(pending_, close);
        if (pending_.size() > hold) out.reasoning = pending_.substr(0, pending_.size() - hold);
        pending_.clear();
        phase_ = Phase::Answer;
        strip_leading_ws_ = true;
        return out;
    }

    bool in_reasoning() const noexcept { return phase_ != Phase::Answer; }
    bool closed() const noexcept { return phase_ == Phase::Answer; }

private:
    enum class Phase { Undecided, Reasoning, Answer };

    /// Longest suffix of `s` that is a proper prefix of `tag` (never the whole
    /// tag: a complete tag is matched by find(), not held back).
    static size_t delimiter_holdback(const std::string & s, const std::string & tag) noexcept {
        const size_t lim = std::min(s.size(), tag.size() - 1);
        for (size_t k = lim; k > 0; --k) {
            if (s.compare(s.size() - k, k, tag, 0, k) == 0) return k;
        }
        return 0;
    }

    void drain(bool final, Pieces & out) {
        for (;;) {
            if (phase_ == Phase::Undecided) {
                const std::string open = kGossThinkOpenTag;
                const size_t n = std::min(pending_.size(), open.size());
                if (n > 0 && pending_.compare(0, n, open, 0, n) == 0) {
                    if (pending_.size() < open.size() && !final) return;  // wait for the tag
                    if (pending_.size() >= open.size()) {
                        pending_.erase(0, open.size());
                    }
                }
                phase_ = Phase::Reasoning;
                continue;
            }

            if (phase_ == Phase::Reasoning) {
                const std::string close = kGossThinkCloseTag;
                const size_t pos = pending_.find(close);
                if (pos != std::string::npos) {
                    out.reasoning += pending_.substr(0, pos);
                    pending_.erase(0, pos + close.size());
                    phase_ = Phase::Answer;
                    strip_leading_ws_ = true;
                    continue;
                }
                if (final) {
                    out.reasoning += pending_;
                    pending_.clear();
                    return;
                }
                const size_t hold = delimiter_holdback(pending_, close);
                const size_t emit = pending_.size() - hold;
                if (emit > 0) {
                    out.reasoning += pending_.substr(0, emit);
                    pending_.erase(0, emit);
                }
                return;
            }

            // Phase::Answer
            if (strip_leading_ws_) {
                // Drop the template padding and an optional repeated close tag,
                // in either order: an injected delimiter is "\n" + close + "\n\n".
                bool waiting = false;
                for (;;) {
                    size_t i = 0;
                    while (i < pending_.size()) {
                        const char c = pending_[i];
                        if (c != '\n' && c != '\r' && c != ' ' && c != '\t') break;
                        ++i;
                    }
                    if (i > 0) pending_.erase(0, i);
                    if (pending_.empty()) {
                        waiting = !final;
                        break;
                    }
                    const std::string close = kGossThinkCloseTag;
                    const size_t n = std::min(pending_.size(), close.size());
                    if (n == 0 || pending_.compare(0, n, close, 0, n) != 0) break;
                    if (pending_.size() < close.size()) {
                        waiting = !final;  // partial delimiter: wait for the rest
                        break;
                    }
                    pending_.erase(0, close.size());
                }
                if (waiting) return;
                if (pending_.empty()) return;
                strip_leading_ws_ = false;
                continue;
            }

            out.content += pending_;
            pending_.clear();
            return;
        }
    }

    Phase       phase_ = Phase::Undecided;
    bool        strip_leading_ws_ = false;
    std::string pending_;
};

// -----------------------------------------------------------------------------
// GossThinkingBudget
//
// Deterministic bookkeeping for the `thinking_budget` / `max_thinking_tokens`
// contract. `run_generation()` owns one of these and updates it from the token
// stream; the unit tests drive the same type directly.
//
//   budget == 0  -> unlimited (never exhausted, in_thinking is ignored)
//   hit          -> latched once the close sequence has been injected
// -----------------------------------------------------------------------------

struct GossThinkingBudget {
    int    budget      = 0;      // max reasoning tokens, 0 = unlimited
    size_t spent       = 0;      // reasoning tokens delivered so far
    bool   in_thinking = true;   // false once ` has been emitted/injected
    bool   hit         = false;  // close sequence injected

    bool active() const noexcept { return budget > 0 && in_thinking; }

    bool exhausted() const noexcept {
        return active() && spent >= static_cast<size_t>(budget);
    }

    /// How many of the next `step_tokens` may still be reasoning tokens.
    /// Returns step_tokens unchanged when the budget does not apply.
    int room(int step_tokens) const noexcept {
        if (step_tokens <= 0) return 0;
        if (!active()) return step_tokens;
        const long long left = static_cast<long long>(budget) - static_cast<long long>(spent);
        if (left <= 0) return 0;
        return (left < static_cast<long long>(step_tokens))
            ? static_cast<int>(left)
            : step_tokens;
    }
};

} // namespace goss
