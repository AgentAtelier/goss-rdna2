// SPDX-License-Identifier: MIT

// Zero-GPU tests for UTF-8 stream decoding and stop-string filtering.
// The decoder is exercised directly; no tokenizer.json or model is needed.

#include "goss_sampler.hpp"
#include "goss_tokenizer.hpp"

#include <cstdio>
#include <string>

namespace {

int failures = 0;
int checks = 0;

void check(bool condition, const std::string & what) {
    ++checks;
    if (!condition) {
        std::fprintf(stderr, "  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

const std::string kReplacement = "\xEF\xBF\xBD";

bool valid_utf8(const std::string & s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char b0 = static_cast<unsigned char>(s[i]);
        size_t n = 0;
        if (b0 < 0x80) n = 1;
        else if (b0 >= 0xC2 && b0 <= 0xDF) n = 2;
        else if (b0 >= 0xE0 && b0 <= 0xEF) n = 3;
        else if (b0 >= 0xF0 && b0 <= 0xF4) n = 4;
        else return false;
        if (i + n > s.size()) return false;
        for (size_t k = 1; k < n; ++k) {
            const unsigned char b = static_cast<unsigned char>(s[i + k]);
            if ((b & 0xC0u) != 0x80u) return false;
        }
        i += n;
    }
    return true;
}

} // namespace

int main() {
    // --- incremental UTF-8 decoding ---
    {
        goss::GossUtf8StreamDecoder dec;
        const std::string euro = "\xE2\x82\xAC"; // U+20AC
        check(dec.push_bytes(euro.substr(0, 1)).empty(), "partial 3-byte scalar held");
        check(dec.push_bytes(euro.substr(1, 1)).empty(), "second partial byte held");
        check(dec.push_bytes(euro.substr(2, 1)) == euro, "completed scalar emitted");
    }
    {
        goss::GossUtf8StreamDecoder dec;
        const std::string emoji = "\xF0\x9F\x98\x80"; // U+1F600
        std::string out;
        for (char c : emoji) out += dec.push_bytes(std::string(1, c));
        check(out == emoji, "4-byte scalar reassembled across four pushes");
        check(valid_utf8(out), "4-byte scalar output is valid UTF-8");
    }
    {
        goss::GossUtf8StreamDecoder dec;
        const std::string mixed = "a\xE2\x82\xACz";
        std::string out = dec.push_bytes(mixed.substr(0, 2));
        out += dec.push_bytes(mixed.substr(2));
        check(out == mixed, "ASCII around a split scalar preserved");
    }
    {
        goss::GossUtf8StreamDecoder dec;
        check(dec.push_bytes("\xE2\x82") == "", "truncated scalar produces no output yet");
        check(dec.flush() == kReplacement, "flush replaces an incomplete tail");
    }
    {
        goss::GossUtf8StreamDecoder dec;
        check(dec.push_bytes("\xFF") == kReplacement, "invalid lead byte replaced");
        check(dec.push_bytes("\x80") == kReplacement, "stray continuation byte replaced");
    }
    {
        goss::GossUtf8StreamDecoder dec;
        check(dec.flush().empty(), "empty decoder flushes nothing");
        check(dec.push_bytes("plain ascii") == "plain ascii", "ASCII passes through");
    }

    // --- stop strings spanning token chunks ---
    {
        goss::GossStopFilter f({"STOP"});
        check(f.push("hello ST") == "hello ", "holds a partial stop suffix");
        check(f.push("OP and more") == "", "detects a stop split across chunks");
        check(f.stopped(), "stop state latched");
        check(f.push("ignored") == "", "nothing emitted after stop");
    }
    {
        goss::GossStopFilter f({"aaa"});
        check(f.push("aa") == "", "overlapping prefix held");
        check(f.push("a") == "", "exact stop detected");
        check(f.stopped(), "overlapping stop latched");
    }
    {
        goss::GossStopFilter f({"END", "STOP"});
        check(f.push("text END tail") == "text ", "earliest stop wins");
        check(f.stopped(), "earliest stop latched");
    }
    {
        goss::GossStopFilter f({"XY"});
        check(f.push("aX") == "a", "emits text before a partial stop");
        check(f.push("Y") == "", "completes the stop from a separate chunk");
        check(f.stopped(), "two-chunk stop latched");
    }
    {
        goss::GossStopFilter f({"ZZ"});
        check(f.push("abc") == "abc", "ordinary text passes through");
        check(f.flush() == "", "nothing held after a complete prefix");
    }
    {
        goss::GossStopFilter f({"END"});
        check(f.push("trailing E") == "trailing ", "partial suffix withheld at end");
        check(f.flush() == "E", "flush emits a non-matching held suffix");
    }
    {
        goss::GossStopFilter f({"END"});
        const std::string euro = "\xE2\x82\xAC";
        const std::string first = f.push("x" + euro.substr(0, 1));
        const std::string second = f.push(euro.substr(1));
        check(valid_utf8(first + second), "UTF-8 boundary preserved while filtering");
        check((first + second) == "x" + euro, "multibyte text preserved across chunks");
    }
    {
        goss::GossStopFilter f({"S"});
        check(f.push("a") == "a", "single-character stop does not hold normal text");
        check(f.push("S") == "", "single-character stop detected");
        check(f.stopped(), "single-character stop latched");
    }
    {
        goss::GossStopFilter f({""});
        check(f.push("empty stop is ignored") == "empty stop is ignored",
              "empty stop strings are ignored");
    }

    std::printf("[%s] %d check(s), %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", checks, failures);
    return failures == 0 ? 0 : 1;
}
