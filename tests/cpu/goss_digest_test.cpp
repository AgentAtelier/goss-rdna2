// SPDX-License-Identifier: MIT

// Zero-GPU test for the format digest contract (P1 M10).
//
// The digest is SHA-256 over THREE segments:
//   header (4096 B, digest field zeroed) + directory (N*128) + remap (V*4)
// It is NOT a hash of the first 642,336 bytes of the file: the file has 128 B
// of alignment padding between the directory and the remap, and the remap ends
// later than the sum of the segments. This test pins both numbers.

#include "goss_format.h"
#include "goss_validate.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int failures = 0;
int checks = 0;

void check(bool ok, const std::string & what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

void check_eq(uint64_t got, uint64_t want, const std::string & what) {
    ++checks;
    if (got != want) {
        std::fprintf(stderr, "  [FAIL] %s: got %llu want %llu\n", what.c_str(),
                     static_cast<unsigned long long>(got),
                     static_cast<unsigned long long>(want));
        ++failures;
    }
}

std::array<uint8_t, 32> sha_segments(const std::vector<uint8_t> & hdr,
                                     const std::vector<uint8_t> & dir,
                                     const std::vector<uint8_t> & remap) {
    goss::Sha256 sha;
    sha.update(hdr.data(), hdr.size());
    sha.update(dir.data(), dir.size());
    sha.update(remap.data(), remap.size());
    return sha.finalize();
}

} // namespace

int main() {
    using namespace goss;

    static_assert(sizeof(GossHeader) == GOSS_HEADER_BYTES, "header must be 4096 B");
    static_assert(sizeof(GossTensorDesc) == GOSS_DESC_BYTES, "descriptor must be 128 B");

    constexpr uint32_t kTensors = 755;
    constexpr uint32_t kVocab = 135400;

    std::vector<uint8_t> hdr(GOSS_HEADER_BYTES);
    {
        GossHeader h{};
        std::memcpy(h.magic, GOSS_MAGIC, 4);
        h.version = GOSS_VERSION;
        h.d_model = 5120;
        h.d_ff = 17408;
        h.n_layers = 64;
        h.vocab_size = kVocab;
        h.h_block = GOSS_DEFAULT_H_BLOCK;
        h.tensor_count = kTensors;
        h.flags = GOSS_HDR_FLAG_SOA_SPLIT;
        h.dir_offset = GOSS_HEADER_BYTES;
        h.remap_offset = 100864;
        h.payload_offset = 642816;
        h.file_bytes = 14457033216ull;
        h.orig_vocab_size = 151936;
        h.full_attn_interval = 4;
        h.ssm_d_state = 128;
        h.ssm_n_group = 16;
        h.ssm_dt_rank = 48;
        h.ssm_d_conv = 4;
        h.head_dim = 256;
        h.n_heads = 24;
        h.n_kv_heads = 4;
        // digest field is left zeroed for the hash, exactly like the loader.
        std::memcpy(hdr.data(), &h, sizeof(h));
    }

    std::vector<uint8_t> dir(static_cast<size_t>(kTensors) * GOSS_DESC_BYTES);
    for (size_t i = 0; i < dir.size(); ++i) dir[i] = static_cast<uint8_t>((i * 31u + 7u) & 0xFFu);

    std::vector<uint8_t> remap(static_cast<size_t>(kVocab) * 4);
    for (uint32_t i = 0; i < kVocab; ++i) {
        const uint32_t v = i * 3u;
        std::memcpy(remap.data() + static_cast<size_t>(i) * 4, &v, 4);
    }

    const uint64_t dir_end = GOSS_HEADER_BYTES + dir.size();
    const uint64_t remap_off = align_up(dir_end, GOSS_PAYLOAD_ALIGN);
    const uint64_t remap_end = remap_off + remap.size();
    const uint64_t digest_bytes = GOSS_HEADER_BYTES + dir.size() + remap.size();

    check_eq(dir.size(), 96'640, "755 descriptors = 96,640 B");
    check_eq(dir_end, 100'736, "directory ends at 100,736");
    check_eq(remap_off, 100'864, "remap starts after 128 B of alignment padding");
    check_eq(remap_off - dir_end, 128, "directory -> remap padding is 128 B");
    check_eq(remap.size(), 541'600, "135,400 ids = 541,600 B");
    check_eq(digest_bytes, 642'336, "digest covers 642,336 B across the three segments");
    check_eq(remap_end, 642'464, "remap ends at 642,464 in the file");

    const auto expected = sha_segments(hdr, dir, remap);

    // A contiguous 642,336-byte read starts with 128 padding bytes and drops
    // the final 128 remap bytes; it must NOT reproduce the digest.
    std::vector<uint8_t> file(remap_end, 0);
    std::memcpy(file.data(), hdr.data(), hdr.size());
    std::memcpy(file.data() + GOSS_HEADER_BYTES, dir.data(), dir.size());
    std::memset(file.data() + dir_end, 0xA5, remap_off - dir_end);
    std::memcpy(file.data() + remap_off, remap.data(), remap.size());

    goss::Sha256 contiguous;
    contiguous.update(file.data(), digest_bytes);
    const auto contiguous_digest = contiguous.finalize();
    check(contiguous_digest != expected,
          "contiguous prefix hash differs from the 3-segment digest");

    // Segment hash from the file image equals the in-memory hash.
    goss::Sha256 seg;
    seg.update(file.data(), GOSS_HEADER_BYTES);
    seg.update(file.data() + GOSS_HEADER_BYTES, dir.size());
    seg.update(file.data() + remap_off, remap.size());
    check(seg.finalize() == expected, "file segments reproduce the digest");

    // Streaming in awkward chunk sizes must not change the result.
    {
        std::vector<uint8_t> joined;
        joined.insert(joined.end(), hdr.begin(), hdr.end());
        joined.insert(joined.end(), dir.begin(), dir.end());
        joined.insert(joined.end(), remap.begin(), remap.end());
        goss::Sha256 chunked;
        const size_t chunks[] = {1, 7, 64, 333, 4096, 65536};
        size_t pos = 0, ci = 0;
        while (pos < joined.size()) {
            const size_t n = std::min(chunks[ci++ % 6], joined.size() - pos);
            chunked.update(joined.data() + pos, n);
            pos += n;
        }
        check(chunked.finalize() == expected, "chunked streaming hash is stable");
    }

    // Known vector: SHA-256("abc").
    {
        goss::Sha256 s;
        s.update("abc", 3);
        const auto d = s.finalize();
        const uint8_t want[32] = {
            0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea,0x41,0x41,0x40,0xde,0x5d,0xae,0x22,0x23,
            0xb0,0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c,0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad};
        check(std::memcmp(d.data(), want, 32) == 0, "SHA-256 known vector");
    }

    // Corrupting any segment changes the digest.
    {
        auto bad_dir = dir;
        bad_dir[100] ^= 0x01;
        check(sha_segments(hdr, bad_dir, remap) != expected, "directory byte is covered");
        auto bad_remap = remap;
        bad_remap[remap.size() - 1] ^= 0x01;
        check(sha_segments(hdr, dir, bad_remap) != expected, "remap byte is covered");
        auto bad_hdr = hdr;
        bad_hdr[200] ^= 0x01;
        check(sha_segments(bad_hdr, dir, remap) != expected, "header byte is covered");
    }

    std::printf("[%s] %d check(s), %d failure(s)\n", failures == 0 ? "PASS" : "FAIL",
                checks, failures);
    return failures == 0 ? 0 : 1;
}
