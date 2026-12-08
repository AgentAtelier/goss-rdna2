// SPDX-License-Identifier: MIT
#pragma once

#include <hip/hip_runtime.h>
#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace goss2 {

// Single-layer Nano-EAGLE3 operating on three target taps and compact target IDs.
// All tap pointers refer to row-major device storage on the supplied stream.
class Goss2MallDrafter {
public:
    static constexpr int kTargetWidth = 5120;
    static constexpr int kTargetVocab = 135400;
    static constexpr int kVocab = 32768;
    static constexpr int kPrimeBatch = 64;
    static constexpr int kMaxProposals = 7;
    static constexpr int kContext = 2048;
    using Taps = std::array<const float *, 3>;

    explicit Goss2MallDrafter(const std::string & path);
    ~Goss2MallDrafter();
    Goss2MallDrafter(const Goss2MallDrafter &) = delete;
    Goss2MallDrafter & operator=(const Goss2MallDrafter &) = delete;

    uint64_t device_bytes() const noexcept;
    int32_t target_token(uint32_t shortlist_id) const;
    void reset() noexcept;

    // At position p, the target features are for token p and the embedding is for token p+1.
    void prime(const Taps & taps, const int32_t * following, int n, hipStream_t stream);
    void propose(const Taps & anchor, int32_t guaranteed, int n, int32_t * output,
                 hipStream_t stream, float * host_logits = nullptr);
    // The anchor KV for the guaranteed token is valid. Rebuild all other accepted
    // entries with verifier taps, overwriting the drafter's speculative states.
    void commit(const Taps & verified, const int32_t * inputs, int keep, hipStream_t stream);

private:
    struct Storage;
    std::unique_ptr<Storage> storage_;
    int position_ = 0;
    int proposals_ = 0;
};

} // namespace goss2
