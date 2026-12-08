// SPDX-License-Identifier: MIT

#pragma once

#include "goss_common.hpp"
#include <string>

namespace goss {

// Load-phase timing telemetry. Populated by GossLoader::load so the server can
// report the hash cost separately from the weight stream (P1 §4).
struct GossLoadStats {
    double read_s   = 0.0;  // pread() of metadata + token_embd + weight payload
    double hash_ms  = 0.0;  // structural validation incl. the 642,336-byte digest
    double h2d_s    = 0.0;  // hipMemcpy host->device of the weight payload
    double total_s  = 0.0;
    uint64_t bytes_read = 0;
};

class GossLoader {
public:
    // verify_sha256: check the header+directory+remap digest (default on).
    // verify_full:   additionally hash the complete file via
    //                goss::sha256_file() (opt-in; ~34 s for the 13.5 GiB model).
    static void load(const std::string & path, GossModelWeights & out,
                     bool verify_sha256 = true, bool verify_full = false,
                     GossLoadStats * stats = nullptr);
};

} // namespace goss
