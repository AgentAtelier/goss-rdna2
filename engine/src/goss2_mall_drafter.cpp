// SPDX-License-Identifier: MIT
#include "goss2_mall_drafter.hpp"
#include "goss2_hw.hpp"
#include "goss2_kernels.hpp"
#include "goss_common.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace goss2 {
namespace {

constexpr int kD = 2048;
constexpr int kFfn = 6144;
constexpr int kHeads = 16;
constexpr int kKvHeads = 4;
constexpr int kHeadDim = kD / kHeads;
constexpr int kKvWidth = kKvHeads * kHeadDim;
constexpr int kVocab = Goss2MallDrafter::kVocab;
constexpr int kTargetVocab = Goss2MallDrafter::kTargetVocab;
constexpr int kTargetWidth = Goss2MallDrafter::kTargetWidth;
constexpr int kBatch = Goss2MallDrafter::kPrimeBatch;
constexpr size_t kHeaderBytes = 256;
constexpr size_t kPayloadStart = 2304;

enum Tensor {
    Head, In, Q, K, V, O, Gate, Up, Down, Fuse, Tap0, Tap1, Tap2, Norm1, Norm2, OutNorm, Oov,
    D2T, T2D, TensorCount,
};

struct Spec {
    std::string_view name;
    uint32_t kind;
    int rows;
    int cols;
};
constexpr std::array<Spec, TensorCount> kSpecs{{
    {"lm_head", 1, kVocab, kD}, {"fc_in", 1, kD, 2 * kD}, {"q_proj", 1, kD, kD},
    {"k_proj", 1, kKvWidth, kD}, {"v_proj", 1, kKvWidth, kD}, {"o_proj", 1, kD, kD},
    {"gate_proj", 1, kFfn, kD}, {"up_proj", 1, kFfn, kD}, {"down_proj", 1, kD, kFfn},
    {"fc_fuse", 1, kD, 3 * kTargetWidth}, {"tap_norm0", 2, kTargetWidth, 1},
    {"tap_norm1", 2, kTargetWidth, 1}, {"tap_norm2", 2, kTargetWidth, 1},
    {"norm1", 2, kD, 1}, {"norm2", 2, kD, 1}, {"out_norm", 2, kD, 1},
    {"oov_embed", 2, kD, 1}, {"d2t", 3, kVocab, 1}, {"t2d", 3, kTargetVocab, 1},
}};

struct DirectoryEntry {
    char name[16];
    uint32_t kind, rows, cols, reserved;
    uint64_t data_offset, data_size, scale_offset, scale_size;
};
static_assert(sizeof(DirectoryEntry) == 64 && std::endian::native == std::endian::little);

struct PackedDrafter {
    std::array<DirectoryEntry, TensorCount> tensors{};
    std::vector<uint8_t> file;
};

PackedDrafter read_weights(const std::string & path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const auto length = input.tellg();
    if (length < std::streamoff(kPayloadStart) || length > std::streamoff(Rx6800Spec::kMallBurstDrafterCap)) {
        throw std::runtime_error("invalid G2MD file length: " + path);
    }
    PackedDrafter packed;
    packed.file.resize(size_t(length));
    input.seekg(0);
    if (!input.read(reinterpret_cast<char *>(packed.file.data()), length)) {
        throw std::runtime_error("short read in G2MD file");
    }
    std::array<uint32_t, 16> header{};
    std::memcpy(header.data(), packed.file.data(), sizeof(header));
    constexpr std::array<uint32_t, 11> expected{
        0x444d3247u, 1, kTargetWidth, kD, kFfn, kHeads, kKvHeads, kVocab,
        kTargetVocab, TensorCount, kPayloadStart,
    };
    if (!std::equal(expected.begin(), expected.end(), header.begin()) || header[11] != packed.file.size()) {
        throw std::runtime_error("unsupported G2MD header");
    }
    std::vector<std::pair<uint64_t, uint64_t>> regions;
    uint64_t hot_weights = 0;
    uint64_t all_weights = 0;
    auto check_region = [&](uint64_t offset, uint64_t size, uint64_t expected_size) {
        if (size != expected_size || offset % 256 != 0 || offset < kPayloadStart ||
            offset > packed.file.size() || size > packed.file.size() - offset) {
            throw std::runtime_error("out-of-range or misaligned G2MD tensor data");
        }
        regions.emplace_back(offset, offset + size);
    };
    for (size_t i = 0; i < TensorCount; ++i) {
        DirectoryEntry entry{};
        std::memcpy(&entry, packed.file.data() + kHeaderBytes + i * sizeof(entry), sizeof(entry));
        const auto end = std::find(std::begin(entry.name), std::end(entry.name), '\0');
        const std::string_view name(entry.name, size_t(end - entry.name));
        const auto spec = std::find_if(kSpecs.begin(), kSpecs.end(),
                                       [&](const Spec & s) { return s.name == name; });
        if (spec == kSpecs.end() || entry.kind != spec->kind || entry.rows != uint32_t(spec->rows) ||
            entry.cols != uint32_t(spec->cols) || entry.reserved != 0) {
            throw std::runtime_error("invalid G2MD tensor: " + std::string(name));
        }
        const size_t index = spec - kSpecs.begin();
        if (packed.tensors[index].data_size != 0) throw std::runtime_error("duplicate G2MD tensor");
        const size_t elements = size_t(spec->rows) * spec->cols;
        if (entry.kind == 1) {
            check_region(entry.data_offset, entry.data_size, elements / 2);
            check_region(entry.scale_offset, entry.scale_size, elements / 256 * sizeof(__half));
            const auto bytes = align256(entry.data_size) + align256(entry.scale_size);
            if (index != Fuse) hot_weights += bytes;
            all_weights += bytes;
        } else {
            check_region(entry.data_offset, entry.data_size, elements * sizeof(uint32_t));
            if (entry.scale_offset || entry.scale_size) throw std::runtime_error("unexpected G2MD vector scale");
            if (entry.kind == 2) all_weights += align256(entry.data_size);
        }
        packed.tensors[index] = entry;
    }
    std::sort(regions.begin(), regions.end());
    for (size_t i = 1; i < regions.size(); ++i) {
        if (regions[i - 1].second > regions[i].first) throw std::runtime_error("overlapping G2MD tensors");
    }
    if (header[12] != hot_weights || header[13] != all_weights) throw std::runtime_error("G2MD weight byte mismatch");
    return packed;
}

} // namespace

struct Goss2MallDrafter::Storage {
    uint8_t * arena = nullptr;
    size_t bytes = 0;
    std::array<DirectoryEntry, TensorCount> tensors{};
    std::vector<uint32_t> d2t, t2d;
    float * fused = nullptr;
    float * x = nullptr;
    float * q = nullptr;
    float * k = nullptr;
    float * v = nullptr;
    float * attn = nullptr;
    float * residual = nullptr;
    float * gate = nullptr;
    float * up = nullptr;
    float * logits = nullptr;
    __half * cache_k = nullptr;
    __half * cache_v = nullptr;
    int32_t * a8 = nullptr;
    float * scale = nullptr;
    uint32_t * input_ids = nullptr;
    uint32_t * proposals = nullptr;

    ~Storage() { if (arena != nullptr) (void)hipFree(arena); }

    template <typename T>
    const T * weight(Tensor index) const {
        return reinterpret_cast<const T *>(arena + tensors[index].data_offset - kPayloadStart);
    }

    uint32_t shortlist(int32_t id) const {
        if (id < 0 || id >= kTargetVocab) throw std::runtime_error("invalid target ID for drafter");
        return t2d[id];
    }

    void linear(Tensor index, float * output, int n, hipStream_t stream) const {
        const auto & spec = kSpecs[index];
        const auto * scales = reinterpret_cast<const __half *>(arena + tensors[index].scale_offset - kPayloadStart);
        // G2MD stores the real group maximum for weights. The draft activation
        // kernels emit amax/127. The dispatcher supplies the second /127.
        goss2_launch_linear_nl4_i8_g256(weight<uint32_t>(index), scales, a8, scale,
                                      output, spec.rows, n, spec.cols, stream);
    }

    void fuse(const Taps & taps, int n, hipStream_t stream) const {
        goss2_launch_draft_fuse3_norm_i8(taps[0], taps[1], taps[2], weight<float>(Tap0),
                                       weight<float>(Tap1), weight<float>(Tap2),
                                       a8, scale, n, kTargetWidth, stream);
        linear(Fuse, fused, n, stream);
    }

    void project(const float * g, const uint32_t * ids, int n, int pos, hipStream_t stream) const {
        const auto * scales = reinterpret_cast<const __half *>(arena + tensors[Head].scale_offset - kPayloadStart);
        goss2_launch_draft_embed_concat_i8(g, ids, weight<uint32_t>(Head), scales,
                                          weight<float>(Oov), a8, scale, n, kD, kVocab, stream);
        linear(In, x, n, stream);
        goss2_launch_rmsnorm_i8(x, nullptr, weight<float>(Norm1), a8, scale, n, kD, stream);
        linear(K, k, n, stream);
        linear(V, v, n, stream);
        goss2_launch_draft_kv_rope_store(k, v, cache_k, cache_v, n, kKvHeads, kHeadDim, pos, kContext, stream);
    }

    void append(const Taps & taps, const int32_t * following, int n, int pos, hipStream_t stream) const {
        std::array<uint32_t, kBatch> ids{};
        for (int i = 0; i < n; ++i) ids[i] = shortlist(following[i]);
        HIP_CHECK(hipMemcpyAsync(input_ids, ids.data(), n * sizeof(uint32_t), hipMemcpyHostToDevice, stream));
        fuse(taps, n, stream);
        project(fused, input_ids, n, pos, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
    }

    void step(const float * g, const uint32_t * id, int pos, uint32_t * output, hipStream_t stream) const {
        project(g, id, 1, pos, stream);
        linear(Q, q, 1, stream);
        goss2_launch_draft_gqa_rope_attn(q, cache_k, cache_v, attn, 1, kHeads, kKvHeads, kHeadDim,
                                        pos, kContext, stream);
        goss2_launch_rmsnorm_i8(attn, nullptr, nullptr, a8, scale, 1, kD, stream);
        linear(O, residual, 1, stream);
        goss2_launch_rmsnorm_i8(x, residual, weight<float>(Norm2), a8, scale, 1, kD, stream);
        linear(Gate, gate, 1, stream);
        linear(Up, up, 1, stream);
        goss2_launch_draft_swiglu_i8(gate, up, a8, scale, 1, kFfn, stream);
        linear(Down, residual, 1, stream);
        goss2_launch_rmsnorm_i8(x, residual, weight<float>(OutNorm), a8, scale, 1, kD, stream);
        linear(Head, logits, 1, stream);
        goss2_launch_argmax_f32(logits, output, kVocab, stream);
    }
};

Goss2MallDrafter::Goss2MallDrafter(const std::string & path) : storage_(std::make_unique<Storage>()) {
    const auto packed = read_weights(path);
    auto & s = *storage_;
    s.tensors = packed.tensors;
    s.d2t.resize(kVocab);
    s.t2d.resize(kTargetVocab);
    std::memcpy(s.d2t.data(), packed.file.data() + s.tensors[D2T].data_offset, s.tensors[D2T].data_size);
    std::memcpy(s.t2d.data(), packed.file.data() + s.tensors[T2D].data_offset, s.tensors[T2D].data_size);
    for (size_t i = 0; i < s.d2t.size(); ++i) {
        if (s.d2t[i] >= s.t2d.size() || s.t2d[s.d2t[i]] != i) throw std::runtime_error("invalid G2MD d2t table");
    }
    for (size_t i = 0; i < s.t2d.size(); ++i) {
        const auto id = s.t2d[i];
        if (id > kVocab || (id < kVocab && s.d2t[id] != i)) throw std::runtime_error("invalid G2MD t2d table");
    }

    const size_t weights = packed.file.size() - kPayloadStart;
    size_t offset = align256(weights);
    auto reserve = [&](auto *& ptr, size_t count) {
        using Value = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
        ptr = s.arena != nullptr ? reinterpret_cast<Value *>(s.arena + offset) : nullptr;
        offset += align256(count * sizeof(Value));
    };
    auto layout = [&] {
        reserve(s.fused, kBatch * kD);
        reserve(s.x, kBatch * kD);
        reserve(s.k, kBatch * kKvWidth);
        reserve(s.v, kBatch * kKvWidth);
        reserve(s.q, kD);
        reserve(s.attn, kD);
        reserve(s.residual, kD);
        reserve(s.gate, kFfn);
        reserve(s.up, kFfn);
        reserve(s.logits, kVocab);
        reserve(s.cache_k, kContext * kKvWidth);
        reserve(s.cache_v, kContext * kKvWidth);
        reserve(s.a8, kBatch * 3 * kTargetWidth / 4);
        reserve(s.scale, kBatch);
        reserve(s.input_ids, kBatch);
        reserve(s.proposals, kMaxProposals);
    };
    layout();
    s.bytes = offset;
    if (s.bytes > Rx6800Spec::kMallBurstDrafterCap) throw std::runtime_error("G2MD allocation exceeds MALL budget");
    HIP_CHECK(hipMalloc(&s.arena, s.bytes));
    offset = align256(weights);
    layout();
    HIP_CHECK(hipMemcpy(s.arena, packed.file.data() + kPayloadStart, weights, hipMemcpyHostToDevice));
}

Goss2MallDrafter::~Goss2MallDrafter() = default;

uint64_t Goss2MallDrafter::device_bytes() const noexcept { return storage_->bytes; }

int32_t Goss2MallDrafter::target_token(uint32_t shortlist_id) const { return storage_->d2t.at(shortlist_id); }

void Goss2MallDrafter::reset() noexcept { position_ = 0; proposals_ = 0; }

void Goss2MallDrafter::prime(const Taps & taps, const int32_t * following, int n, hipStream_t stream) {
    if (proposals_ != 0 || n < 1 || n > kBatch || position_ + n > kContext) {
        throw std::runtime_error("invalid drafter prefix append");
    }
    storage_->append(taps, following, n, position_, stream);
    position_ += n;
}

void Goss2MallDrafter::propose(const Taps & anchor, int32_t guaranteed, int n, int32_t * output,
                              hipStream_t stream, float * host_logits) {
    if (proposals_ != 0 || n < 1 || n > kMaxProposals || position_ + n > kContext) {
        throw std::runtime_error("invalid drafter proposal span");
    }
    auto & s = *storage_;
    const uint32_t seed = s.shortlist(guaranteed);
    HIP_CHECK(hipMemcpyAsync(s.input_ids, &seed, sizeof(seed), hipMemcpyHostToDevice, stream));
    s.fuse(anchor, 1, stream);
    for (int i = 0; i < n; ++i) {
        s.step(i == 0 ? s.fused : s.x, i == 0 ? s.input_ids : s.proposals + i - 1,
               position_ + i, s.proposals + i, stream);
        if (host_logits != nullptr) {
            HIP_CHECK(hipMemcpyAsync(host_logits + size_t(i) * kVocab, s.logits,
                                     kVocab * sizeof(float), hipMemcpyDeviceToHost, stream));
        }
    }
    std::array<uint32_t, kMaxProposals> ids{};
    HIP_CHECK(hipMemcpyAsync(ids.data(), s.proposals, n * sizeof(uint32_t), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    for (int i = 0; i < n; ++i) output[i] = target_token(ids[i]);
    proposals_ = n;
}

void Goss2MallDrafter::commit(const Taps & verified, const int32_t * inputs, int keep, hipStream_t stream) {
    if (proposals_ == 0 || keep < 1 || keep > proposals_ + 1 || position_ + keep > kContext) {
        throw std::runtime_error("invalid drafter commit span");
    }
    if (keep > 1) storage_->append(verified, inputs + 1, keep - 1, position_ + 1, stream);
    position_ += keep;
    proposals_ = 0;
}

} // namespace goss2
