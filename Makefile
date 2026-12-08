# SPDX-License-Identifier: MIT

-include config.local.mk

ROCM_PATH ?= /opt/rocm
CXX       ?= g++
PYTHON    ?= python3
HIPCC     := $(ROCM_PATH)/bin/hipcc

INC_COMMON := -Iinclude/goss -Iengine/include -Ikernels/include
INC_FRONT  := -Ifrontend/include -isystem third_party

CXXFLAGS     := -std=c++20 -O2 -Wall -Wextra -Werror -Wpedantic $(INC_COMMON)
SANFLAGS     := -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -Wpedantic $(INC_COMMON)
TEST_CFLAGS  := -std=c++20 -O2 -Wall -Wextra -Werror $(INC_COMMON) $(INC_FRONT)
HIPFLAGS_WGP := -O3 -std=c++20 -Wall -Wextra --offload-arch=gfx1030 $(INC_COMMON)
HIPFLAGS_CU  := $(HIPFLAGS_WGP) -mcumode

CPU_ENV := env ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= HSA_OVERRIDE_GFX_VERSION=
HIP_ENV := env -u HSA_OVERRIDE_GFX_VERSION -u HIP_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES

BUILD := build
BIN   := bin

GOSS_HEADERS    := $(wildcard include/goss/*.h)
ENGINE_HEADERS  := $(wildcard engine/include/*.hpp)
KERNEL_HEADERS  := $(wildcard kernels/include/*.hpp kernels/include/*.cuh)
FRONT_HEADERS   := $(wildcard frontend/include/*.hpp third_party/nlohmann/*.hpp)
ALL_CORE_HDRS   := $(GOSS_HEADERS) $(ENGINE_HEADERS) $(KERNEL_HEADERS)

KERNEL_CU_OBJS := \
	$(BUILD)/kernels/cu/goss2_kernels_cu.o \
	$(BUILD)/kernels/cu/kernels_mmvq_cu.o \
	$(BUILD)/kernels/cu/kernels_paged_kv_cu.o \
	$(BUILD)/kernels/cu/kernels_fused_cu.o \
	$(BUILD)/kernels/cu/kernels_seq_cu.o

KERNEL_WGP_OBJS := \
	$(BUILD)/kernels/wgp/kernels_gemm_w4_wgp.o \
	$(BUILD)/kernels/wgp/kernels_topk_wgp.o

KERNEL_OBJS := $(KERNEL_CU_OBJS) $(KERNEL_WGP_OBJS)

ENGINE_OBJS := \
	$(BUILD)/engine/goss_loader.o \
	$(BUILD)/engine/goss2_spine.o \
	$(BUILD)/engine/goss2_kv_substrate.o \
	$(BUILD)/engine/goss2_mallard_kv.o \
	$(BUILD)/engine/goss2_dmtp.o \
	$(BUILD)/engine/goss2_mall_drafter.o \
	$(BUILD)/engine/goss2_native_mtp.o

SERVER_OBJS := \
	$(BUILD)/frontend/goss2_server.o \
	$(BUILD)/frontend/goss_tokenizer.o \
	$(BUILD)/frontend/httplib.o

CPU_TEST_BINS := \
	$(BUILD)/tests/goss2-stage0-test \
	$(BUILD)/tests/goss2-stage0-test-san \
	$(BUILD)/tests/goss-container-test \
	$(BUILD)/tests/goss-digest-test \
	$(BUILD)/tests/goss-request-test \
	$(BUILD)/tests/goss-tools-test \
	$(BUILD)/tests/goss-stream-test \
	$(BUILD)/tests/goss-penalty-test \
	$(BUILD)/tests/goss-sampler-test \
	$(BUILD)/tests/goss-sampler-test-san

AUDIT_SPECS := \
	$(BUILD)/kernels/cu/goss2_kernels_cu.o:101 \
	$(BUILD)/kernels/cu/kernels_mmvq_cu.o:21 \
	$(BUILD)/kernels/cu/kernels_paged_kv_cu.o:8 \
	$(BUILD)/kernels/cu/kernels_fused_cu.o:14 \
	$(BUILD)/kernels/cu/kernels_seq_cu.o:33 \
	$(BUILD)/kernels/wgp/kernels_gemm_w4_wgp.o:4 \
	$(BUILD)/kernels/wgp/kernels_topk_wgp.o:4

.PHONY: all server tools eval check audit release-check clean gpu-verify-bin

all: server tools eval check audit

server: $(BIN)/goss-server

tools: $(BIN)/goss-ledger-cli $(BIN)/goss-verify

eval: $(BIN)/goss-eval $(BIN)/goss-bench-eval

gpu-verify-bin: $(BUILD)/tests/branch3-verify $(BUILD)/tests/branch4-verify

$(BUILD)/tests/branch3_verify.o: tests/gpu/branch3_verify.cpp $(ALL_CORE_HDRS) $(FRONT_HEADERS) | $(BUILD)/tests
	$(HIP_ENV) $(HIPCC) $(HIPFLAGS_WGP) $(INC_FRONT) -c $< -o $@

$(BUILD)/tests/branch3-verify: $(BUILD)/tests/branch3_verify.o $(KERNEL_OBJS) $(ENGINE_OBJS) $(BUILD)/frontend/goss_tokenizer.o | $(BUILD)/tests
	$(HIP_ENV) $(HIPCC) $(HIPFLAGS_WGP) -Wl,-rpath,$(ROCM_PATH)/lib $^ -lpcre2-8 -pthread -o $@

$(BUILD)/tests/branch4_verify.o: tests/gpu/branch4_verify.cpp $(ALL_CORE_HDRS) $(FRONT_HEADERS) | $(BUILD)/tests
	$(HIP_ENV) $(HIPCC) $(HIPFLAGS_WGP) $(INC_FRONT) -c $< -o $@

$(BUILD)/tests/branch4-verify: $(BUILD)/tests/branch4_verify.o $(KERNEL_OBJS) $(ENGINE_OBJS) $(BUILD)/frontend/goss_tokenizer.o | $(BUILD)/tests
	$(HIP_ENV) $(HIPCC) $(HIPFLAGS_WGP) -Wl,-rpath,$(ROCM_PATH)/lib $^ -lpcre2-8 -pthread -o $@

$(BIN) $(BUILD)/kernels/cu $(BUILD)/kernels/wgp $(BUILD)/engine $(BUILD)/frontend $(BUILD)/eval $(BUILD)/tests:
	mkdir -p $@

# --- Split-TU HIP Kernels (-mcumode vs WGP) ---

$(BUILD)/kernels/cu/goss2_kernels_cu.o: kernels/src/cu/goss2_kernels_cu.hip $(ALL_CORE_HDRS) | $(BUILD)/kernels/cu
	$(HIP_ENV) $(HIPCC) $(HIPFLAGS_CU) -x hip -c $< -o $@

$(BUILD)/kernels/cu/kernels_mmvq_cu.o: kernels/src/cu/kernels_mmvq_cu.hip $(ALL_CORE_HDRS) | $(BUILD)/kernels/cu
	$(HIP_ENV) $(HIPCC) $(HIPFLAGS_CU) -x hip -c $< -o $@

$(BUILD)/kernels/cu/kernels_paged_kv_cu.o: kernels/src/cu/kernels_paged_kv_cu.hip $(ALL_CORE_HDRS) | $(BUILD)/kernels/cu
	$(HIP_ENV) $(HIPCC) $(HIPFLAGS_CU) -x hip -c $< -o $@

$(BUILD)/kernels/cu/kernels_fused_cu.o: kernels/src/cu/kernels_fused_cu.hip $(ALL_CORE_HDRS) | $(BUILD)/kernels/cu
	$(HIP_ENV) $(HIPCC) $(HIPFLAGS_CU) -x hip -c $< -o $@

$(BUILD)/kernels/cu/kernels_seq_cu.o: kernels/src/cu/kernels_seq_cu.hip $(ALL_CORE_HDRS) | $(BUILD)/kernels/cu
	$(HIP_ENV) $(HIPCC) $(HIPFLAGS_CU) -x hip -c $< -o $@

$(BUILD)/kernels/wgp/kernels_gemm_w4_wgp.o: kernels/src/wgp/kernels_gemm_w4_wgp.hip $(ALL_CORE_HDRS) | $(BUILD)/kernels/wgp
	$(HIP_ENV) $(HIPCC) $(HIPFLAGS_WGP) -x hip -c $< -o $@

$(BUILD)/kernels/wgp/kernels_topk_wgp.o: kernels/src/wgp/kernels_topk_wgp.hip $(ALL_CORE_HDRS) | $(BUILD)/kernels/wgp
	$(HIP_ENV) $(HIPCC) $(HIPFLAGS_WGP) -x hip -c $< -o $@

# --- Engine Objects ---

$(BUILD)/engine/goss_loader.o: engine/src/goss_loader.cpp $(ALL_CORE_HDRS) | $(BUILD)/engine
	$(HIP_ENV) $(HIPCC) $(HIPFLAGS_WGP) -x hip -c $< -o $@

$(BUILD)/engine/%.o: engine/src/%.cpp $(ALL_CORE_HDRS) | $(BUILD)/engine
	$(HIP_ENV) $(HIPCC) $(HIPFLAGS_WGP) -c $< -o $@

# --- Frontend & Server ---

$(BUILD)/frontend/goss2_server.o: frontend/src/goss2_server.cpp $(ALL_CORE_HDRS) $(FRONT_HEADERS) third_party/cpp-httplib/httplib.h | $(BUILD)/frontend
	$(HIP_ENV) $(HIPCC) $(HIPFLAGS_WGP) $(INC_FRONT) -c $< -o $@

$(BUILD)/frontend/goss_tokenizer.o: frontend/src/goss_tokenizer.cpp $(GOSS_HEADERS) $(FRONT_HEADERS) | $(BUILD)/frontend
	$(CPU_ENV) $(CXX) -O2 -std=c++20 -Wall -Wextra $(INC_COMMON) $(INC_FRONT) -c $< -o $@

$(BUILD)/frontend/httplib.o: third_party/cpp-httplib/httplib.cpp third_party/cpp-httplib/httplib.h | $(BUILD)/frontend
	$(CPU_ENV) $(CXX) -O2 -std=c++20 -isystem third_party/cpp-httplib -c $< -o $@

$(BIN)/goss-server: $(KERNEL_OBJS) $(ENGINE_OBJS) $(SERVER_OBJS) | $(BIN)
	$(HIP_ENV) $(HIPCC) $(HIPFLAGS_WGP) -Wl,-rpath,$(ROCM_PATH)/lib $^ -lpcre2-8 -pthread -o $@

# --- CLI Tools ---

$(BIN)/goss-ledger-cli: engine/src/goss2_ledger_cli.cpp $(ALL_CORE_HDRS) | $(BIN)
	$(CPU_ENV) $(CXX) $(CXXFLAGS) $< -o $@

$(BIN)/goss-verify: packers/goss_verify.cpp $(GOSS_HEADERS) engine/include/goss2_trunk_probe.hpp | $(BIN)
	$(CPU_ENV) $(CXX) $(CXXFLAGS) $< -o $@

# --- Unified Eval Binaries ---

$(BUILD)/eval/goss_eval.o: eval/src/goss_eval.cpp $(ALL_CORE_HDRS) | $(BUILD)/eval
	$(HIP_ENV) $(HIPCC) $(HIPFLAGS_WGP) -c $< -o $@

$(BIN)/goss-eval: $(BUILD)/eval/goss_eval.o $(KERNEL_OBJS) $(ENGINE_OBJS) | $(BIN)
	$(HIP_ENV) $(HIPCC) $(HIPFLAGS_WGP) -Wl,-rpath,$(ROCM_PATH)/lib $^ -pthread -o $@

$(BUILD)/eval/goss_bench_eval.o: eval/src/goss_bench_eval.cpp $(ALL_CORE_HDRS) $(FRONT_HEADERS) | $(BUILD)/eval
	$(HIP_ENV) $(HIPCC) $(HIPFLAGS_WGP) $(INC_FRONT) -c $< -o $@

$(BIN)/goss-bench-eval: $(BUILD)/eval/goss_bench_eval.o $(KERNEL_OBJS) $(ENGINE_OBJS) $(BUILD)/frontend/goss_tokenizer.o | $(BIN)
	$(HIP_ENV) $(HIPCC) $(HIPFLAGS_WGP) -Wl,-rpath,$(ROCM_PATH)/lib $^ -lpcre2-8 -pthread -o $@

# --- CPU Tests ---

$(BUILD)/tests/goss2-stage0-test: tests/cpu/goss2_stage0_test.cpp $(ALL_CORE_HDRS) | $(BUILD)/tests
	$(CPU_ENV) $(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/tests/goss2-stage0-test-san: tests/cpu/goss2_stage0_test.cpp $(ALL_CORE_HDRS) | $(BUILD)/tests
	$(CPU_ENV) $(CXX) $(SANFLAGS) $< -o $@

$(BUILD)/tests/goss-container-test: tests/cpu/goss_container_test.cpp $(GOSS_HEADERS) | $(BUILD)/tests
	$(CPU_ENV) $(CXX) $(TEST_CFLAGS) $< -o $@

$(BUILD)/tests/goss-digest-test: tests/cpu/goss_digest_test.cpp $(GOSS_HEADERS) | $(BUILD)/tests
	$(CPU_ENV) $(CXX) $(TEST_CFLAGS) $< -o $@

$(BUILD)/tests/goss-request-test: tests/cpu/goss_request_test.cpp $(GOSS_HEADERS) $(FRONT_HEADERS) | $(BUILD)/tests
	$(CPU_ENV) $(CXX) $(TEST_CFLAGS) $< -o $@

$(BUILD)/tests/goss-tools-test: tests/cpu/goss_tools_test.cpp $(BUILD)/frontend/goss_tokenizer.o $(GOSS_HEADERS) $(FRONT_HEADERS) | $(BUILD)/tests
	$(CPU_ENV) $(CXX) $(TEST_CFLAGS) $< $(BUILD)/frontend/goss_tokenizer.o -lpcre2-8 -o $@

$(BUILD)/tests/goss-stream-test: tests/cpu/goss_stream_test.cpp $(BUILD)/frontend/goss_tokenizer.o $(GOSS_HEADERS) $(FRONT_HEADERS) | $(BUILD)/tests
	$(CPU_ENV) $(CXX) $(TEST_CFLAGS) $< $(BUILD)/frontend/goss_tokenizer.o -lpcre2-8 -o $@

$(BUILD)/tests/goss-penalty-test: tests/cpu/goss_penalty_test.cpp $(GOSS_HEADERS) $(FRONT_HEADERS) | $(BUILD)/tests
	$(CPU_ENV) $(CXX) $(TEST_CFLAGS) $< -o $@

$(BUILD)/tests/goss-sampler-test: tests/cpu/goss_sampler_test.cpp $(GOSS_HEADERS) $(FRONT_HEADERS) | $(BUILD)/tests
	$(CPU_ENV) $(CXX) $(TEST_CFLAGS) -Wpedantic $< -o $@

$(BUILD)/tests/goss-sampler-test-san: tests/cpu/goss_sampler_test.cpp $(GOSS_HEADERS) $(FRONT_HEADERS) | $(BUILD)/tests
	$(CPU_ENV) $(CXX) $(SANFLAGS) $(INC_FRONT) $< -o $@

# --- Gates ---

audit: $(KERNEL_OBJS)
	@$(CPU_ENV) $(PYTHON) tools/audit_hsaco.py --rocm $(ROCM_PATH) -q $(AUDIT_SPECS)

release-check: server tools eval audit
	@$(CPU_ENV) $(PYTHON) tools/verify_release.py --rocm $(ROCM_PATH)

check: tools eval $(CPU_TEST_BINS)
	$(CPU_ENV) ./$(BUILD)/tests/goss2-stage0-test
	$(CPU_ENV) ./$(BUILD)/tests/goss2-stage0-test-san
	$(CPU_ENV) ./$(BUILD)/tests/goss-container-test
	$(CPU_ENV) ./$(BUILD)/tests/goss-digest-test
	$(CPU_ENV) ./$(BUILD)/tests/goss-request-test
	$(CPU_ENV) ./$(BUILD)/tests/goss-tools-test
	$(CPU_ENV) ./$(BUILD)/tests/goss-stream-test
	$(CPU_ENV) ./$(BUILD)/tests/goss-penalty-test
	$(CPU_ENV) ./$(BUILD)/tests/goss-sampler-test
	$(CPU_ENV) ./$(BUILD)/tests/goss-sampler-test-san
	$(CPU_ENV) ./$(BIN)/goss-ledger-cli
	$(CPU_ENV) $(PYTHON) tests/cpu/test_packers.py
	$(CPU_ENV) $(PYTHON) tests/cpu/test_eval_suite.py

clean:
	rm -rf $(BUILD) $(BIN)
