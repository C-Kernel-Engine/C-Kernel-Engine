# GCC is the correctness-certified default, even when Intel oneAPI is installed.
# Qwen3-VL parity demonstrated that compiler-dependent contraction and reduction
# choices can change logits and eventually greedy tokens. ICX can still be used
# as an explicit performance experiment (`make CC=icx` or
# `CK_V8_COMPILER=icx`), but it must pass the same numerical contracts before a
# provider compiled with it is promoted. ICX-built binaries also depend on the
# Intel runtime, for example `libimf.so`.
#
# Explicit compiler selection:
#   make CC=gcc
#   make CC=icx CXX=icpx

# Detect Intel oneAPI compilers for explicit CC=icx builds.
ICX_CXX := $(shell command -v icpx 2>/dev/null)
ICX_CC := $(shell command -v icx 2>/dev/null)

# Keep the repository default deterministic and parity-certified. Environment
# exports do not override this policy; use a command-line assignment for an
# intentional compiler experiment.
ifneq ($(filter default environment,$(origin CC)),)
    CC := gcc
endif

# Handle CC=cc (some environments export this - reset to gcc)
ifeq ($(CC),cc)
    CC := gcc
    CXX := g++
endif

# If user explicitly set CC=icx, also set CXX
ifneq ($(findstring icx,$(CC)),)
    CXX ?= icpx
endif

# Return a compiler flag only when the selected compiler accepts it. This keeps
# host CPU feature detection from adding flags that older GCC/Clang/icx releases
# or non-x86 toolchains do not understand.
CK_COMPILER_PROBE_DIR ?= $(if $(CK_V8_TMPDIR),$(CK_V8_TMPDIR),$(if $(TMPDIR),$(TMPDIR),/tmp))
cc-option = $(shell probe="$(CK_COMPILER_PROBE_DIR)/ck_cc_flag_test.$$$$.o"; mkdir -p "$(CK_COMPILER_PROBE_DIR)" >/dev/null 2>&1 && printf 'int main(void){return 0;}\n' | TMPDIR="$(CK_COMPILER_PROBE_DIR)" $(CC) $(1) -x c - -c -o "$$probe" >/dev/null 2>&1 && rm -f "$$probe" && echo $(1) || { rm -f "$$probe"; true; })
cc-options = $(strip $(foreach flag,$(1),$(call cc-option,$(flag))))

# OpenMP is opt-in for runtime stability (v6.6 uses threadpool parallelism).
# Enable explicitly when needed:
#   make CK_ENABLE_OPENMP=1
CK_ENABLE_OPENMP ?= 0
OPENMP_FLAG :=
ifeq ($(CK_ENABLE_OPENMP),1)
OPENMP_FLAG := -fopenmp
ifneq (,$(findstring icc,$(CC)))
OPENMP_FLAG := -qopenmp
endif
ifneq (,$(findstring icx,$(CC)))
OPENMP_FLAG := -qopenmp
endif
endif
# You can override AVX/arch flags from the environment if needed, e.g.:
#   make AVX_FLAGS="-mavx2"
#   make AVX_FLAGS=""            # scalar build
# Detect host architecture so we can avoid compiling x86-only kernels on ARM.
UNAME_M := $(shell uname -m 2>/dev/null)
IS_X86_ARCH := $(filter x86_64 amd64 i386 i486 i586 i686,$(UNAME_M))
IS_ARM_ARCH := $(filter aarch64 arm64 armv7l armv8l,$(UNAME_M))
ARCH_DEFINES :=
ifneq ($(IS_X86_ARCH),)
ARCH_DEFINES += -DCK_TARGET_X86=1
endif
ifneq ($(IS_ARM_ARCH),)
ARCH_DEFINES += -DCK_TARGET_ARM=1
endif
# Get ALL flags lines (AVX-512/AMX might be on subsequent lines).
CPU_FLAGS := $(if $(IS_X86_ARCH),$(shell grep '^flags' /proc/cpuinfo | tr '\n' ' ' 2>/dev/null),)
# Detect FMA support
ifneq (,$(findstring fma,$(CPU_FLAGS)))
FMA_FLAGS := $(call cc-option,-mfma)
else
FMA_FLAGS :=
endif

# Detect AVX level and set appropriate flags for the compiler
# Intel icx uses -x<target> or -xHost, GCC uses -mavx*
DEFAULT_AVX_FLAGS_GCC :=
DEFAULT_AVX_FLAGS_INTEL :=

# Check CPU capabilities
AVX512_SUPPORT := $(findstring avx512f,$(CPU_FLAGS))
AVX2_SUPPORT := $(findstring avx2,$(CPU_FLAGS))
AVX_SUPPORT := $(findstring avx,$(CPU_FLAGS))
F16C_SUPPORT := $(findstring f16c,$(CPU_FLAGS))
AVX_VNNI_SUPPORT := $(findstring avx_vnni,$(CPU_FLAGS))
AVX_VNNI_ALT_SUPPORT := $(findstring avxvnni,$(CPU_FLAGS))
AVX_VNNI_INT16_SUPPORT := $(findstring avx_vnni_int16,$(CPU_FLAGS))
SSE41_SUPPORT := $(findstring sse4_1,$(CPU_FLAGS))
AMX_SUPPORT := $(findstring amx_tile,$(CPU_FLAGS))
AMX_INT8_SUPPORT := $(findstring amx_int8,$(CPU_FLAGS))
AMX_BF16_SUPPORT := $(findstring amx_bf16,$(CPU_FLAGS))
AVX512_BASE_FLAGS_GCC := -mavx512f -mavx512bw -mavx512dq -mavx512vl
AVX512_BASE_FLAGS_GCC_SUPPORTED := $(call cc-options,$(AVX512_BASE_FLAGS_GCC))
AVX2_BASE_FLAGS_GCC_SUPPORTED := $(call cc-option,-mavx2)
AVX_BASE_FLAGS_GCC_SUPPORTED := $(call cc-option,-mavx)
F16C_FLAGS_SUPPORTED := $(call cc-option,-mf16c)
AVX_VNNI_FLAGS_SUPPORTED := $(call cc-option,-mavxvnni)
AVX_VNNI_INT16_FLAGS_SUPPORTED := $(call cc-option,-mavxvnniint16)
NATIVE_TUNE_FLAGS_SUPPORTED := $(call cc-option,-mtune=native)
NO_MATH_ERRNO_FLAGS_SUPPORTED := $(call cc-option,-fno-math-errno)
AVX512_BASE_FLAGS_INTEL := -xcore-avx512 -mavx512f -mavx512bw -mavx512dq -mavx512vl
AVX512_BASE_FLAGS_INTEL_SUPPORTED := $(call cc-options,$(AVX512_BASE_FLAGS_INTEL))
AVX2_BASE_FLAGS_INTEL_SUPPORTED := $(call cc-option,-xAVX2)
AVX_BASE_FLAGS_INTEL_SUPPORTED := $(call cc-option,-xAVX)
SSE41_BASE_FLAGS_SUPPORTED := $(call cc-options,-msse4.1 -mssse3)

# GCC flags (used when CC=gcc/clang)
ifneq (,$(AVX512_SUPPORT))
ifeq ($(AVX512_BASE_FLAGS_GCC_SUPPORTED),$(AVX512_BASE_FLAGS_GCC))
# Full AVX-512 requires F, BW, DQ for all kernels (including _mm512_extractf32x8_ps)
DEFAULT_AVX_FLAGS_GCC := $(AVX512_BASE_FLAGS_GCC_SUPPORTED) $(FMA_FLAGS)
ifneq (,$(findstring avx512vnni,$(CPU_FLAGS)))
DEFAULT_AVX_FLAGS_GCC += $(call cc-option,-mavx512vnni)
endif
ifneq (,$(findstring avx512_vnni,$(CPU_FLAGS)))
DEFAULT_AVX_FLAGS_GCC += $(call cc-option,-mavx512vnni)
endif
ifneq (,$(findstring avx512_bf16,$(CPU_FLAGS)))
DEFAULT_AVX_FLAGS_GCC += $(call cc-option,-mavx512bf16)
endif
ifneq (,$(AMX_SUPPORT))
DEFAULT_AVX_FLAGS_GCC += $(call cc-option,-mamx-tile)
endif
ifneq (,$(AMX_INT8_SUPPORT))
DEFAULT_AVX_FLAGS_GCC += $(call cc-option,-mamx-int8)
endif
ifneq (,$(AMX_BF16_SUPPORT))
DEFAULT_AVX_FLAGS_GCC += $(call cc-option,-mamx-bf16)
endif
else ifneq (,$(AVX2_SUPPORT))
DEFAULT_AVX_FLAGS_GCC := $(AVX2_BASE_FLAGS_GCC_SUPPORTED) $(FMA_FLAGS)
endif
else ifneq (,$(AVX2_SUPPORT))
ifneq (,$(AVX2_BASE_FLAGS_GCC_SUPPORTED))
DEFAULT_AVX_FLAGS_GCC := $(AVX2_BASE_FLAGS_GCC_SUPPORTED) $(FMA_FLAGS)
endif
else ifneq (,$(AVX_SUPPORT))
ifneq (,$(AVX_BASE_FLAGS_GCC_SUPPORTED))
DEFAULT_AVX_FLAGS_GCC := $(AVX_BASE_FLAGS_GCC_SUPPORTED) $(FMA_FLAGS)
endif
else ifneq (,$(SSE41_SUPPORT))
ifeq ($(SSE41_BASE_FLAGS_SUPPORTED),-msse4.1 -mssse3)
DEFAULT_AVX_FLAGS_GCC := $(SSE41_BASE_FLAGS_SUPPORTED)
endif
endif
ifneq (,$(AVX_VNNI_SUPPORT))
DEFAULT_AVX_FLAGS_GCC += $(AVX_VNNI_FLAGS_SUPPORTED)
endif
ifneq (,$(AVX_VNNI_ALT_SUPPORT))
DEFAULT_AVX_FLAGS_GCC += $(AVX_VNNI_FLAGS_SUPPORTED)
endif
ifneq (,$(AVX_VNNI_INT16_SUPPORT))
DEFAULT_AVX_FLAGS_GCC += $(AVX_VNNI_INT16_FLAGS_SUPPORTED)
endif
ifneq (,$(F16C_SUPPORT))
DEFAULT_AVX_FLAGS_GCC += $(F16C_FLAGS_SUPPORTED)
endif

# Intel icx flags - use -xHost to auto-detect CPU, or -xAVX2 for Ivy Bridge
# -xHost auto-detects but generates code for the BUILD machine's CPU
# Since we might build on a different machine, use explicit targeting
ifneq (,$(AVX512_SUPPORT))
ifeq ($(AVX512_BASE_FLAGS_INTEL_SUPPORTED),$(AVX512_BASE_FLAGS_INTEL))
# AVX-512 baseline plus Xeon extensions when present. Explicit -m flags keep
# feature macros visible to per-kernel dispatch code under icx.
DEFAULT_AVX_FLAGS_INTEL := $(AVX512_BASE_FLAGS_INTEL_SUPPORTED)
ifneq (,$(findstring avx512vnni,$(CPU_FLAGS)))
DEFAULT_AVX_FLAGS_INTEL += $(call cc-option,-mavx512vnni)
endif
ifneq (,$(findstring avx512_vnni,$(CPU_FLAGS)))
DEFAULT_AVX_FLAGS_INTEL += $(call cc-option,-mavx512vnni)
endif
ifneq (,$(findstring avx512_bf16,$(CPU_FLAGS)))
DEFAULT_AVX_FLAGS_INTEL += $(call cc-option,-mavx512bf16)
endif
ifneq (,$(AMX_SUPPORT))
DEFAULT_AVX_FLAGS_INTEL += $(call cc-option,-mamx-tile)
endif
ifneq (,$(AMX_INT8_SUPPORT))
DEFAULT_AVX_FLAGS_INTEL += $(call cc-option,-mamx-int8)
endif
ifneq (,$(AMX_BF16_SUPPORT))
DEFAULT_AVX_FLAGS_INTEL += $(call cc-option,-mamx-bf16)
endif
else ifneq (,$(AVX2_SUPPORT))
DEFAULT_AVX_FLAGS_INTEL := $(AVX2_BASE_FLAGS_INTEL_SUPPORTED)
endif
else ifneq (,$(AVX2_SUPPORT))
# Ivy Bridge/Skylake or newer - use AVX2
DEFAULT_AVX_FLAGS_INTEL := $(AVX2_BASE_FLAGS_INTEL_SUPPORTED)
else ifneq (,$(AVX_SUPPORT))
DEFAULT_AVX_FLAGS_INTEL := $(AVX_BASE_FLAGS_INTEL_SUPPORTED)
else ifneq (,$(SSE41_SUPPORT))
ifeq ($(SSE41_BASE_FLAGS_SUPPORTED),-msse4.1 -mssse3)
DEFAULT_AVX_FLAGS_INTEL := $(SSE41_BASE_FLAGS_SUPPORTED)
endif
else
# Older CPUs
DEFAULT_AVX_FLAGS_INTEL :=
endif
ifneq (,$(F16C_SUPPORT))
DEFAULT_AVX_FLAGS_INTEL += $(F16C_FLAGS_SUPPORTED)
endif
ifneq (,$(AVX_VNNI_SUPPORT))
DEFAULT_AVX_FLAGS_INTEL += $(AVX_VNNI_FLAGS_SUPPORTED)
endif
ifneq (,$(AVX_VNNI_ALT_SUPPORT))
DEFAULT_AVX_FLAGS_INTEL += $(AVX_VNNI_FLAGS_SUPPORTED)
endif
ifneq (,$(AVX_VNNI_INT16_SUPPORT))
DEFAULT_AVX_FLAGS_INTEL += $(AVX_VNNI_INT16_FLAGS_SUPPORTED)
endif

# Use appropriate flags based on compiler
ifneq (,$(findstring icx,$(CC)))
AVX_FLAGS ?= $(DEFAULT_AVX_FLAGS_INTEL)
else
AVX_FLAGS ?= $(DEFAULT_AVX_FLAGS_GCC)
endif

# Detect SSSE3 support (needed for _mm_maddubs_epi16 etc.)
ifneq (,$(findstring ssse3,$(CPU_FLAGS)))
SSSE3_FLAGS := $(call cc-option,-mssse3)
else
SSSE3_FLAGS :=
endif

WARNING_FLAGS := -Wall
ifeq ($(CK_ENABLE_OPENMP),0)
WARNING_FLAGS += -Wno-unknown-pragmas
endif
ifneq ($(IS_ARM_ARCH),)
WARNING_FLAGS += -Wno-unused-function
endif

INCLUDES := -Iinclude
# Opt-in ARM ISA flags for the engine library. Default stays baseline
# armv8-a (NEON is mandatory on AArch64, so NEON kernel paths are always
# compiled). CK_ARM_NATIVE=1 adds -march=native where the compiler recognizes
# the host CPU; on hosts it does not (e.g. gcc 13 on Cortex-X925/GB10, which
# silently falls back to armv8-a), pass an explicit CK_ARM_ARCH instead, e.g.
#   make CK_ARM_ARCH="armv9-a+sve2+dotprod+i8mm+bf16"   # NVIDIA GB10
#   make CK_ARM_ARCH="armv8.2-a+dotprod"                # Neoverse N1/N2 CI
ARM_ARCH_FLAGS :=
ifeq ($(CK_ARM_Q5K_STRIDED),1)
ifeq ($(IS_ARM_ARCH),)
$(error CK_ARM_Q5K_STRIDED requires an AArch64 build)
endif
ARCH_DEFINES += -DCK_ARM_Q5K_STRIDED=1
endif
ifneq ($(IS_ARM_ARCH),)
ifeq ($(CK_ARM_NATIVE),1)
ARM_ARCH_FLAGS := $(call cc-option,-march=native)
endif
ifdef CK_ARM_ARCH
ARM_ARCH_FLAGS := $(call cc-option,-march=$(CK_ARM_ARCH))
endif
endif
CFLAGS  := -O3 -fPIC $(OPENMP_FLAG) $(WARNING_FLAGS) $(ARCH_DEFINES) $(AVX_FLAGS) $(SSSE3_FLAGS) $(ARM_ARCH_FLAGS) $(NATIVE_TUNE_FLAGS_SUPPORTED) $(NO_MATH_ERRNO_FLAGS_SUPPORTED) $(INCLUDES)
CXX ?= g++
BENCH_CC ?= gcc
BENCH_CXX ?= $(CXX)

BUILD_DIR := build
BUILD_STAMP := $(BUILD_DIR)/.ck_build_flags
V8_QWEN3VL_MODEL ?= hf://Qwen/Qwen3-VL-8B-Instruct-GGUF/Qwen3VL-8B-Instruct-Q4_K_M.gguf
V8_QWEN3VL_MMPROJ ?= $(CURDIR)/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf
V8_QWEN3VL_CACHE_DIR ?= /opt/app-root/src/.cache/ck-engine-v8/models/Qwen--Qwen3-VL-8B-Instruct-GGUF
V8_QWEN3VL_CACHED_MODEL ?= $(V8_QWEN3VL_CACHE_DIR)/Qwen3VL-8B-Instruct-Q4_K_M.gguf
V8_QWEN3VL_CACHED_MMPROJ ?= $(V8_QWEN3VL_CACHE_DIR)/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf
V8_QWEN3VL_IMAGE ?= version/v8/test_assets/v8_vision_doc_card_72.ppm
V8_QWEN3VL_MAX_TOKENS ?= 32
V8_QWEN3VL_OCR_IMAGE ?= version/v8/test_assets/v8_ocr_clean_text.ppm
V8_QWEN3VL_OCR_PROMPT ?= Read the text in this image. Return only the visible text.
V8_QWEN3VL_OCR_MAX_TOKENS ?= 8
V8_QWEN3VL_OCR_IMAGE_MIN_TOKENS ?= 128
V8_QWEN3VL_OCR_IMAGE_MAX_TOKENS ?=
V8_QWEN3VL_ENCODER_PARITY_SUMMARY ?= build/sdpr_ck_ocr_report_full/summary.json
V8_QWEN3VL_ENCODER_PARITY_OUTPUT ?= build/qwen3vl_encoder_prefix_parity
V8_QWEN3VL_ENCODER_PARITY_RUNTIME ?= /tmp/qwen3vl_encoder_prefix_runtime
V8_QWEN3VL_ENCODER_PARITY_LIMIT ?= 10
V8_QWEN3VL_ENCODER_PARITY_IMAGE_MAX_TOKENS ?= 1024
V8_QWEN3VL_ENCODER_PARITY_MIN_COSINE ?= 0.99
V8_QWEN3VL_ENCODER_PARITY_MAX_RMSE ?= 0.03
V8_QWEN3VL_ENCODER_PARITY_LLAMA_FLASH_ATTN ?= enabled
V8_QWEN3VL_ENCODER_PARITY_LLAMA_CPP_ROOT ?= /opt/app-root/src/Software/llama.cpp
V8_QWEN3VL_METHODICAL_MMPROJ ?= $(V8_QWEN3VL_CACHED_MMPROJ)
V8_QWEN3VL_METHODICAL_IMAGE ?= $(V8_QWEN3VL_IMAGE)
V8_QWEN3VL_METHODICAL_LAYERS ?= 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26
V8_QWEN3VL_METHODICAL_WORKDIR ?= build/qwen3vl_methodical_parity
V8_VISION_ENCODER_FAMILY ?= qwen3vl
V8_VISION_ENCODER_MODE ?= all
V8_VISION_ENCODER_OUTPUT ?= build/vision_encoder_accuracy
V8_VISION_ENCODER_THREADS ?= 20
V8_VISION_ENCODER_REQUIRE_ARTIFACTS ?= 0
V8_VISION_ENCODER_ALLOW_NON_AVX512 ?= 0
V8_VISION_ENCODER_FULL_LAYERS ?= 0
V8_VISION_ENCODER_KEEP_ARTIFACTS ?= 0
V8_QWEN3VL_BF16_CHECKPOINT ?=
V8_QWEN3VL_BF16_RUNTIME ?=
V8_QWEN3VL_BF16_WEIGHTS ?=
V8_GEMMA4_MODEL ?= hf://unsloth/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_K_M.gguf
V8_GEMMA4_MMPROJ ?= hf://unsloth/gemma-4-E4B-it-GGUF/mmproj-F16.gguf
V8_GEMMA4_CACHE_DIR ?= /opt/app-root/src/.cache/ck-engine-v8/models/unsloth--gemma-4-E4B-it-GGUF
V8_GEMMA4_CACHED_MODEL ?= $(V8_GEMMA4_CACHE_DIR)/gemma-4-E4B-it-Q4_K_M.gguf
V8_GEMMA4_CACHED_MMPROJ ?= $(V8_GEMMA4_CACHE_DIR)/mmproj-F16.gguf
V8_GEMMA4_MIN_MEM_GB ?= 50
V8_GEMMA4_CONTEXT ?= 2048
V8_GEMMA4_MAX_TOKENS ?= 64
V8_GEMMA4_PROMPT ?= Give me a short example of C code.
V8_GEMMA4_CERT_WORK_ROOT ?= $(HOME)/.cache/ck-engine-v8/nightly/gemma4-certification
V8_GEMMA4_CERT_REPORT ?= build/v8_gemma4_certification/summary.json
V8_GEMMA4_CERT_THREADS ?= 16
V8_GEMMA4_VISION_CONTEXT ?= 1024
V8_GEMMA4_VISION_MAX_TOKENS ?= 8
V8_GEMMA4_VISION_IMAGE ?= version/v8/test_assets/v8_vision_doc_card_72.ppm
V8_GEMMA4_VISION_PROMPT ?= Explain this image.
V8_NEMOTRON9_MODEL ?= hf://bartowski/nvidia_NVIDIA-Nemotron-Nano-9B-v2-GGUF/nvidia_NVIDIA-Nemotron-Nano-9B-v2-Q4_K_M.gguf
V8_NEMOTRON9_MIN_MEM_GB ?= 16
V8_NEMOTRON9_CONTEXT ?= 2048
V8_NEMOTRON9_MAX_TOKENS ?= 64
V8_NEMOTRON9_PROMPT ?= Give me a concise example of C code.
V8_NEMOTRON9_CERT_WORK_ROOT ?= $(HOME)/.cache/ck-engine-v8/nightly/nemotron9-certification
V8_NEMOTRON9_CERT_REPORT_ROOT ?= build/v8_nemotron9_certification
V8_GLM4_MODEL ?= hf://unsloth/GLM-4-9B-0414-GGUF/GLM-4-9B-0414-Q4_K_M.gguf
V8_GLM4_MIN_MEM_GB ?= 70
V8_GLM4_CONTEXT ?= 1024
V8_GLM4_MAX_TOKENS ?= 64
V8_GLM4_PROMPT ?= Give me a concise example of C, Python, and SQL code.
V8_KIMI_MODEL ?=
V8_KIMI_MIN_MEM_GB ?= 40
V8_KIMI_CONTEXT ?= 2048
V8_KIMI_MAX_TOKENS ?= 64
V8_KIMI_PROMPT ?= Give me a concise example of C, Python, and SQL code.
V8_QWEN36_MODEL ?=
V8_QWEN36_MIN_MEM_GB ?= 40
V8_QWEN36_CONTEXT ?= 1034
V8_QWEN36_MAX_TOKENS ?= 256
V8_QWEN36_PROMPT ?= Give me a detailed explanation with working examples of C, Python, and SQL code.
V8_QWEN36_COMPILER ?= icx

# =============================================================================
# Intel oneAPI Integration (MKL / oneDNN)
# =============================================================================
# Auto-detection: default to native backend for runtime portability.
# Use MKL/oneDNN explicitly when needed:
#   make USE_MKL=1
#   make USE_ONEDNN=1
# (This avoids pulling Intel OpenMP runtime into default builds.)
USE_NATIVE ?= 1
# Force MKL:    make USE_MKL=1
# Force oneDNN: make USE_ONEDNN=1

ONEAPI_ROOT ?= /opt/intel/oneapi

# MKL paths
MKL_ROOT ?= $(ONEAPI_ROOT)/mkl/latest
MKL_INC := $(MKL_ROOT)/include
MKL_LIB := $(MKL_ROOT)/lib/intel64

# Auto-detect MKL availability
MKL_AVAILABLE := $(wildcard $(MKL_INC)/mkl.h)

# Auto-enable MKL if available and not explicitly using native/oneDNN
ifndef USE_NATIVE
ifndef USE_ONEDNN
ifndef USE_MKL
ifneq ($(MKL_AVAILABLE),)
USE_MKL := 1
endif
endif
endif
endif

# oneDNN paths
# Prefer oneAPI if installed; otherwise default to /usr/local (typical from-source install).
DNNL_ROOT_WAS_EXPLICIT := $(if $(filter undefined,$(origin DNNL_ROOT)),,1)
DNNL_INC_WAS_EXPLICIT := $(if $(filter undefined,$(origin DNNL_INC)),,1)
DNNL_LIB_WAS_EXPLICIT := $(if $(filter undefined,$(origin DNNL_LIB)),,1)
DNNL_ROOT ?= $(if $(wildcard $(ONEAPI_ROOT)/dnnl/latest/include/dnnl.h),$(ONEAPI_ROOT)/dnnl/latest,/usr/local)
DNNL_INC ?= $(DNNL_ROOT)/include
DNNL_LIB ?= $(DNNL_ROOT)/lib

DNNL_HPP := $(wildcard $(DNNL_INC)/dnnl.hpp)

# Add MKL support
ifdef USE_MKL
    # Intel compiler runtime library (libimf.so, etc.) needed by MKL
    INTEL_COMPILER_LIB := $(ONEAPI_ROOT)/compiler/latest/lib
    CFLAGS += -DUSE_MKL -I$(MKL_INC)
    LDFLAGS += -L$(MKL_LIB) -lmkl_rt -Wl,-rpath,$(MKL_LIB)
    LDFLAGS += -L$(INTEL_COMPILER_LIB) -Wl,-rpath,$(INTEL_COMPILER_LIB)
    $(if $(filter %-discover %-discovery performance-ledger show-ai-families ai-compatibility,$(MAKECMDGOALS)),,$(info Building with Intel MKL backend for GEMM))
endif

# Add oneDNN support
ifdef USE_ONEDNN
    # Prefer /usr/local OpenMP-based oneDNN over Intel oneAPI SYCL version only
    # for auto-detected builds. Explicit roots/paths identify a numerical
    # provider runtime and must not be silently replaced.
    DNNL_LOCAL := $(wildcard /usr/local/lib/libdnnl.so)
    ifeq ($(DNNL_ROOT_WAS_EXPLICIT)$(DNNL_INC_WAS_EXPLICIT)$(DNNL_LIB_WAS_EXPLICIT),)
    ifdef DNNL_LOCAL
        DNNL_INC := /usr/local/include
        DNNL_LIB := /usr/local/lib
    else
        # Intel compiler runtime library (libimf.so, etc.) needed by oneAPI oneDNN
        INTEL_COMPILER_LIB := $(ONEAPI_ROOT)/compiler/latest/lib
        LDFLAGS += -L$(INTEL_COMPILER_LIB) -Wl,-rpath,$(INTEL_COMPILER_LIB)
    endif
    endif
    CFLAGS += -DUSE_ONEDNN -I$(DNNL_INC)
    LDFLAGS += -L$(DNNL_LIB) -ldnnl -Wl,-rpath,$(DNNL_LIB)
    $(if $(filter %-discover %-discovery performance-ledger show-ai-families ai-compatibility,$(MAKECMDGOALS)),,$(info Building with Intel oneDNN backend for GEMM))
endif

# Default message
ifndef USE_MKL
ifndef USE_ONEDNN
ifneq ($(IS_ARM_ARCH),)
    $(if $(filter %-discover %-discovery performance-ledger show-ai-families ai-compatibility,$(MAKECMDGOALS)),,$(info Building with native ARM/generic kernels for GEMM))
else
    $(if $(filter %-discover %-discovery performance-ledger show-ai-families ai-compatibility,$(MAKECMDGOALS)),,$(info Building with native AVX kernels for GEMM))
endif
endif
endif

SRCS_v2 := src/v2_legacy/ckernel_ir_v2.c \
            src/v2_legacy/ckernel_ir_v2_builder.c \
            src/v2_legacy/ckernel_ir_v2_lower.c \
            src/v2_legacy/ckernel_codegen_v2.c \
            src/v2_legacy/ckernel_codegen_v2_struct.c \
            src/v2_legacy/ckernel_codegen_v2_dispatch.c \
            src/v2_legacy/ckernel_codegen_v2_schedule.c \
            src/v2_legacy/ckernel_codegen_v2_sections.c \
            src/v2_legacy/ck_tokenizer_v2.c \

SRCS_v4 := src/ckernel_model_load_v4.c \

SRCS    := src/backend_native.c \
           src/ckernel_ir.c \
           src/ckernel_codegen.c \
           src/ckernel_kernel_specs.c \
           src/ckernel_mem_plan.c \
           src/ckernel_alloc.c \
           src/ckernel_strict.c \
           src/ckernel_registry.c \
           src/ckernel_orchestration.c \
           src/ckernel_model_layout.c \
           src/ckernel_model_load.c \
           src/ck_tokenizer.c \
           src/cpu_features.c \
            src/kernels/gemm_kernels.c \
           src/kernels/gemm_fused_kernels.c \
           src/kernels/mlp_fused_decode.c \
            src/kernels/fused/prefill_fused_gemm.c \
            src/kernels/fused/mega_fused_attention_avx.c \
            src/kernels/fused/mega_fused_attention_prefill.c \
            src/kernels/fused/mega_fused_attention_prefill_q8_0.c \
            src/kernels/fused/mega_fused_outproj_mlp_prefill.c \
            src/kernels/fused/gemv_fused_quant_bias.c \
            src/kernels/gemm_head_major_output.c \
            src/kernels/layout_kernels.c \
            src/kernels/gemm_microkernel.c \
	           src/kernels/layernorm_kernels.c \
	           src/kernels/layernorm_rows_checked.c \
	           src/kernels/decision_scoring_backward.c \
	           src/kernels/indexed_rows_train.c \
	           src/kernels/last_valid_row_checked.c \
	           src/kernels/expand_group_row_indices_checked.c \
	           src/kernels/decision_tensor_ops.c \
	           src/kernels/transformer_rows_checked.c \
	           src/kernels/image_plane_ops_checked.c \
	           src/kernels/image_hwc_conv_checked.c \
	           src/kernels/affine_pointwise_checked.c \
	           src/kernels/attention_cross_token_major_checked.c \
	           src/kernels/attention_last_query_prob_trace_f32.c \
	           src/kernels/alignment_attention_dtw_f32.c \
	           src/kernels/gelu_rows_tanh_checked.c \
	           src/kernels/gelu_rows_erf_checked.c \
	           src/kernels/head_backward.c \
	           src/kernels/activation_train.c \
	           src/kernels/projection_bf16_train.c \
	           src/kernels/packed_projection_train.c \
	           src/kernels/grouped_cross_entropy.c \
	           src/kernels/token_span_mean_checked.c \
	           src/kernels/grouped_weighted_rows.c \
	           src/kernels/layernorm_kernels_bf16.c \
	           src/kernels/gelu_kernels.c \
	           src/kernels/geglu_kernels.c \
	           src/kernels/gelu_kernels_bf16.c \
	           src/kernels/softmax_kernels.c \
	           src/kernels/softmax_kernels_bf16.c \
	           src/kernels/attention_kernels.c \
	           src/kernels/attention_kernels_sliding.c \
	           src/kernels/attention_flash_true.c \
	           src/kernels/ssm_kernels.c \
	           src/kernels/hybrid_attention_kernels.c \
	           src/kernels/hyper_connection_kernels.c \
	           src/kernels/qwen4_exp_kernels.c \
	           src/kernels/recurrent_split_kernels.c \
	           src/kernels/recurrent_gate_kernels.c \
	           src/kernels/recurrent_state_kernels.c \
	           src/kernels/recurrent_qk_norm_kernels.c \
	           src/kernels/recurrent_norm_kernels.c \
	           src/kernels/mamba2_kernels.c \
	           src/kernels/deltanet_kernels.c \
	           src/kernels/deltanet_chunked_bf16.c \
	           src/kernels/rwkv7_decode.c \
	           src/kernels/deepseek_kernels.c \
	           src/kernels/gemma4_per_layer_embed.c \
	           src/kernels/logit_kernels.c \
	           src/kernels/attention_decode_fused.c \
	           src/kernels/embedding_kernels.c \
	           src/kernels/embedding_kernels_bf16.c \
	           src/kernels/loss_kernels.c \
	           src/kernels/loss_kernels_bf16.c \
	           src/kernels/mlp_kernels.c \
	           src/kernels/mlp_kernels_bf16.c \
	           src/kernels/rmsnorm_kernels.c \
	            src/kernels/rmsnorm_kernels_bf16.c \
	            src/kernels/rmsnorm_kernels_int8.c \
	            src/kernels/rmsnorm_kernels_int4.c \
	            src/kernels/qk_norm_kernels.c \
	            src/kernels/swiglu_kernels.c \
	           src/kernels/swiglu_kernels_bf16.c \
	           src/kernels/sigmoid_kernels.c \
	           src/kernels/sigmoid_kernels_bf16.c \
	           src/kernels/relu_kernels.c \
	           src/kernels/relu_kernels_bf16.c \
	           src/kernels/vision_kernels.c \
	           src/kernels/vision_kernels_bf16.c \
	           src/kernels/audio_kernels.c src/kernels/audio_filterbank.c src/kernels/audio_fbank_kernels.c \
	           src/kernels/audio_lstm_scan.c \
	           src/kernels/audio_adaptive_layer_norm.c \
	           src/kernels/audio_adain_instance_norm.c \
	           src/kernels/rope_kernels.c \
	           src/kernels/rope_kernels_bf16.c \
	           src/kernels/kv_cache_kernels.c \
	           src/kernels/dequant_kernels.c \
	           src/kernels/gemm_kernels_bf16.c \
	           src/kernels/gemm_kernels_q4_0.c \
	           src/kernels/gemm_kernels_q4_1.c \
	           src/kernels/gemm_kernels_q5_0.c \
	           src/kernels/gemm_kernels_q5_0_sse_v2.c \
	           src/kernels/gemm_kernels_q5_1.c \
	           src/kernels/gemm_kernels_q5_1_q8_1.c \
	           src/kernels/gemm_kernels_q5_k.c \
	           src/kernels/gemm_kernels_q4k.c \
	           src/kernels/gemm_kernels_q4k_sse.c \
	           src/kernels/gemm_kernels_q4k_avx.c \
	           src/kernels/gemm_kernels_q6k.c \
	           src/kernels/gemm_kernels_q6k_sse.c \
	           src/kernels/gemm_kernels_q4k_q8k.c \
	           src/kernels/gemm_kernels_q4k_q8k_avx2.c \
	           src/kernels/gemm_kernels_q4k_q8k_vnni.c \
	           src/kernels/gemm_kernels_amx.c \
	           src/kernels/gemm_kernels_q6k_q8k.c \
	           src/kernels/gemm_batch_int8.c \
	           src/kernels/fused/fused_rmsnorm_linear.c \
	           src/kernels/gemm_kernels_q8_0.c \
	           src/kernels/attention_gqa_ring.c \
	           src/kernels/gemm_kernels_gguf_lowbit.c \
	           src/kernels/gemm_kernels_nvfp4.c \
	           src/kernels/gemm_kernels_q8_0_q8_0_contract.c \
	           src/kernels/gemv_omp.c \
	           src/kernels/quantize_row_q8_k_sse.c \
	           src/kernels/quantize_row_q8_k_avx.c \
	           src/kernels/quantize_row_q8_k_avx2.c \
	           src/kernels/quantize_row_q8_k_avx512.c \
	           src/kernels/fused/rmsnorm_q8_k_fused.c \
	           src/kernels/gemm_kernels_f16.c \
	           src/kernels/optimizer_kernels.c \
	           src/kernels/muon_kernels.c \
	           src/kernels/optimizer_kernels_bf16.c \
	           src/kernels/add_kernels_bf16.c \
	           src/kernels/topk_kernels.c \
	           src/kernels/axpy_kernels.c \
	           src/kernels/fused/rmsnorm_qkv.c \
	           src/kernels/fused/attention_mlp_fused.c \
	           version/v8/src/ck_parallel_decode_v8.c \
	           version/v8/src/ck_parallel_prefill_v8.c \
	           src/ck_threadpool.c \
	           src/ck_topology.c \
           src/ck_parallel_train.c

X86_ONLY_SRCS := src/kernels/gemm_kernels_q5_0_sse_v2.c \
	           src/kernels/gemm_kernels_q4k_sse.c \
	           src/kernels/gemm_kernels_q4k_avx.c \
	           src/kernels/gemm_kernels_q6k_sse.c \
	           src/kernels/gemm_kernels_q4k_q8k_avx2.c \
	           src/kernels/gemm_kernels_amx.c \
	           src/kernels/gemv_omp.c \
	           src/kernels/quantize_row_q8_k_sse.c \
	           src/kernels/quantize_row_q8_k_avx.c \
	           src/kernels/quantize_row_q8_k_avx2.c \
	           src/kernels/quantize_row_q8_k_avx512.c \
	           src/kernels/fused/rmsnorm_q8_k_fused.c

ifneq ($(strip $(IS_ARM_ARCH) $(filter 1,$(CK_SCALAR_KERNELS))),)
SRCS := $(filter-out $(X86_ONLY_SRCS),$(SRCS))
ifeq ($(CK_SCALAR_KERNELS),1)
CFLAGS += -fno-tree-vectorize
endif
AVX_FLAGS :=
SSSE3_FLAGS :=
ARM_ENGINE_LINK_FLAGS := -Wl,-z,defs
endif

# Opt-in llama.cpp-backed engine for strict stitched parity diagnostics.
# This keeps ordinary CK builds independent from a local llama.cpp checkout.
ifdef CK_LLAMA_PARITY_ENGINE
LLAMA_CPP_PARITY_ROOT ?= $(V8_QWEN3VL_ENCODER_PARITY_LLAMA_CPP_ROOT)
SRCS += src/kernels/attention_oracle_ggml.c
CFLAGS += -DCK_ENABLE_LLAMA_CPP_PARITY=1 -I$(LLAMA_CPP_PARITY_ROOT)/ggml/include -I$(LLAMA_CPP_PARITY_ROOT)/ggml/src
$(if $(filter %-discover %-discovery,$(MAKECMDGOALS)),,$(info Building strict llama.cpp-backed parity engine))
endif

QUANT_COMMON_SRCS := src/kernels/dequant_kernels.c \
	src/kernels/gemm_kernels_q4_0.c \
	src/kernels/gemm_kernels_q4_1.c \
	src/kernels/gemm_kernels_q5_0.c \
	src/kernels/gemm_kernels_q5_1.c \
	src/kernels/gemm_kernels_q5_1_q8_1.c \
	src/kernels/gemm_kernels_q4k.c \
	src/kernels/gemm_kernels_q6k.c \
	src/kernels/gemm_kernels_q4k_q8k.c \
	src/kernels/gemm_kernels_q8_0.c \
	src/kernels/gemm_kernels_nvfp4.c \
	src/kernels/gemm_kernels_q8_0_q8_0_contract.c \
	src/kernels/gemm_kernels_f16.c \
	src/ckernel_strict.c \
	src/ck_threadpool.c \
	src/ck_topology.c

QUANT_X86_SRCS := src/kernels/gemm_kernels_q5_0_sse_v2.c \
	src/kernels/gemm_kernels_q4k_sse.c \
	src/kernels/gemm_kernels_q4k_q8k_avx2.c \
	src/kernels/gemm_kernels_q4k_q8k_vnni.c \
	src/kernels/quantize_row_q8_k_sse.c \
	src/kernels/quantize_row_q8_k_avx.c \
	src/kernels/quantize_row_q8_k_avx2.c \
	src/kernels/quantize_row_q8_k_avx512.c

QUANT_SRCS := $(QUANT_COMMON_SRCS)
ifneq ($(IS_ARM_ARCH),)
else
QUANT_SRCS += $(QUANT_X86_SRCS)
endif
LIB          := $(BUILD_DIR)/libckernel_engine.so
LIB_QUANT    := $(BUILD_DIR)/libckernel_quant.so
LIB_GELU     := $(BUILD_DIR)/libckernel_gelu.so
LIB_RMSNORM  := $(BUILD_DIR)/libckernel_rmsnorm.so
LIB_LN       := $(BUILD_DIR)/libckernel_layernorm.so
LIB_SOFT     := $(BUILD_DIR)/libckernel_softmax.so
LIB_SWIGLU   := $(BUILD_DIR)/libckernel_swiglu.so
LIB_SIGMOID  := $(BUILD_DIR)/libckernel_sigmoid.so
LIB_RELU     := $(BUILD_DIR)/libckernel_relu.so
LIB_VISION   := $(BUILD_DIR)/libckernel_vision.so
LIB_AUDIO    := $(BUILD_DIR)/libckernel_audio.so
LIB_ATTENTION := $(BUILD_DIR)/libckernel_attention.so
LIB_ROPE     := $(BUILD_DIR)/libckernel_rope.so
LIB_PARITY   := $(BUILD_DIR)/libck_parity.so
LIB_PARITY_LLAMA := $(BUILD_DIR)/libck_parity_llama.so
LLAMA_CPP_DIR ?= llama.cpp
LLAMA_CPP_ABS = $(abspath $(LLAMA_CPP_DIR))
LLAMA_KERNEL_TEST := $(LLAMA_CPP_DIR)/libggml_kernel_test.so

# Tokenizer library (new - from src/tokenizer/)
SRCS_TOKENIZER := src/tokenizer/murmurhash3.c \
                  src/tokenizer/hash_table.c \
                  src/tokenizer/memory_pool.c \
                  src/tokenizer/utf8.c \
                  src/tokenizer/tokenizer.c \
                  src/tokenizer/tokenizer_spm.c \
                  src/tokenizer/true_bpe.c \
                  src/data_structures/tries/trie.c
LIB_TOKENIZER := $(BUILD_DIR)/libckernel_tokenizer.so

IR_DEMO := $(BUILD_DIR)/ck_ir_demo
IR_V2_DEMO := $(BUILD_DIR)/ck_ir_v2_demo
IR_V2_SCRIPT := scripts/build_ir_v2.py
IR_V4_SCRIPT := scripts/v4/build_ir_v4.py
IR_V4_Q4K_SCRIPT := scripts/v4/build_ir_v4_q4k.py
DEFAULT_CONFIG := version/legacy/v6.6/configs/default.config.json
CONFIG ?= $(DEFAULT_CONFIG)
OUT ?= $(BUILD_DIR)/generated_model.c
IR ?=
IR_V2_OUT ?= $(BUILD_DIR)/ir_v2.json
IR_V2_WEIGHTS ?=
IR_V2_META ?= $(BUILD_DIR)/weights_meta.json
IR_V2_HF ?=
IR_V2_REV ?= main
IR_V2_CTX ?=
IR_V2_KERNEL_DTYPE ?=
IR_V2_ACT_DTYPE ?=
IR_V4_MODEL ?=
IR_V4_CONFIG ?=
IR_V4_PRESET ?=
IR_V4_PREFIX ?=
IR_V4_TOKENS ?=
IR_V4_MODES ?= prefill,decode
IR_V4_EMIT ?= exe
IR_V4_DTYPE ?=
IR_V4_WEIGHTS_HEADER ?=
IR_V4_WEIGHTS_INDEX ?=
IR_V4_KERNEL_SPECS ?=
IR_V4_Q4K_CHECKPOINT ?=
IR_V4_Q4K_GGUF ?=
IR_V4_Q4K_PRESET ?=
IR_V4_Q4K_CONFIG ?=
IR_V4_Q4K_PREFIX ?=
IR_V4_Q4K_MODES ?= prefill,decode
IR_V4_Q4K_TOKENS ?=
IR_V4_Q4K_CONTEXT ?=
IR_V4_Q4K_FUSION ?= off
IR_V4_Q4K_EMIT ?= lib
IR_V4_Q4K_VERBOSE ?=
GGUF ?=
GGUF_OUT ?= $(BUILD_DIR)/gguf_weights.bump
GGUF_CONFIG_OUT ?= $(BUILD_DIR)/gguf_config.json
GGUF_CONTEXT ?=
GGUF_V4_OUT ?= $(BUILD_DIR)/gguf_weights_v4.bump
GGUF_V4_CONFIG_OUT ?= $(BUILD_DIR)/gguf_config_v4.json
GGUF_V4_CONTEXT ?=
HF_V4_CHECKPOINT ?=
HF_V4_OUT ?= $(BUILD_DIR)/weights_v4.bump
HF_V4_CONFIG ?=
HF_V4_DTYPE ?=
HF_V4_CONTEXT ?=
HF_V4_MAP_OUT ?=
TINY_CONFIG ?= tiny.config.json
SMALL_CONFIG ?= small10mb.config.json
TINY_TRAIN_LR ?= 1e-3
TINY_TRAIN_ARGS ?= --dump
TINY_PARITY_ARGS ?=
ALL_TEST_LAYER_ARGS ?= --tokens 256 --embed 64 --heads 4 --kv-heads 2 --intermediate 128 --rope --strict-ref
ALL_TEST_LAYER_TOL ?= 2e-3
SMOLLM_CONFIG ?= smolLM-135.json
SMOLLM_MODEL_DIR ?= $(HOME)/.cache/huggingface/hub/SmolLM-135M
SMOLLM_REPO ?= HuggingFaceTB/SmolLM-135M
SMOLLM_DOWNLOAD ?=
SMOLLM_CONTEXT ?= 2
SMOLLM_DATASET ?= roneneldan/TinyStories
SMOLLM_DATASET_CONFIG ?=
SMOLLM_SPLIT ?= train
SMOLLM_MAX_SAMPLES ?= 4
SMOLLM_TEXT ?= Once upon a time
SMOLLM_TOPK ?= 5
SMOLLM_LAYER ?= 0
SMOLLM_STAGE_TOL ?= 1e-3
SMOLLM_STAGE_DUMP ?=
SMOLLM_BUMP ?= $(BUILD_DIR)/smollm_weights.bin
SMOLLM_OUT_WEIGHTS ?= $(BUILD_DIR)/smollm_weights_after.bin
SMOLLM_MAX_LAYERS ?=

# Linked git worktrees do not normally contain the primary checkout's .venv.
# Reuse that environment before falling back to the system interpreter so
# model lanes do not fail uniformly because optional runtime packages vanished.
CK_GIT_COMMON_DIR := $(shell git rev-parse --path-format=absolute --git-common-dir 2>/dev/null)
CK_LOCAL_VENV_PYTHON ?= .venv/bin/python
CK_PRIMARY_VENV_PYTHON := $(patsubst %/.git,%/.venv/bin/python,$(CK_GIT_COMMON_DIR))
CK_ACTIVE_VENV_PYTHON := $(if $(VIRTUAL_ENV),$(VIRTUAL_ENV)/bin/python)
PYTHON  ?= $(firstword \
	$(wildcard $(CK_LOCAL_VENV_PYTHON)) \
	$(wildcard $(CK_PRIMARY_VENV_PYTHON)) \
	$(wildcard $(CK_ACTIVE_VENV_PYTHON)) \
	python3)
PYTHONFLAGS ?= -B
PY_TESTS := unittest/test_layernorm.py \
            unittest/test_gelu.py \
            unittest/test_softmax.py \
            unittest/test_softmax_backward.py \
            unittest/test_gemm.py \
            unittest/test_q4_k_quantize.py \
            unittest/test_q4_k_q8_k_matvec.py \
            unittest/test_gemm_fused.py \
            unittest/test_gemm_microkernel.py \
            unittest/test_mlp.py \
            unittest/test_rmsnorm.py \
            unittest/test_qk_norm.py \
            tests/test_deltanet.py \
            tests/test_deltanet_pytorch_bf16.py \
            unittest/test_recurrent_conv_state_update.py \
            unittest/test_nemotron_router.py \
            unittest/test_moe_relu2_expert.py \
            unittest/test_mamba2_reference.py \
            unittest/test_deepseek_reference_kernels.py \
            unittest/test_gemma4_assistant_kernels.py \
            unittest/test_swiglu.py \
            unittest/test_fused_swiglu_decode.py \
            unittest/test_fused_attention_decode.py \
            unittest/fusion/test_mega_fused_attention.py \
            unittest/test_sigmoid.py \
            unittest/test_relu.py \
            unittest/test_attention.py \
            unittest/test_attention_full.py \
            unittest/test_attention_sliding_contract.py \
            unittest/test_attention_llama_regular.py \
            unittest/test_attention_flash_prefill_continuation.py \
            unittest/test_attention_backward.py \
            unittest/test_kv_cache_attention.py \
            unittest/test_kv_cache_layer_decode.py \
            unittest/test_rope.py \
            unittest/test_embedding.py \
            unittest/test_cross_entropy.py \
            unittest/test_orchestration_layer.py \
            unittest/test_lm_head_litmus.py \
            unittest/test_optimizer.py \
            unittest/test_gemv_kernels_comprehensive.py \
            unittest/test_fused_rmsnorm_qkv.py \
            unittest/test_prefill_fused_rmsnorm_qkv_quant.py \
            unittest/test_prefill_fused_mlp_quant.py \
            unittest/test_head_major_q5_outproj.py \
            unittest/fusion/test_mega_fused_attention_prefill.py \
            unittest/fusion/test_mega_fused_attention_prefill_q8_0.py \
            unittest/fusion/test_mega_fused_outproj_mlp_prefill.py \
            unittest/test_fused_attention_mlp.py

PY_TESTS_BF16 := unittest/bf16/test_sigmoid_bf16.py \
                unittest/bf16/test_rmsnorm_bf16.py \
                unittest/bf16/test_gemm_backward_bf16.py \
                unittest/bf16/test_mlp_bf16.py \
                unittest/bf16/test_attention_bf16.py \
                unittest/bf16/test_gelu_bf16.py \
                unittest/bf16/test_geglu_bf16.py \
                unittest/bf16/test_layernorm_bf16.py \
                unittest/bf16/test_rope_bf16.py \
                unittest/bf16/test_relu_bf16.py \
                unittest/bf16/test_swiglu_bf16.py \
                unittest/bf16/test_embedding_bf16.py \
                unittest/bf16/test_cross_entropy_bf16.py \
                unittest/bf16/test_vision_position_storage_bf16.py \
                unittest/bf16/test_layernorm_storage_contract_bf16.py \
                unittest/bf16/test_rmsnorm_pytorch_storage_bf16.py \
                unittest/bf16/test_qk_norm_pytorch_storage_bf16.py \
                unittest/bf16/test_muse_glimmer_norms_bf16.py \
                unittest/bf16/test_embedding_bf16_fp32.py \
                unittest/bf16/test_gemm_storage_contract_bf16.py \
                unittest/bf16/test_attention_storage_contract_bf16.py \
                unittest/bf16/test_attention_decode_gqa_pytorch_math_bf16.py \
                unittest/bf16/test_kv_cache_storage_bf16.py \
                unittest/bf16/test_residual_storage_contract_bf16.py \
                unittest/bf16/test_gelu_pytorch_tanh_storage_bf16.py \
                unittest/bf16/test_gelu_pytorch_erf_sleef_storage_bf16.py \
                unittest/bf16/test_swiglu_pytorch_storage_bf16.py \
                unittest/bf16/test_text_mrope_pytorch_bf16.py \
                unittest/bf16/test_text_mrope_positions_pytorch_bf16.py \
                unittest/bf16/test_vision_mrope_pytorch_bf16.py \
                unittest/bf16/test_pytorch_onednn_oracle_contract_bf16.py \
                unittest/bf16/test_qwen3vl_practical_precision_bf16.py
PY_TESTS_BF16_V8 := version/v8/scripts/bf16_safetensors_lowering_guard_v8.py
PY_TESTS_QWEN3VL_BF16_ORACLES := \
                unittest/bf16/test_patch_projection_pytorch_onednn_bf16.py \
                unittest/bf16/test_embedding_bf16_fp32.py \
                unittest/bf16/test_vision_position_storage_bf16.py \
                unittest/bf16/test_layernorm_storage_contract_bf16.py \
                unittest/bf16/test_rmsnorm_pytorch_storage_bf16.py \
                unittest/bf16/test_qk_norm_pytorch_storage_bf16.py \
                unittest/bf16/test_attention_storage_contract_bf16.py \
                unittest/bf16/test_attention_decode_gqa_pytorch_math_bf16.py \
                unittest/bf16/test_residual_storage_contract_bf16.py \
                unittest/bf16/test_kv_cache_storage_bf16.py \
                unittest/bf16/test_gelu_pytorch_tanh_storage_bf16.py \
                unittest/bf16/test_gelu_pytorch_erf_sleef_storage_bf16.py \
                unittest/bf16/test_swiglu_pytorch_storage_bf16.py \
                unittest/bf16/test_text_mrope_pytorch_bf16.py \
                unittest/bf16/test_text_mrope_positions_pytorch_bf16.py \
                unittest/bf16/test_vision_mrope_pytorch_bf16.py \
                unittest/bf16/test_pytorch_onednn_oracle_contract_bf16.py

LITMUS_DEMO_ARGS ?= --vocab 100 --ctx 100 --embed 64 --intermediate 128 --heads 4 --kv-heads 2
LITMUS_DEMO_SVG ?= $(BUILD_DIR)/litmus_report.svg
LITMUS_DEMO_LOG ?= $(BUILD_DIR)/litmus_demo.log
CK_GELU_TOL ?= 1e-7
TEST_ENV :=
ifneq (,$(findstring icx,$(CC)))
CK_GELU_TOL := 1e-6
TEST_ENV += CK_GELU_TOL=$(CK_GELU_TOL)
endif
ifneq (,$(findstring icc,$(CC)))
CK_GELU_TOL := 1e-6
TEST_ENV += CK_GELU_TOL=$(CK_GELU_TOL)
endif
export CK_GELU_TOL

# MKL compatibility: Force SSE code paths on CPUs without AVX-512
# MKL may incorrectly detect AVX-512 support based on processor family
ifdef USE_MKL
ifeq (,$(findstring avx512f,$(CPU_FLAGS)))
TEST_ENV += MKL_DEBUG_CPU_TYPE=5
endif
endif

FLASH_ATTN_LONG_CONTEXTS ?= 51200
FLASH_ATTN_LONG_HEADS ?= 32
FLASH_ATTN_LONG_KV_HEADS ?= $(FLASH_ATTN_LONG_HEADS)
FLASH_ATTN_TILE_K ?= 32
FLASH_ATTN_FAST_EXP ?= 1
FLASH_ATTN_OMP_THREADS ?= $(shell nproc 2>/dev/null || echo 1)
FLASH_ATTN_LLAMA_PERF ?= 1
FLASH_ATTN_LLAMA_PERF_MAX_TK ?= 51200

all: $(BUILD_DIR) $(LIB)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

.PHONY: FORCE_BUILD_FLAGS
FORCE_BUILD_FLAGS:

$(BUILD_STAMP): FORCE_BUILD_FLAGS | $(BUILD_DIR)
	@set -e; \
	tmp=$$(mktemp "$@.XXXXXX"); \
	trap 'rm -f "$$tmp"' EXIT; \
	printf 'CC=%s\nCFLAGS=%s\nLDFLAGS=%s\n' "$(CC)" "$(CFLAGS)" "$(LDFLAGS)" > "$$tmp"; \
	if [ ! -f "$@" ] || ! $(PYTHON) -c 'import pathlib, sys; sys.exit(pathlib.Path(sys.argv[1]).read_bytes() != pathlib.Path(sys.argv[2]).read_bytes())' "$$tmp" "$@"; then \
		mv "$$tmp" "$@"; \
	fi

# Isolated calibration library. A profile build must start from a fresh target.
Q8_PROFILE_HEADER ?=
$(BUILD_DIR)/q8-ordered/libckernel_engine.so: $(BUILD_STAMP) $(SRCS) src/kernels/q8_serial_panel.h Makefile $(Q8_PROFILE_HEADER) FORCE_BUILD_FLAGS
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DCK_EXPERIMENT_Q8_SERIAL_PANEL=1 $(if $(Q8_PROFILE_HEADER),-include "$(Q8_PROFILE_HEADER)") -shared -Wl,-soname,libckernel_engine.so -o $@ $(SRCS) $(LDFLAGS) -lm -lpthread

# Opt-in block reduction for the generated-session qualification job.
# Keep the default engine and the strict-parity fallback intact.
$(BUILD_DIR)/q8-block16/libckernel_engine.so: $(BUILD_STAMP) $(SRCS) src/kernels/q8_block16.h Makefile
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DCK_EXPERIMENT_Q8_BLOCK16=1 -shared -Wl,-soname,libckernel_engine.so -o $@ $(SRCS) $(LDFLAGS) -lm -lpthread

# Private engine for portable BF16 storage and ascending FP32 reductions.
$(BUILD_DIR)/portable-bf16/libckernel_engine.so: $(BUILD_STAMP) $(SRCS) src/kernels/ck_bf16_projection.h Makefile
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DCK_PORTABLE_BF16 -shared -Wl,-soname,libckernel_engine.so $(ARM_ENGINE_LINK_FLAGS) -o $@ $(SRCS) $(LDFLAGS) -lm -lpthread

# A separate numerical contract for newer GGML. Never overwrite the default library.
WIDE_F16_LIB := $(BUILD_DIR)/fp32-input/libckernel_engine.so
$(WIDE_F16_LIB): $(BUILD_STAMP) $(SRCS) Makefile
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -DCK_F16_FP32_INPUT -shared -Wl,-soname,libckernel_engine.so $(ARM_ENGINE_LINK_FLAGS) -o $@ $(SRCS) $(LDFLAGS) -lm -lpthread

.PHONY: test-fp32-input-attention test-fp32-input-gemm
test-fp32-input-attention test-fp32-input-gemm: $(WIDE_F16_LIB)
	@set -e; for threads in $(if $(filter test-fp32-input-attention,$@),$${CK_ATTN_F16_ORACLE_THREADS:-1 16 20 24},1); do \
		CK_NUM_THREADS=$$threads CK_F16_CONTRACT=fp32-input CK_BUILD_DIR="$(abspath $(dir $<))" \
		CK_LLAMA_CPP_ROOT="$(LLAMA_CPP_ABS)" LD_LIBRARY_PATH="$(LLAMA_CPP_ABS)/build/bin:$$LD_LIBRARY_PATH" \
		$(PYTHON) unittest/$(if $(filter test-fp32-input-attention,$@),test_attention_f16_split_kv,test_f16_gemm_llama_contract).py; \
	done

$(LIB) $(LIB_AUDIO): include/ck_wave_parse.h

$(LIB): $(BUILD_STAMP) $(SRCS) Makefile
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -shared -Wl,-soname,libckernel_engine.so $(ARM_ENGINE_LINK_FLAGS) -o $@ $(SRCS) $(LDFLAGS) -lm -lpthread

$(IR_DEMO): $(BUILD_DIR) src/ckernel_ir.c src/ckernel_ir_demo.c src/ckernel_codegen.c src/ckernel_kernel_specs.c src/ckernel_registry.c include/ckernel_ir.h include/ckernel_codegen.h include/ckernel_registry.h include/ckernel_kernel_specs.h
	$(CC) -O2 -Wall -Iinclude -o $@ src/ckernel_ir.c src/ckernel_codegen.c src/ckernel_kernel_specs.c src/ckernel_registry.c src/ckernel_ir_demo.c

$(IR_V2_DEMO): $(BUILD_DIR) src/ckernel_ir.c src/ckernel_ir_v2.c src/ckernel_ir_v2_builder.c src/ckernel_ir_v2_lower.c src/ckernel_ir_v2_demo.c src/ckernel_codegen_v2.c src/ckernel_codegen_v2_struct.c src/ckernel_codegen_v2_dispatch.c src/ckernel_codegen_v2_schedule.c src/ckernel_codegen_v2_sections.c src/ckernel_mem_plan.c src/ckernel_kernel_specs.c include/ckernel_ir.h include/ckernel_ir_v2.h include/ckernel_ir_v2_lower.h include/ckernel_codegen_v2.h include/ckernel_mem_plan.h include/ckernel_kernel_specs.h
	$(CC) -O2 -Wall -Iinclude -o $@ src/ckernel_ir.c src/ckernel_ir_v2.c src/ckernel_ir_v2_builder.c src/ckernel_ir_v2_lower.c src/ckernel_codegen_v2.c src/ckernel_codegen_v2_struct.c src/ckernel_codegen_v2_dispatch.c src/ckernel_codegen_v2_schedule.c src/ckernel_codegen_v2_sections.c src/ckernel_mem_plan.c src/ckernel_kernel_specs.c src/ckernel_ir_v2_demo.c

ck: $(IR_DEMO)
	@echo "Running $(IR_DEMO) with $(DEFAULT_CONFIG)..."
	./$(IR_DEMO) $(DEFAULT_CONFIG)

ck-v2: $(IR_V2_DEMO)
	@echo "Running $(IR_V2_DEMO) with $(DEFAULT_CONFIG)..."
	./$(IR_V2_DEMO) $(DEFAULT_CONFIG)

ck_V2: ck-v2

# Tokenizer library
$(LIB_TOKENIZER): $(SRCS_TOKENIZER) src/tokenizer/case_spans.h src/tokenizer/bpe_unicode.inc include/tokenizer/true_bpe.h
	@mkdir -p $(BUILD_DIR)
	# Bind tokenizer-internal symbol references locally to avoid collisions with
	# legacy tokenizer symbols that may also be exported by libckernel_engine.so.
	$(CC) $(CFLAGS) -shared -Wl,-Bsymbolic -o $@ $(SRCS_TOKENIZER) -lm

tokenizer: $(LIB_TOKENIZER)
	@echo "Tokenizer library built: $(LIB_TOKENIZER)"
	@true

# Tokenizer tests (unified test suite)
test-tokenizer: $(LIB_TOKENIZER)
	@echo ""
	@echo "========================================"
	@echo "  Running Unified Tokenizer Tests"
	@echo "========================================"
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_tokenizer_unified.py

test-tokenizer-quick: $(LIB_TOKENIZER)
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_tokenizer_unified.py --quick

.PHONY: test-v8-gguf-bytelevel-pretokenizer
test-v8-gguf-bytelevel-pretokenizer: $(LIB_TOKENIZER)
	@$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_gguf_bytelevel_pretokenizer.py tests/test_v8_cascade3_chat_ids.py

test-tokenizer-llama: $(LIB_TOKENIZER)
	@echo ""
	@echo "========================================"
	@echo "  C-Kernel vs llama.cpp Comparison"
	@echo "========================================"
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_tokenizer_llamacpp.py

test-tokenizer-special: $(LIB_TOKENIZER)
	@echo ""
	@echo "========================================"
	@echo "  Special Token & Byte Decode Tests"
	@echo "========================================"
	@CK_TOKENIZER_REQUIRE_HF_ORACLE=1 LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_true_bpe_special_tokens.py

test-tokenizer-spm: $(LIB_TOKENIZER)
	@echo ""
	@echo "========================================"
	@echo "  REAL SPM Parity Tests (SentencePiece)"
	@echo "========================================"
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) unittest/test_generated_token_count.py
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_tokenizer_spm_real.py
	@echo ""
	@echo "========================================"
	@echo "  Tokenizer Codegen Sync (init vs C)"
	@echo "========================================"
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) version/legacy/v6.6/test/test_tokenizer_codegen_sync.py
	@echo ""
	@echo "========================================"
	@echo "  Model Tokenizer Regression (GGUF vs C)"
	@echo "========================================"
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) version/legacy/v6.6/test/test_tokenizer_model_parity.py

.PHONY: tokenizer test-tokenizer test-tokenizer-quick test-tokenizer-llama test-tokenizer-special test-tokenizer-spm

# ═══════════════════════════════════════════════════════════════════════════════
# MEGA-FUSED ATTENTION TESTS (DRAM Pressure & Flamegraph)
# ═══════════════════════════════════════════════════════════════════════════════
# CRITICAL: Test order is ENFORCED - correctness first, then performance!
#
#   1. CORRECTNESS  →  Numerical parity vs PyTorch (MUST PASS FIRST!)
#   2. PERFORMANCE  →  DRAM pressure reduction (perf)
#   3. FLAMEGRAPH   →  Visual confirmation
#
# If correctness fails, performance/flamegraph are skipped!
#
# Key metrics:
#   - cache-misses: LLC misses = DRAM access
#   - LLC-load-misses: Requests that go to DRAM
#   - Expected: 10-100x reduction in DRAM traffic
#
# Run with:
#   make test-mega-fused-correctness    # Step 1: Numerical correctness
#   make test-mega-fused-perf           # Step 2: DRAM pressure (requires correctness)
#   make test-mega-fused-flamegraph     # Step 3: Visual (requires correctness)
#   make test-mega-fused                # All 3 steps in order
# ═══════════════════════════════════════════════════════════════════════════════

TEST_MODEL ?= Qwen2-0.5B-Instruct
TEST_TOKENS ?= 100

test-mega-fused-correctness: $(CK_CLI_V6_5)
	@echo ""
	@echo "========================================"
	@echo "  STEP 1: NUMERICAL CORRECTNESS"
	@echo "  (Must pass before performance tests!)"
	@echo "========================================"
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/fusion/test_mega_fused_attention.py --correctness

test-mega-fused-perf: test-mega-fused-correctness $(CK_CLI_V6_5)
	@echo ""
	@echo "========================================"
	@echo "  STEP 2: DRAM PRESSURE TEST"
	@echo "  (THE CRITICAL TEST - fusion's whole point!)"
	@echo "========================================"
	@mkdir -p test_results
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/fusion/test_mega_fused_attention.py --perf --model $(TEST_MODEL) --tokens $(TEST_TOKENS)

test-mega-fused-flamegraph: test-mega-fused-correctness $(CK_CLI_V6_5)
	@echo ""
	@echo "========================================"
	@echo "  STEP 3: FLAMEGRAPH VISUALIZATION"
	@echo "  (Visual confirmation of reduced memory)"
	@echo "========================================"
	@mkdir -p test_results
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/fusion/test_mega_fused_attention.py --flamegraph --model $(TEST_MODEL) --tokens $(TEST_TOKENS)

test-mega-fused: $(CK_CLI_V6_5)
	@echo ""
	@echo "========================================"
	@echo "  MEGA-FUSED ATTENTION: ALL TESTS"
	@echo "  (Correctness → Performance → Flamegraph)"
	@echo "========================================"
	@mkdir -p test_results
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/fusion/test_mega_fused_attention.py --all --model $(TEST_MODEL) --tokens $(TEST_TOKENS)

# Direct perf measurement (without Python)
test-perf-baseline:
	@echo "Measuring baseline (unfused) DRAM pressure..."
	@perf stat -e cycles,instructions,cache-references,cache-misses,LLC-loads \
		-o test_results/perf_baseline.txt -- \
		./$(CK_CLI_V6_5) --model $(TEST_MODEL) --max-tokens $(TEST_TOKENS) --prompt "Test"

test-perf-megafused:
	@echo "Measuring mega-fused DRAM pressure..."
	@perf stat -e cycles,instructions,cache-references,cache-misses,LLC-loads \
		-o test_results/perf_megafused.txt -- \
		./$(CK_CLI_V6_5) --model $(TEST_MODEL) --max-tokens $(TEST_TOKENS) --mega-fused --prompt "Test"

test-perf-compare: test-perf-baseline test-perf-megafused
	@echo ""
	@echo "Comparing results..."
	@python3 scripts/test/compare_perf_results.py test_results/perf_baseline.txt test_results/perf_megafused.txt

.PHONY: test-mega-fused-correctness test-mega-fused-perf test-mega-fused-flamegraph test-mega-fused
.PHONY: test-perf-baseline test-perf-megafused test-perf-compare

# ============================================================================
# FUSED KERNEL TESTS (v6.6 Fusion Suite)
# ============================================================================
# Run all fused kernel tests with unified output showing:
#   1. Individual kernel benchmarks (rmsnorm, gemv)
#   2. Non-fused pipeline (baseline)
#   3. Fused kernel (optimized)
#   4. Speedup summary with DRAM analysis

test-fused: $(LIB)
	@echo ""
	@echo "========================================"
	@echo "  FUSED KERNEL TESTS (v6.6 Suite)"
	@echo "========================================"
	@echo ""
	@mkdir -p test_results
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH \
		$(PYTHON) $(PYTHONFLAGS) unittest/test_fused_rmsnorm_qkv.py

# Quick accuracy-only fused test (no benchmarks)
test-fused-quick: $(LIB)
	@echo "Running fused kernel accuracy tests..."
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH \
		$(PYTHON) $(PYTHONFLAGS) unittest/test_fused_rmsnorm_qkv.py --quick

# All fused kernel tests including perf analysis
test-fused-all: $(LIB)
	@echo ""
	@echo "========================================"
	@echo "  FUSED KERNEL TESTS (Full Suite)"
	@echo "========================================"
	@mkdir -p test_results
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH \
		$(PYTHON) $(PYTHONFLAGS) unittest/test_fused_rmsnorm_qkv.py --all

.PHONY: test-fused test-fused-quick test-fused-all

# Fused kernel parity: Test with different model sizes
test-fused-small: $(LIB)
	@echo ""
	@echo "========================================"
	@echo "  FUSED KERNEL TEST: Small Model (Qwen2-0.5B)"
	@echo "========================================"
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH \
		$(PYTHON) $(PYTHONFLAGS) unittest/test_fused_rmsnorm_qkv.py \
		--embed 896 --q-dim 896 --kv-dim 128 --iter 100

test-fused-7b: $(LIB)
	@echo ""
	@echo "========================================"
	@echo "  FUSED KERNEL TEST: Llama 7B Scale"
	@echo "========================================"
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH \
		$(PYTHON) $(PYTHONFLAGS) unittest/test_fused_rmsnorm_qkv.py \
		--embed 4096 --q-dim 4096 --kv-dim 4096 --iter 50

test-fused-13b: $(LIB)
	@echo ""
	@echo "========================================"
	@echo "  FUSED KERNEL TEST: Llama 13B Scale"
	@echo "  (embed_dim > 4096 not yet supported)"
	@echo "========================================"
	@echo "TODO: Increase stack buffer size or use heap allocation"

# Full fused parity suite: all model sizes
test-fused-parity-full: $(LIB)
	@echo ""
	@echo "╔══════════════════════════════════════════════════════════════════════╗"
	@echo "║         FUSED KERNEL PARITY SUITE (Q4_K Weights)                     ║"
	@echo "╠══════════════════════════════════════════════════════════════════════╣"
	@echo "║  Tests fused vs separate kernels with quantized weights              ║"
	@echo "║  Fusion benefit: normed[] stays in L1 cache                          ║"
	@echo "╚══════════════════════════════════════════════════════════════════════╝"
	@echo ""
	@$(MAKE) --no-print-directory test-fused-small
	@echo ""
	@$(MAKE) --no-print-directory test-fused-7b
	@echo ""
	@echo "╔══════════════════════════════════════════════════════════════════════╗"
	@echo "║                    FUSED PARITY SUITE COMPLETE                       ║"
	@echo "╚══════════════════════════════════════════════════════════════════════╝"

.PHONY: test-fused-small test-fused-7b test-fused-13b test-fused-parity-full

# Mega-fused Attention + MLP test
test-mega-fused-block: $(LIB)
	@echo ""
	@echo "╔══════════════════════════════════════════════════════════════════════╗"
	@echo "║  MEGA-FUSED TEST: Attention + MLP Block                              ║"
	@echo "║  Fuses entire block from attention output to next layer input        ║"
	@echo "╚══════════════════════════════════════════════════════════════════════╝"
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH \
		$(PYTHON) $(PYTHONFLAGS) unittest/test_fused_attention_mlp.py

test-mega-fused-block-7b: $(LIB)
	@echo ""
	@echo "╔══════════════════════════════════════════════════════════════════════╗"
	@echo "║  MEGA-FUSED TEST: Attention + MLP (Llama 7B Scale)                   ║"
	@echo "╚══════════════════════════════════════════════════════════════════════╝"
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH \
		$(PYTHON) $(PYTHONFLAGS) unittest/test_fused_attention_mlp.py \
		--embed 4096 --intermediate 11008 --heads 32 --kv-heads 32 --head-dim 128 --seq-len 512

# Test fused GEMV kernels (quantize + gemv + bias)
test-fusion-gemv: $(LIB)
	@echo ""
	@echo "╔══════════════════════════════════════════════════════════════════════╗"
	@echo "║  FUSED GEMV TEST: quantize_row_q8_0 + gemv + bias_add                ║"
	@echo "╚══════════════════════════════════════════════════════════════════════╝"
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH \
		$(PYTHON) $(PYTHONFLAGS) unittest/fusion/test_gemv_fused_quant_bias.py

test-fusion-gemv-quick: $(LIB)
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH \
		$(PYTHON) $(PYTHONFLAGS) unittest/fusion/test_gemv_fused_quant_bias.py --quick

# All fusion tests combined
test-fusion-all: $(LIB)
	@echo ""
	@echo "╔══════════════════════════════════════════════════════════════════════╗"
	@echo "║         COMPLETE FUSION TEST SUITE (v6.6)                            ║"
	@echo "╠══════════════════════════════════════════════════════════════════════╣"
	@echo "║  1. RMSNorm + QKV fusion                                             ║"
	@echo "║  2. Mega-fused Attention + MLP block                                 ║"
	@echo "║  3. Fused GEMV (quantize + gemv + bias)                              ║"
	@echo "╚══════════════════════════════════════════════════════════════════════╝"
	@$(MAKE) --no-print-directory test-fused
	@echo ""
	@$(MAKE) --no-print-directory test-mega-fused-block
	@echo ""
	@$(MAKE) --no-print-directory test-fusion-gemv
	@echo ""
	@echo "╔══════════════════════════════════════════════════════════════════════╗"
	@echo "║                    ALL FUSION TESTS COMPLETE                         ║"
	@echo "╚══════════════════════════════════════════════════════════════════════╝"

.PHONY: test-mega-fused-block test-mega-fused-block-7b test-fusion-all test-fusion-gemv test-fusion-gemv-quick

ir-v2-meta: $(IR_V2_DEMO)
	@echo "Generating IR v2 from $(CONFIG) + $(IR_V2_META)..."
	./$(IR_V2_DEMO) $(CONFIG) --meta $(IR_V2_META)

ir-v2:
	@echo "Generating IR v2 from $(CONFIG) -> $(IR_V2_OUT)..."
	@if [ -n "$(IR_V2_HF)" ]; then \
	  $(PYTHON) $(PYTHONFLAGS) $(IR_V2_SCRIPT) --hf $(IR_V2_HF) --revision $(IR_V2_REV) --out $(IR_V2_OUT) \
	    $(if $(IR_V2_WEIGHTS),--weights $(IR_V2_WEIGHTS),) \
	    $(if $(IR_V2_META),--meta-out $(IR_V2_META),) \
	    $(if $(IR_V2_CTX),--ctx $(IR_V2_CTX),) \
	    $(if $(IR_V2_KERNEL_DTYPE),--kernel-dtype $(IR_V2_KERNEL_DTYPE),) \
	    $(if $(IR_V2_ACT_DTYPE),--activation-dtype $(IR_V2_ACT_DTYPE),); \
	else \
	  $(PYTHON) $(PYTHONFLAGS) $(IR_V2_SCRIPT) --config $(CONFIG) --out $(IR_V2_OUT) \
	    $(if $(IR_V2_WEIGHTS),--weights $(IR_V2_WEIGHTS),) \
	    $(if $(IR_V2_META),--meta-out $(IR_V2_META),) \
	    $(if $(IR_V2_CTX),--ctx $(IR_V2_CTX),) \
	    $(if $(IR_V2_KERNEL_DTYPE),--kernel-dtype $(IR_V2_KERNEL_DTYPE),) \
	    $(if $(IR_V2_ACT_DTYPE),--activation-dtype $(IR_V2_ACT_DTYPE),); \
	fi

fetch-v2:
	@echo "Fetching config/weights meta -> $(IR_V2_META)..."
	@if [ -n "$(IR_V2_HF)" ]; then \
	  $(PYTHON) $(PYTHONFLAGS) $(IR_V2_SCRIPT) --hf $(IR_V2_HF) --revision $(IR_V2_REV) --meta-out $(IR_V2_META) --meta-only \
	    $(if $(IR_V2_WEIGHTS),--weights $(IR_V2_WEIGHTS),) \
	    --cache-dir $(BUILD_DIR); \
	else \
	  $(PYTHON) $(PYTHONFLAGS) $(IR_V2_SCRIPT) --config $(CONFIG) --meta-out $(IR_V2_META) --meta-only \
	    $(if $(IR_V2_WEIGHTS),--weights $(IR_V2_WEIGHTS),) \
	    --cache-dir $(BUILD_DIR); \
	fi

# ═══════════════════════════════════════════════════════════════════════════════
# LEGACY V4 PIPELINE (Deprecated - use v5 instead)
# ═══════════════════════════════════════════════════════════════════════════════
# Note: v4 targets are kept for backwards compatibility but v5 is recommended.
# v5 provides: explicit per-layer functions, better debugging, parity testing.
# See: make v5 for documentation on the new pipeline.
# ═══════════════════════════════════════════════════════════════════════════════

ir-v4:
	@echo "Generating IR v4 into $(IR_V4_PREFIX)..."
	@if [ -n "$(IR_V4_PRESET)" ]; then \
	  $(PYTHON) $(PYTHONFLAGS) $(IR_V4_SCRIPT) --preset="$(IR_V4_PRESET)" \
	    $(if $(IR_V4_PREFIX),--prefix="$(IR_V4_PREFIX)",) \
	    $(if $(IR_V4_TOKENS),--tokens="$(IR_V4_TOKENS)",) \
	    $(if $(IR_V4_MODES),--modes="$(IR_V4_MODES)",) \
	    $(if $(IR_V4_EMIT),--emit="$(IR_V4_EMIT)",) \
	    $(if $(IR_V4_DTYPE),--dtype="$(IR_V4_DTYPE)",) \
	    $(if $(IR_V4_WEIGHTS_HEADER),--weights-header="$(IR_V4_WEIGHTS_HEADER)",) \
	    $(if $(IR_V4_WEIGHTS_INDEX),--weights-index="$(IR_V4_WEIGHTS_INDEX)",) \
	    $(if $(IR_V4_KERNEL_SPECS),--kernel-specs="$(IR_V4_KERNEL_SPECS)",); \
	elif [ -n "$(IR_V4_CONFIG)" ]; then \
	  $(PYTHON) $(PYTHONFLAGS) $(IR_V4_SCRIPT) --config="$(IR_V4_CONFIG)" \
	    $(if $(IR_V4_PREFIX),--prefix="$(IR_V4_PREFIX)",) \
	    $(if $(IR_V4_TOKENS),--tokens="$(IR_V4_TOKENS)",) \
	    $(if $(IR_V4_MODES),--modes="$(IR_V4_MODES)",) \
	    $(if $(IR_V4_EMIT),--emit="$(IR_V4_EMIT)",) \
	    $(if $(IR_V4_DTYPE),--dtype="$(IR_V4_DTYPE)",) \
	    $(if $(IR_V4_WEIGHTS_HEADER),--weights-header="$(IR_V4_WEIGHTS_HEADER)",) \
	    $(if $(IR_V4_WEIGHTS_INDEX),--weights-index="$(IR_V4_WEIGHTS_INDEX)",) \
	    $(if $(IR_V4_KERNEL_SPECS),--kernel-specs="$(IR_V4_KERNEL_SPECS)",); \
	elif [ -n "$(IR_V4_MODEL)" ]; then \
	  $(PYTHON) $(PYTHONFLAGS) $(IR_V4_SCRIPT) "$(IR_V4_MODEL)" \
	    $(if $(IR_V4_PREFIX),--prefix="$(IR_V4_PREFIX)",) \
	    $(if $(IR_V4_TOKENS),--tokens="$(IR_V4_TOKENS)",) \
	    $(if $(IR_V4_MODES),--modes="$(IR_V4_MODES)",) \
	    $(if $(IR_V4_EMIT),--emit="$(IR_V4_EMIT)",) \
	    $(if $(IR_V4_DTYPE),--dtype="$(IR_V4_DTYPE)",) \
	    $(if $(IR_V4_WEIGHTS_HEADER),--weights-header="$(IR_V4_WEIGHTS_HEADER)",) \
	    $(if $(IR_V4_WEIGHTS_INDEX),--weights-index="$(IR_V4_WEIGHTS_INDEX)",) \
	    $(if $(IR_V4_KERNEL_SPECS),--kernel-specs="$(IR_V4_KERNEL_SPECS)",); \
	else \
	  echo "Usage: make ir-v4 IR_V4_PRESET=name | IR_V4_CONFIG=path | IR_V4_MODEL=hf_id_or_url"; \
	  exit 1; \
	fi

ir-v4-q4k:
	@echo "Generating IR v4 (Q4_K weights) ..."
	@if [ -n "$(IR_V4_Q4K_CHECKPOINT)" ]; then \
	  $(PYTHON) $(PYTHONFLAGS) $(IR_V4_Q4K_SCRIPT) --checkpoint="$(IR_V4_Q4K_CHECKPOINT)" \
	    $(if $(IR_V4_Q4K_PRESET),--preset="$(IR_V4_Q4K_PRESET)",) \
	    $(if $(IR_V4_Q4K_CONFIG),--config="$(IR_V4_Q4K_CONFIG)",) \
	    $(if $(IR_V4_Q4K_PREFIX),--prefix="$(IR_V4_Q4K_PREFIX)",) \
	    $(if $(IR_V4_Q4K_MODES),--modes="$(IR_V4_Q4K_MODES)",) \
	    $(if $(IR_V4_Q4K_TOKENS),--tokens="$(IR_V4_Q4K_TOKENS)",) \
	    $(if $(IR_V4_Q4K_CONTEXT),--context="$(IR_V4_Q4K_CONTEXT)",) \
	    $(if $(IR_V4_Q4K_FUSION),--fusion="$(IR_V4_Q4K_FUSION)",) \
	    $(if $(IR_V4_Q4K_EMIT),--emit="$(IR_V4_Q4K_EMIT)",) \
	    $(if $(IR_V4_Q4K_VERBOSE),--verbose,); \
	elif [ -n "$(IR_V4_Q4K_GGUF)" ]; then \
	  $(PYTHON) $(PYTHONFLAGS) $(IR_V4_Q4K_SCRIPT) --gguf="$(IR_V4_Q4K_GGUF)" \
	    $(if $(IR_V4_Q4K_CONFIG),--config="$(IR_V4_Q4K_CONFIG)",) \
	    $(if $(IR_V4_Q4K_PREFIX),--prefix="$(IR_V4_Q4K_PREFIX)",) \
	    $(if $(IR_V4_Q4K_MODES),--modes="$(IR_V4_Q4K_MODES)",) \
	    $(if $(IR_V4_Q4K_TOKENS),--tokens="$(IR_V4_Q4K_TOKENS)",) \
	    $(if $(IR_V4_Q4K_CONTEXT),--context="$(IR_V4_Q4K_CONTEXT)",) \
	    $(if $(IR_V4_Q4K_FUSION),--fusion="$(IR_V4_Q4K_FUSION)",) \
	    $(if $(IR_V4_Q4K_EMIT),--emit="$(IR_V4_Q4K_EMIT)",) \
	    $(if $(IR_V4_Q4K_VERBOSE),--verbose,); \
	else \
	  echo "Usage: make ir-v4-q4k IR_V4_Q4K_CHECKPOINT=dir | IR_V4_Q4K_GGUF=path"; \
	  exit 1; \
	fi

emit: $(IR_DEMO)
	@echo "Generating runtime from $(CONFIG) -> $(OUT)..."
	./$(IR_DEMO) $(CONFIG) --emit $(OUT)

emit-v2: $(IR_V2_DEMO)
	@if [ -n "$(IR)" ]; then \
	  echo "Generating v2 runtime from $(IR) -> $(OUT)..."; \
	  ./$(IR_V2_DEMO) --ir $(IR) --emit $(OUT); \
	else \
	  echo "Generating v2 runtime from $(CONFIG) -> $(OUT)..."; \
	  ./$(IR_V2_DEMO) $(CONFIG) --emit $(OUT); \
	fi

ck-emit-v2: emit-v2
	@true

ck-emit: emit
	@true

$(LIB_GELU): $(BUILD_STAMP) src/kernels/gelu_kernels.c src/kernels/geglu_kernels.c src/kernels/gelu_kernels_bf16.c src/ckernel_strict.c src/ck_threadpool.c include/ckernel_engine.h
	$(CC) $(CFLAGS) -shared -o $@ src/kernels/gelu_kernels.c src/kernels/geglu_kernels.c src/kernels/gelu_kernels_bf16.c src/ckernel_strict.c src/ck_threadpool.c -lm -lpthread

$(LIB_RMSNORM): $(BUILD_STAMP) src/kernels/rmsnorm_kernels.c src/kernels/rmsnorm_kernels_bf16.c src/kernels/rmsnorm_kernels_int8.c src/kernels/rmsnorm_kernels_int4.c src/ckernel_strict.c src/ck_threadpool.c include/ckernel_engine.h
	$(CC) $(CFLAGS) -shared -o $@ src/kernels/rmsnorm_kernels.c src/kernels/rmsnorm_kernels_bf16.c src/kernels/rmsnorm_kernels_int8.c src/kernels/rmsnorm_kernels_int4.c src/ckernel_strict.c src/ck_threadpool.c -lm -lpthread

$(LIB_LN): $(BUILD_STAMP) src/kernels/layernorm_kernels.c src/kernels/layernorm_kernels_bf16.c src/ckernel_strict.c src/ck_threadpool.c include/ckernel_engine.h
	$(CC) $(CFLAGS) -shared -o $@ src/kernels/layernorm_kernels.c src/kernels/layernorm_kernels_bf16.c src/ckernel_strict.c src/ck_threadpool.c -lm -lpthread

$(LIB_SOFT): $(BUILD_STAMP) src/kernels/softmax_kernels.c src/kernels/softmax_kernels_bf16.c include/ckernel_engine.h
	$(CC) $(CFLAGS) -shared -o $@ src/kernels/softmax_kernels.c src/kernels/softmax_kernels_bf16.c -lm

$(LIB_SWIGLU): $(BUILD_STAMP) src/kernels/swiglu_kernels.c src/kernels/swiglu_kernels_bf16.c src/kernels/sigmoid_kernels.c src/kernels/gemm_kernels_q4k_q8k.c src/kernels/gemm_kernels_q4k_q8k_vnni.c src/kernels/quantize_row_q8_k_sse.c src/kernels/quantize_row_q8_k_avx.c src/kernels/quantize_row_q8_k_avx2.c src/kernels/quantize_row_q8_k_avx512.c src/ckernel_strict.c src/ck_threadpool.c include/ckernel_engine.h
	$(CC) $(CFLAGS) -shared -o $@ src/kernels/swiglu_kernels.c src/kernels/swiglu_kernels_bf16.c src/kernels/sigmoid_kernels.c src/kernels/gemm_kernels_q4k_q8k.c src/kernels/gemm_kernels_q4k_q8k_vnni.c src/kernels/quantize_row_q8_k_sse.c src/kernels/quantize_row_q8_k_avx.c src/kernels/quantize_row_q8_k_avx2.c src/kernels/quantize_row_q8_k_avx512.c src/ckernel_strict.c src/ck_threadpool.c -lm -lpthread

$(LIB_SIGMOID): $(BUILD_STAMP) src/kernels/sigmoid_kernels.c src/kernels/sigmoid_kernels_bf16.c include/ckernel_engine.h
	$(CC) $(CFLAGS) -shared -o $@ src/kernels/sigmoid_kernels.c src/kernels/sigmoid_kernels_bf16.c -lm

$(LIB_RELU): $(BUILD_STAMP) src/kernels/relu_kernels.c src/kernels/relu_kernels_bf16.c include/ckernel_engine.h
	$(CC) $(CFLAGS) -shared -o $@ src/kernels/relu_kernels.c src/kernels/relu_kernels_bf16.c -lm

$(LIB_VISION): $(BUILD_STAMP) src/kernels/vision_kernels.c src/kernels/vision_kernels_bf16.c src/kernels/rope_kernels.c src/kernels/rope_kernels_bf16.c src/ckernel_strict.c src/ck_threadpool.c include/ckernel_engine.h
	$(CC) $(CFLAGS) -shared -o $@ src/kernels/vision_kernels.c src/kernels/vision_kernels_bf16.c src/kernels/rope_kernels.c src/kernels/rope_kernels_bf16.c src/ckernel_strict.c src/ck_threadpool.c -lm -lpthread

$(LIB_AUDIO): $(LIB) $(BUILD_STAMP) src/kernels/audio_kernels.c src/kernels/audio_filterbank.c src/kernels/audio_fbank_kernels.c src/kernels/audio_lstm_scan.c src/kernels/audio_adaptive_layer_norm.c src/kernels/audio_adain_instance_norm.c src/ckernel_strict.c src/ck_threadpool.c include/ckernel_audio.h
	$(CC) $(CFLAGS) -shared -o $@ src/kernels/audio_kernels.c src/kernels/audio_filterbank.c src/kernels/audio_fbank_kernels.c src/kernels/audio_lstm_scan.c src/kernels/audio_adaptive_layer_norm.c src/kernels/audio_adain_instance_norm.c src/ckernel_strict.c src/ck_threadpool.c -L$(BUILD_DIR) -lckernel_engine -Wl,-rpath,'$$ORIGIN' -lm -lpthread

$(LIB_ATTENTION): $(LIB) $(BUILD_STAMP) src/kernels/attention_kernels.c src/kernels/attention_kernels_sliding.c src/kernels/attention_flash_true.c src/kernels/softmax_kernels.c src/kernels/gemm_kernels_bf16.c src/ckernel_strict.c src/ck_threadpool.c include/ckernel_engine.h
	$(CC) $(CFLAGS) -shared -o $@ src/kernels/attention_kernels.c src/kernels/attention_kernels_sliding.c src/kernels/attention_flash_true.c src/kernels/softmax_kernels.c src/kernels/gemm_kernels_bf16.c src/ckernel_strict.c src/ck_threadpool.c -L$(BUILD_DIR) -lckernel_engine -Wl,--no-undefined,-rpath,'$$ORIGIN' -lm -lpthread

$(LIB_ROPE): $(BUILD_STAMP) src/kernels/rope_kernels.c src/kernels/rope_kernels_bf16.c src/ckernel_strict.c src/ck_threadpool.c include/ckernel_engine.h
	$(CC) $(CFLAGS) -shared -o $@ src/kernels/rope_kernels.c src/kernels/rope_kernels_bf16.c src/ckernel_strict.c src/ck_threadpool.c -lm -lpthread

$(LIB_QUANT): $(BUILD_STAMP) $(QUANT_SRCS) include/ckernel_quant.h include/ckernel_dtype.h
	$(CC) $(CFLAGS) -shared -o $@ $(QUANT_SRCS) -lm -lpthread

# Convenience alias targets so existing commands still work.
libckernel_gelu.so: $(LIB_GELU)
	@true

libckernel_rmsnorm.so: $(LIB_RMSNORM)
	@true

libckernel_layernorm.so: $(LIB_LN)
	@true

libckernel_softmax.so: $(LIB_SOFT)
	@true

libckernel_swiglu.so: $(LIB_SWIGLU)
	@true

libckernel_sigmoid.so: $(LIB_SIGMOID)
	@true

libckernel_attention.so: $(LIB_ATTENTION)
	@true

libckernel_relu.so: $(LIB_RELU)
	@true

libckernel_vision.so: $(LIB_VISION)
	@true

libckernel_audio.so: $(LIB_AUDIO)
	@true

test-relu: $(LIB_RELU)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_relu.py

test-vision: $(LIB_VISION)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_vision.py

test-audio: $(LIB_AUDIO) $(LIB_ATTENTION) $(LIB_GELU)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_audio.py
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_audio_encoder.py
	$(MAKE) --no-print-directory test-audio-v8-contracts

test-audio-v8-contracts:
	$(PYTHON) $(PYTHONFLAGS) -m unittest tests.test_v8_wav_header_gate -v
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_cohere_asr_v2_intake.py
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_cohere_asr_v2_conversion.py
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_cohere_asr_v2_frontend.py
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_cohere_asr_v2_subsampling.py
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_cohere_asr_v2_encoder_block.py
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_cohere_asr_v2_decoder.py
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_audio_transcription_quality_harness.py
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_cohere_asr_v2_generated_long.py
	$(PYTHON) $(PYTHONFLAGS) -m unittest tests.test_v8_audio_contract -v
	$(PYTHON) $(PYTHONFLAGS) -m unittest tests.test_v8_audio_encoder_contract -v
	$(PYTHON) $(PYTHONFLAGS) -m unittest tests.test_v8_cohere_transcribe_model_contract -v
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_cohere_transcribe_certification.py
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_cohere_transcribe_native.py
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_cohere_generated_frontend.py
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_cohere_generated_encoder.py
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_cohere_generated_decoder.py
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_cohere_transcribe_long_audio.py
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_parakeet_inventory.py
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_parakeet_native.py
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_parakeet_generated_frontend.py
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_parakeet_generated_subsampling.py
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_parakeet_generated_fastconformer.py
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_parakeet_generated_tdt.py
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_safetensors_to_bump.py -k "whisper_encoder or whisper_decoder"
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_whisper_runner.py
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_whisper_long_audio_certification.py
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_whisper_benchmark.py
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_whisper_f16_gemm_benchmark.py
	$(MAKE) --no-print-directory test-whisper-pytorch-e2e-auto

.PHONY: test-workflow-graders v8-workflow-observe
test-workflow-graders:
	@$(PYTHON) -m unittest server.tests.test_workflow_acceptance

v8-regression-fast: test-workflow-graders

v8-workflow-observe: test-workflow-graders
	@$(PYTHON) -m server.workflow_acceptance $(WORKFLOW_ARGS)

.PHONY: server-discover test-python-server-freeze
server-discover:
	@echo "Serving changes belong in native C (version/v8/src/ck_http_v8.c)."
	@echo "Python serving is frozen for decommissioning. See server/README.md."
	@echo "Run make test-python-server-freeze and make test-native-responses-v8."

test-python-server-freeze:
	@$(PYTHON) -m unittest server.tests.test_python_server_freeze

.PHONY: test-server-schema
test-server-schema: ck-session-v8 ck-cli-v8
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q server/tests

# Explicit integration target. Missing weights must fail a requested replay.
.PHONY: test-v8-bienenelfe-tools
test-v8-bienenelfe-tools:
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_bienenelfe_api.py tests/bienenelfe_replay/released_api.py

.PHONY: test-v8-serve-localhost-e2e
test-v8-serve-localhost-e2e:
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_serve_localhost_e2e.py
	$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/test_serve_localhost_e2e.py

ARM_Q5_PLAN_DIR := $(BUILD_DIR)/arm-q5
.PHONY: performance-plan-arm-q5
performance-plan-arm-q5:
	@grep -qw asimddp /proc/cpuinfo || { echo "Requires Linux AArch64 with dot product"; exit 1; }
	@set -e; for variant in generic strided sdot; do \
	  arch=armv8-a; stride=0; dir="$(ARM_Q5_PLAN_DIR)/$$variant"; \
	  case $$variant in strided) stride=1;; sdot) arch=armv8.2-a+dotprod;; esac; \
	  $(MAKE) BUILD_DIR="$$dir" CK_ARM_NATIVE=0 CK_ARM_ARCH="$$arch" CK_ARM_Q5K_STRIDED=$$stride NATIVE_TUNE_FLAGS_SUPPORTED=-mtune=generic "$$dir/libckernel_engine.so"; \
	done
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CK_NUM_THREADS=1 $(PYTHON) benchmarks/plan_arm_q5.py --builds $(ARM_Q5_PLAN_DIR) --out $(BUILD_DIR)/arm_q5_plan.json $(PLAN_ARGS)

.PHONY: performance-plan-projections
performance-plan-projections: $(BUILD_DIR)/libckernel_engine.so
	$(PYTHON) benchmarks/sweep_projection_contracts.py --lib $< --out $(BUILD_DIR)/projection_contracts.json $(PLAN_ARGS)

.PHONY: test-arm-spark-baseline
test-arm-spark-baseline:
ifeq ($(IS_ARM_ARCH),)
	@echo "SKIP: ARM Spark baseline fixture only runs on AArch64 hosts"
else
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_arm_spark_baseline.py
endif

.PHONY: test-v8-serve-native-jinja
test-v8-serve-native-jinja:
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q server/tests/test_native_qwen_jinja_contract.py server/tests/test_serving_bundle.py tests/test_bienenelfe_api.py

.PHONY: test-native-session-v8
test-native-session-v8: $(BUILD_DIR)/libckernel_engine.so ck-cli-v8 ck-session-v8
	CK_TEST_BUILD_DIR="$(abspath $(BUILD_DIR))" $(PYTHON) $(PYTHONFLAGS) -m pytest -q server/tests/test_native_session_loader.py
	$(PYTHON) $(PYTHONFLAGS) -m unittest -v tests.test_v8_native_sampler
	$(PYTHON) $(PYTHONFLAGS) -m unittest -v tests.test_v8_batch_session_scheduler
	$(PYTHON) $(PYTHONFLAGS) -m unittest -v \
		tests.test_v8_native_bridge_host.V8NativeBridgeHostTests.test_ck_session_v8_ffi_formats_tokenizes_and_streams_generation \
		tests.test_v8_native_bridge_host.V8NativeBridgeHostTests.test_generated_prefill_cancellation_releases_native_session \
		tests.test_v8_native_bridge_host.V8NativeBridgeHostTests.test_decode_layout_prompt_replay_acknowledges_cancellation \
		tests.test_v8_native_bridge_host.V8NativeBridgeHostTests.test_generated_runtime_exports_circuit_chat_and_stop_contracts

test-whisper-e2e-auto:
	$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_whisper_runner.py \
		-k exact_transcript

.PHONY: test-whisper-long-audio-nightly
V8_WHISPER_LONG_AUDIO_MODEL ?= base
V8_WHISPER_LONG_AUDIO_WORK_ROOT ?= $(HOME)/.cache/ck-engine-v8/nightly/whisper-long-audio
V8_WHISPER_LONG_AUDIO_REPORT_ROOT ?= build/whisper-long-audio
test-whisper-long-audio-nightly:
	$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/run_whisper_long_audio_nightly_v8.py \
		--model "$(V8_WHISPER_LONG_AUDIO_MODEL)" \
		--work-root "$(V8_WHISPER_LONG_AUDIO_WORK_ROOT)" \
		--output-root "$(V8_WHISPER_LONG_AUDIO_REPORT_ROOT)"

.PHONY: test-whisper-pytorch-e2e-auto
test-whisper-pytorch-e2e-auto:
	@if [ -z "$$CK_WHISPER_CHECKPOINT" ] || \
	    [ -z "$$CK_WHISPER_ENCODER_RUN_DIR" ] || \
	    [ -z "$$CK_WHISPER_DECODER_RUN_DIR" ] || \
	    [ -z "$$CK_WHISPER_WAV" ]; then \
		echo "SKIP: set CK_WHISPER_CHECKPOINT, CK_WHISPER_ENCODER_RUN_DIR, CK_WHISPER_DECODER_RUN_DIR, and CK_WHISPER_WAV"; \
	else \
		timestamp_arg=""; \
		if [ "$${CK_WHISPER_TIMESTAMPS:-0}" = "1" ]; then \
			timestamp_arg="--timestamps"; \
		fi; \
		$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/compare_whisper_e2e_pytorch_v8.py \
			--checkpoint "$$CK_WHISPER_CHECKPOINT" \
			--encoder-run-dir "$$CK_WHISPER_ENCODER_RUN_DIR" \
			--decoder-run-dir "$$CK_WHISPER_DECODER_RUN_DIR" \
			--wav "$$CK_WHISPER_WAV" \
			--language "$${CK_WHISPER_LANGUAGE:-en}" \
			--task "$${CK_WHISPER_TASK:-transcribe}" \
			$$timestamp_arg \
			--max-tokens "$${CK_WHISPER_MAX_TOKENS:-64}" \
			--threads "$${CK_NUM_THREADS:-1}" \
			--output "$${CK_WHISPER_PARITY_OUTPUT:-build/whisper-pytorch-parity.json}"; \
	fi

.PHONY: test-cohere-transcribe-oracle-auto
test-cohere-transcribe-oracle-auto:
	@if [ -z "$$CK_COHERE_TRANSCRIBE_ORACLE" ] || \
	    [ -z "$$CK_COHERE_TRANSCRIBE_MODEL" ] || \
	    [ -z "$$CK_COHERE_TRANSCRIBE_AUDIO" ]; then \
		echo "SKIP: set CK_COHERE_TRANSCRIBE_ORACLE, CK_COHERE_TRANSCRIBE_MODEL, and CK_COHERE_TRANSCRIBE_AUDIO"; \
	else \
		attention_arg=""; \
		if [ "$${CK_COHERE_TRANSCRIBE_DUMP_ATTN:-0}" = "1" ]; then \
			attention_arg="--dump-attention"; \
		fi; \
		$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/certify_cohere_transcribe_oracle_v8.py \
			--oracle-bin "$$CK_COHERE_TRANSCRIBE_ORACLE" \
			--model "$$CK_COHERE_TRANSCRIBE_MODEL" \
			--audio "$$CK_COHERE_TRANSCRIBE_AUDIO" \
			--language "$${CK_COHERE_TRANSCRIBE_LANGUAGE:-en}" \
			--threads "$${CK_NUM_THREADS:-1}" \
			--output-dir "$${CK_COHERE_TRANSCRIBE_OUTPUT:-build/cohere-transcribe-oracle}" \
			$$attention_arg; \
	fi

.PHONY: test-cohere-transcribe-native-auto
test-cohere-transcribe-native-auto: $(BUILD_DIR)/libckernel_engine.so $(LIB_AUDIO)
	@if [ -z "$$CK_COHERE_TRANSCRIBE_MODEL" ] || \
	    [ -z "$$CK_COHERE_TRANSCRIBE_AUDIO" ] || \
	    [ -z "$$CK_COHERE_TRANSCRIBE_REFERENCE_MANIFEST" ] || \
	    [ -z "$$CK_COHERE_TRANSCRIBE_REFERENCE_SUMMARY" ]; then \
		echo "SKIP: set CK_COHERE_TRANSCRIBE_MODEL, CK_COHERE_TRANSCRIBE_AUDIO, CK_COHERE_TRANSCRIBE_REFERENCE_MANIFEST, and CK_COHERE_TRANSCRIBE_REFERENCE_SUMMARY"; \
	else \
		bundle="$${CK_COHERE_TRANSCRIBE_BUMP:-build/cohere-transcribe-bump}"; \
		$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/convert_cohere_transcribe_gguf_to_bump_v8.py \
			--gguf "$$CK_COHERE_TRANSCRIBE_MODEL" --output-dir "$$bundle" && \
		$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/run_cohere_transcribe_native_v8.py \
			--model "$$bundle" \
			--audio "$$CK_COHERE_TRANSCRIBE_AUDIO" \
			--engine "$(BUILD_DIR)/libckernel_engine.so" \
			--audio-lib "$(LIB_AUDIO)" \
			--reference-manifest "$$CK_COHERE_TRANSCRIBE_REFERENCE_MANIFEST" \
			--reference-summary "$$CK_COHERE_TRANSCRIBE_REFERENCE_SUMMARY" \
			--language "$${CK_COHERE_TRANSCRIBE_LANGUAGE:-en}" \
			--max-new-tokens "$${CK_COHERE_TRANSCRIBE_MAX_TOKENS:-64}" \
			--decode \
			--output "$${CK_COHERE_TRANSCRIBE_NATIVE_OUTPUT:-build/cohere-transcribe-native.json}"; \
	fi

.PHONY: test-cohere-transcribe-long-audio-auto
test-cohere-transcribe-long-audio-auto: $(BUILD_DIR)/libckernel_engine.so $(LIB_AUDIO)
	@if [ -z "$$CK_COHERE_TRANSCRIBE_BUMP" ] || \
	    [ -z "$$CK_COHERE_TRANSCRIBE_LONG_AUDIO" ] || \
	    [ -z "$$CK_COHERE_TRANSCRIBE_SPEECH_SEGMENTS" ] || \
	    [ -z "$$CK_COHERE_TRANSCRIBE_LONG_REFERENCE" ]; then \
		echo "SKIP: set CK_COHERE_TRANSCRIBE_BUMP, CK_COHERE_TRANSCRIBE_LONG_AUDIO, CK_COHERE_TRANSCRIBE_SPEECH_SEGMENTS, and CK_COHERE_TRANSCRIBE_LONG_REFERENCE"; \
	else \
		output_dir="$${CK_COHERE_TRANSCRIBE_LONG_OUTPUT:-build/cohere-transcribe-long-audio}"; \
		mkdir -p "$$output_dir"; \
		for run in first repeat; do \
			$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/run_cohere_transcribe_long_audio_v8.py \
				--model "$$CK_COHERE_TRANSCRIBE_BUMP" \
				--audio "$$CK_COHERE_TRANSCRIBE_LONG_AUDIO" \
				--engine "$(BUILD_DIR)/libckernel_engine.so" \
				--audio-lib "$(LIB_AUDIO)" \
				--speech-segments "$$CK_COHERE_TRANSCRIBE_SPEECH_SEGMENTS" \
				--reference-transcript "$$CK_COHERE_TRANSCRIBE_LONG_REFERENCE" \
				--language "$${CK_COHERE_TRANSCRIBE_LANGUAGE:-en}" \
				--max-new-tokens "$${CK_COHERE_TRANSCRIBE_MAX_TOKENS:-256}" \
				--output "$$output_dir/$$run.json" \
				--text-output "$$output_dir/$$run.txt" \
				--srt-output "$$output_dir/$$run.srt" || exit $$?; \
		done; \
		$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/certify_cohere_transcribe_long_audio_v8.py \
			--candidate "$$output_dir/first.json" \
			--repeat "$$output_dir/repeat.json" \
			--reference "$$CK_COHERE_TRANSCRIBE_LONG_REFERENCE" \
			--output "$$output_dir/certification.json"; \
	fi

.PHONY: test-cohere-transcribe-generated-long-audio-auto
test-cohere-transcribe-generated-long-audio-auto:
	@if [ -z "$$CK_COHERE_GENERATED_ENCODER_RUNTIME" ] || \
	    [ -z "$$CK_COHERE_GENERATED_DECODER_RUNTIME" ] || \
	    [ -z "$$CK_COHERE_TRANSCRIBE_LONG_AUDIO" ] || \
	    [ -z "$$CK_COHERE_TRANSCRIBE_SPEECH_SEGMENTS" ] || \
	    [ -z "$$CK_COHERE_GENERATED_LONG_REFERENCE" ]; then \
		echo "SKIP: set CK_COHERE_GENERATED_ENCODER_RUNTIME, CK_COHERE_GENERATED_DECODER_RUNTIME, CK_COHERE_TRANSCRIBE_LONG_AUDIO, CK_COHERE_TRANSCRIBE_SPEECH_SEGMENTS, and CK_COHERE_GENERATED_LONG_REFERENCE"; \
	else \
		output_dir="$${CK_COHERE_GENERATED_LONG_OUTPUT:-build/cohere-generated-long-audio}"; \
		profile_arg=""; \
		if [ "$${CK_COHERE_GENERATED_PROFILE:-0}" = "1" ]; then profile_arg="--profile"; fi; \
		mkdir -p "$$output_dir"; \
		$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/export_audio_segment_plan_v8.py \
			--vad "$$CK_COHERE_TRANSCRIBE_SPEECH_SEGMENTS" \
			--audio "$$CK_COHERE_TRANSCRIBE_LONG_AUDIO" \
			--output "$$output_dir/segments.txt" && \
		$(CC) $(CFLAGS) -std=c11 -Wall -Wextra -Werror \
			version/v8/src/ck_audio_encoder_decoder_transcribe_v8.c \
			-ldl -o "$$output_dir/cohere-transcribe" && \
		$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/run_cohere_generated_long_audio_v8.py \
			--host "$$output_dir/cohere-transcribe" \
			--host-source version/v8/src/ck_audio_encoder_decoder_transcribe_v8.c \
			--source-revision "$$(git rev-parse HEAD)" \
			--encoder-runtime "$$CK_COHERE_GENERATED_ENCODER_RUNTIME" \
			--decoder-runtime "$$CK_COHERE_GENERATED_DECODER_RUNTIME" \
			--input "$$CK_COHERE_TRANSCRIBE_LONG_AUDIO" \
			--segment-plan "$$output_dir/segments.txt" \
			--reference-report "$$CK_COHERE_GENERATED_LONG_REFERENCE" \
			--timeout "$${CK_COHERE_GENERATED_LONG_TIMEOUT:-7200}" \
			$$profile_arg \
			--output "$$output_dir/certification.json"; \
	fi

.PHONY: test-cohere-asr-v2-generated-long-audio-auto
test-cohere-asr-v2-generated-long-audio-auto:
	@if [ -z "$$CK_COHERE_ASR_V2_LONG_RUNTIME" ] || \
	    [ -z "$$CK_COHERE_ASR_V2_LONG_AUDIO" ] || \
	    [ -z "$$CK_COHERE_ASR_V2_LONG_REFERENCE" ]; then \
		echo "SKIP: set CK_COHERE_ASR_V2_LONG_RUNTIME, CK_COHERE_ASR_V2_LONG_AUDIO, and CK_COHERE_ASR_V2_LONG_REFERENCE"; \
	else \
		set --; \
		if [ -n "$$CK_COHERE_ASR_V2_LONG_WEIGHTS" ]; then set -- "$$@" --weights "$$CK_COHERE_ASR_V2_LONG_WEIGHTS"; fi; \
		if [ -n "$$CK_COHERE_ASR_V2_LONG_MAX_WORD_EDITS" ]; then set -- "$$@" --max-reference-word-edits "$$CK_COHERE_ASR_V2_LONG_MAX_WORD_EDITS"; fi; \
		if [ "$$CK_COHERE_ASR_V2_LONG_KV_CACHE" = 1 ]; then set -- "$$@" --kv-cache; fi; \
		if [ -n "$$CK_COHERE_ASR_V2_LONG_BASELINE" ]; then set -- "$$@" --baseline-report "$$CK_COHERE_ASR_V2_LONG_BASELINE"; fi; \
		$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/run_cohere_asr_v2_generated_long_v8.py \
			--runtime-dir "$$CK_COHERE_ASR_V2_LONG_RUNTIME" \
			--summary-only \
			--audio "$$CK_COHERE_ASR_V2_LONG_AUDIO" \
			--reference-report "$$CK_COHERE_ASR_V2_LONG_REFERENCE" \
			--output "$${CK_COHERE_ASR_V2_LONG_REPORT:-build/cohere-asr-v2-generated-long-audio.json}" "$$@"; \
	fi

.PHONY: test-cohere-asr-v2-generated-e2e-auto
test-cohere-asr-v2-generated-e2e-auto:
	@if [ -z "$$CK_COHERE_ASR_V2_RUNTIME" ] || \
	    [ -z "$$CK_COHERE_ASR_V2_AUDIO" ] || \
	    [ -z "$$CK_COHERE_ASR_V2_FIXTURE" ] || \
	    [ -z "$$CK_COHERE_ASR_V2_FRONTEND_FIXTURE" ] || \
	    [ -z "$$CK_COHERE_ASR_V2_TOKENIZER" ]; then \
		echo "SKIP: set CK_COHERE_ASR_V2_RUNTIME, CK_COHERE_ASR_V2_AUDIO, CK_COHERE_ASR_V2_FIXTURE, CK_COHERE_ASR_V2_FRONTEND_FIXTURE, and CK_COHERE_ASR_V2_TOKENIZER"; \
	else \
		output="$${CK_COHERE_ASR_V2_E2E_REPORT:-build/cohere-asr-v2-generated-e2e.json}"; \
		mkdir -p "$$(dirname "$$output")"; \
		$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/run_cohere_asr_v2_generated_e2e_v8.py \
			--runtime-dir "$$CK_COHERE_ASR_V2_RUNTIME" \
			--weights "$$CK_COHERE_ASR_V2_RUNTIME/weights.bump" \
			--manifest-map "$$CK_COHERE_ASR_V2_RUNTIME/weights_manifest.map" \
			--wav "$$CK_COHERE_ASR_V2_AUDIO" \
			--fixture "$$CK_COHERE_ASR_V2_FIXTURE" \
			--frontend-fixture "$$CK_COHERE_ASR_V2_FRONTEND_FIXTURE" \
			--tokenizer "$$CK_COHERE_ASR_V2_TOKENIZER" \
			--output "$$output"; \
	fi

# Policy:
# - Keep public/operator-facing test entrypoints version-neutral (`make test`,
#   `make nightly`, `make regression-fast`, future `make vision-test`,
#   `make vision-parity`).
# - Versioned targets below are internal bring-up shims only. Do not grow the
#   public surface with bespoke `test-vX-*` / `nightly-vX-*` names.
# - New lanes are promoted behind the stable parent targets only after they pass
#   the current regression lane plus the newer capability-specific coverage.
test-v8-vision: $(LIB_VISION)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_vision.py
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) tests/test_v8_siglip_template.py

test-v8-vision-kernels: $(LIB_VISION)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_vision.py

test-head-major-q5-outproj: $(LIB)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_head_major_q5_outproj.py

test-head-major-q5-outproj-quick: $(LIB)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_head_major_q5_outproj.py --quick

test-v8-qwen3vl: $(LIB_VISION) $(LIB)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) tests/test_v8_qwen3vl_template.py
	$(PYTHON) $(PYTHONFLAGS) -m unittest tests.test_v8_codegen_bridge.V8CodegenBridgeTests.test_qwen3vl_decode_uses_resolved_mrope_and_attention_contracts -v
	$(PYTHON) $(PYTHONFLAGS) -m unittest \
		tests.test_v8_native_bridge_host.V8NativeBridgeHostTests.test_engine_has_canonical_soname \
		tests.test_v8_native_bridge_host.V8NativeBridgeHostTests.test_decoder_loader_uses_requested_engine_when_adjacent_copy_matches \
		tests.test_v8_native_bridge_host.V8NativeBridgeHostTests.test_decoder_loader_rejects_mismatched_adjacent_engine -v
	$(PYTHON) $(PYTHONFLAGS) tests/test_v8_vision_encoder_accuracy_gate.py
	$(PYTHON) $(PYTHONFLAGS) tests/test_nightly_runner_artifact_status.py

# Fast production-order contract lane. This validates the real circuit and
# production dimensions without claiming that model artifacts were executed.
test-qwen3vl-methodical-parity: $(LIB) $(LIB_VISION)
	@$(PYTHON) $(PYTHONFLAGS) -m unittest tests.test_v8_qwen3vl_methodical_parity -v
	@echo "qwen3vl_checkpoint_coverage max_diff=0 tol=0 [PASS]"
	@$(PYTHON) $(PYTHONFLAGS) -m unittest tests.test_v8_qwen3vl_template -v
	@echo "qwen3vl_circuit_codegen max_diff=0 tol=0 [PASS]"
	@$(PYTHON) $(PYTHONFLAGS) -m unittest tests.test_v8_encoder_row_parallel -v
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_vision.py
	@echo "qwen3vl_frontend_mrope max_diff=0 tol=0 [PASS]"
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_attention_full.py
	@echo "qwen3vl_attention_contract max_diff=0 tol=0 [PASS]"
	@$(MAKE) --no-print-directory test-q8-composed-llama-parity
	@echo "qwen3vl_q8_projection_matrix max_diff=0 tol=0 [PASS]"
	@$(PYTHON) $(PYTHONFLAGS) -m unittest tests.test_v8_multitoken_eos_contract -v
	@echo "qwen3vl_eos_contract max_diff=0 tol=0 [PASS]"
	@$(PYTHON) $(PYTHONFLAGS) -m unittest tests.test_v8_decoder_first_token_parity -v
	@echo "qwen3vl_segmented_dump_alignment max_diff=0 tol=0 [PASS]"

# Artifact-backed lane. Each invocation runs the generated encoder through the
# requested layer and X-ray reports the first failing semantic edge. Missing
# artifacts are a hard failure because this target is the full-model claim.
test-qwen3vl-methodical-parity-full: test-qwen3vl-methodical-parity
	@test -f "$(V8_QWEN3VL_METHODICAL_MMPROJ)" || { echo "ERROR: missing Qwen3-VL mmproj: $(V8_QWEN3VL_METHODICAL_MMPROJ)"; exit 2; }
	@test -f "$(V8_QWEN3VL_METHODICAL_IMAGE)" || { echo "ERROR: missing canonical image: $(V8_QWEN3VL_METHODICAL_IMAGE)"; exit 2; }
	@set -e; for layer in $(V8_QWEN3VL_METHODICAL_LAYERS); do \
		echo "Qwen3-VL X-ray layer $$layer"; \
		layer_dir="$(V8_QWEN3VL_METHODICAL_WORKDIR)/layer_$$layer"; \
		if ! $(PYTHON) version/v8/scripts/xray_vision_parity_v8.py \
			--backend llamacpp \
			--gguf "$(V8_QWEN3VL_METHODICAL_MMPROJ)" \
			--image "$(V8_QWEN3VL_METHODICAL_IMAGE)" \
			--image-max-tokens 1024 \
			--layer $$layer \
			--execution-mode production \
			--output-dir "$$layer_dir"; then \
			control_dump="$$layer_dir/capture/llama_parity_dumps/dump.bin"; \
			if [ -f "$$control_dump" ]; then \
				echo "Running exact-input Q8 control for first divergent layer $$layer"; \
				V8_Q8_COMPOSED_REAL_DUMP="$$control_dump" V8_Q8_COMPOSED_LAYER="$$layer" \
					$(MAKE) --no-print-directory test-q8-composed-llama-parity; \
			fi; \
			exit 1; \
		fi; \
	done

.PHONY: test-qwen3vl-methodical-parity test-qwen3vl-methodical-parity-full

test-v8-qwen3vl-e2e-smoke:
	@if [ ! -f "$(V8_QWEN3VL_CACHED_MODEL)" ] || [ ! -f "$(V8_QWEN3VL_CACHED_MMPROJ)" ]; then \
		echo "SKIP: Qwen3-VL cached decoder/mmproj not found under $(V8_QWEN3VL_CACHE_DIR)"; \
	else \
		echo "Running cached v8 Qwen3-VL image -> mmproj -> decoder smoke..."; \
		CK_NUM_THREADS=$(V8_VISION_ENCODER_THREADS) OMP_NUM_THREADS=1 \
			$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/ck_run_v8.py run "$(V8_QWEN3VL_CACHED_MODEL)" \
			--mmproj "$(V8_QWEN3VL_CACHED_MMPROJ)" \
			--image-path "$(V8_QWEN3VL_IMAGE)" \
			--prompt "Explain this image." \
			--context-len 1024 \
			--force-compile \
			--thinking-mode suppressed \
			--max-tokens $(V8_QWEN3VL_MAX_TOKENS) \
			--temperature 0.0; \
	fi

test-v8-qwen3vl-ocr-smoke:
	@if [ ! -f "$(V8_QWEN3VL_CACHED_MODEL)" ] || [ ! -f "$(V8_QWEN3VL_CACHED_MMPROJ)" ]; then \
		echo "SKIP: Qwen3-VL cached decoder/mmproj not found under $(V8_QWEN3VL_CACHE_DIR)"; \
	else \
		$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/generate_ocr_assets_v8.py; \
		echo "Running cached v8 Qwen3-VL OCR smoke..."; \
		CK_NUM_THREADS=$${CK_NUM_THREADS:-24} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
			$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/ck_run_v8.py run "$(V8_QWEN3VL_MODEL)" \
			--mmproj "hf://Qwen/Qwen3-VL-8B-Instruct-GGUF/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf" \
			--image-path "$(V8_QWEN3VL_OCR_IMAGE)" \
			--image-min-tokens $(V8_QWEN3VL_OCR_IMAGE_MIN_TOKENS) \
			$(if $(V8_QWEN3VL_OCR_IMAGE_MAX_TOKENS),--image-max-tokens $(V8_QWEN3VL_OCR_IMAGE_MAX_TOKENS),) \
			--prompt "$(V8_QWEN3VL_OCR_PROMPT)" \
			--context-len 1024 \
			--force-compile \
			--thinking-mode suppressed \
			--max-tokens $(V8_QWEN3VL_OCR_MAX_TOKENS) \
			--temperature 0.0; \
	fi

bench-v8-qwen3vl-ocr-quick:
	@$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/generate_ocr_assets_v8.py
	CK_NUM_THREADS=$${CK_NUM_THREADS:-24} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/bench_v8_qwen3vl_ocr.py \
		--images "$(V8_QWEN3VL_OCR_IMAGE)" \
		--threads $${CK_NUM_THREADS:-24} \
		--max-tokens $(V8_QWEN3VL_OCR_MAX_TOKENS) \
		--context-len 1024 \
		--image-min-tokens $(V8_QWEN3VL_OCR_IMAGE_MIN_TOKENS) \
		$(if $(V8_QWEN3VL_OCR_IMAGE_MAX_TOKENS),--image-max-tokens $(V8_QWEN3VL_OCR_IMAGE_MAX_TOKENS),) \
		$${V8_QWEN3VL_OCR_EXTRA_ARGS:-} \
		--json-out build/v8_qwen3vl_ocr_quick_t$${CK_NUM_THREADS:-24}.json

bench-v8-qwen3vl-ocr-fast:
	@$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/generate_ocr_assets_v8.py
	CK_NUM_THREADS=$${CK_NUM_THREADS:-24} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/bench_v8_qwen3vl_ocr.py \
		--threads $${CK_NUM_THREADS:-24} \
		--max-tokens $(V8_QWEN3VL_OCR_MAX_TOKENS) \
		--context-len 1024 \
		--image-min-tokens 64 \
		--image-max-tokens 64 \
		$${V8_QWEN3VL_OCR_EXTRA_ARGS:-} \
		--json-out build/v8_qwen3vl_ocr_fast_t$${CK_NUM_THREADS:-24}.json

bench-v8-qwen3vl-ocr:
	@$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/generate_ocr_assets_v8.py
	CK_NUM_THREADS=$${CK_NUM_THREADS:-24} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/bench_v8_qwen3vl_ocr.py \
		--threads $${CK_NUM_THREADS:-24} \
		--max-tokens $(V8_QWEN3VL_OCR_MAX_TOKENS) \
		--context-len 1024 \
		--image-min-tokens $(V8_QWEN3VL_OCR_IMAGE_MIN_TOKENS) \
		$(if $(V8_QWEN3VL_OCR_IMAGE_MAX_TOKENS),--image-max-tokens $(V8_QWEN3VL_OCR_IMAGE_MAX_TOKENS),) \
		$${V8_QWEN3VL_OCR_EXTRA_ARGS:-} \
		--json-out build/v8_qwen3vl_ocr_t$${CK_NUM_THREADS:-24}.json

test-v8-gemma4-vision-smoke:
	@avail_kb=$$(awk '/MemAvailable:/ {print $$2}' /proc/meminfo 2>/dev/null || echo 0); \
	threshold_kb=$$(( $(V8_GEMMA4_MIN_MEM_GB) * 1024 * 1024 )); \
	if [ "$$avail_kb" -lt "$$threshold_kb" ]; then \
		avail_gb=$$(( $$avail_kb / 1024 / 1024 )); \
		echo "SKIP: Gemma4 vision smoke needs >=$(V8_GEMMA4_MIN_MEM_GB) GiB MemAvailable; found $${avail_gb} GiB"; \
	elif [ ! -f "$(V8_GEMMA4_CACHED_MODEL)" ] || [ ! -f "$(V8_GEMMA4_CACHED_MMPROJ)" ]; then \
		echo "SKIP: Gemma4 cached decoder/mmproj not found under $(V8_GEMMA4_CACHE_DIR)"; \
	else \
		echo "Running cached v8 Gemma4 image -> mmproj -> decoder smoke..."; \
		CK_NUM_THREADS=$${CK_NUM_THREADS:-24} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
			version/v8/scripts/cks-v8-run run "$(V8_GEMMA4_CACHED_MODEL)" \
			--mmproj "$(V8_GEMMA4_CACHED_MMPROJ)" \
			--image-path "$(V8_GEMMA4_VISION_IMAGE)" \
			--prompt "$(V8_GEMMA4_VISION_PROMPT)" \
			--context-len $(V8_GEMMA4_VISION_CONTEXT) \
			--force-compile \
			--chat-template gemma4 \
			--max-tokens $(V8_GEMMA4_VISION_MAX_TOKENS) \
			--temperature 0.0; \
	fi

test-v8-vision-smoke: test-v8-vision-kernels test-v8-qwen3vl test-v8-qwen3vl-e2e-smoke test-v8-gemma4-vision-smoke

test-v8-qwen36-contract:
	@echo "Running Qwen3.6-27B official config and tensor-inventory contracts..."
	@$(PYTHON) -m unittest tests.test_v8_qwen36_contract -v

test-v8-xeon-family-contracts:
	@echo "Running Xeon/high-memory family compiler and circuit contracts..."
	@$(PYTHON) -m unittest \
		tests.test_v8_gemma4_scaffold \
		tests.test_v8_native_bridge_host.V8NativeBridgeHostTests.test_vision_prefix_decode_policy_respects_gemma_variant \
		tests.test_v8_native_bridge_host.V8NativeBridgeHostTests.test_gemma4_e4b_rejects_stale_noncausal_encoder_bundle \
		tests.test_v8_native_bridge_host.V8NativeBridgeHostTests.test_gemma4_stale_decode_policy_rejected_before_encoder_load \
		tests.test_v8_glm4_template \
		tests.test_v8_kimi_template \
		tests.test_v8_qwen36_contract \
		tests.test_v8_template_circuit_audit \
		-v

.PHONY: test-v8-qwen38-dense-contracts
test-v8-qwen38-dense-contracts:
	@$(PYTHON) -m pytest -q \
		tests/test_v8_qwen38_contract.py \
		tests/test_v8_qwen36_contract.py \
		tests/test_ck_chat_runtime_contract.py

.PHONY: test-v8-dense-vision-contracts
test-v8-dense-vision-contracts:
	@$(PYTHON) -m pytest -q \
		tests/test_v8_vision_declarations.py \
		tests/test_v8_xray_precision_sensitivity.py \
		tests/test_v8_vision_checkpoint.py \
		tests/test_v8_full_vision_xray.py \
		tests/test_v8_visual_prefix.py \
		tests/test_v8_dense_contracts.py \
		tests/test_v8_grid_encoder.py \
		tests/test_v8_clip_grid.py \
		tests/test_v8_gguf_bytelevel_pretokenizer.py \
		server/tests/test_visual_session.py \
		server/tests/test_session_image_audit.py

.PHONY: test-v8-multimodal-ocr-contracts
test-v8-multimodal-ocr-contracts:
	@$(PYTHON) -m unittest -q \
		tests.test_v8_multimodal_ocr_corpus_certification \
		tests.test_v8_gemma4_scaffold.Gemma3RopeMetadataTests.test_gemma4_bridge_uses_persistent_cache_after_mixed_prefill \
		tests.test_v8_decoder_first_token_parity \
		tests.test_v8_multitoken_eos_contract

.PHONY: test-v8-routed-moe-contracts
test-v8-routed-moe-contracts:
	@$(PYTHON) -m pytest -q \
		tests/test_v8_qwen35moe_contract.py \
		unittest/test_moe_swiglu_q4k_mixed_parallel.py

.PHONY: test-v8-qwen38-flash-contracts
test-v8-qwen38-flash-contracts: $(BUILD_DIR)/libckernel_engine.so
	@$(PYTHON) -m pytest -q \
		tests/test_v8_terminal_rows.py \
		tests/test_v8_qwen4_exp_contract.py \
		tests/test_v8_runtime_kernel_build_requirements.py \
		tests/test_compare_multitoken_logits_v8.py \
		unittest/test_hyper_connection_bf16.py \
		unittest/test_hyper_connection_quantized.py \
		unittest/test_qwen4_exp_packed_moe_bf16.py \
		unittest/test_qwen4_exp_ple_bf16.py \
		unittest/test_qwen4_exp_ple_quantized.py \
		unittest/test_qwen4_exp_qsa_bf16.py \
		unittest/test_moe_swiglu_q4k_k_gated.py \
		unittest/test_moe_swiglu_q4k_q5_0.py \
		unittest/test_moe_swiglu_q4k_q8_0.py \
		unittest/test_moe_q4k_expert_reuse.py \
		unittest/test_moe_swiglu_shared_bf16_gated.py \
		unittest/test_recurrent_norm_sigmoid_gate_llama.py \
		unittest/bf16/test_attn_gate_sigmoid_pytorch_storage_bf16.py \
		unittest/bf16/test_gemv_storage_contract_bf16.py \
		unittest/bf16/test_moe_softmax_topk_router_bf16.py \
		unittest/bf16/test_recurrent_dt_gate_pytorch_fp32.py

.PHONY: test-v8-cohere-laguna-contracts
test-v8-cohere-laguna-contracts:
	@echo "Running Cohere and Laguna compiler/circuit contracts..."
	@$(PYTHON) -m unittest \
		tests.test_v8_cohere2_contract \
		tests.test_v8_cohere2_moe_contract \
		tests.test_v8_cohere_compass_contract \
		tests.test_v8_cohere_generated_audio_profile \
		tests.test_v8_laguna_contract \
		-v

.PHONY: test-v8-artifact-compile-matrix
test-v8-artifact-compile-matrix: $(BUILD_DIR)/libckernel_engine.so $(BUILD_DIR)/libckernel_tokenizer.so
	@echo "Running real-manifest lowering, link, and load matrix..."
	@$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_artifact_compile_matrix.py tests/test_v8_bert_encoder.py tests/test_v8_embedding_batch.py

.PHONY: test-v8-muse-glimmer-contracts
test-v8-muse-glimmer-contracts: $(BUILD_DIR)/libckernel_engine.so
	@echo "Running Muse-Glimmer text compiler and exact BF16 kernel contracts..."
	@$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_muse_glimmer_text.py tests/test_v8_muse_glimmer_gguf.py
	@CK_ENGINE_SO=$(BUILD_DIR)/libckernel_engine.so \
		CK_MUSE_SKIP_ONEDNN_ATTENTION=$(if $(filter 1,$(USE_ONEDNN)),0,1) \
		LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH \
		$(PYTHON) unittest/bf16/test_muse_glimmer_norms_bf16.py

.PHONY: test-v8-capability-cases
test-v8-capability-cases:
	@$(PYTHON) -m pytest -q \
		tests/test_v8_capability_cases.py \
		tests/test_v8_capability_evidence.py
	@$(PYTHON) version/v8/scripts/audit_capability_cases_v8.py \
		--report $(BUILD_DIR)/v8/capability-case-audit.json

test-v8-model-smoke: test-v8-template-circuit-audit v8-regression-fast test-v8-qwen36-highmem test-v8-gemma4-highmem test-v8-nemotron9-highmem test-v8-glm4-highmem test-v8-kimi-highmem

test-v8-xeon-highmem: test-v8-xeon-family-contracts test-v8-qwen36-highmem test-v8-gemma4-highmem test-v8-nemotron9-highmem test-v8-glm4-highmem test-v8-kimi-highmem
	@echo "Xeon/high-memory family suite complete."

parity-v8-qwen3vl-mmproj:
	@if [ ! -f "$(V8_QWEN3VL_MMPROJ)" ]; then \
		echo "Skipping v8 Qwen3-VL mmproj parity: $(V8_QWEN3VL_MMPROJ) not found"; \
		exit 0; \
	fi
	$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/parity_qwen3vl_mmproj_v8.py --gguf "$(V8_QWEN3VL_MMPROJ)"

qwen3vl-encoder-prefix-parity:
	@if [ ! -f "$(V8_QWEN3VL_CACHED_MMPROJ)" ]; then \
		echo "SKIP: Qwen3-VL cached mmproj not found: $(V8_QWEN3VL_CACHED_MMPROJ)"; \
	elif [ ! -f "$(V8_QWEN3VL_ENCODER_PARITY_SUMMARY)" ]; then \
		echo "SKIP: Qwen3-VL encoder parity summary not found: $(V8_QWEN3VL_ENCODER_PARITY_SUMMARY)"; \
	else \
		CK_NUM_THREADS=$${CK_NUM_THREADS:-20} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-20} CK_LLAMA_CPP_ROOT=$${CK_LLAMA_CPP_ROOT:-$(V8_QWEN3VL_ENCODER_PARITY_LLAMA_CPP_ROOT)} \
		$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/qwen3vl_encoder_prefix_parity_suite_v8.py \
			--gguf "$(V8_QWEN3VL_CACHED_MMPROJ)" \
			--summary-json "$(V8_QWEN3VL_ENCODER_PARITY_SUMMARY)" \
			--limit $(V8_QWEN3VL_ENCODER_PARITY_LIMIT) \
			--output-dir "$(V8_QWEN3VL_ENCODER_PARITY_OUTPUT)" \
			--runtime-dir "$(V8_QWEN3VL_ENCODER_PARITY_RUNTIME)" \
			--image-max-tokens $(V8_QWEN3VL_ENCODER_PARITY_IMAGE_MAX_TOKENS) \
			--llama-flash-attn $(V8_QWEN3VL_ENCODER_PARITY_LLAMA_FLASH_ATTN) \
			--threads $${CK_NUM_THREADS:-20} \
			--ck-threads $${CK_NUM_THREADS:-20} \
			--min-cosine $(V8_QWEN3VL_ENCODER_PARITY_MIN_COSINE) \
			--max-rmse $(V8_QWEN3VL_ENCODER_PARITY_MAX_RMSE); \
	fi

vision-encoder-full:
	CK_NUM_THREADS=$(V8_VISION_ENCODER_THREADS) OMP_NUM_THREADS=$(V8_VISION_ENCODER_THREADS) \
		$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/vision_encoder_accuracy_gate_v8.py \
		--family "$(V8_VISION_ENCODER_FAMILY)" --mode "$(V8_VISION_ENCODER_MODE)" \
		--output-dir "$(V8_VISION_ENCODER_OUTPUT)" --threads "$(V8_VISION_ENCODER_THREADS)" \
		$(if $(wildcard $(V8_QWEN3VL_CACHED_MMPROJ)),--q4-mmproj "$(V8_QWEN3VL_CACHED_MMPROJ)",) \
		$(if $(V8_QWEN3VL_BF16_CHECKPOINT),--bf16-checkpoint "$(V8_QWEN3VL_BF16_CHECKPOINT)",) \
		$(if $(V8_QWEN3VL_BF16_RUNTIME),--bf16-runtime-dir "$(V8_QWEN3VL_BF16_RUNTIME)",) \
		$(if $(V8_QWEN3VL_BF16_WEIGHTS),--bf16-weights-bump "$(V8_QWEN3VL_BF16_WEIGHTS)",) \
		$(if $(filter 1,$(V8_VISION_ENCODER_REQUIRE_ARTIFACTS)),--require-artifacts,) \
		$(if $(filter 1,$(V8_VISION_ENCODER_ALLOW_NON_AVX512)),--allow-non-avx512,) \
		$(if $(filter 1,$(V8_VISION_ENCODER_FULL_LAYERS)),--full-layers,) \
		$(if $(filter 1,$(V8_VISION_ENCODER_KEEP_ARTIFACTS)),--keep-artifacts,)

vision-encoder-q4-full:
	$(MAKE) vision-encoder-full V8_VISION_ENCODER_MODE=q4 V8_VISION_ENCODER_OUTPUT="$(V8_VISION_ENCODER_OUTPUT)/q4-only"

vision-encoder-bf16-full:
	$(MAKE) vision-encoder-full V8_VISION_ENCODER_MODE=bf16 V8_VISION_ENCODER_OUTPUT="$(V8_VISION_ENCODER_OUTPUT)/bf16-only"

.PHONY: vision-encoder-full vision-encoder-q4-full vision-encoder-bf16-full

test-deltanet: $(LIB)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) tests/test_deltanet.py $(ARGS)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_deltanet_pytorch_bf16.py $(ARGS)

test-ssm-conv: $(LIB)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_ssm_conv.py $(ARGS)

test-recurrent-split-qkv: $(LIB)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_recurrent_split_qkv.py $(ARGS)

test-split-q-gate: $(LIB)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_split_q_gate.py $(ARGS)

test-recurrent-dt-gate: $(LIB)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_recurrent_dt_gate.py $(ARGS)

test-recurrent-conv-state-update: $(LIB)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_recurrent_conv_state_update.py $(ARGS)

test-recurrent-silu: $(LIB)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_recurrent_silu.py $(ARGS)

test-relu2: $(LIB)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_relu2.py $(ARGS)

test-relu2-perf: $(LIB)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_relu2.py --benchmark

test-nemotron-router: $(LIB)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_nemotron_router.py $(ARGS)

test-nemotron-router-perf: $(LIB)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_nemotron_router.py --benchmark

test-moe-relu2-expert: $(LIB)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_moe_relu2_expert.py $(ARGS)

test-moe-relu2-expert-perf: $(LIB)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_moe_relu2_expert.py --benchmark

test-mamba2-reference: $(LIB)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_mamba2_reference.py $(ARGS)

test-mamba2-reference-perf: $(LIB)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_mamba2_reference.py --benchmark

test-recurrent-split-conv-qkv: $(LIB)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_recurrent_split_conv_qkv.py $(ARGS)

test-recurrent-qk-l2-norm: $(LIB)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_recurrent_qk_l2_norm.py $(ARGS)

test-recurrent-norm-gate: $(LIB)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_recurrent_norm_gate.py $(ARGS)

test-attn-gate-sigmoid-mul: $(LIB)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_attn_gate_sigmoid_mul.py $(ARGS)

libckernel_rope.so: $(LIB_ROPE)
	@true

libckernel_quant.so: $(LIB_QUANT)
	@true

test-libs: $(LIB_GELU) $(LIB_RMSNORM) $(LIB_LN) $(LIB_SOFT) $(LIB_SWIGLU) $(LIB_SIGMOID) $(LIB_ATTENTION) $(LIB_ROPE) $(LIB_RELU) $(LIB_VISION) $(LIB_QUANT) $(LIB_PARITY)

test-quant: $(LIB_QUANT) $(LIB)
	@set -e; \
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_quant_kernels.py; \
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_q4_k_q8_k_matvec.py; \
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_q6k_kernels.py; \
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_q4_k_quantize.py

# =============================================================================
# E2E Integration Tests
# =============================================================================
# Full end-to-end integration tests: kernel compilation, IR codegen, inference
# Downloads Qwen/SmolLM if not cached, runs full pipeline validation
#
# Usage:
#   make e2e           - Run full integration tests (uses cached model if available)
#   make e2e-quick     - Quick test with smallest available model
#   make e2e-qwen      - Test with Qwen2-0.5B (recommended, ~400MB)
#   make e2e-smollm    - Test with SmolLM2-360M (~200MB)
#
.PHONY: test-legacy-runner-kernel-source-policy
test-legacy-runner-kernel-source-policy:
	@$(PYTHON) $(PYTHONFLAGS) -m unittest tests.test_legacy_runner_kernel_source_policy -v

e2e: test-legacy-runner-kernel-source-policy
	@echo "========================================"
	@echo "  CK-Engine E2E Integration Tests"
	@echo "========================================"
	@bash scripts/full_integration_testing.sh

e2e-quick:
	@echo "Running quick E2E test..."
	@bash scripts/full_integration_testing.sh --quick 2>/dev/null || bash scripts/full_integration_testing.sh

e2e-qwen:
	@echo "Running E2E test with Qwen2-0.5B..."
	@$(PYTHON) scripts/v6.5/ck_run_v6_5.py run "hf://Qwen/Qwen2-0.5B-Instruct-GGUF/qwen2-0_5b-instruct-q4_k_m.gguf" --prompt "Hello" --max-tokens 10

e2e-smollm:
	@echo "Running E2E test with SmolLM2-360M..."
	@$(PYTHON) scripts/v6.5/ck_run_v6_5.py run "hf://itlwas/SmolLM2-360M-Q4_K_M-GGUF/smollm2-360m-instruct-q4_k_m.gguf" --prompt "Hello" --max-tokens 10

# v6.6 E2E test - runs release gate + local sanity.
# NOTE:
# - `v6.6-gate` is runtime-optional for parity (SKIP is allowed when llama runtime is absent).
# - Use `v6.6-validate-parity-matrix-required` for strict runtime-required parity.
e2e-v66:
	@echo "========================================"
	@echo "  CK-Engine v6.6 E2E Test"
	@echo "========================================"
	@echo "[1/2] Run v6.6 gate suite (contracts + matrix-smoke + parity + long decode)..."
	@$(MAKE) --no-print-directory v6.6-gate || { echo "v6.6 gate failed"; exit 1; }
	@echo "[2/2] Run quick sanity tests..."
	@cd version/legacy/v6.6/test && $(MAKE) quick || { echo "Tests failed"; exit 1; }
	@echo "========================================"
	@echo "  v6.6 E2E Test PASSED"
	@echo "========================================"

# v6.6 E2E with full test suite
e2e-v66-full:
	@echo "========================================"
	@echo "  CK-Engine v6.6 Full E2E Test"
	@echo "========================================"
	@$(MAKE) --no-print-directory v6.6-gate || { echo "v6.6 gate failed"; exit 1; }
	@cd version/legacy/v6.6/test && $(MAKE) all
	@echo "========================================"
	@echo "  v6.6 Full E2E Test PASSED"
	@echo "========================================"

# =============================================================================
# LOCAL CI - Mirrors .github/workflows/ci-fast.yml
# =============================================================================
# Run this before pushing to catch failures early
# Each step stops on first failure

ci-local:
	@echo "========================================"
	@echo "  CK-Engine Local CI"
	@echo "========================================"
	@echo ""
	@echo "[1/7] Tooling contract validation..."
	@$(PYTHON) version/legacy/v6.6/scripts/validate_tooling_contracts.py || { echo "FAIL: Tooling contracts"; exit 1; }
	@echo ""
	@echo "[2/7] Kernel map validation..."
	@$(PYTHON) version/legacy/v6.6/kernel_maps/test_validation.py --quick || { echo "FAIL: Kernel map validation"; exit 1; }
	@echo ""
	@echo "[3/7] Registry validation..."
	@$(PYTHON) version/legacy/v6.6/scripts/validate_kernel_registry.py || { echo "FAIL: Registry validation"; exit 1; }
	@echo ""
	@echo "[4/7] Unit tests (bindings, IR lowering, templates)..."
	@$(PYTHON) -m pytest version/legacy/v6.6/test/test_kernel_bindings.py version/legacy/v6.6/test/test_ir_lowering.py version/legacy/v6.6/test/test_template_smoke.py -v || { echo "FAIL: Unit tests"; exit 1; }
	@echo ""
	@echo "[5/7] Build CK-Engine..."
	@$(MAKE) clean || true
	@$(MAKE) -j$(nproc) || { echo "FAIL: Build"; exit 1; }
	@echo ""
	@echo "[6/7] E2E Qwen2..."
	@$(PYTHON) version/legacy/v6.6/scripts/ck_run_v6_6.py run "hf://Qwen/Qwen2-0.5B-Instruct-GGUF/qwen2-0_5b-instruct-q4_k_m.gguf" --prompt "Hello" --max-tokens 4 --context-len 512 --force-compile || { echo "FAIL: Qwen2 E2E"; exit 1; }
	@echo ""
	@echo "[7/7] E2E Qwen3..."
	@$(PYTHON) version/legacy/v6.6/scripts/ck_run_v6_6.py run "hf://Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf" --prompt "Hello" --max-tokens 4 --context-len 512 --force-compile || { echo "FAIL: Qwen3 E2E"; exit 1; }
	@echo ""
	@echo "========================================"
	@echo "  Local CI PASSED - safe to push"
	@echo "========================================"

# Fast version: validation only, no build/inference
ci-local-fast:
	@echo "========================================"
	@echo "  CK-Engine Local CI (Fast)"
	@echo "========================================"
	@echo ""
	@echo "[1/4] Tooling contract validation..."
	@$(PYTHON) version/legacy/v6.6/scripts/validate_tooling_contracts.py || { echo "FAIL: Tooling contracts"; exit 1; }
	@echo ""
	@echo "[2/4] Kernel map validation..."
	@$(PYTHON) version/legacy/v6.6/kernel_maps/test_validation.py --quick || { echo "FAIL: Kernel map validation"; exit 1; }
	@echo ""
	@echo "[3/4] Registry validation..."
	@$(PYTHON) version/legacy/v6.6/scripts/validate_kernel_registry.py || { echo "FAIL: Registry validation"; exit 1; }
	@echo ""
	@echo "[4/4] Unit tests (bindings, IR lowering, templates)..."
	@$(PYTHON) -m pytest version/legacy/v6.6/test/test_kernel_bindings.py version/legacy/v6.6/test/test_ir_lowering.py version/legacy/v6.6/test/test_template_smoke.py -v || { echo "FAIL: Unit tests"; exit 1; }
	@echo ""
	@echo "========================================"
	@echo "  Fast CI PASSED - ready for full CI"
	@echo "========================================"

# =============================================================================
# LAYERED PIPELINE TESTS
# =============================================================================
# These tests validate each stage of the inference pipeline independently.
# Run them in order to pinpoint exactly where failures occur.
#
# Layer 1: Kernel parity with llama.cpp (do kernels match?)
# Layer 2: Bump conversion (are weights correct?)
# Layer 3: IR structure (is computation graph correct?)
# Layer 4: Codegen validation (does code compile?)
# Layer 5: Tensor flow (are dimensions correct?)
# Layer 6: E2E inference (does it produce coherent output?)
# =============================================================================

# Run all 6 layers of testing (stops at first failure)
test-full-pipeline:
	@echo "========================================"
	@echo "  CK-Engine Full Pipeline Validation"
	@echo "========================================"
	@bash scripts/test_full_pipeline.sh

# Quick pipeline test (skips slow kernel parity)
test-pipeline-quick:
	@bash scripts/test_full_pipeline.sh --quick

# Pipeline layers 1..5 only (skip L6 E2E)
test-pipeline-l1-l5:
	@bash scripts/test_full_pipeline.sh --max-layer 5

# Layer 1: Kernel parity with llama.cpp
test-kernel-parity:
	@echo "[Layer 1] Kernel Parity Tests..."
	@if [ -f scripts/test_kernels_vs_llamacpp.py ]; then \
		$(PYTHON) scripts/test_kernels_vs_llamacpp.py --quick; \
	else \
		echo "Kernel parity test not found"; \
	fi

test-kernel-parity-full:
	@echo "[Layer 1] Full Kernel Parity Tests..."
	@$(PYTHON) scripts/test_kernels_vs_llamacpp.py 2>&1 || { echo "Run 'make parity-libs' first"; exit 1; }

# Layer 2: Bump conversion validation
test-bump-conversion:
	@echo "[Layer 2] Bump Conversion Tests..."
	@$(PYTHON) scripts/test_bump_conversion.py --auto

# Layer 3: IR structure validation
test-ir-validation:
	@echo "[Layer 3] IR Structure Validation..."
	@$(PYTHON) scripts/test_ir_validation.py --auto

# Layer 4: Codegen validation
test-codegen-validation:
	@echo "[Layer 4] Codegen Validation..."
	@$(PYTHON) scripts/test_codegen_validation.py --auto

# Layer 5: Tensor flow validation (the "gibberish" detector)
test-tensor-flow:
	@echo "[Layer 5] Tensor Flow Validation..."
	@$(PYTHON) scripts/test_tensor_flow.py --auto

# Individual layer with specific model
test-layer-%:
	@bash scripts/test_full_pipeline.sh --layer $*

# List all pipeline test layers
test-pipeline-help:
	@echo ""
	@echo "Layered Pipeline Tests:"
	@echo "  make test-full-pipeline      - Run all 6 layers"
	@echo "  make test-pipeline-quick     - Run layers 2-6 (skip kernel parity)"
	@echo "  make test-pipeline-l1-l5     - Run layers 1-5 (skip L6 e2e)"
	@echo ""
	@echo "Individual Layers:"
	@echo "  make test-kernel-parity      - Layer 1: Kernel parity (quick)"
	@echo "  make test-kernel-parity-full - Layer 1: Kernel parity (all)"
	@echo "  make test-bump-conversion    - Layer 2: Bump conversion"
	@echo "  make test-ir-validation      - Layer 3: IR structure"
	@echo "  make test-codegen-validation - Layer 4: Codegen"
	@echo "  make test-tensor-flow        - Layer 5: Tensor flow"
	@echo "  make e2e                     - Layer 6: E2E inference"
	@echo ""
	@echo "Run specific layer:"
	@echo "  make test-layer-1            - Run layer 1 only"
	@echo "  make test-layer-5            - Run layer 5 only"
	@echo ""

unittest:
	@echo ""
	@echo "=========================================="
	@echo "  C-Kernel-Engine Unit Tests"
	@echo "=========================================="
	@echo ""
	@echo "Run with: python3 <script> or make test/nightly"
	@echo ""
	@echo "GEMM Backends:"
	@echo "  - MKL (USE_MKL=1):     Intel MKL cblas_sgemm - best for FP32 training"
	@echo "  - Native (default):   Custom AVX/AVX2/AVX-512 SIMD kernels"
	@echo "  - Quantized:          Custom Q4_K/Q6_K/Q8_K kernels (no MKL needed)"
	@echo ""
	@echo "FP32 Kernel Tests:"
	@echo "  unittest/test_gelu.py                  - GELU forward/backward"
	@echo "  unittest/test_rmsnorm.py               - RMSNorm forward/backward"
	@echo "  unittest/test_sigmoid.py               - Sigmoid forward/backward"
	@echo "  unittest/test_layernorm.py             - LayerNorm forward/backward"
	@echo "  unittest/test_softmax.py               - Causal softmax forward"
	@echo "  unittest/test_softmax_backward.py      - Causal softmax backward"
	@echo "  unittest/test_gemm.py                  - GEMM variants vs PyTorch"
	@echo "  unittest/test_mlp.py                   - MLP block forward/backward"
	@echo "  unittest/test_swiglu.py                - SwiGLU activation"
	@echo "  tests/test_deltanet.py                 - Gated DeltaNet forward/backward"
	@echo "  unittest/test_ssm_conv.py              - SSM causal conv forward/backward"
	@echo "  unittest/test_relu.py                  - ReLU activation"
	@echo "  unittest/test_attention.py             - Attention forward/backward"
	@echo "  unittest/test_attention_sliding_contract.py - Sliding-window attention contract"
	@echo "  unittest/test_rope.py                  - RoPE forward/backward"
	@echo ""
	@echo "Orchestration Tests:"
	@echo "  unittest/test_orchestration_layer.py   - Full layer forward (GQA/MHA)"
	@echo "  unittest/test_fused_swiglu_decode.py   - Fused SwiGLU decode MLP"
	@echo "  unittest/test_fused_attention_decode.py - Fused attention decode"
	@echo ""
	@echo "Quantization Tests:"
	@echo "  unittest/test_q4k_kernels.py           - Q4_K dequant + matvec"
	@echo "  unittest/test_q6k_kernels.py           - Q6_K dequant + matvec"
	@echo "  unittest/test_q4_k_quantize.py         - Q4_K quantization"
	@echo "  unittest/test_q4k_q8k_matvec.py        - Q4_K x Q8_K matmul"
	@echo "  unittest/test_v4_conversion.py         - GGUF -> bump v4 conversion sanity (requires GGUF)"
	@echo ""
	@echo "BF16 Tests:"
	@echo "  unittest/bf16/test_sigmoid_bf16.py     - BF16 sigmoid"
	@echo "  unittest/bf16/test_rmsnorm_bf16.py     - BF16 RMSNorm"
	@echo "  unittest/bf16/test_mlp_bf16.py         - BF16 MLP"
	@echo "  unittest/bf16/test_attention_bf16.py   - BF16 attention"
	@echo ""
	@echo "Tokenizer Tests:"
	@echo "  unittest/test_tokenizer_unified.py     - Unified tokenizer test suite"
	@echo "    - Foundation Tests: Custom vocab, UTF-8, emojis"
	@echo "    - True BPE Parity: 100% HuggingFace parity"
	@echo "    - Performance: Hash vs Trie vs Python"
	@echo ""
	@echo "Batch Commands:"
	@echo "  make test             - Run core kernel tests"
	@echo "  make test-bf16        - Run BF16 kernel tests"
	@echo "  make test-tokenizer   - Run tokenizer tests"
	@echo "  make nightly          - Run full nightly test suite (scripts/nightly_runner.py)"
	@echo "  make visualizer       - Run v7 IR visualizer E2E regression"
	@echo "  make visualizer-full  - Run visualizer E2E + train-runtime ASan artifact checks"
	@echo "  make v7-visualizer-health - Fast HTML/JS health check (tabs, functions, contracts)"
	@echo "  make v7-visualizer-generated-e2e - L3: generate + validate all visualizer artifacts"
	@echo ""

# Typo aliases
uittest: unittest
unittest-show: unittest
show_test: showtests

# Show all test-related make targets
showtests:
	@echo ""
	@echo "=========================================="
	@echo "  C-Kernel-Engine Test Targets"
	@echo "=========================================="
	@echo ""
	@echo "Quick Commands:"
	@echo "  make test             Run core kernel tests"
	@echo "  make test-bf16        Run BF16 kernel tests"
	@echo "  make test-quant       Run quantization kernel tests"
	@echo "  make test-flash-attention  Run flash attention tests (50K+ contexts)"
	@echo "  make test-attention-f16-split-kv  Run llama-backed FP16 split-KV contract"
	@echo "  make nightly          Run full test suite (doesn't stop on failure)"
	@echo ""
	@echo "Per-Kernel Libraries:"
	@echo "  make test-libs        Build per-kernel .so files for testing"
	@echo "  make test-relu        Run isolated ReLU C kernel tests (with PyTorch parity)"
	@echo ""
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	@echo "  QUANTIZATION TESTS (All Formats)"
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	@echo ""
	@echo "Legacy Quant Formats:"
	@echo "  unittest/test_q4_0_kernels.py     Q4_0 (4-bit, simple block)"
	@echo "  unittest/test_q4_1_kernels.py     Q4_1 (4-bit with min)"
	@echo "  unittest/test_q5_0_kernels.py     Q5_0 (5-bit, simple block)"
	@echo "  unittest/test_q5_1_kernels.py     Q5_1 (5-bit with min)"
	@echo "  unittest/test_q8_0_kernels.py     Q8_0 (8-bit, simple block)"
	@echo ""
	@echo "K-Quant Formats (Recommended):"
	@echo "  unittest/test_q4k_kernels.py      Q4_K dequant/quantize/gemv"
	@echo "  unittest/test_q6k_kernels.py      Q6_K dequant/quantize"
	@echo "  unittest/test_q4_k_quantize.py    Q4_K quantization"
	@echo "  unittest/test_q4_k_q8_k_matvec.py Q4_K x Q8_K matrix-vector"
	@echo "  unittest/test_quant_kernels.py    General quant kernel tests"
	@echo ""
	@echo "Batch Commands:"
	@echo "  make test-quant       Run all quantization tests"
	@echo "  make test-quant-server  Run on VNNI server (AVX-512)"
	@echo ""
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	@echo "  PARITY TESTS"
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	@echo ""
	@echo "PyTorch Parity:"
	@echo "  make litmus           LM head + cross-entropy backward parity"
	@echo "  make litmus-demo      100x100 litmus demo with SVG output"
	@echo "  make layer-parity     Full layer forward parity (GQA/MHA)"
	@echo "  make layer-parity-scalar  Layer parity with scalar build"
	@echo "  make tiny-parity      Tiny end-to-end training parity (1 step)"
	@echo ""
	@echo "llama.cpp Parity (Q4_K kernel validation):"
	@echo "  make llamacpp-parity      Quick parity vs llama.cpp/ggml"
	@echo "  make llamacpp-parity-full Full parity test (all kernels)"
	@echo "  make llamacpp-parity-full-all-isa-variants Full parity + AVX/AVX2/AVX-512 sweep"
	@echo "  make llamacpp-parity-stitched  v8 Qwen3-VL bridge + multitoken + granular divergence harness"
	@echo "  Note: Requires llama.cpp submodule (git submodule update --init)"
	@echo ""
	@echo "End-to-End Tests:"
	@echo "  make tiny-e2e         Random weights + tiny forward pass"
	@echo "  make tiny-train       Random weights + forward/backward/SGD"
	@echo ""
	@echo "SmolLM Tests (requires HuggingFace weights):"
	@echo "  make smollm-demo      Tiny SmolLM training demo"
	@echo "  make smollm-forward   Forward parity vs PyTorch"
	@echo "  make smollm-layer-diff  Per-stage diffs for one layer"
	@echo "  make smollm-layer-stack  Per-layer outputs across full stack"
	@echo "  make smollm-train-parity  Full forward+backward parity"
	@echo ""
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	@echo "  COMPREHENSIVE TEST SUITES"
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	@echo ""
	@echo "  make all-tests        Kernel tests + layer parity + tiny parity"
	@echo "  make test-quick       Quick tests (<1 min)"
	@echo "  make test-full        Full tests (5-10 min)"
	@echo "  make test-stress      Stress tests (10+ min)"
	@echo ""
	@echo "Mega-Fusion Attention Tests:"
	@echo "  make llamacpp-fusion-test-full     Full mega-fusion test vs llama.cpp"
	@echo "  make llamacpp-fusion-test-quick    Quick mega-fusion test"
	@echo ""
	@echo "Nightly / CI:"
	@echo "  make nightly          Run all tests with summary"
	@echo "  make nightly-quick    Quick subset (~5 min)"
	@echo "  make nightly-json     Run all + JSON report"
	@echo "  make nightly-kernels  Only kernel tests"
	@echo "  make backprop-kernel-audit   Show v8 inference, gradients and gaps by dtype"
	@echo "  make backprop-training-check  Require all eligible training maps to have gradient rules"
	@echo "  make backprop-kernel-verify  Run backward checks (BACKPROP_DTYPE, BACKPROP_ROLE)"
	@echo "  make performance-ledger           Search prior projection trials with PLAN_QUERY"
	@echo "  make performance-planner-discovery  Find planner commands, evidence and limitations"
	@echo "  make performance-plan-q6  Advisory Q6 prefill roofline and schedule comparison"
	@echo "  make test-kernel-maps v8 kernel-map gate (interfaces, allocations, selection, ABI, registry)"
	@echo "  make validate-pr-metadata BODY=f  Check a PR body against the Change Metadata gate locally"
	@echo "  make nightly-bf16     Only BF16 tests"
	@echo "  make nightly-quant    Only quantization tests"
	@echo "  make nightly-inference Only v8 inference/runtime contract tests"
	@echo "  make nightly-parity   Only parity tests (PyTorch + llama.cpp + v7 visualizer E2E)"
	@echo "  make nightly-archive  Historical/manual v6.6 compatibility checks"
	@echo "  make visualizer       Run v7 IR visualizer E2E regression"
	@echo "  make visualizer-full  Run visualizer E2E + train-runtime ASan artifact checks"
	@echo ""
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	@echo "  LAYERED PIPELINE TESTS (Pinpoint Failures)"
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	@echo ""
	@echo "Full Pipeline (6 layers):"
	@echo "  make test-full-pipeline   Run all 6 validation layers"
	@echo "  make test-pipeline-quick  Skip kernel parity (faster)"
	@echo "  make test-pipeline-l1-l5  Run L1-L5 only (no e2e)"
	@echo ""
	@echo "Individual Layers:"
	@echo "  make test-kernel-parity      L1: Kernel parity vs llama.cpp"
	@echo "  make test-kernel-parity-full L1: Full kernel parity (all dtypes)"
	@echo "  make test-bump-conversion    L2: GGUF→Bump weight conversion"
	@echo "  make test-ir-validation      L3: IR structure validation"
	@echo "  make test-codegen-validation L4: Generated code validation"
	@echo "  make test-tensor-flow        L5: Tensor dimension flow (*gibberish detector*)"
	@echo "  make e2e                     L6: End-to-end inference"
	@echo ""
	@echo "Run Specific Layer:"
	@echo "  make test-layer-1 through test-layer-6"
	@echo ""
	@echo "E2E Integration:"
	@echo "  make e2e              Full integration test suite"
	@echo "  make e2e-quick        Quick E2E test"
	@echo "  make e2e-qwen         E2E with Qwen2-0.5B"
	@echo "  make e2e-smollm       E2E with SmolLM2-360M"
	@echo ""
	@echo "For Python unittest scripts: make unittest"
	@echo ""

show-tests: showtests

gguf-inspect:
	@if [ -z "$(GGUF)" ]; then \
	  echo "Usage: make gguf-inspect GGUF=/path/to/model.gguf"; \
	  exit 2; \
	fi
	@$(PYTHON) $(PYTHONFLAGS) scripts/convert_gguf_to_bump.py --gguf "$(GGUF)" --inspect

gguf-list:
	@if [ -z "$(GGUF)" ]; then \
	  echo "Usage: make gguf-list GGUF=/path/to/model.gguf"; \
	  exit 2; \
	fi
	@$(PYTHON) $(PYTHONFLAGS) scripts/convert_gguf_to_bump.py --gguf "$(GGUF)" --list

gguf-to-bump:
	@if [ -z "$(GGUF)" ]; then \
	  echo "Usage: make gguf-to-bump GGUF=/path/to/model.gguf [GGUF_OUT=$(GGUF_OUT)] [GGUF_CONFIG_OUT=$(GGUF_CONFIG_OUT)] [GGUF_CONTEXT=<n>]"; \
	  exit 2; \
	fi
	@$(PYTHON) $(PYTHONFLAGS) scripts/convert_gguf_to_bump.py \
	  --gguf "$(GGUF)" \
	  --output "$(GGUF_OUT)" \
	  $(if $(GGUF_CONFIG_OUT),--config-out "$(GGUF_CONFIG_OUT)") \
	  $(if $(GGUF_CONTEXT),--context "$(GGUF_CONTEXT)")

gguf-to-bump-v4:
	@if [ -z "$(GGUF)" ]; then \
	  echo "Usage: make gguf-to-bump-v4 GGUF=/path/to/model.gguf [GGUF_V4_OUT=$(GGUF_V4_OUT)] [GGUF_V4_CONFIG_OUT=$(GGUF_V4_CONFIG_OUT)] [GGUF_V4_CONTEXT=<n>]"; \
	  exit 2; \
	fi
	@$(PYTHON) $(PYTHONFLAGS) scripts/v4/convert_gguf_to_bump_v4.py \
	  --gguf "$(GGUF)" \
	  --output "$(GGUF_V4_OUT)" \
	  $(if $(GGUF_V4_CONFIG_OUT),--config-out "$(GGUF_V4_CONFIG_OUT)") \
	  $(if $(GGUF_V4_CONTEXT),--context "$(GGUF_V4_CONTEXT)")

hf-to-bump-v4:
	@if [ -z "$(HF_V4_CHECKPOINT)" ]; then \
	  echo "Usage: make hf-to-bump-v4 HF_V4_CHECKPOINT=/path/to/hf_model [HF_V4_OUT=$(HF_V4_OUT)] [HF_V4_DTYPE=q4_k] [HF_V4_CONTEXT=<n>]"; \
	  exit 2; \
	fi
	@$(PYTHON) $(PYTHONFLAGS) scripts/v4/convert_hf_to_bump_v4.py \
	  --checkpoint "$(HF_V4_CHECKPOINT)" \
	  --output "$(HF_V4_OUT)" \
	  $(if $(HF_V4_CONFIG),--config "$(HF_V4_CONFIG)") \
	  $(if $(HF_V4_DTYPE),--dtype "$(HF_V4_DTYPE)") \
	  $(if $(HF_V4_CONTEXT),--context "$(HF_V4_CONTEXT)") \
	  $(if $(HF_V4_MAP_OUT),--map-out "$(HF_V4_MAP_OUT)")

test: $(LIB) test-libs test-v8-quant-oracles test-llamacpp-contracts test-packed-input-gradients test-provider-matrix
	@set -e; \
	for t in $(PY_TESTS); do \
	  echo "Running $$t"; \
	  extra_args=""; \
	  extra_env=""; \
	  case "$$t" in \
	    *test_gemm_microkernel.py|*test_gemv_kernels_comprehensive.py) extra_args="--quick";; \
	    *test_head_major_q5_outproj.py) extra_args="--quick";; \
	    *test_qk_norm.py) extra_args="--quick";; \
	    *test_mega_fused_attention.py) extra_args="--correctness";; \
	    *test_orchestration_layer.py) extra_args="--strict-ref";; \
	  esac; \
	  case "$$t" in \
	    *test_gemv_kernels_comprehensive.py) extra_env="CK_SKIP_IF_MISSING=1";; \
	  esac; \
		  env LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(TEST_ENV) $$extra_env $(PYTHON) $(PYTHONFLAGS) $$t $$extra_args; \
	done; \
	echo "All Python kernel tests completed."
	@echo ""
	@echo "Running OpenMP GEMV parity tests..."
	@$(MAKE) --no-print-directory test-gemv-omp-quick
	@echo ""
	@echo "Running Thread Pool GEMV parity tests..."
	@$(MAKE) --no-print-directory test-threadpool-parity-quick
	@echo ""
	@echo "Running GEMM AVX vs scalar benchmark (quick)..."
	@$(MAKE) --no-print-directory test-gemm-avx-bench-quick
	@echo ""
	@echo "Kernel-focused suite complete."
	@echo "For v7 visualizer runbook E2E use: make visualizer"

# Run full benchmarks (including GEMM microkernel performance tests)
test-bench: $(LIB) test-libs
	@echo "Running GEMM microkernel benchmarks (this may take a few minutes)..."
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_gemm_microkernel.py



.PHONY: test-bf16-performance-sweep
test-bf16-performance-sweep: $(LIB)
	@echo "Running BF16 numerical performance thread sweep..."
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) \
		unittest/bf16/test_qwen3vl_performance_sweep_bf16.py \
		--report version/v8/.cache/reports/bf16_performance_sweep_latest.json

.PHONY: test-bf16-practical-precision
test-bf16-practical-precision: $(LIB)
	@echo "Running practical-shape BF16 precision matrix..."
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) \
		unittest/bf16/test_qwen3vl_practical_precision_bf16.py \
		--report version/v8/.cache/reports/bf16_practical_precision_latest.json

.PHONY: test-bf16-practical-precision-full
test-bf16-practical-precision-full: $(LIB)
	@echo "Running production-shape BF16 precision matrix..."
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) \
		unittest/bf16/test_qwen3vl_practical_precision_bf16.py \
		--full-shapes \
		--report version/v8/.cache/reports/bf16_practical_precision_full_latest.json

BF16_ONEDNN_SRC ?= $(HOME)/.cache/onednn-3.7.1-src
BF16_ONEDNN_BUILD ?= $(HOME)/.cache/onednn-3.7.1-build
BF16_ONEDNN_THREADS ?= 1 16 20 24
BF16_ONEDNN_PROBE_DIR ?= build/research_bf16_onednn
BF16_ONEDNN_PROBE_LIB := $(BF16_ONEDNN_PROBE_DIR)/libonednn_pytorch_linear_probe.so
BF16_ONEDNN_REPORT ?= version/v8/.cache/reports/bf16_pytorch_onednn_real_shapes_latest.json

.PHONY: test-bf16-pytorch-onednn-real-shapes test-bf16-pytorch-onednn-oracle-auto
test-bf16-pytorch-onednn-real-shapes:
	@test -f "$(BF16_ONEDNN_SRC)/include/dnnl.h" || { echo "ERROR: exact oneDNN 3.7 source not found at $(BF16_ONEDNN_SRC)"; exit 2; }
	@test -f "$(BF16_ONEDNN_BUILD)/src/libdnnl.so" || { echo "ERROR: exact oneDNN 3.7 library not found at $(BF16_ONEDNN_BUILD)/src/libdnnl.so"; exit 2; }
	@$(PYTHON) -c 'import torch; assert torch.backends.mkldnn.is_available(), "PyTorch oneDNN backend unavailable"'
	@mkdir -p "$(BF16_ONEDNN_PROBE_DIR)"
	$(CC) -O3 -shared -fPIC -I"$(BF16_ONEDNN_SRC)/include" \
		-o "$(BF16_ONEDNN_PROBE_LIB)" research/bf16/onednn_pytorch_linear_probe.c \
		-L"$(BF16_ONEDNN_BUILD)/src" -ldnnl -Wl,-rpath,"$(BF16_ONEDNN_BUILD)/src"
	@$(MAKE) --no-print-directory BUILD_DIR=build_onednn USE_ONEDNN=1 USE_NATIVE= \
		DNNL_INC="$(BF16_ONEDNN_SRC)/include" DNNL_LIB="$(BF16_ONEDNN_BUILD)/src" \
		build_onednn/libckernel_engine.so
	@OMP_NUM_THREADS=1 $(PYTHON) $(PYTHONFLAGS) \
		research/bf16/run_pytorch_onednn_real_shapes.py \
		--workdir "$(BF16_ONEDNN_PROBE_DIR)/real_shapes" \
		--library "$(BF16_ONEDNN_PROBE_LIB)" \
		--ck-library build_onednn/libckernel_engine.so \
		--threads $(BF16_ONEDNN_THREADS) \
		--report "$(BF16_ONEDNN_REPORT)"

test-bf16-pytorch-onednn-oracle-auto:
	@if [ ! -f "$(BF16_ONEDNN_SRC)/include/dnnl.h" ] || \
	    [ ! -f "$(BF16_ONEDNN_BUILD)/src/libdnnl.so" ]; then \
		echo "SKIP: exact oneDNN 3.7.1 source/build unavailable"; \
	elif ! $(PYTHON) -c 'import torch; raise SystemExit(0 if torch.backends.mkldnn.is_available() else 1)' >/dev/null 2>&1; then \
		echo "SKIP: PyTorch oneDNN backend unavailable"; \
	elif ! grep -qw avx512_bf16 /proc/cpuinfo || ! grep -qw amx_bf16 /proc/cpuinfo; then \
		echo "SKIP: AVX512-BF16 and AMX-BF16 are required by the exact provider"; \
	else \
		$(MAKE) --no-print-directory test-bf16-pytorch-onednn-real-shapes; \
	fi

test-bf16: $(LIB) test-libs
	@failed=0; \
	for t in $(PY_TESTS_BF16); do \
	  echo "Running $$t"; \
	  if ! LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(TEST_ENV) $(PYTHON) $(PYTHONFLAGS) $$t; then \
	    failed=1; \
	  fi; \
	done; \
	if [ $$failed -ne 0 ]; then \
	  echo "BF16 Python kernel tests failed."; \
	  exit 1; \
	fi; \
	echo "BF16 Python kernel tests completed."
	@echo "Running v8 BF16 safetensors/lowering guardrails..."
	$(PYTHON) $(PYTHONFLAGS) $(PY_TESTS_BF16_V8)
	@echo "Running Qwen3-VL BF16 generated-provider matrix..."
	$(PYTHON) $(PYTHONFLAGS) tests/test_v8_qwen3vl_bf16_kernel_matrix.py
	@echo "Running v8 BF16 file-backed BUMP allocator guardrail..."
	$(PYTHON) $(PYTHONFLAGS) unittest/test_bump_alloc_mixed.py
	@$(MAKE) --no-print-directory test-bf16-xray
	@$(MAKE) --no-print-directory test-bf16-pytorch-onednn-oracle-auto
	@if [ "$${CK_BF16_FULL_SHAPES:-0}" = "1" ]; then \
		$(MAKE) --no-print-directory test-bf16-practical-precision-full; \
	else \
		echo "SKIP: BF16 H=16 T=4032 D=72 attention gate (set CK_BF16_FULL_SHAPES=1)"; \
	fi

.PHONY: test-qwen3vl-bf16-kernel-oracles
test-qwen3vl-bf16-kernel-oracles: $(LIB)
	@failed=0; \
	for t in $(PY_TESTS_QWEN3VL_BF16_ORACLES); do \
	  echo "Running $$t"; \
	  case "$$t" in \
	    *test_patch_projection_pytorch_onednn_bf16.py) \
	      if [ "$(USE_ONEDNN)" != "1" ]; then \
	        echo "SKIP: $$t requires a USE_ONEDNN=1 engine"; \
	        continue; \
	      fi ;; \
	    *test_gelu_pytorch_erf_sleef_storage_bf16.py) \
	      if [ -z "$(AVX512_SUPPORT)" ]; then \
	        echo "SKIP: $$t requires an AVX-512 engine"; \
	        continue; \
	      fi ;; \
	  esac; \
	  if ! CK_ENGINE_SO=$(BUILD_DIR)/libckernel_engine.so \
	       CK_ENGINE_LIB=$(BUILD_DIR)/libckernel_engine.so \
	       LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH \
	       $(TEST_ENV) $(PYTHON) $(PYTHONFLAGS) $$t; then \
	    failed=1; \
	  fi; \
	done; \
	if [ $$failed -ne 0 ]; then \
	  echo "Qwen3-VL BF16 kernel oracle matrix failed."; \
	  exit 1; \
	fi
	@$(PYTHON) $(PYTHONFLAGS) tests/test_v8_qwen3vl_bf16_kernel_matrix.py

.PHONY: install-git-hooks test-git-patch-archive
install-git-hooks:
	@git config core.hooksPath .githooks
	@echo "Installed CKE Git hooks from .githooks"

test-git-patch-archive:
	@tmp="$$(mktemp -d)"; \
	CK_PATCH_ARCHIVE_DIR="$$tmp" scripts/git_hooks/export_commit_patch.sh HEAD; \
	test "$$(find "$$tmp" -maxdepth 1 -name '*.patch' | wc -l)" -eq 1; \
	test "$$(find "$$tmp" -maxdepth 1 -name '*.patch.sha256' | wc -l)" -eq 1; \
	(cd "$$tmp" && sha256sum -c *.patch.sha256); \
	echo "PASS: binary-safe commit patch and SHA-256 archive"

test-v4-q4k:
	@if [ -z "$(GGUF_PATH)" ]; then \
	  echo "Usage: make test-v4-q4k GGUF_PATH=/path/to/model.gguf [V4_LAYERS=1,2] [V4_VALIDATE=1] [V4_FULL=1]"; \
	  exit 2; \
	fi
	@$(PYTHON) $(PYTHONFLAGS) scripts/test_v4_q4k_pipeline.py \
	  --gguf "$(GGUF_PATH)" \
	  $(if $(V4_LAYERS),--layers "$(V4_LAYERS)") \
	  $(if $(V4_VALIDATE),--validate) \
	  $(if $(V4_FULL),--full)

test-flash-attention: $(LIB)
	@echo "Running flash attention tests (long context enforced)..."
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH \
		CK_FLASH_ATTN_LONG_CONTEXTS=$(FLASH_ATTN_LONG_CONTEXTS) \
		CK_FLASH_ATTN_LONG_HEADS=$(FLASH_ATTN_LONG_HEADS) \
		CK_FLASH_ATTN_LONG_KV_HEADS=$(FLASH_ATTN_LONG_KV_HEADS) \
		CK_FLASH_ATTN_TILE_K=$(FLASH_ATTN_TILE_K) \
		CK_FLASH_ATTN_FAST_EXP=$(FLASH_ATTN_FAST_EXP) \
		CK_FLASH_ATTN_OMP_THREADS=$(FLASH_ATTN_OMP_THREADS) \
		CK_FLASH_ATTN_LLAMA_PERF=$(FLASH_ATTN_LLAMA_PERF) \
		CK_FLASH_ATTN_LLAMA_PERF_MAX_TK=$(FLASH_ATTN_LLAMA_PERF_MAX_TK) \
		$(PYTHON) $(PYTHONFLAGS) unittest/test_flash_attention.py

test_flash_attention: test-flash-attention

test-attention-f16-split-kv: test-fp32-input-attention

.PHONY: test-legacy-f16-attention
test-legacy-f16-attention: $(LIB)
	@echo "Running FP16 prefill/decode attention contract tests..."
	@set -e; \
	for threads in $${CK_ATTN_F16_ORACLE_THREADS:-1 16 20 24}; do \
		echo "  CK_NUM_THREADS=$$threads"; \
		CK_NUM_THREADS=$$threads \
		LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH \
			$(PYTHON) $(PYTHONFLAGS) unittest/test_attention_f16_split_kv.py; \
	done

.PHONY: test-attention-f16-split-kv

test-v8-dump-alignment:
	@echo "Running v8 stitched dump alignment contract tests..."
	@$(PYTHON) $(PYTHONFLAGS) unittest/test_v8_dump_alignment.py

.PHONY: test-v8-dump-alignment

qwen3vl-parity-guards:
	@$(MAKE) --no-print-directory test-qwen3vl-methodical-parity
	@$(MAKE) --no-print-directory test-attention-f16-split-kv
	@$(MAKE) --no-print-directory test-v8-dump-alignment
	@$(MAKE) --no-print-directory test-v8-vision-kernels
	@$(MAKE) --no-print-directory nightly-bf16

.PHONY: qwen3vl-parity-guards

# GEMM benchmark comparing CKernel (Native + MKL if available) vs PyTorch
bench_gemm:
	@echo "Building native kernels..."
	@rm -f $(BUILD_DIR)/libckernel_engine.so $(BUILD_DIR)/libckernel_native.so $(BUILD_DIR)/libckernel_mkl.so
	@# Force true native build even if MKL is auto-detected (or exported via env).
	@$(MAKE) --no-print-directory USE_NATIVE=1 USE_MKL= USE_ONEDNN=
	@cp $(BUILD_DIR)/libckernel_engine.so $(BUILD_DIR)/libckernel_native.so
ifneq ($(MKL_AVAILABLE),)
	@echo "Building MKL kernels..."
	@rm -f $(BUILD_DIR)/libckernel_engine.so
	@$(MAKE) --no-print-directory USE_MKL=1 USE_NATIVE= USE_ONEDNN=
	@cp $(BUILD_DIR)/libckernel_engine.so $(BUILD_DIR)/libckernel_mkl.so
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH \
		CK_NATIVE_LIB=$(BUILD_DIR)/libckernel_native.so \
		CK_MKL_LIB=$(BUILD_DIR)/libckernel_mkl.so \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/bench_gemm_vs_pytorch.py
else
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH \
		CK_NATIVE_LIB=$(BUILD_DIR)/libckernel_native.so \
		CK_MKL_MISSING=1 \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/bench_gemm_vs_pytorch.py
endif

# Benchmark with MKL only
bench_gemm_mkl:
ifneq ($(MKL_AVAILABLE),)
	@$(MAKE) --no-print-directory clean
	@$(MAKE) --no-print-directory USE_MKL=1 USE_NATIVE= USE_ONEDNN=
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH CK_LIB_PATH=$(BUILD_DIR)/libckernel_engine.so \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/bench_gemm_vs_pytorch.py
else
	@echo "Error: MKL not found at $(MKL_INC)"
	@echo "Install Intel oneAPI: https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit.html"
	@exit 1
endif

# Benchmark with native kernels only
bench_gemm_native:
	@$(MAKE) --no-print-directory clean
	@$(MAKE) --no-print-directory USE_NATIVE=1 USE_MKL= USE_ONEDNN=
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH CK_LIB_PATH=$(BUILD_DIR)/libckernel_engine.so \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/bench_gemm_vs_pytorch.py

# Benchmark parallel GEMV with OpenMP (tests true parallel speedup)
bench_parallel_gemv: $(LIB)
	$(CC) -O3 -qopenmp -Iinclude -o $(BUILD_DIR)/bench_parallel_gemv \
		benchmarks/bench_parallel_gemv.c -L$(BUILD_DIR) -lckernel_engine -lm \
		-Wl,-rpath,$(BUILD_DIR)
	./$(BUILD_DIR)/bench_parallel_gemv

tests-list:
	@echo ""
	@echo "╔══════════════════════════════════════════════════════════════════════════════╗"
	@echo "║                      C-KERNEL-ENGINE UNIT TESTS                              ║"
	@echo "╚══════════════════════════════════════════════════════════════════════════════╝"
	@echo ""
	@echo "Run all tests:     make test"
	@echo "Run BF16 tests:    make test-bf16"
	@echo "Run single test:   python3 <script>"
	@echo "Run v4 pipeline:  make test-v4-q4k GGUF_PATH=/path/to/model.gguf"
	@echo ""
	@echo "┌──────────────────────────────────────────────────────────────────────────────┐"
	@echo "│  FP32 Unit Tests                                                             │"
	@echo "└──────────────────────────────────────────────────────────────────────────────┘"
	@echo "  unittest/test_gelu.py              - GELU forward/backward vs PyTorch"
	@echo "  unittest/test_rmsnorm.py           - RMSNorm forward/backward vs PyTorch"
	@echo "  unittest/test_sigmoid.py           - Sigmoid forward/backward vs PyTorch"
	@echo "  unittest/test_relu.py              - ReLU forward/backward vs PyTorch"
	@echo "  unittest/test_layernorm.py         - LayerNorm forward/backward vs PyTorch"
	@echo "  unittest/test_softmax.py           - Causal softmax forward vs PyTorch"
	@echo "  unittest/test_softmax_backward.py  - Causal softmax backward vs PyTorch"
	@echo "  unittest/test_gemm.py              - GEMM variants vs PyTorch matmul"
	@echo "  unittest/test_q4_k_q8_k_matvec.py  - Q4_K x Q8_K matvec (inference)"
	@echo "  unittest/test_gemm_fused.py        - Fused GEMM+activation (ReLU/GELU/SiLU/SwiGLU)"
	@echo "  unittest/test_gemm_microkernel.py  - GEMM 8x8 microkernel with register blocking"
	@echo "  unittest/test_mlp.py               - MLP block forward/backward vs PyTorch"
	@echo "  unittest/test_swiglu.py            - SwiGLU activation forward/backward"
	@echo "  tests/test_deltanet.py             - Gated DeltaNet forward/backward vs PyTorch"
	@echo "  unittest/test_ssm_conv.py          - SSM causal conv forward/backward vs PyTorch"
	@echo "  unittest/test_attention.py         - Multi-head attention forward vs PyTorch"
	@echo "  unittest/test_attention_sliding_contract.py - Sliding-window attention contract"
	@echo "  unittest/test_attention_backward.py - Attention backward (MHA/GQA)"
	@echo "  unittest/test_kv_cache_attention.py - Flash prefill + KV-cache decode attention"
	@echo "  unittest/test_kv_cache_layer_decode.py - Layer prefill+decode parity (KV cache)"
	@echo "  unittest/test_rope.py              - RoPE forward/backward vs PyTorch"
	@echo "  unittest/test_embedding.py         - Embedding forward/backward vs PyTorch"
	@echo "  unittest/test_cross_entropy.py     - Cross-entropy loss vs PyTorch"
	@echo "  unittest/test_orchestration_layer.py - Full layer stitch (GQA/MHA)"
	@echo "  unittest/test_lm_head_litmus.py    - LM head + CE end-to-end test"
	@echo "  unittest/test_fused_swiglu_decode.py - Fused SwiGLU decode MLP parity"
	@echo "  unittest/test_fused_attention_decode.py - Fused attention decode parity"
	@echo "  unittest/test_v4_conversion.py    - GGUF -> bump v4 conversion sanity (requires GGUF)"
	@echo "  unittest/test_v4_conversion.py    - GGUF -> bump v4 conversion sanity (requires GGUF)"
	@echo ""
	@echo "┌──────────────────────────────────────────────────────────────────────────────┐"
	@echo "│  BF16 Unit Tests                                                             │"
	@echo "└──────────────────────────────────────────────────────────────────────────────┘"
	@echo "  unittest/bf16/test_sigmoid_bf16.py   - BF16 sigmoid forward/backward"
	@echo "  unittest/bf16/test_rmsnorm_bf16.py   - BF16 RMSNorm forward/backward"
	@echo "  unittest/bf16/test_gelu_bf16.py      - BF16 GELU forward/backward"
	@echo "  unittest/bf16/test_relu_bf16.py      - BF16 ReLU forward/backward"
	@echo "  unittest/bf16/test_layernorm_bf16.py - BF16 LayerNorm forward/backward"
	@echo "  unittest/bf16/test_mlp_bf16.py       - BF16 MLP forward"
	@echo "  unittest/bf16/test_attention_bf16.py - BF16 attention forward/backward"
	@echo "  unittest/bf16/test_rope_bf16.py      - BF16 RoPE forward/backward"
	@echo "  unittest/bf16/test_swiglu_bf16.py    - BF16 SwiGLU forward/backward"
	@echo "  unittest/bf16/test_swiglu_pytorch_storage_bf16.py - Exact PyTorch/SLEEF BF16 SwiGLU storage"
	@echo "  unittest/bf16/test_embedding_bf16.py - BF16 embedding forward/backward"
	@echo "  unittest/bf16/test_cross_entropy_bf16.py - BF16 cross-entropy loss"
	@echo ""

$(BUILD_DIR)/bench_gemm_gemm_kernels.o: src/kernels/gemm_kernels.c include/ckernel_engine.h
	$(BENCH_CC) -O3 -Wall $(AVX_FLAGS) $(OPENMP_FLAG) -Iinclude -c -o $@ src/kernels/gemm_kernels.c

$(BUILD_DIR)/bench_gemm_strict.o: src/ckernel_strict.c include/ckernel_engine.h
	$(BENCH_CC) -O3 -Wall -Iinclude -c -o $@ src/ckernel_strict.c

rope-test: $(LIB) test-libs
	$(PYTHON) $(PYTHONFLAGS) unittest/test_rope.py

test-attention-sliding: $(LIB) test-libs
	$(PYTHON) $(PYTHONFLAGS) unittest/test_attention_sliding_contract.py

litmus:
	$(PYTHON) $(PYTHONFLAGS) unittest/test_lm_head_litmus.py $(ARGS)

litmus-demo: $(BUILD_DIR)
	@echo "Running litmus demo: $(LITMUS_DEMO_ARGS)"
	@$(PYTHON) $(PYTHONFLAGS) unittest/test_lm_head_litmus.py $(LITMUS_DEMO_ARGS) --svg $(LITMUS_DEMO_SVG) | tee $(LITMUS_DEMO_LOG)

layer-parity: $(LIB)
	$(PYTHON) $(PYTHONFLAGS) unittest/test_orchestration_layer.py $(ARGS) $(if $(TOL),--tol $(TOL),)

layer-parity-scalar:
	$(MAKE) -B $(LIB) AVX_FLAGS=
	$(PYTHON) $(PYTHONFLAGS) unittest/test_orchestration_layer.py $(ARGS) $(if $(TOL),--tol $(TOL),)

gen-specs:
	$(PYTHON) $(PYTHONFLAGS) scripts/gen_kernel_specs.py

tiny-e2e: $(IR_DEMO) $(LIB)
	$(PYTHON) $(PYTHONFLAGS) scripts/gen_random_bump.py --config $(TINY_CONFIG) --output $(BUILD_DIR)/tiny_weights.bin
	$(PYTHON) $(PYTHONFLAGS) scripts/gen_random_tokens.py --config $(TINY_CONFIG) --output $(BUILD_DIR)/tiny_tokens.bin
	./$(IR_DEMO) $(TINY_CONFIG) --emit $(BUILD_DIR)/tiny_generated.c
	$(CC) $(CFLAGS) -Iinclude $(BUILD_DIR)/tiny_generated.c $$(cat $(BUILD_DIR)/tiny_generated.c.kernels) -o $(BUILD_DIR)/tiny_model -lm
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(BUILD_DIR)/tiny_model \
	  --model-weights $(BUILD_DIR)/tiny_weights.bin \
	  --tokens $(BUILD_DIR)/tiny_tokens.bin \
	  --out-logits $(BUILD_DIR)/tiny_logits.bin

tiny-train: $(IR_DEMO) $(LIB)
	$(PYTHON) $(PYTHONFLAGS) scripts/gen_random_bump.py --config $(TINY_CONFIG) --output $(BUILD_DIR)/tiny_weights.bin
	$(PYTHON) $(PYTHONFLAGS) scripts/gen_random_tokens.py --config $(TINY_CONFIG) --output $(BUILD_DIR)/tiny_tokens.bin --targets $(BUILD_DIR)/tiny_targets.bin
	./$(IR_DEMO) $(TINY_CONFIG) --emit $(BUILD_DIR)/tiny_generated.c
	$(CC) $(CFLAGS) -Iinclude $(BUILD_DIR)/tiny_generated.c $$(cat $(BUILD_DIR)/tiny_generated.c.kernels) -o $(BUILD_DIR)/tiny_model -lm
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(BUILD_DIR)/tiny_model \
	  --model-weights $(BUILD_DIR)/tiny_weights.bin \
	  --tokens $(BUILD_DIR)/tiny_tokens.bin \
	  --targets $(BUILD_DIR)/tiny_targets.bin \
	  --backward --lr $(TINY_TRAIN_LR) $(TINY_TRAIN_ARGS)

tiny-parity: $(IR_DEMO)
	$(PYTHON) $(PYTHONFLAGS) scripts/tiny_train_parity.py --config $(TINY_CONFIG) $(TINY_PARITY_ARGS)

smollm-demo:
	$(PYTHON) $(PYTHONFLAGS) scripts/smollm_train_demo.py \
	  --model-dir $(SMOLLM_MODEL_DIR) \
	  $(if $(SMOLLM_DOWNLOAD),--download-model --repo $(SMOLLM_REPO),) \
	  --context $(SMOLLM_CONTEXT) \
	  --dataset $(SMOLLM_DATASET) \
	  $(if $(SMOLLM_DATASET_CONFIG),--dataset-config $(SMOLLM_DATASET_CONFIG),) \
	  --split $(SMOLLM_SPLIT) \
	  --max-samples $(SMOLLM_MAX_SAMPLES)

smollm-forward:
	$(PYTHON) $(PYTHONFLAGS) scripts/smollm_forward_parity.py \
	  --model-dir $(SMOLLM_MODEL_DIR) \
	  $(if $(SMOLLM_DOWNLOAD),--download-model --repo $(SMOLLM_REPO),) \
	  --context $(SMOLLM_CONTEXT) \
	  --text "$(SMOLLM_TEXT)" \
	  --topk $(SMOLLM_TOPK)

smollm-layer-diff: $(LIB)
	$(PYTHON) $(PYTHONFLAGS) scripts/smollm_layer_stage_diff.py \
	  --model-dir $(SMOLLM_MODEL_DIR) \
	  $(if $(SMOLLM_DOWNLOAD),--download-model --repo $(SMOLLM_REPO),) \
	  --context $(SMOLLM_CONTEXT) \
	  --text "$(SMOLLM_TEXT)" \
	  --layer $(SMOLLM_LAYER) \
	  --tol $(SMOLLM_STAGE_TOL) \
	  $(if $(SMOLLM_STAGE_DUMP),--dump-stages,)

smollm-bump-compare:
	$(PYTHON) $(PYTHONFLAGS) scripts/compare_bump_to_hf.py \
	  --checkpoint $(SMOLLM_MODEL_DIR) \
	  --bump $(SMOLLM_BUMP) \
	  --context $(SMOLLM_CONTEXT) \
	  --layer $(SMOLLM_LAYER)

smollm-weight-check:
	$(PYTHON) $(PYTHONFLAGS) scripts/compare_bump_payload.py \
	  --bump $(SMOLLM_BUMP) \
	  --raw $(SMOLLM_OUT_WEIGHTS)

smollm-layer-stack:
	$(PYTHON) $(PYTHONFLAGS) scripts/smollm_layer_stack_diff.py \
	  --model-dir $(SMOLLM_MODEL_DIR) \
	  --context $(SMOLLM_CONTEXT) \
	  --text "$(SMOLLM_TEXT)" \
	  $(if $(SMOLLM_MAX_LAYERS),--max-layers $(SMOLLM_MAX_LAYERS),) \
	  --tol $(SMOLLM_STAGE_TOL)

smollm-train-parity: $(LIB)
	$(PYTHON) $(PYTHONFLAGS) scripts/tiny_train_parity.py \
	  --checkpoint $(SMOLLM_MODEL_DIR) \
	  --context $(SMOLLM_CONTEXT) \
	  --steps 1 \
	  --lr 1e-4

# llama.cpp parity test (compares CK kernels against llama.cpp/ggml)
# The parity helper builds directly from third_party/diagnostics/llama.cpp/test-kernel-parity.cpp.
# AVX-512 is auto-detected and enabled if available
#
# RECOMMENDED: Run 'make llamacpp-parity-rebuild' first time or when patches change

V8_STITCHED_TEMPLATE ?= qwen3vl
V8_STITCHED_MODE ?= fast
V8_STITCHED_WORKDIR ?= build/stitched_parity/$(V8_STITCHED_TEMPLATE)
V8_STITCHED_THREADS ?= 20
V8_STITCHED_CTX ?= 4096
V8_STITCHED_TOP_K ?= 16
V8_STITCHED_MAX_NEW_TOKENS ?= 64
V8_STITCHED_PHASE_TIMEOUT_SEC ?= 0
V8_STITCHED_SKIP_ENCODER_NUMERIC ?= 0
V8_STITCHED_NO_GRANULAR ?= 0
V8_STITCHED_GRANULAR_CK_STOP ?= 1
V8_STITCHED_GRANULAR_LAYERS ?=
CK_RUN_STITCHED_PARITY ?= 0
V8_QWEN3VL_LOCAL_MODEL ?= models/Qwen3-VL-8B-Instruct-GGUF/Qwen3VL-8B-Instruct-Q4_K_M.gguf
V8_QWEN3VL_LOCAL_MMPROJ ?= models/Qwen3-VL-8B-Instruct-GGUF/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf
V8_PRIVATE_VISION_CORPUS_MANIFEST ?= $(CK_QWEN3VL_OCR_MANIFEST)
V8_PRIVATE_VISION_CORPUS_REQUIRED_IMAGES ?= 40
QWEN3VL_PRIVATE_CORPUS_MANIFEST ?= $(V8_PRIVATE_VISION_CORPUS_MANIFEST)
QWEN3VL_PRIVATE_CORPUS_DECODER ?= $(V8_QWEN3VL_LOCAL_MODEL)
QWEN3VL_PRIVATE_CORPUS_MMPROJ ?= $(V8_QWEN3VL_LOCAL_MMPROJ)
QWEN3VL_PRIVATE_CORPUS_LLAMA_ROOT ?= $(CK_LLAMA_CPP_ROOT)
QWEN3VL_PRIVATE_CORPUS_OUTPUT ?= $(HOME)/.cache/ck-engine-v8/private/qwen3vl-llamacpp-corpus
QWEN3VL_PRIVATE_CORPUS_ARGS ?=
QWEN3VL_PRIVATE_CORPUS_PRETTY ?= auto
QWEN3VL_PRIVATE_CORPUS_FORCE_RERUN ?= 0
QWEN3VL_PRIVATE_CORPUS_REQUIRED_IMAGES ?= $(V8_PRIVATE_VISION_CORPUS_REQUIRED_IMAGES)
QWEN36VL_PRIVATE_CORPUS_MANIFEST ?= $(V8_PRIVATE_VISION_CORPUS_MANIFEST)
QWEN36VL_PRIVATE_CORPUS_DECODER ?= $(CK_QWEN36VL_DECODER_GGUF)
QWEN36VL_PRIVATE_CORPUS_ENCODER_RUNTIME ?= $(CK_QWEN36VL_ENCODER_RUNTIME)
QWEN36VL_PRIVATE_CORPUS_LLAMA_ROOT ?= $(CK_LLAMA_CPP_ROOT)
QWEN36VL_PRIVATE_CORPUS_OUTPUT ?= $(HOME)/.cache/ck-engine-v8/private/qwen36vl-llamacpp-corpus
QWEN36VL_PRIVATE_CORPUS_THREADS ?= 20
QWEN36VL_PRIVATE_CORPUS_CONTEXT ?= 1400
QWEN36VL_PRIVATE_CORPUS_MAX_NEW_TOKENS ?= 128
QWEN36VL_PRIVATE_CORPUS_REQUIRED_IMAGES ?= $(V8_PRIVATE_VISION_CORPUS_REQUIRED_IMAGES)
QWEN36VL_PRIVATE_CORPUS_COMPILER ?= $(if $(CK_V8_COMPILER),$(CK_V8_COMPILER),gcc)
QWEN36VL_PRIVATE_CORPUS_ARGS ?=
QWEN36VL_PRIVATE_CORPUS_PRETTY ?= auto
QWEN36VL_PRIVATE_CORPUS_FORCE_RERUN ?= 0
GEMMA4_PRIVATE_CORPUS_MANIFEST ?= $(V8_PRIVATE_VISION_CORPUS_MANIFEST)
GEMMA4_PRIVATE_CORPUS_DECODER ?= $(V8_GEMMA4_CACHED_MODEL)
GEMMA4_PRIVATE_CORPUS_MMPROJ ?= $(V8_GEMMA4_CACHED_MMPROJ)
GEMMA4_PRIVATE_CORPUS_LLAMA_ROOT ?= $(CK_LLAMA_CPP_ROOT)
GEMMA4_PRIVATE_CORPUS_OUTPUT ?= $(HOME)/.cache/ck-engine-v8/private/gemma4-llamacpp-corpus
GEMMA4_PRIVATE_CORPUS_THREADS ?= 16
GEMMA4_PRIVATE_CORPUS_CONTEXT ?= 1024
GEMMA4_PRIVATE_CORPUS_MAX_NEW_TOKENS ?= 1
GEMMA4_PRIVATE_CORPUS_REQUIRED_IMAGES ?= $(V8_PRIVATE_VISION_CORPUS_REQUIRED_IMAGES)
GEMMA4_PRIVATE_CORPUS_COMPILER ?= $(if $(CK_V8_COMPILER),$(CK_V8_COMPILER),gcc)
GEMMA4_PRIVATE_CORPUS_LLAMA_REQUIRED_ISA ?= auto
GEMMA4_PRIVATE_CORPUS_EXPECTED_LLAMA_COMMIT ?=
GEMMA4_PRIVATE_CORPUS_ARGS ?=
GEMMA4_PRIVATE_CORPUS_PRETTY ?= auto
GEMMA4_PRIVATE_CORPUS_FORCE_RERUN ?= 0
QWEN3VL_BF16_PRIVATE_CORPUS_MANIFEST ?= $(CK_QWEN3VL_OCR_MANIFEST)
QWEN3VL_BF16_PRIVATE_CHECKPOINT ?= $(CK_QWEN3VL_BF16_CHECKPOINT)
QWEN3VL_BF16_PRIVATE_ENCODER_RUNTIMES ?= $(CK_QWEN3VL_BF16_ENCODER_RUNTIMES)
QWEN3VL_BF16_PRIVATE_ENCODER_WEIGHTS ?= $(CK_QWEN3VL_BF16_ENCODER_WEIGHTS)
QWEN3VL_BF16_PRIVATE_DECODER_RUNTIME ?= $(CK_QWEN3VL_BF16_DECODER_RUNTIME)
QWEN3VL_BF16_PRIVATE_ENGINE ?= $(CK_QWEN3VL_BF16_ENGINE)
QWEN3VL_BF16_PRIVATE_SLEEF_LIBRARY ?= $(CK_SLEEF_LIBRARY)
QWEN3VL_BF16_PRIVATE_OUTPUT ?= $(HOME)/.cache/ck-engine-v8/private/qwen3vl-bf16-corpus
QWEN3VL_BF16_PRIVATE_THREADS ?= 24
QWEN3VL_BF16_PRIVATE_MAX_NEW_TOKENS ?= 64
QWEN3VL_BF16_PRIVATE_REQUIRED_IMAGES ?= 40
QWEN3VL_BF16_PRIVATE_ARGS ?=
COHERE_COMPASS_PRIVATE_OCR_MANIFEST ?= $(V8_PRIVATE_VISION_CORPUS_MANIFEST)
COHERE_COMPASS_PRIVATE_OCR_DECODER_RUNTIME ?= $(CK_COHERE_COMPASS_DECODER_RUNTIME)
COHERE_COMPASS_PRIVATE_OCR_ENCODER_RUNTIME ?= $(CK_COHERE_COMPASS_ENCODER_RUNTIME)
COHERE_COMPASS_PRIVATE_OCR_OUTPUT ?= $(HOME)/.cache/ck-engine-v8/private/cohere-compass-ocr
COHERE_COMPASS_PRIVATE_OCR_THREADS ?= 16
COHERE_COMPASS_PRIVATE_OCR_CONTEXT ?= 8192
COHERE_COMPASS_PRIVATE_OCR_MAX_NEW_TOKENS ?= 896
COHERE_COMPASS_PRIVATE_OCR_REQUIRED_IMAGES ?= $(V8_PRIVATE_VISION_CORPUS_REQUIRED_IMAGES)
COHERE_COMPASS_PRIVATE_OCR_ARGS ?=
COHERE_COMPASS_PRIVATE_PYTORCH_CHECKPOINT ?= $(CK_COHERE_COMPASS_BF16_CHECKPOINT)
COHERE_COMPASS_PRIVATE_PYTORCH_PYTHON ?= $(PYTHON)
COHERE_COMPASS_PRIVATE_PYTORCH_PYTHONPATH ?= $(CK_COHERE_COMPASS_TRANSFORMERS_SRC)
COHERE_COMPASS_PRIVATE_PYTORCH_OUTPUT ?= $(HOME)/.cache/ck-engine-v8/private/cohere-compass-pytorch-ocr
COHERE_COMPASS_PRIVATE_TOKEN_PARITY_OUTPUT ?= $(HOME)/.cache/ck-engine-v8/private/cohere-compass-token-parity.json
COHERE_COMPASS_PRIVATE_PYTORCH_ARGS ?=
COHERE_COMPASS_PRIVATE_PYTORCH_REPETITIONS ?= 1
V8_QWEN3VL_STITCHED_DECODER ?= $(V8_QWEN3VL_LOCAL_MODEL)
V8_QWEN3VL_STITCHED_MMPROJ ?= $(V8_QWEN3VL_LOCAL_MMPROJ)
V8_QWEN3VL_STITCHED_IMAGE ?= ocr/1 81.jpg
V8_QWEN3VL_STITCHED_PROMPT ?= Extract visible form fields as compact JSON.
V8_QWEN3VL_STITCHED_IMAGE_MIN_TOKENS ?=
V8_QWEN3VL_STITCHED_IMAGE_MAX_TOKENS ?= 1024

.PHONY: test-qwen3vl-private-corpus-parity-auto
test-qwen3vl-private-corpus-parity-auto:
	@if [ -z "$(QWEN3VL_PRIVATE_CORPUS_MANIFEST)" ]; then \
		echo "SKIP: private Qwen3-VL corpus is not configured on this runner"; \
	else \
		test -f "$(QWEN3VL_PRIVATE_CORPUS_MANIFEST)" || { echo "ERROR: private corpus manifest is missing"; exit 2; }; \
		test -f "$(QWEN3VL_PRIVATE_CORPUS_DECODER)" || { echo "ERROR: Qwen3-VL decoder GGUF is missing"; exit 2; }; \
		test -f "$(QWEN3VL_PRIVATE_CORPUS_MMPROJ)" || { echo "ERROR: Qwen3-VL mmproj GGUF is missing"; exit 2; }; \
		test -f "$(QWEN3VL_PRIVATE_CORPUS_LLAMA_ROOT)/build/bin/libllama.so" || { echo "ERROR: pinned llama.cpp build is missing"; exit 2; }; \
		$(MAKE) --no-print-directory ck-cli-v8; \
		$(PYTHON) version/v8/scripts/certify_multimodal_llamacpp_corpus_v8.py \
			--model-profile qwen3vl \
			--manifest "$(QWEN3VL_PRIVATE_CORPUS_MANIFEST)" \
			--decoder-gguf "$(QWEN3VL_PRIVATE_CORPUS_DECODER)" \
			--mmproj-gguf "$(QWEN3VL_PRIVATE_CORPUS_MMPROJ)" \
			--llama-root "$(QWEN3VL_PRIVATE_CORPUS_LLAMA_ROOT)" \
			--output-dir "$(QWEN3VL_PRIVATE_CORPUS_OUTPUT)" \
			--require-images "$(QWEN3VL_PRIVATE_CORPUS_REQUIRED_IMAGES)" \
			--require-selected-images "$(QWEN3VL_PRIVATE_CORPUS_REQUIRED_IMAGES)" \
			$(if $(filter 1,$(QWEN3VL_PRIVATE_CORPUS_PRETTY)),--show-private-details,) \
			$(if $(filter 0,$(QWEN3VL_PRIVATE_CORPUS_PRETTY)),--redacted-console,) \
			$(if $(filter 1,$(QWEN3VL_PRIVATE_CORPUS_FORCE_RERUN)),--force-rerun,) \
			--continue-on-failure $(QWEN3VL_PRIVATE_CORPUS_ARGS); \
	fi

.PHONY: test-qwen36vl-private-corpus-parity-auto
test-qwen36vl-private-corpus-parity-auto:
	@if [ -z "$(QWEN36VL_PRIVATE_CORPUS_MANIFEST)" ]; then \
		echo "SKIP: private Qwen3.6-VL corpus is not configured on this runner"; \
	else \
		test -f "$(QWEN36VL_PRIVATE_CORPUS_MANIFEST)" || { echo "ERROR: private corpus manifest is missing"; exit 2; }; \
		test -f "$(QWEN36VL_PRIVATE_CORPUS_DECODER)" || { echo "ERROR: Qwen3.6-VL decoder GGUF is missing"; exit 2; }; \
		test -d "$(QWEN36VL_PRIVATE_CORPUS_ENCODER_RUNTIME)" || { echo "ERROR: Qwen3.6-VL encoder runtime is missing"; exit 2; }; \
		test -f "$(QWEN36VL_PRIVATE_CORPUS_ENCODER_RUNTIME)/libckernel_engine.so" || { echo "ERROR: Qwen3.6-VL encoder runtime engine is missing"; exit 2; }; \
		test -f "$(QWEN36VL_PRIVATE_CORPUS_LLAMA_ROOT)/build/bin/libllama.so" || { echo "ERROR: pinned llama.cpp build is missing"; exit 2; }; \
		$(MAKE) --no-print-directory ck-cli-v8; \
		$(PYTHON) version/v8/scripts/certify_multimodal_llamacpp_corpus_v8.py \
			--model-profile qwen36vl \
			--manifest "$(QWEN36VL_PRIVATE_CORPUS_MANIFEST)" \
			--decoder-gguf "$(QWEN36VL_PRIVATE_CORPUS_DECODER)" \
			--encoder-runtime "$(QWEN36VL_PRIVATE_CORPUS_ENCODER_RUNTIME)" \
			--llama-root "$(QWEN36VL_PRIVATE_CORPUS_LLAMA_ROOT)" \
			--output-dir "$(QWEN36VL_PRIVATE_CORPUS_OUTPUT)" \
			--threads "$(QWEN36VL_PRIVATE_CORPUS_THREADS)" \
			--ck-threads "$(QWEN36VL_PRIVATE_CORPUS_THREADS)" \
			--context-len "$(QWEN36VL_PRIVATE_CORPUS_CONTEXT)" \
			--max-new-tokens "$(QWEN36VL_PRIVATE_CORPUS_MAX_NEW_TOKENS)" \
			--require-images "$(QWEN36VL_PRIVATE_CORPUS_REQUIRED_IMAGES)" \
			--require-selected-images "$(QWEN36VL_PRIVATE_CORPUS_REQUIRED_IMAGES)" \
			--compiler "$(QWEN36VL_PRIVATE_CORPUS_COMPILER)" \
			$(if $(filter 1,$(QWEN36VL_PRIVATE_CORPUS_PRETTY)),--show-private-details,) \
			$(if $(filter 0,$(QWEN36VL_PRIVATE_CORPUS_PRETTY)),--redacted-console,) \
			$(if $(filter 1,$(QWEN36VL_PRIVATE_CORPUS_FORCE_RERUN)),--force-rerun,) \
			--continue-on-failure $(QWEN36VL_PRIVATE_CORPUS_ARGS); \
	fi

.PHONY: test-qwen-vl-private-corpus-parity-auto
test-qwen-vl-private-corpus-parity-auto: test-qwen3vl-private-corpus-parity-auto test-qwen36vl-private-corpus-parity-auto

.PHONY: test-gemma4-private-corpus-parity-auto
test-gemma4-private-corpus-parity-auto:
	@if [ -z "$(GEMMA4_PRIVATE_CORPUS_MANIFEST)" ]; then \
		echo "SKIP: private Gemma4 vision corpus is not configured on this runner"; \
	else \
		test -f "$(GEMMA4_PRIVATE_CORPUS_MANIFEST)" || { echo "ERROR: private corpus manifest is missing"; exit 2; }; \
		test -f "$(GEMMA4_PRIVATE_CORPUS_DECODER)" || { echo "ERROR: Gemma4 decoder GGUF is missing"; exit 2; }; \
		test -f "$(GEMMA4_PRIVATE_CORPUS_MMPROJ)" || { echo "ERROR: Gemma4 mmproj GGUF is missing"; exit 2; }; \
		test -f "$(GEMMA4_PRIVATE_CORPUS_LLAMA_ROOT)/build/bin/libllama.so" || { echo "ERROR: pinned llama.cpp build is missing"; exit 2; }; \
		$(PYTHON) -c 'import numpy; from PIL import Image' >/dev/null 2>&1 || { echo "ERROR: Gemma4 corpus parity requires NumPy and Pillow in PYTHON=$(PYTHON)"; exit 2; }; \
		$(MAKE) --no-print-directory ck-cli-v8; \
		$(PYTHON) version/v8/scripts/certify_multimodal_llamacpp_corpus_v8.py \
			--model-profile gemma4 \
			--manifest "$(GEMMA4_PRIVATE_CORPUS_MANIFEST)" \
			--decoder-gguf "$(GEMMA4_PRIVATE_CORPUS_DECODER)" \
			--mmproj-gguf "$(GEMMA4_PRIVATE_CORPUS_MMPROJ)" \
			--llama-root "$(GEMMA4_PRIVATE_CORPUS_LLAMA_ROOT)" \
			--output-dir "$(GEMMA4_PRIVATE_CORPUS_OUTPUT)" \
			--threads "$(GEMMA4_PRIVATE_CORPUS_THREADS)" \
			--ck-threads "$(GEMMA4_PRIVATE_CORPUS_THREADS)" \
			--context-len "$(GEMMA4_PRIVATE_CORPUS_CONTEXT)" \
			--max-new-tokens "$(GEMMA4_PRIVATE_CORPUS_MAX_NEW_TOKENS)" \
			--require-images "$(GEMMA4_PRIVATE_CORPUS_REQUIRED_IMAGES)" \
			--require-selected-images "$(GEMMA4_PRIVATE_CORPUS_REQUIRED_IMAGES)" \
			--compiler "$(GEMMA4_PRIVATE_CORPUS_COMPILER)" \
			--llama-required-isa "$(GEMMA4_PRIVATE_CORPUS_LLAMA_REQUIRED_ISA)" \
			$(if $(GEMMA4_PRIVATE_CORPUS_EXPECTED_LLAMA_COMMIT),--expected-llama-commit "$(GEMMA4_PRIVATE_CORPUS_EXPECTED_LLAMA_COMMIT)",) \
			$(if $(filter 1,$(GEMMA4_PRIVATE_CORPUS_PRETTY)),--show-private-details,) \
			$(if $(filter 0,$(GEMMA4_PRIVATE_CORPUS_PRETTY)),--redacted-console,) \
			$(if $(filter 1,$(GEMMA4_PRIVATE_CORPUS_FORCE_RERUN)),--force-rerun,) \
			--skip-native-cli --continue-on-failure $(GEMMA4_PRIVATE_CORPUS_ARGS); \
	fi

.PHONY: test-cohere-compass-private-ocr-auto
test-cohere-compass-private-ocr-auto:
	@if [ -z "$(COHERE_COMPASS_PRIVATE_OCR_MANIFEST)" ]; then \
		echo "SKIP: private Cohere Compass OCR corpus is not configured on this runner"; \
	else \
		test -f "$(COHERE_COMPASS_PRIVATE_OCR_MANIFEST)" || { echo "ERROR: private OCR manifest is missing"; exit 2; }; \
		test -d "$(COHERE_COMPASS_PRIVATE_OCR_DECODER_RUNTIME)" || { echo "ERROR: Cohere decoder runtime is missing"; exit 2; }; \
		test -d "$(COHERE_COMPASS_PRIVATE_OCR_ENCODER_RUNTIME)" || { echo "ERROR: Cohere encoder runtime is missing"; exit 2; }; \
		$(PYTHON) version/v8/scripts/certify_multimodal_ocr_corpus_v8.py \
			--manifest "$(COHERE_COMPASS_PRIVATE_OCR_MANIFEST)" \
			--decoder-runtime "$(COHERE_COMPASS_PRIVATE_OCR_DECODER_RUNTIME)" \
			--encoder-runtime "$(COHERE_COMPASS_PRIVATE_OCR_ENCODER_RUNTIME)" \
			--composition-circuit cohere_compass \
			--adapter-id cohere_compass \
			--model-label "Cohere North Micro Vision" \
			--output-dir "$(COHERE_COMPASS_PRIVATE_OCR_OUTPUT)" \
			--threads "$(COHERE_COMPASS_PRIVATE_OCR_THREADS)" \
			--context-len "$(COHERE_COMPASS_PRIVATE_OCR_CONTEXT)" \
			--max-new-tokens "$(COHERE_COMPASS_PRIVATE_OCR_MAX_NEW_TOKENS)" \
			--require-images "$(COHERE_COMPASS_PRIVATE_OCR_REQUIRED_IMAGES)" \
			--adapt-encoder-geometry \
			--oracle-id llama.cpp \
			--oracle-status unsupported \
			--oracle-note "installed llama.cpp has no Cohere Compass vision frontend" \
			--continue-on-failure $(COHERE_COMPASS_PRIVATE_OCR_ARGS); \
	fi

.PHONY: test-cohere-compass-private-pytorch-ocr-auto
test-cohere-compass-private-pytorch-ocr-auto:
	@if [ -z "$(COHERE_COMPASS_PRIVATE_OCR_MANIFEST)" ] || \
	    [ -z "$(COHERE_COMPASS_PRIVATE_PYTORCH_CHECKPOINT)" ]; then \
		echo "SKIP: private Cohere Compass PyTorch OCR oracle is not configured on this runner"; \
	else \
		test -f "$(COHERE_COMPASS_PRIVATE_OCR_MANIFEST)" || { echo "ERROR: private OCR manifest is missing"; exit 2; }; \
		test -d "$(COHERE_COMPASS_PRIVATE_PYTORCH_CHECKPOINT)" || { echo "ERROR: Cohere PyTorch checkpoint is missing"; exit 2; }; \
		oracle_pythonpath='$(COHERE_COMPASS_PRIVATE_PYTORCH_PYTHONPATH)'; \
		if [ -n "$$oracle_pythonpath" ]; then \
			export PYTHONPATH="$$oracle_pythonpath$${PYTHONPATH:+:$${PYTHONPATH}}"; \
		fi; \
		$(COHERE_COMPASS_PRIVATE_PYTORCH_PYTHON) version/v8/scripts/certify_cohere_compass_pytorch_ocr_v8.py \
			--checkpoint "$(COHERE_COMPASS_PRIVATE_PYTORCH_CHECKPOINT)" \
			--manifest "$(COHERE_COMPASS_PRIVATE_OCR_MANIFEST)" \
			--output-dir "$(COHERE_COMPASS_PRIVATE_PYTORCH_OUTPUT)" \
			--threads "$(COHERE_COMPASS_PRIVATE_OCR_THREADS)" \
			--max-new-tokens "$(COHERE_COMPASS_PRIVATE_OCR_MAX_NEW_TOKENS)" \
			--repetitions "$(COHERE_COMPASS_PRIVATE_PYTORCH_REPETITIONS)" \
			--require-images "$(COHERE_COMPASS_PRIVATE_OCR_REQUIRED_IMAGES)" \
			$(COHERE_COMPASS_PRIVATE_PYTORCH_ARGS); \
	fi

.PHONY: test-cohere-compass-private-token-parity-auto
test-cohere-compass-private-token-parity-auto: test-cohere-compass-private-ocr-auto \
		test-cohere-compass-private-pytorch-ocr-auto
	@if [ ! -f "$(COHERE_COMPASS_PRIVATE_OCR_OUTPUT)/summary.json" ] || \
	    [ ! -f "$(COHERE_COMPASS_PRIVATE_PYTORCH_OUTPUT)/summary.json" ]; then \
		echo "SKIP: paired Cohere Compass CKE/PyTorch corpus results are not available"; \
	else \
		$(PYTHON) version/v8/scripts/compare_multimodal_corpus_runs_v8.py \
			--subject-dir "$(COHERE_COMPASS_PRIVATE_OCR_OUTPUT)" \
			--oracle-dir "$(COHERE_COMPASS_PRIVATE_PYTORCH_OUTPUT)" \
			--output "$(COHERE_COMPASS_PRIVATE_TOKEN_PARITY_OUTPUT)"; \
	fi

.PHONY: test-v8-private-vision-corpus-auto
test-v8-private-vision-corpus-auto: test-qwen-vl-private-corpus-parity-auto \
		test-cohere-compass-private-token-parity-auto

.PHONY: test-qwen3vl-bf16-private-corpus-parity-auto
test-qwen3vl-bf16-private-corpus-parity-auto:
	@if [ -z "$(QWEN3VL_BF16_PRIVATE_CORPUS_MANIFEST)" ] && \
	    [ -z "$(QWEN3VL_BF16_PRIVATE_CHECKPOINT)" ]; then \
		echo "SKIP: private Qwen3-VL BF16 corpus is not configured on this runner"; \
	else \
		test -f "$(QWEN3VL_BF16_PRIVATE_CORPUS_MANIFEST)" || { echo "ERROR: BF16 private corpus manifest is missing"; exit 2; }; \
		test -d "$(QWEN3VL_BF16_PRIVATE_CHECKPOINT)" || { echo "ERROR: BF16 safetensors checkpoint is missing"; exit 2; }; \
		test -n "$(QWEN3VL_BF16_PRIVATE_ENCODER_RUNTIMES)" || { echo "ERROR: BF16 encoder runtimes are not configured"; exit 2; }; \
		for runtime in $(QWEN3VL_BF16_PRIVATE_ENCODER_RUNTIMES); do \
			test -d "$$runtime" || { echo "ERROR: BF16 encoder runtime is missing: $$runtime"; exit 2; }; \
		done; \
		test -f "$(QWEN3VL_BF16_PRIVATE_ENCODER_WEIGHTS)" || { echo "ERROR: BF16 encoder weights BUMP is missing"; exit 2; }; \
		test -d "$(QWEN3VL_BF16_PRIVATE_DECODER_RUNTIME)" || { echo "ERROR: BF16 decoder runtime is missing"; exit 2; }; \
		test -f "$(QWEN3VL_BF16_PRIVATE_ENGINE)" || { echo "ERROR: canonical BF16 engine is missing"; exit 2; }; \
		$(PYTHON) -c 'import torch, transformers' >/dev/null 2>&1 || { \
			echo "ERROR: PYTHON=$(PYTHON) must provide torch and transformers"; exit 2; \
		}; \
		sleef="$(QWEN3VL_BF16_PRIVATE_SLEEF_LIBRARY)"; \
		if [ -z "$$sleef" ]; then \
			sleef="$$( $(PYTHON) -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent / "lib" / "libtorch_cpu.so")' )"; \
		fi; \
		test -f "$$sleef" || { echo "ERROR: PyTorch/SLEEF provider library is missing: $$sleef"; exit 2; }; \
		CK_CERT_ENGINE_SO="$(QWEN3VL_BF16_PRIVATE_ENGINE)" \
		CK_SLEEF_LIBRARY="$$sleef" \
		CK_NUM_THREADS="$(QWEN3VL_BF16_PRIVATE_THREADS)" \
		OMP_NUM_THREADS="$(QWEN3VL_BF16_PRIVATE_THREADS)" \
		MKL_NUM_THREADS="$(QWEN3VL_BF16_PRIVATE_THREADS)" \
		$(PYTHON) version/v8/scripts/certify_qwen3vl_bf16_corpus_v8.py \
			--checkpoint "$(QWEN3VL_BF16_PRIVATE_CHECKPOINT)" \
			--manifest "$(QWEN3VL_BF16_PRIVATE_CORPUS_MANIFEST)" \
			$(foreach runtime,$(QWEN3VL_BF16_PRIVATE_ENCODER_RUNTIMES),--encoder-runtime "$(runtime)") \
			--encoder-weights-bump "$(QWEN3VL_BF16_PRIVATE_ENCODER_WEIGHTS)" \
			--decoder-runtime "$(QWEN3VL_BF16_PRIVATE_DECODER_RUNTIME)" \
			--output-dir "$(QWEN3VL_BF16_PRIVATE_OUTPUT)" \
			--require-images "$(QWEN3VL_BF16_PRIVATE_REQUIRED_IMAGES)" \
			--max-new-tokens "$(QWEN3VL_BF16_PRIVATE_MAX_NEW_TOKENS)" \
			--threads "$(QWEN3VL_BF16_PRIVATE_THREADS)" \
			--decoder-process spawn $(QWEN3VL_BF16_PRIVATE_ARGS); \
	fi

# First time / fix everything: clean rebuild with all patches
llamacpp-parity-rebuild:
	@echo "Force rebuilding llama.cpp with latest patches..."
	@./scripts/run_parity_smoketest.sh --force-rebuild

# Build only - clone, patch, and compile llama.cpp (no tests)
llamacpp-parity-build:
	@echo "Building llama.cpp for parity testing..."
	@./scripts/run_parity_smoketest.sh --skip-tests

# Quick parity test
llamacpp-parity:
	@echo "Running llama.cpp parity smoketest..."
	@./scripts/run_parity_smoketest.sh --quick

test-llamacpp-parity: llamacpp-parity

# Full parity test (assumes already built) — kernel parity only
# IMPORTANT: keep this target restricted to kernel-level parity/ISA coverage.
# Do not add model-family, template, or end-to-end compatibility checks here.
# Those belong in llamacpp-e2e / regression lanes so kernel testing stays clean.
# Bounded family checks. Keep skipped publisher captures visible in the report.
.PHONY: test-runtime-family-contracts
test-runtime-family-contracts: test-runtime-prefill-contracts
	@mkdir -p $(BUILD_DIR)
	@OMP_NUM_THREADS=1 CK_NUM_THREADS=$${CK_NUM_THREADS:-6} $(PYTHON) -m pytest -q -rs \
		--junitxml=$(BUILD_DIR)/runtime-family-contracts.xml \
		tests/test_v8_gemma4*.py tests/test_v8_nemotron*.py \
		tests/test_v8_cohere*.py tests/test_v8_instella*.py

test: test-runtime-prefill-contracts
.PHONY: test-runtime-prefill-contracts
test-runtime-prefill-contracts:
	@$(PYTHON) -m unittest tests.test_runtime_prefill_gate

.PHONY: test-llamacpp-contracts
test-llamacpp-contracts:
	@$(PYTHON) -m unittest tests.test_llamacpp_parity_smoketest_contract tests.test_make_diagnostic_verdicts tests.test_llamacpp_rolling_compat tests.test_oracle_diagnostics

ORACLE ?= llama.cpp
.PHONY: patch patch-llama check-oracle stage-oracle check-llama-patch llamacpp-parity-trace
check-oracle:
	@$(PYTHON) scripts/oracle_diagnostics.py "$(ORACLE)"

stage-oracle:
	@$(PYTHON) scripts/oracle_diagnostics.py "$(ORACLE)" --stage

check-llama-patch:
	@$(PYTHON) scripts/oracle_diagnostics.py llama.cpp --require-patch

patch patch-llama:
	@PYTHON="$(PYTHON)" bash third_party/diagnostics/llama.cpp/build-ggml-trace.sh

llamacpp-parity-trace:
	@PYTHON="$(PYTHON)" bash third_party/diagnostics/llama.cpp/build-ggml-trace.sh --test

llamacpp-parity-full: test-llamacpp-contracts check-llama-patch test-provider-matrix-ggml
	@echo "Running full llama.cpp kernel parity test..."
	@./scripts/run_parity_smoketest.sh --skip-build --kernels --require-kernel-parity
	@echo ""
	@echo "Building llama.cpp-backed CK attention oracle library..."
	@$(MAKE) --no-print-directory libck_parity_llama.so
	@echo ""
	@echo "Running OpenMP GEMV parity tests (serial vs parallel)..."
	@$(MAKE) --no-print-directory test-gemv-omp
	@echo ""
	@echo "Running Thread Pool GEMV parity tests (serial vs dispatch)..."
	@$(MAKE) --no-print-directory test-threadpool-parity
	@echo ""
	@echo "Running GEMM AVX vs scalar benchmark..."
	@$(MAKE) --no-print-directory test-gemm-avx-bench
	@echo ""
	@echo "Running DeltaNet ISA benchmark..."
	@$(MAKE) --no-print-directory test-deltanet-avx-bench
	@echo ""
	@echo "Running v8 vision kernel oracle tests..."
	@$(MAKE) --no-print-directory test-v8-vision-kernels
	@echo ""
	@echo "Running FP16 split-KV decode attention contract tests..."
	@$(MAKE) --no-print-directory test-attention-f16-split-kv
	@echo ""
	@echo "Running composed Q8 activation/projection parity at vision dimensions..."
	@$(MAKE) --no-print-directory test-q8-composed-llama-parity
	@echo ""
	@$(MAKE) --no-print-directory test-precision-isolation
	@echo ""
	@echo "Running hash-locked private production replay fixtures when configured..."
	@$(MAKE) --no-print-directory test-private-numerical-replays
	@echo ""
	@echo "Running F16 GEMM production reduction contract against llama.cpp..."
	@$(MAKE) --no-print-directory test-f16-gemm-llama-contract
	@echo ""
	@echo "Running head-major Q5 out-proj parity benchmark..."
	@$(MAKE) --no-print-directory test-head-major-q5-outproj
	@echo ""
	@echo "Running head-major Q5 CK vs llama.cpp benchmark..."
	@$(MAKE) --no-print-directory test-head-major-q5-vs-llama

test-llamacpp-parity-full: llamacpp-parity-full

.PHONY: test-q8-composed-llama-parity
test-q8-composed-llama-parity: $(LIB)
	@CK_BUILD_DIR="$(BUILD_DIR)" LD_LIBRARY_PATH="$(LLAMA_CPP_ABS)/build/bin:$${LD_LIBRARY_PATH}" \
		$(PYTHON) unittest/test_q8_composed_llama_parity.py

.PHONY: test-private-numerical-replay-runner test-private-numerical-replays
test-private-numerical-replay-runner:
	@echo "Running private numerical replay manifest/adapter tests..."
	@$(PYTHON) -m unittest tests.test_v8_numerical_replay_fixtures -v

test-private-numerical-replays:
	@if [ -z "$${CK_NUMERICAL_REPLAY_MANIFEST:-}" ]; then \
		$(PYTHON) version/v8/scripts/run_numerical_replay_fixtures_v8.py; \
	else \
		$(MAKE) --no-print-directory $(Q4K_Q8K_LLAMA_PACKED_BIN) $(Q6K_Q8K_LLAMA_PRODUCTION_BIN); \
		$(PYTHON) version/v8/scripts/run_numerical_replay_fixtures_v8.py \
			--manifest "$${CK_NUMERICAL_REPLAY_MANIFEST}" \
			--q4-binary "$(Q4K_Q8K_LLAMA_PACKED_BIN)" \
			--q6-binary "$(Q6K_Q8K_LLAMA_PRODUCTION_BIN)"; \
	fi

.PHONY: test-f16-gemm-llama-contract
test-f16-gemm-llama-contract: test-fp32-input-gemm

.PHONY: test-legacy-f16-gemm
test-legacy-f16-gemm: $(LIB)
	@CK_BUILD_DIR="$(BUILD_DIR)" LD_LIBRARY_PATH="$(LLAMA_CPP_ABS)/build/bin:$${LD_LIBRARY_PATH}" \
		$(PYTHON) unittest/test_f16_gemm_llama_contract.py

.PHONY: test-whisper-f16-gemm-performance
test-whisper-f16-gemm-performance: $(LIB)
	@echo "Running Whisper AVX2 FP16 GEMM exactness + performance gate..."
	@OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/bench_whisper_f16_gemm.py \
			--library $(LIB) \
			--threads $${CK_WHISPER_F16_GEMM_THREADS:-16} \
			--repeats $${CK_WHISPER_F16_GEMM_REPEATS:-7} \
			--shape base_projection --shape base_mlp_up --shape base_mlp_down \
			--min-speedup $${CK_WHISPER_F16_GEMM_MIN_SPEEDUP:-1.05}

# End-to-end llama.cpp compatibility suite
# This lane is where model-family and stitched graph checks belong.
llamacpp-e2e:
	@echo "Running llama.cpp end-to-end compatibility suite..."
	@echo ""
	@echo "Running v8 Qwen3-VL mmproj contract/codegen parity..."
	@$(MAKE) --no-print-directory parity-v8-qwen3vl-mmproj
	@if [ "$(CK_RUN_STITCHED_PARITY)" = "1" ]; then \
	  echo ""; \
	  echo "Running v8 stitched parity harness..."; \
	  $(MAKE) --no-print-directory llamacpp-parity-stitched; \
	else \
	  echo ""; \
	  echo "Skipping v8 stitched parity harness (set CK_RUN_STITCHED_PARITY=1 to enable)."; \
	fi

llamacpp-parity-stitched:
	@echo "Running v8 stitched parity harness ($(V8_STITCHED_TEMPLATE), $(V8_STITCHED_MODE))..."
	@CK_LLAMA_PARITY_ENGINE=1 $(PYTHON) version/v8/scripts/stitched_parity_v8.py \
	  --template "$(V8_STITCHED_TEMPLATE)" \
	  --mode "$(V8_STITCHED_MODE)" \
	  --decoder-gguf "$(V8_QWEN3VL_STITCHED_DECODER)" \
	  --mmproj-gguf "$(V8_QWEN3VL_STITCHED_MMPROJ)" \
	  --image-path "$(V8_QWEN3VL_STITCHED_IMAGE)" \
	  --prompt "$(V8_QWEN3VL_STITCHED_PROMPT)" \
	  --workdir "$(V8_STITCHED_WORKDIR)" \
	  --ctx-len "$(V8_STITCHED_CTX)" \
	  --threads "$(V8_STITCHED_THREADS)" \
	  --top-k "$(V8_STITCHED_TOP_K)" \
	  --max-new-tokens "$(V8_STITCHED_MAX_NEW_TOKENS)" \
	  --phase-timeout-sec "$(V8_STITCHED_PHASE_TIMEOUT_SEC)" \
	  $(if $(V8_QWEN3VL_STITCHED_IMAGE_MIN_TOKENS),--image-min-tokens "$(V8_QWEN3VL_STITCHED_IMAGE_MIN_TOKENS)",) \
	  $(if $(V8_QWEN3VL_STITCHED_IMAGE_MAX_TOKENS),--image-max-tokens "$(V8_QWEN3VL_STITCHED_IMAGE_MAX_TOKENS)",) \
	  $(if $(filter 1,$(V8_STITCHED_SKIP_ENCODER_NUMERIC)),--skip-encoder-numeric,) \
	  $(if $(filter 1,$(V8_STITCHED_NO_GRANULAR)),--no-granular,) \
	  $(if $(filter 0,$(V8_STITCHED_GRANULAR_CK_STOP)),--no-granular-ck-stop,--granular-ck-stop) \
	  $(if $(V8_STITCHED_GRANULAR_LAYERS),--granular-layers "$(V8_STITCHED_GRANULAR_LAYERS)",)

test-qwen3vl-strict-attn-oracle-build:
	@if [ ! -f "$(V8_QWEN3VL_ENCODER_PARITY_LLAMA_CPP_ROOT)/ggml/include/ggml.h" ]; then \
	  echo "ERROR: llama.cpp GGML headers are required for the strict attention oracle at $(V8_QWEN3VL_ENCODER_PARITY_LLAMA_CPP_ROOT)."; \
	  exit 2; \
	fi
	@$(MAKE) --no-print-directory CK_LLAMA_PARITY_ENGINE=1 LLAMA_CPP_PARITY_ROOT="$(V8_QWEN3VL_ENCODER_PARITY_LLAMA_CPP_ROOT)" build/libckernel_engine.so
	@nm -D build/libckernel_engine.so | grep -q ' ck_attention_full_ggml_graph_oracle_multihead$$' || { \
	  echo "ERROR: strict attention oracle symbol is missing from build/libckernel_engine.so"; \
	  exit 1; \
	}
	@echo "Strict Qwen3-VL attention oracle build: PASS"

.PHONY: test-qwen3vl-strict-attn-oracle-build

llamacpp-parity-full-stitched: llamacpp-parity-full llamacpp-parity-stitched

# Nightly runs the complete kernel helper matrix. Model tensor-dump parity
# remains a separate asset-backed lane and must not be inferred from this target.
llamacpp-parity-nightly:
	@echo "Running nightly llama.cpp parity test..."
	@./scripts/run_parity_smoketest.sh --skip-build --kernels --require-kernel-parity
	@echo ""
	@echo "Running OpenMP GEMV parity tests (serial vs parallel)..."
	@$(MAKE) --no-print-directory test-gemv-omp
	@echo ""
	@echo "Running Thread Pool GEMV parity tests (serial vs dispatch)..."
	@$(MAKE) --no-print-directory test-threadpool-parity
	@echo ""
	@echo "Running composed Q8 activation/projection parity at vision dimensions..."
	@$(MAKE) --no-print-directory test-q8-composed-llama-parity
	@echo ""
	@echo "Running bounded Q4_K x Q8_K production packed-sequence parity..."
	@$(MAKE) --no-print-directory test-q4k-q8k-isa-compile
	@$(MAKE) --no-print-directory test-q4k-q8k-llama-packed-quick
	@$(MAKE) --no-print-directory test-q6k-q8k-llama-production-quick
	@echo ""
	@echo "Building Qwen3-VL mtmd adapter against pinned llama.cpp..."
	@CK_LLAMA_CPP_ROOT="$(CURDIR)/llama.cpp" $(PYTHON) tests/test_v8_mtmd_clip_shim_build.py
	@echo ""
	@echo "Running F16 GEMM production reduction contract against llama.cpp..."
	@$(MAKE) --no-print-directory test-f16-gemm-llama-contract
	@echo ""
	@echo "Running comprehensive Q4/Q5/Q8 GEMV CK vs llama.cpp tests (quick)..."
	@if [ -f "$(LLAMA_KERNEL_TEST)" ]; then \
	  $(MAKE) --no-print-directory test-gemv-comprehensive-quick; \
	else \
	  echo "[SKIP] $(LLAMA_KERNEL_TEST) is unavailable"; \
	fi
	@echo ""
	@echo "Running GEMM AVX vs scalar benchmark (quick)..."
	@$(MAKE) --no-print-directory test-gemm-avx-bench-quick
	@echo ""
	@echo "Running DeltaNet ISA benchmark (quick)..."
	@if [ -f "$(LLAMA_KERNEL_TEST)" ]; then \
	  $(MAKE) --no-print-directory test-deltanet-avx-bench-quick; \
	else \
	  echo "[SKIP] $(LLAMA_KERNEL_TEST) is unavailable"; \
	fi
	@echo ""
	@echo "Running head-major Q5 out-proj parity benchmark..."
	@LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) \
		unittest/test_head_major_q5_outproj.py --quick --no-performance-gate
	@echo ""
	@echo "Running head-major Q5 CK vs llama.cpp benchmark..."
	@if [ -f "$(LLAMA_KERNEL_TEST)" ]; then \
	  $(MAKE) --no-print-directory test-head-major-q5-vs-llama-quick; \
	else \
	  echo "[SKIP] $(LLAMA_KERNEL_TEST) is unavailable"; \
	fi

.PHONY: test-llamacpp-xray-callback
test-llamacpp-xray-callback:
	@test -f "$(CK_LLAMA_CALLBACK_MODEL)" || { echo "ERROR: CK_LLAMA_CALLBACK_MODEL is missing"; exit 2; }
	@llama_root="$${CK_LLAMA_CPP_ROOT:-$(CURDIR)/llama.cpp}"; \
		CK_LLAMA_CPP_ROOT="$$llama_root" $(PYTHON) scripts/test_llamacpp_xray_callback_v8.py \
		--model "$(CK_LLAMA_CALLBACK_MODEL)" --llama-root "$$llama_root" \
		$(if $(CK_LLAMA_CALLBACK_COMMIT),--expected-commit "$(CK_LLAMA_CALLBACK_COMMIT)",) \
		--output-dir "$(BUILD_DIR)/llama_xray_callback"

# Full parity + ISA variant sweep for GEMM AVX benchmarks
llamacpp-parity-full-all-isa-variants:
	@echo "Running ISA variant sweep (AVX/AVX2/AVX-512) + full parity..."
	@./scripts/test_isa_variants.sh
	@if grep -q avx2 /proc/cpuinfo 2>/dev/null; then \
		$(MAKE) --no-print-directory test-avx2-no-vnni-llama-quant-oracles; \
	else \
		echo "Skipping direct AVX2 quant oracle: AVX2 unavailable"; \
	fi
	@$(MAKE) --no-print-directory llamacpp-parity-full

# Parity tests with performance benchmarks (CK vs llama.cpp)
llamacpp-parity-perf:
	@echo "Running llama.cpp parity + performance benchmarks..."
	@./scripts/run_parity_smoketest.sh --require-kernel-parity --kernels --skip-build --perf

# Parity tests with 7B dimension performance benchmarks
llamacpp-parity-perf-large:
	@echo "Running llama.cpp parity + large (7B) performance benchmarks..."
	@./scripts/run_parity_smoketest.sh --require-kernel-parity --kernels --skip-build --perf-large

# AVX-512 specific parity test
llamacpp-parity-avx512:
	@echo "Running AVX-512 parity tests..."
	@if grep -q avx512f /proc/cpuinfo 2>/dev/null; then \
		$(PYTHON) $(PYTHONFLAGS) scripts/test_avx512_parity.py --cross --full; \
	else \
		echo "SKIP: AVX-512 not available on this machine"; \
	fi

# =============================================================================
# Mega-Fusion Attention Tests
# =============================================================================
# Test CK-Engine's mega-fused attention against llama.cpp implementation

# Mega-Fusion Attention Test (CK-Engine vs llama.cpp)
llamacpp-fusion-test-full:
	@echo "Running mega-fusion attention test with llama.cpp comparison..."
	@./scripts/run_mega_fusion_test.sh --skip-build

# Quick mega-fusion test
llamacpp-fusion-test-quick:
	@echo "Running quick mega-fusion attention test..."
	@./scripts/run_mega_fusion_test.sh --quick --skip-build

# =============================================================================
# Profiling: Flamegraph and Performance Analysis
# =============================================================================
# Generate flamegraphs comparing CK-Engine vs llama.cpp
# Prerequisites: perf, FlameGraph (auto-cloned)
# Results saved to: profile_results/<timestamp>/

# Profile both CK-Engine and llama.cpp (100 tokens)
profile:
	@./scripts/profile_comparison.sh

# Profile with more tokens for better sampling
profile-extended:
	@./scripts/profile_comparison.sh --tokens 200

# Profile CK-Engine only
profile-ck:
	@./scripts/profile_comparison.sh --ck-only --tokens 200

# Profile llama.cpp only
profile-llama:
	@./scripts/profile_comparison.sh --llama-only --tokens 200

# Quick profile (50 tokens, faster)
profile-quick:
	@./scripts/profile_comparison.sh --tokens 50

# View latest flamegraphs (opens in browser)
profile-view:
	@LATEST=$$(ls -td profile_results/*/ 2>/dev/null | head -1); \
	if [ -n "$$LATEST" ]; then \
		echo "Opening flamegraphs from $$LATEST"; \
		[ -f "$$LATEST/ck_flamegraph.svg" ] && xdg-open "$$LATEST/ck_flamegraph.svg" 2>/dev/null || firefox "$$LATEST/ck_flamegraph.svg" &; \
		[ -f "$$LATEST/llama_flamegraph.svg" ] && xdg-open "$$LATEST/llama_flamegraph.svg" 2>/dev/null || firefox "$$LATEST/llama_flamegraph.svg" &; \
	else \
		echo "No profile results found. Run 'make profile' first."; \
	fi

# Show profiling guide
profile-help:
	@echo ""
	@echo "==================================================================="
	@echo "  Profiling Guide: CK-Engine vs llama.cpp"
	@echo "==================================================================="
	@echo ""
	@echo "QUICK START:"
	@echo "  make profile          # Profile both (100 tokens)"
	@echo "  make profile-view     # Open flamegraphs in browser"
	@echo ""
	@echo "TARGETS:"
	@echo "  make profile          Profile both engines (100 tokens)"
	@echo "  make profile-extended Profile both engines (200 tokens)"
	@echo "  make profile-ck       Profile CK-Engine only"
	@echo "  make profile-llama    Profile llama.cpp only"
	@echo "  make profile-quick    Quick profile (50 tokens)"
	@echo "  make profile-view     Open latest flamegraphs"
	@echo ""
	@echo "READING FLAMEGRAPHS:"
	@echo "  - X-axis: % of total CPU time (wider = slower)"
	@echo "  - Y-axis: Call stack depth (bottom = entry point)"
	@echo "  - Click to zoom into a function"
	@echo "  - Search box to find specific functions"
	@echo ""
	@echo "WHAT TO LOOK FOR:"
	@echo "  [Good] gemv_*, gemm_*, vec_dot_* (GEMM kernels)"
	@echo "  [Bad]  malloc, free, mmap (memory allocation)"
	@echo "  [Bad]  memcpy, memmove (unnecessary copies)"
	@echo "  [Bad]  __intel_*, mkl_* very wide (MKL overhead)"
	@echo ""
	@echo "COMPARING CK vs LLAMA.CPP:"
	@echo "  1. Open both flamegraphs side by side"
	@echo "  2. Compare width of equivalent kernels:"
	@echo "     - CK: gemv_q6_k_q8_k, gemm_nt_q4_k_q8_k"
	@echo "     - llama: ggml_vec_dot_q6_K_q8_K, ggml_vec_dot_q4_K_q8_K"
	@echo "  3. Look for overhead not present in llama.cpp"
	@echo ""
	@echo "See docs/PROFILING_GUIDE.md for detailed analysis instructions."
	@echo ""

.PHONY: profile profile-extended profile-ck profile-llama profile-quick profile-view profile-help

# GEMV kernel performance benchmark
# Links against the full library to get all kernel implementations
benchmark-gemv: $(LIB)
	@echo "Building GEMV performance benchmark..."
	@mkdir -p build
	$(CC) -O3 -mavx -march=native -fopenmp -Iinclude \
		unittest/test_gemv_performance.c \
		-L$(BUILD_DIR) -lckernel_engine \
		-Wl,-rpath,$(BUILD_DIR) \
		-o build/test_gemv_performance -lm
	@echo ""
	@echo "Running benchmark..."
	@./build/test_gemv_performance

benchmark-gemv-quick: $(LIB)
	@$(MAKE) -s benchmark-gemv
	@./build/test_gemv_performance --quick

benchmark-gemv-large: $(LIB)
	@$(MAKE) -s benchmark-gemv
	@./build/test_gemv_performance --large

# Comprehensive GEMV kernel test - accuracy and performance for all quant types
test-gemv-comprehensive: $(LIB_PARITY)
	@echo "Running comprehensive GEMV kernel tests..."
	@$(PYTHON) unittest/test_gemv_kernels_comprehensive.py

test-gemv-comprehensive-quick: $(LIB_PARITY)
	@echo "Running quick GEMV kernel tests..."
	@$(PYTHON) unittest/test_gemv_kernels_comprehensive.py --quick

test-gemv-comprehensive-large: $(LIB_PARITY)
	@echo "Running comprehensive GEMV kernel tests with 7B dimensions..."
	@$(PYTHON) unittest/test_gemv_kernels_comprehensive.py --large

# =============================================================================
# OpenMP GEMV Parity & Speed Tests
# =============================================================================
# Compare serial GEMV kernels vs OpenMP-parallel variants:
#   - Numerical parity (max abs diff < 1e-3)
#   - Speed comparison (serial vs OMP, thread scaling)
#
# Targets:
#   make test-gemv-omp          Full parity + speed test (all model dimensions)
#   make test-gemv-omp-quick    Quick parity test (small dimensions)
#   make test-gemv-omp-verbose  Full test with detailed diff output

GEMV_OMP_BIN := $(BUILD_DIR)/test_gemv_omp_parity

$(GEMV_OMP_BIN): $(LIB) tests/test_gemv_omp_parity.c
	@mkdir -p $(BUILD_DIR)
	$(CC) -O3 -march=native -fopenmp -Iinclude \
		tests/test_gemv_omp_parity.c \
		-L$(BUILD_DIR) -lckernel_engine -lm \
		-Wl,-rpath,$(BUILD_DIR) \
		-o $(GEMV_OMP_BIN)

test-gemv-omp: $(GEMV_OMP_BIN)
	@echo "Running OpenMP GEMV parity + speed test (full)..."
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(GEMV_OMP_BIN)

test-gemv-omp-quick: $(GEMV_OMP_BIN)
	@echo "Running OpenMP GEMV parity test (quick)..."
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(GEMV_OMP_BIN) --quick

test-gemv-omp-verbose: $(GEMV_OMP_BIN)
	@echo "Running OpenMP GEMV parity + speed test (verbose)..."
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(GEMV_OMP_BIN) --verbose

.PHONY: test-gemv-omp test-gemv-omp-quick test-gemv-omp-verbose

# =============================================================================
# Thread Pool GEMV/GEMM Parity & Speed Tests
# =============================================================================
# Compare serial GEMV/GEMM kernels vs persistent pthread thread pool dispatch
# (ck_parallel_decode.h, ck_parallel_prefill.h). This is the PRODUCTION
# parallelization path — thread pool replaced OpenMP due to:
#   - Zero fork/join overhead (threads spin-wait on atomics, ~0.1us wake)
#   - No core oversubscription (one pool, known thread count)
#   - Consistent (ith, nth) work splitting to kernels
#
# Tests dispatch wrappers against serial baselines:
#   1. gemv_q8_0_q8_0_parallel_dispatch       (decode)
#   2. gemv_q5_0_q8_0_parallel_dispatch       (decode)
#   3. gemv_fused_q5_0_bias_parallel_dispatch  (decode, fused: quantize+gemv+bias)
#   4. Dispatch latency measurement            (overhead on small M)
#   5. gemm_nt_q5_0_q8_0_parallel_dispatch    (prefill, Q8_0 x Q5_0)
#   6. gemm_nt_q8_0_q8_0_parallel_dispatch    (prefill, Q8_0 x Q8_0)
#   7. gemm_nt_q6_k_q8_k_parallel_dispatch    (prefill, Q8_K x Q6_K)
#
# Targets:
#   make test-threadpool-parity          Full parity + speed test
#   make test-threadpool-parity-quick    Quick parity test
#   make test-threadpool-parity-verbose  Full test with detailed diff output

THREADPOOL_BIN := $(BUILD_DIR)/test_threadpool_parity
Q4K_DISPATCH_MATRIX_BIN := $(BUILD_DIR)/bench_q4k_dispatch_matrix
Q4Q6_PIPELINE_BENCH_BIN := $(BUILD_DIR)/bench_q4q6_pipeline
Q4K_EXACT_PREFILL_BIN := $(BUILD_DIR)/bench_q4k_exact_prefill
Q4K_Q8K_LLAMA_PACKED_BIN := $(BUILD_DIR)/test_q4k_q8k_llama_packed
Q6K_Q8K_LLAMA_PRODUCTION_BIN := $(BUILD_DIR)/test_q6k_q8k_llama_production
Q5K_Q8K_LLAMA_PRODUCTION_BIN := $(BUILD_DIR)/test_q5k_q8k_llama_production
Q51_Q81_LLAMA_PRODUCTION_BIN := $(BUILD_DIR)/test_q51_q81_llama_production
RMSNORM_LLAMA_PRODUCTION_BIN := $(BUILD_DIR)/test_rmsnorm_llama_production
RECURRENT_QK_L2_LLAMA_PRODUCTION_BIN := $(BUILD_DIR)/test_recurrent_qk_l2_norm_llama_production
DELTANET_LLAMA_PRODUCTION_BIN := $(BUILD_DIR)/test_deltanet_llamacpp_production
DELTANET_PARALLEL_DECODE_OBJ := $(BUILD_DIR)/test_deltanet_parallel_decode.o
DELTANET_PARALLEL_PREFILL_OBJ := $(BUILD_DIR)/test_deltanet_parallel_prefill.o
DELTANET_GROUPED_DECODE_BENCH_BIN := $(BUILD_DIR)/bench_deltanet_grouped_decode
SSM_CONV_LLAMA_PRODUCTION_BIN := $(BUILD_DIR)/test_ssm_conv_llama_production
RECURRENT_SILU_LLAMA_PRODUCTION_BIN := $(BUILD_DIR)/test_recurrent_silu_llama_production
F32_GEMM_LLAMA_PRODUCTION_BIN := $(BUILD_DIR)/test_f32_gemm_llama_production
MROPE_TEXT_LLAMA_PRODUCTION_BIN := $(BUILD_DIR)/test_mrope_text_llama_production
Q4Q6_LLAMA_CPP_DIR ?= $(LLAMA_CPP_DIR)
Q4Q6_LLAMA_CPP_BIN_DIR ?= $(Q4Q6_LLAMA_CPP_DIR)/build/bin
Q4K_Q8K_LLAMA_PACKED_PREFILL_OBJ := $(BUILD_DIR)/test_q4k_q8k_llama_prefill.o
Q4K_Q8K_LLAMA_PACKED_DECODE_OBJ := $(BUILD_DIR)/test_q4k_q8k_llama_decode.o
Q4K_Q8K_ISA_AVX2_OBJ := $(BUILD_DIR)/test_q4k_q8k_isa_avx2.o
Q4K_Q8K_ISA_AVXVNNI_OBJ := $(BUILD_DIR)/test_q4k_q8k_isa_avxvnni.o
Q4K_Q8K_ISA_AVX512_OBJ := $(BUILD_DIR)/test_q4k_q8k_isa_avx512.o
Q6K_Q8K_ISA_AVX2_OBJ := $(BUILD_DIR)/test_q6k_q8k_isa_avx2.o
Q6K_Q8K_ISA_AVX512_OBJ := $(BUILD_DIR)/test_q6k_q8k_isa_avx512.o
Q4K_GATEUP_SWIGLU_BIN := $(BUILD_DIR)/bench_q4k_gateup_swiglu
Q4K_GATEUP_SWIGLU_OMP_BIN := $(BUILD_DIR)/bench_q4k_gateup_swiglu_omp_standalone
QWEN3VL_ENCODER_ATTN_BIN := $(BUILD_DIR)/bench_qwen3vl_encoder_attention
Q80_FP32_GEMM_BIN := $(BUILD_DIR)/bench_q8_0_fp32_gemm
V66_SRC_DIR    := version/legacy/v6.6/src
V8_SRC_DIR     := version/v8/src
V8_KERNEL_DISPATCH_POLICY := $(V8_SRC_DIR)/ck_kernel_dispatch_policy_v8.inc

$(THREADPOOL_BIN): $(LIB) tests/test_threadpool_parity.c $(V8_SRC_DIR)/ck_parallel_decode_v8.c $(V8_SRC_DIR)/ck_parallel_prefill_v8.c $(V8_KERNEL_DISPATCH_POLICY)
	@mkdir -p $(BUILD_DIR)
	$(CC) -O3 -march=native -Iinclude -I$(V66_SRC_DIR) -I$(V8_SRC_DIR) \
		tests/test_threadpool_parity.c \
		$(V8_SRC_DIR)/ck_parallel_decode_v8.c \
		$(V8_SRC_DIR)/ck_parallel_prefill_v8.c \
		-L$(BUILD_DIR) -lckernel_engine -lm -lpthread \
		-Wl,-rpath,$(BUILD_DIR) \
		-o $(THREADPOOL_BIN)

test-threadpool-parity: $(THREADPOOL_BIN)
	@echo "Running Thread Pool GEMV parity + speed test (full)..."
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(THREADPOOL_BIN)

test-threadpool-parity-quick: $(THREADPOOL_BIN)
	@echo "Running Thread Pool GEMV parity test (quick)..."
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(THREADPOOL_BIN) --quick

test-threadpool-parity-verbose: $(THREADPOOL_BIN)
	@echo "Running Thread Pool GEMV parity + speed test (verbose)..."
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(THREADPOOL_BIN) --verbose

$(Q4K_Q8K_LLAMA_PACKED_PREFILL_OBJ): $(V8_SRC_DIR)/ck_parallel_prefill_v8.c $(V8_KERNEL_DISPATCH_POLICY)
	@mkdir -p $(BUILD_DIR)
	$(CC) -O3 $(AVX_FLAGS) -Iinclude -I$(V8_SRC_DIR) -c $< -o $@

$(Q4K_Q8K_LLAMA_PACKED_DECODE_OBJ): $(V8_SRC_DIR)/ck_parallel_decode_v8.c
	@mkdir -p $(BUILD_DIR)
	$(CC) -O3 $(AVX_FLAGS) -Iinclude -I$(V8_SRC_DIR) -c $< -o $@

.PHONY: test-q4k-q8k-isa-compile
test-q4k-q8k-isa-compile:
ifeq ($(IS_X86_ARCH),)
	@echo "Q4_K x Q8_K ISA compile matrix: SKIP ($(UNAME_M))"
else
	@mkdir -p $(BUILD_DIR)
	$(CC) -O3 -fPIC -Iinclude -mavx2 -mfma -mf16c -mssse3 \
		-c src/kernels/gemm_kernels_q4k_q8k_vnni.c -o $(Q4K_Q8K_ISA_AVX2_OBJ)
	$(CC) -O3 -fPIC -Iinclude -mavx2 -mfma -mavxvnni -mf16c -mssse3 \
		-c src/kernels/gemm_kernels_q4k_q8k_vnni.c -o $(Q4K_Q8K_ISA_AVXVNNI_OBJ)
	$(CC) -O3 -fPIC -Iinclude -mavx512f -mavx512bw -mavx512dq -mavx512vl \
		-mfma -mavx512vnni -mavx512bf16 -mf16c -mssse3 \
		-c src/kernels/gemm_kernels_q4k_q8k_vnni.c -o $(Q4K_Q8K_ISA_AVX512_OBJ)
	$(CC) -O3 -fPIC -Iinclude -mavx2 -mfma -mf16c -mssse3 \
		-c src/kernels/gemm_kernels_q6k_q8k.c -o $(Q6K_Q8K_ISA_AVX2_OBJ)
	$(CC) -O3 -fPIC -Iinclude -mavx512f -mavx512bw -mavx512dq -mavx512vl \
		-mfma -mavx512vnni -mavx512bf16 -mf16c -mssse3 \
		-c src/kernels/gemm_kernels_q6k_q8k.c -o $(Q6K_Q8K_ISA_AVX512_OBJ)
	@echo "Q4_K/Q6_K x Q8_K ISA compile matrix: PASS (AVX2, AVX-VNNI, AVX-512/VNNI)"
endif

# Switching GGML revisions can change the SONAME even when CKE sources are unchanged.
.PHONY: force-ggml-relink
$(Q4K_Q8K_LLAMA_PACKED_BIN) $(Q6K_Q8K_LLAMA_PRODUCTION_BIN): force-ggml-relink

$(Q4K_Q8K_LLAMA_PACKED_BIN): $(LIB) unittest/test_q4k_q8k_llama_packed.cpp $(Q4K_Q8K_LLAMA_PACKED_PREFILL_OBJ) $(Q4K_Q8K_LLAMA_PACKED_DECODE_OBJ)
	@mkdir -p $(BUILD_DIR)
	$(CXX) -O3 $(AVX_FLAGS) -Iinclude -I$(V8_SRC_DIR) \
		-I$(Q4Q6_LLAMA_CPP_DIR)/ggml/include -I$(Q4Q6_LLAMA_CPP_DIR)/ggml/src \
		unittest/test_q4k_q8k_llama_packed.cpp \
		$(Q4K_Q8K_LLAMA_PACKED_PREFILL_OBJ) \
		$(Q4K_Q8K_LLAMA_PACKED_DECODE_OBJ) \
		-L$(BUILD_DIR) -lckernel_engine \
		-L$(Q4Q6_LLAMA_CPP_BIN_DIR) -lggml-cpu -lggml-base -lggml \
		-lm -lpthread -ldl \
		-Wl,-rpath,$(BUILD_DIR) -Wl,-rpath,$(Q4Q6_LLAMA_CPP_BIN_DIR) \
		-o $(Q4K_Q8K_LLAMA_PACKED_BIN)

$(Q6K_Q8K_LLAMA_PRODUCTION_BIN): $(LIB) unittest/test_q6k_q8k_llama_production.cpp $(Q4K_Q8K_LLAMA_PACKED_PREFILL_OBJ) $(Q4K_Q8K_LLAMA_PACKED_DECODE_OBJ)
	@mkdir -p $(BUILD_DIR)
	$(CXX) -O3 $(AVX_FLAGS) -Iinclude -I$(V8_SRC_DIR) \
		-I$(Q4Q6_LLAMA_CPP_DIR)/ggml/include -I$(Q4Q6_LLAMA_CPP_DIR)/ggml/src \
		unittest/test_q6k_q8k_llama_production.cpp \
		$(Q4K_Q8K_LLAMA_PACKED_PREFILL_OBJ) \
		$(Q4K_Q8K_LLAMA_PACKED_DECODE_OBJ) \
		-L$(BUILD_DIR) -lckernel_engine \
		-L$(Q4Q6_LLAMA_CPP_BIN_DIR) -lggml-cpu -lggml-base -lggml \
		-lm -lpthread -ldl \
		-Wl,-rpath,$(BUILD_DIR) -Wl,-rpath,$(Q4Q6_LLAMA_CPP_BIN_DIR) \
		-o $(Q6K_Q8K_LLAMA_PRODUCTION_BIN)

$(Q5K_Q8K_LLAMA_PRODUCTION_BIN): $(LIB) unittest/test_q5k_q8k_llama_production.cpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) -O3 $(AVX_FLAGS) -Iinclude -I$(V8_SRC_DIR) \
		-I$(Q4Q6_LLAMA_CPP_DIR)/ggml/include -I$(Q4Q6_LLAMA_CPP_DIR)/ggml/src \
		unittest/test_q5k_q8k_llama_production.cpp \
		-L$(BUILD_DIR) -lckernel_engine \
		-L$(Q4Q6_LLAMA_CPP_BIN_DIR) -lggml-cpu -lggml-base -lggml \
		-lm -lpthread -ldl \
		-Wl,-rpath,$(BUILD_DIR) -Wl,-rpath,$(Q4Q6_LLAMA_CPP_BIN_DIR) \
		-o $(Q5K_Q8K_LLAMA_PRODUCTION_BIN)

.PHONY: test-q5k-q8k-llama-production test-q5k-q8k-llama-production-quick
test-q5k-q8k-llama-production: $(Q5K_Q8K_LLAMA_PRODUCTION_BIN)
	@set -e; for threads in $${CK_Q5K_ORACLE_THREADS:-1 16 20 24}; do \
		echo "Q5_K x Q8_K llama.cpp production oracle: threads=$$threads"; \
		CK_NUM_THREADS=$$threads OMP_NUM_THREADS=1 \
			LD_LIBRARY_PATH=$(BUILD_DIR):$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
			$(Q5K_Q8K_LLAMA_PRODUCTION_BIN); \
	done

test-q5k-q8k-llama-production-quick: $(Q5K_Q8K_LLAMA_PRODUCTION_BIN)
	@CK_NUM_THREADS=$${CK_NUM_THREADS:-1} OMP_NUM_THREADS=1 \
		LD_LIBRARY_PATH=$(BUILD_DIR):$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
		$(Q5K_Q8K_LLAMA_PRODUCTION_BIN) --quick

$(Q51_Q81_LLAMA_PRODUCTION_BIN): $(LIB) unittest/test_q51_q81_llama_production.cpp $(DELTANET_PARALLEL_PREFILL_OBJ)
	@mkdir -p $(BUILD_DIR)
	$(CXX) -O3 $(AVX_FLAGS) -Iinclude -I$(V8_SRC_DIR) \
		-I$(Q4Q6_LLAMA_CPP_DIR)/ggml/include -I$(Q4Q6_LLAMA_CPP_DIR)/ggml/src \
		unittest/test_q51_q81_llama_production.cpp \
		$(DELTANET_PARALLEL_PREFILL_OBJ) \
		-L$(BUILD_DIR) -lckernel_engine \
		-L$(Q4Q6_LLAMA_CPP_BIN_DIR) -lggml-cpu -lggml-base -lggml \
		-lm -lpthread -ldl \
		-Wl,-rpath,$(BUILD_DIR) -Wl,-rpath,$(Q4Q6_LLAMA_CPP_BIN_DIR) \
		-o $(Q51_Q81_LLAMA_PRODUCTION_BIN)

# Run independent math contracts even when the first one fails. No later
# success may hide an earlier failure. Keep one build and CPU configuration.
.PHONY: test-precision-isolation
test-precision-isolation:
	@failed=""; for lane in test-q4q6-llama-production-native \
		test-f32-gemm-llama-production test-q51-q81-llama-production-quick; do \
		echo "Checking $$lane"; \
		$(MAKE) --no-print-directory "$$lane" || failed="$$failed $$lane"; \
	done; \
	if [ -n "$$failed" ]; then echo "Failed precision gates:$$failed" >&2; exit 1; fi

.PHONY: test-q51-q81-llama-production test-q51-q81-llama-production-quick
test-q51-q81-llama-production: $(Q51_Q81_LLAMA_PRODUCTION_BIN)
	@set -e; for threads in $${CK_Q51_ORACLE_THREADS:-1 16 20 24}; do \
		echo "Q5_1 x Q8_1 llama.cpp production oracle: threads=$$threads"; \
		CK_NUM_THREADS=$$threads OMP_NUM_THREADS=1 \
			LD_LIBRARY_PATH=$(BUILD_DIR):$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
			$(Q51_Q81_LLAMA_PRODUCTION_BIN); \
	done

test-q51-q81-llama-production-quick: $(Q51_Q81_LLAMA_PRODUCTION_BIN)
	@CK_NUM_THREADS=$${CK_NUM_THREADS:-1} OMP_NUM_THREADS=1 \
		LD_LIBRARY_PATH=$(BUILD_DIR):$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
		$(Q51_Q81_LLAMA_PRODUCTION_BIN)

$(DELTANET_PARALLEL_DECODE_OBJ): $(V8_SRC_DIR)/ck_parallel_decode_v8.c
	@mkdir -p $(BUILD_DIR)
	$(CC) -O3 $(AVX_FLAGS) -Iinclude -I$(V8_SRC_DIR) -c $< -o $@

$(DELTANET_PARALLEL_PREFILL_OBJ): $(V8_SRC_DIR)/ck_parallel_prefill_v8.c $(V8_KERNEL_DISPATCH_POLICY)
	@mkdir -p $(BUILD_DIR)
	$(CC) -O3 $(AVX_FLAGS) -Iinclude -I$(V8_SRC_DIR) -c $< -o $@

$(DELTANET_LLAMA_PRODUCTION_BIN): $(LIB) unittest/test_deltanet_llamacpp_production.cpp $(DELTANET_PARALLEL_DECODE_OBJ) $(DELTANET_PARALLEL_PREFILL_OBJ)
	@mkdir -p $(BUILD_DIR)
	$(CXX) -O3 $(AVX_FLAGS) -Iinclude -I$(V8_SRC_DIR) \
		-I$(Q4Q6_LLAMA_CPP_DIR)/ggml/include -I$(Q4Q6_LLAMA_CPP_DIR)/ggml/src \
		unittest/test_deltanet_llamacpp_production.cpp \
		$(DELTANET_PARALLEL_DECODE_OBJ) \
		$(DELTANET_PARALLEL_PREFILL_OBJ) \
		-L$(BUILD_DIR) -lckernel_engine \
		-L$(Q4Q6_LLAMA_CPP_BIN_DIR) -lggml-cpu -lggml-base -lggml \
		-lm -lpthread -ldl \
		-Wl,-rpath,$(BUILD_DIR) -Wl,-rpath,$(Q4Q6_LLAMA_CPP_BIN_DIR) \
		-o $(DELTANET_LLAMA_PRODUCTION_BIN)

.PHONY: test-deltanet-llamacpp-production
test-deltanet-llamacpp-production: $(DELTANET_LLAMA_PRODUCTION_BIN)
	@set -e; for threads in $${CK_DELTANET_ORACLE_THREADS:-1 16 20 24}; do \
		echo "Gated DeltaNet llama.cpp production oracle: threads=$$threads"; \
		CK_NUM_THREADS=$$threads OMP_NUM_THREADS=1 \
			LD_LIBRARY_PATH=$(BUILD_DIR):$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
			$(DELTANET_LLAMA_PRODUCTION_BIN); \
	done

$(DELTANET_GROUPED_DECODE_BENCH_BIN): $(LIB) benchmarks/bench_deltanet_grouped_decode.c $(DELTANET_PARALLEL_DECODE_OBJ)
	@mkdir -p $(BUILD_DIR)
	$(CC) -O3 $(AVX_FLAGS) -Iinclude -I$(V8_SRC_DIR) \
		benchmarks/bench_deltanet_grouped_decode.c \
		$(DELTANET_PARALLEL_DECODE_OBJ) \
		-L$(BUILD_DIR) -lckernel_engine -lm -lpthread -ldl \
		-Wl,-rpath,$(BUILD_DIR) \
		-o $(DELTANET_GROUPED_DECODE_BENCH_BIN)

.PHONY: bench-deltanet-grouped-decode
bench-deltanet-grouped-decode: $(DELTANET_GROUPED_DECODE_BENCH_BIN)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH \
		$(DELTANET_GROUPED_DECODE_BENCH_BIN)

$(SSM_CONV_LLAMA_PRODUCTION_BIN): $(LIB) unittest/test_ssm_conv_llama_production.cpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) -O3 $(AVX_FLAGS) -Iinclude -I$(V8_SRC_DIR) \
		-I$(Q4Q6_LLAMA_CPP_DIR)/ggml/include -I$(Q4Q6_LLAMA_CPP_DIR)/ggml/src \
		unittest/test_ssm_conv_llama_production.cpp \
		-L$(BUILD_DIR) -lckernel_engine \
		-L$(Q4Q6_LLAMA_CPP_BIN_DIR) -lggml-cpu -lggml-base -lggml \
		-lm -lpthread -ldl \
		-Wl,-rpath,$(BUILD_DIR) -Wl,-rpath,$(Q4Q6_LLAMA_CPP_BIN_DIR) \
		-o $(SSM_CONV_LLAMA_PRODUCTION_BIN)

.PHONY: test-ssm-conv-llama-production
test-ssm-conv-llama-production: $(SSM_CONV_LLAMA_PRODUCTION_BIN)
	@set -e; for threads in $${CK_SSM_CONV_ORACLE_THREADS:-1 16 20 24}; do \
		echo "SSM convolution llama.cpp production oracle: threads=$$threads"; \
		CK_NUM_THREADS=$$threads OMP_NUM_THREADS=1 \
			LD_LIBRARY_PATH=$(BUILD_DIR):$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
			$(SSM_CONV_LLAMA_PRODUCTION_BIN); \
	done

$(RECURRENT_SILU_LLAMA_PRODUCTION_BIN): $(LIB) unittest/test_recurrent_silu_llama_production.cpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) -O3 $(AVX_FLAGS) -Iinclude -I$(V8_SRC_DIR) \
		unittest/test_recurrent_silu_llama_production.cpp \
		-L$(BUILD_DIR) -lckernel_engine \
		-L$(Q4Q6_LLAMA_CPP_BIN_DIR) -lggml-cpu -lggml-base -lggml \
		-lm -lpthread -ldl \
		-Wl,-rpath,$(BUILD_DIR) -Wl,-rpath,$(Q4Q6_LLAMA_CPP_BIN_DIR) \
		-o $(RECURRENT_SILU_LLAMA_PRODUCTION_BIN)

.PHONY: test-recurrent-silu-llama-production
test-recurrent-silu-llama-production: $(RECURRENT_SILU_LLAMA_PRODUCTION_BIN)
	@set -e; for threads in $${CK_RECURRENT_SILU_ORACLE_THREADS:-1 16 20 24}; do \
		echo "Recurrent SiLU llama.cpp production oracle: threads=$$threads"; \
		CK_NUM_THREADS=$$threads OMP_NUM_THREADS=1 \
			LD_LIBRARY_PATH=$(BUILD_DIR):$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
			$(RECURRENT_SILU_LLAMA_PRODUCTION_BIN); \
	done

$(F32_GEMM_LLAMA_PRODUCTION_BIN): $(LIB) unittest/test_f32_gemm_llama_production.cpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) -O3 $(AVX_FLAGS) -Iinclude -I$(V8_SRC_DIR) \
		-I$(Q4Q6_LLAMA_CPP_DIR)/ggml/include -I$(Q4Q6_LLAMA_CPP_DIR)/ggml/src \
		unittest/test_f32_gemm_llama_production.cpp \
		-L$(BUILD_DIR) -lckernel_engine \
		-L$(Q4Q6_LLAMA_CPP_BIN_DIR) -lggml-cpu -lggml-base -lggml \
		-lm -lpthread -ldl \
		-Wl,-rpath,$(BUILD_DIR) -Wl,-rpath,$(Q4Q6_LLAMA_CPP_BIN_DIR) \
		-o $(F32_GEMM_LLAMA_PRODUCTION_BIN)

.PHONY: test-f32-gemm-llama-production
test-f32-gemm-llama-production: $(F32_GEMM_LLAMA_PRODUCTION_BIN)
	@set -e; for threads in $${CK_F32_GEMM_ORACLE_THREADS:-1 16 20 24}; do \
		echo "FP32 GEMM llama.cpp production oracle: threads=$$threads"; \
		CK_NUM_THREADS=$$threads OMP_NUM_THREADS=$$threads \
			LD_LIBRARY_PATH=$(BUILD_DIR):$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
			$(F32_GEMM_LLAMA_PRODUCTION_BIN); \
	done

$(RMSNORM_LLAMA_PRODUCTION_BIN): $(LIB) unittest/test_rmsnorm_llama_production.cpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) -O3 $(AVX_FLAGS) -Iinclude -I$(V8_SRC_DIR) \
		-I$(Q4Q6_LLAMA_CPP_DIR)/ggml/include -I$(Q4Q6_LLAMA_CPP_DIR)/ggml/src \
		unittest/test_rmsnorm_llama_production.cpp \
		-L$(BUILD_DIR) -lckernel_engine \
		-L$(Q4Q6_LLAMA_CPP_BIN_DIR) -lggml-cpu -lggml-base -lggml \
		-lm -lpthread -ldl \
		-Wl,-rpath,$(BUILD_DIR) -Wl,-rpath,$(Q4Q6_LLAMA_CPP_BIN_DIR) \
		-o $(RMSNORM_LLAMA_PRODUCTION_BIN)

$(RECURRENT_QK_L2_LLAMA_PRODUCTION_BIN): $(LIB) unittest/test_recurrent_qk_l2_norm_llama_production.cpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) -O3 $(AVX_FLAGS) -Iinclude -I$(V8_SRC_DIR) \
		-I$(Q4Q6_LLAMA_CPP_DIR)/ggml/include -I$(Q4Q6_LLAMA_CPP_DIR)/ggml/src \
		unittest/test_recurrent_qk_l2_norm_llama_production.cpp \
		-L$(BUILD_DIR) -lckernel_engine \
		-L$(Q4Q6_LLAMA_CPP_BIN_DIR) -lggml-cpu -lggml-base -lggml \
		-lm -lpthread -ldl \
		-Wl,-rpath,$(BUILD_DIR) -Wl,-rpath,$(Q4Q6_LLAMA_CPP_BIN_DIR) \
		-o $(RECURRENT_QK_L2_LLAMA_PRODUCTION_BIN)

.PHONY: test-mrope-text-llama-production
test-mrope-text-llama-production: $(MROPE_TEXT_LLAMA_PRODUCTION_BIN)
	@echo "Running text M-RoPE against llama.cpp production graph..."
	@set -e; for threads in $${CK_MROPE_ORACLE_THREADS:-1 20}; do \
		echo "Text M-RoPE llama.cpp production oracle: threads=$$threads"; \
		CK_NUM_THREADS=$$threads OMP_NUM_THREADS=1 \
			LD_LIBRARY_PATH=$(BUILD_DIR):$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
			$(MROPE_TEXT_LLAMA_PRODUCTION_BIN); \
	done

$(MROPE_TEXT_LLAMA_PRODUCTION_BIN): $(LIB) unittest/test_mrope_text_llama_production.cpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) -O3 $(AVX_FLAGS) -Iinclude -I$(V8_SRC_DIR) \
		-I$(Q4Q6_LLAMA_CPP_DIR)/ggml/include -I$(Q4Q6_LLAMA_CPP_DIR)/ggml/src \
		unittest/test_mrope_text_llama_production.cpp \
		-L$(BUILD_DIR) -lckernel_engine \
		-L$(Q4Q6_LLAMA_CPP_BIN_DIR) -lggml-cpu -lggml-base -lggml \
		-lm -lpthread -ldl \
		-Wl,-rpath,$(BUILD_DIR) -Wl,-rpath,$(Q4Q6_LLAMA_CPP_BIN_DIR) \
		-o $(MROPE_TEXT_LLAMA_PRODUCTION_BIN)

.PHONY: test-rmsnorm-llama-production
.PHONY: test-geglu-ggml-native
test-geglu-ggml-native: $(LIB)
	$(CXX) -O2 -I$(Q4Q6_LLAMA_CPP_DIR)/ggml/include unittest/test_geglu_ggml_native.cpp \
		-Lbuild -lckernel_engine -L$(Q4Q6_LLAMA_CPP_BIN_DIR) -lggml-cpu -lggml-base -lggml \
		-lm -lpthread -ldl -Wl,-rpath,$(CURDIR)/build \
		-Wl,-rpath,$(abspath $(Q4Q6_LLAMA_CPP_BIN_DIR)) -o build/test_geglu_ggml_native
	./build/test_geglu_ggml_native

test-rmsnorm-llama-production: $(RMSNORM_LLAMA_PRODUCTION_BIN)
	@echo "Running RMSNorm against llama.cpp fused production graph..."
	@set -e; for threads in $${CK_RMSNORM_ORACLE_THREADS:-1 16 20 24}; do \
		echo "RMSNorm llama.cpp production oracle: threads=$$threads"; \
		CK_NUM_THREADS=$$threads OMP_NUM_THREADS=1 \
			LD_LIBRARY_PATH=$(BUILD_DIR):$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
			$(RMSNORM_LLAMA_PRODUCTION_BIN); \
	done

.PHONY: test-recurrent-qk-l2-llama-production
test-recurrent-qk-l2-llama-production: $(RECURRENT_QK_L2_LLAMA_PRODUCTION_BIN)
	@echo "Running recurrent Q/K L2 normalization against llama.cpp production graph..."
	@set -e; for threads in $${CK_RECURRENT_QK_L2_ORACLE_THREADS:-1 16 20 24}; do \
		echo "Recurrent Q/K L2 llama.cpp production oracle: threads=$$threads"; \
		CK_NUM_THREADS=$$threads OMP_NUM_THREADS=1 \
			LD_LIBRARY_PATH=$(BUILD_DIR):$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
			$(RECURRENT_QK_L2_LLAMA_PRODUCTION_BIN); \
	done

.PHONY: test-q4k-q8k-llama-packed
test-q4k-q8k-llama-packed: $(Q4K_Q8K_LLAMA_PACKED_BIN)
	@echo "Running Q4_K x Q8_K production dispatcher against llama.cpp..."
	CK_NUM_THREADS=1 \
		LD_LIBRARY_PATH=$(BUILD_DIR):$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
		$(Q4K_Q8K_LLAMA_PACKED_BIN)
	CK_NUM_THREADS=4 \
		LD_LIBRARY_PATH=$(BUILD_DIR):$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
		$(Q4K_Q8K_LLAMA_PACKED_BIN)

.PHONY: test-q4k-q8k-llama-packed-quick
test-q4k-q8k-llama-packed-quick: $(Q4K_Q8K_LLAMA_PACKED_BIN)
	@echo "Running bounded Q4_K x Q8_K production parity against llama.cpp..."
	CK_NUM_THREADS=4 \
		LD_LIBRARY_PATH=$(BUILD_DIR):$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
		$(Q4K_Q8K_LLAMA_PACKED_BIN) --quick

.PHONY: profile-q4k-prefill
profile-q4k-prefill: $(Q4K_Q8K_LLAMA_PACKED_BIN)
	@LD_LIBRARY_PATH=$(BUILD_DIR):$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
		scripts/profile_q4k_prefill.sh "$<" "$(BUILD_DIR)/q4k-profile"

.PHONY: test-q4k-prefill-sweep
test-q4k-prefill-sweep: $(Q4K_Q8K_LLAMA_PACKED_BIN)
	@LD_LIBRARY_PATH=$(BUILD_DIR):$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
		$(PYTHON) scripts/check_q4k_prefill.py "$<" "$(Q4Q6_LLAMA_CPP_DIR)" "$(BUILD_DIR)/q4k-prefill.json"

.PHONY: test-q4k-q8k-llama-performance
test-q4k-q8k-llama-performance: $(Q4K_Q8K_LLAMA_PACKED_BIN)
	@echo "Running same-host production-shape Q4_K x Q8_K performance gate against llama.cpp..."
	CK_NUM_THREADS=$${CK_Q4K_PERF_DEFAULT_THREADS:-$${CK_Q4K_PERF_THREADS:-4}} \
		CK_THREADPOOL_CAPACITY=$${CK_Q4K_PERF_CAPACITY_THREADS:-$${CK_Q4K_PERF_DEFAULT_THREADS:-$${CK_Q4K_PERF_THREADS:-4}}} \
		CK_Q4K_LLAMA_THREADS=$${CK_Q4K_PERF_THREADS:-4} OMP_NUM_THREADS=1 \
		CK_Q4K_PERF_M=$${CK_Q4K_PERF_M:-1028} \
		CK_Q4K_PERF_N=$${CK_Q4K_PERF_N:-4096} \
		CK_Q4K_PERF_K=$${CK_Q4K_PERF_K:-4096} \
		CK_Q4K_PERF_REPEATS=$${CK_Q4K_PERF_REPEATS:-3} \
		CK_Q4K_LLAMA_MAX_RATIO=$${CK_Q4K_LLAMA_MAX_RATIO:-2.5} \
		LD_LIBRARY_PATH=$(BUILD_DIR):$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
		$(Q4K_Q8K_LLAMA_PACKED_BIN) --perf

.PHONY: test-q6k-q8k-llama-production test-q6k-q8k-llama-production-quick test-q6k-q8k-prepared-exact
test-q6k-q8k-llama-production: $(Q6K_Q8K_LLAMA_PRODUCTION_BIN)
	@echo "Running Q6_K x Q8_K native production parity against llama.cpp..."
	@set -e; for threads in $${CK_Q6K_ORACLE_THREADS:-1 16 20 24}; do \
		echo "Q6_K x Q8_K thread count: $$threads"; \
		CK_NUM_THREADS=$$threads OMP_NUM_THREADS=1 \
			LD_LIBRARY_PATH=$(BUILD_DIR):$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
			$(Q6K_Q8K_LLAMA_PRODUCTION_BIN); \
	done

test-q6k-q8k-llama-production-quick: $(Q6K_Q8K_LLAMA_PRODUCTION_BIN)
	@echo "Running bounded Q6_K x Q8_K production parity against llama.cpp..."
	CK_NUM_THREADS=$${CK_NUM_THREADS:-4} OMP_NUM_THREADS=1 \
		LD_LIBRARY_PATH=$(BUILD_DIR):$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
		$(Q6K_Q8K_LLAMA_PRODUCTION_BIN) --quick

test-q6k-q8k-prepared-exact: $(Q6K_Q8K_LLAMA_PRODUCTION_BIN)
	@echo "Running Q6_K prepared-provider exactness against the established CKE path..."
	CK_NUM_THREADS=$${CK_NUM_THREADS:-4} OMP_NUM_THREADS=1 \
		LD_LIBRARY_PATH=$(BUILD_DIR):$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
		$(Q6K_Q8K_LLAMA_PRODUCTION_BIN) --prepared-only

.PHONY: test-q4q6-llama-production-native test-q4q6-llama-production-native-avx512 test-q4q6-llama-production-forced-avx2
test-q4q6-llama-production-native: $(Q4K_Q8K_LLAMA_PACKED_BIN) $(Q6K_Q8K_LLAMA_PRODUCTION_BIN)
	@set -e; for threads in $${CK_QUANT_ORACLE_THREADS:-1 16 20 24}; do \
		echo "Native Q4/Q6 llama.cpp production oracle: threads=$$threads"; \
		CK_NUM_THREADS=$$threads OMP_NUM_THREADS=1 \
			LD_LIBRARY_PATH=$(BUILD_DIR):$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
			$(Q4K_Q8K_LLAMA_PACKED_BIN) --quick; \
		CK_NUM_THREADS=$$threads OMP_NUM_THREADS=1 \
			LD_LIBRARY_PATH=$(BUILD_DIR):$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
			$(Q6K_Q8K_LLAMA_PRODUCTION_BIN) --quick; \
	done

# The explicit requirement prevents an AVX2-only ggml build from being
# reported as native Xeon AVX-512 evidence.
test-q4q6-llama-production-native-avx512:
	@CK_REQUIRE_LLAMA_AVX512=1 $(MAKE) --no-print-directory \
		Q4Q6_LLAMA_CPP_DIR="$(Q4Q6_LLAMA_CPP_DIR)" \
		Q4Q6_LLAMA_CPP_BIN_DIR="$(Q4Q6_LLAMA_CPP_BIN_DIR)" \
		CK_QUANT_ORACLE_THREADS="$${CK_QUANT_ORACLE_THREADS:-1 16 20 24}" \
		test-q4q6-llama-production-native

test-q4q6-llama-production-forced-avx2:
	@$(MAKE) --no-print-directory \
		BUILD_DIR=build_quant_avx2 \
		AVX_FLAGS="-xAVX2 -mfma -mf16c -mssse3" \
		build_quant_avx2/test_q4k_q8k_llama_packed \
		build_quant_avx2/test_q6k_q8k_llama_production
	@set -e; for threads in $${CK_QUANT_ORACLE_THREADS:-1 16 20 24}; do \
		echo "Forced AVX2 Q4/Q6 llama.cpp production oracle: threads=$$threads"; \
		CK_NUM_THREADS=$$threads OMP_NUM_THREADS=1 \
			LD_LIBRARY_PATH=build_quant_avx2:$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
			build_quant_avx2/test_q4k_q8k_llama_packed --quick; \
		CK_NUM_THREADS=$$threads OMP_NUM_THREADS=1 \
			LD_LIBRARY_PATH=build_quant_avx2:$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
			build_quant_avx2/test_q6k_q8k_llama_production --quick; \
	done

$(Q4K_DISPATCH_MATRIX_BIN): $(LIB) benchmarks/bench_q4k_dispatch_matrix.c $(V8_SRC_DIR)/ck_parallel_decode_v8.c $(V8_SRC_DIR)/ck_parallel_prefill_v8.c $(V8_KERNEL_DISPATCH_POLICY)
	@mkdir -p $(BUILD_DIR)
	$(CC) -O3 -march=native -Iinclude -I$(V8_SRC_DIR) \
		benchmarks/bench_q4k_dispatch_matrix.c \
		$(V8_SRC_DIR)/ck_parallel_decode_v8.c \
		$(V8_SRC_DIR)/ck_parallel_prefill_v8.c \
		-L$(BUILD_DIR) -lckernel_engine -lm -lpthread -ldl \
		-Wl,-rpath,$(BUILD_DIR) \
		-o $(Q4K_DISPATCH_MATRIX_BIN)

bench-q4k-dispatch-matrix: $(Q4K_DISPATCH_MATRIX_BIN)
	@echo "Running Q4_K dispatch matrix benchmark..."
	LD_LIBRARY_PATH=$(BUILD_DIR):llama.cpp:$$LD_LIBRARY_PATH $(Q4K_DISPATCH_MATRIX_BIN)

bench-q4k-dispatch-matrix-quick: $(Q4K_DISPATCH_MATRIX_BIN)
	@echo "Running Q4_K dispatch matrix benchmark (quick)..."
	LD_LIBRARY_PATH=$(BUILD_DIR):llama.cpp:$$LD_LIBRARY_PATH $(Q4K_DISPATCH_MATRIX_BIN) --quick

$(Q4Q6_PIPELINE_BENCH_BIN): $(LIB_PARITY) benchmarks/bench_q4q6_pipeline.c
	@mkdir -p $(BUILD_DIR)
	$(CC) -O3 -std=c11 $(AVX_FLAGS) -Iinclude \
		benchmarks/bench_q4q6_pipeline.c \
		-L$(BUILD_DIR) -lck_parity -lm -lpthread -ldl \
		-Wl,-rpath,$(BUILD_DIR) -o $@

.PHONY: bench-q4q6-pipeline bench-q4q6-pipeline-quick
bench-q4q6-pipeline: $(Q4Q6_PIPELINE_BENCH_BIN)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(Q4Q6_PIPELINE_BENCH_BIN)

bench-q4q6-pipeline-quick: $(Q4Q6_PIPELINE_BENCH_BIN)
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(Q4Q6_PIPELINE_BENCH_BIN) \
		--leaf-iters 1000 --jobs 512 --pool-iters 1

$(Q4K_EXACT_PREFILL_BIN): $(LIB) benchmarks/bench_q4k_exact_prefill.c
	@mkdir -p $(BUILD_DIR)
	$(CC) -O3 -g -fno-omit-frame-pointer -march=native -Iinclude \
		benchmarks/bench_q4k_exact_prefill.c \
		-L$(BUILD_DIR) -lckernel_engine -lm -lpthread \
		-Wl,-rpath,$(BUILD_DIR) \
		-o $(Q4K_EXACT_PREFILL_BIN)

bench-q4k-exact-prefill: $(Q4K_EXACT_PREFILL_BIN)
	CK_NUM_THREADS=$${CK_NUM_THREADS:-20} OMP_NUM_THREADS=1 \
		LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH \
		$(Q4K_EXACT_PREFILL_BIN)

.PHONY: test-q4k-exact-prefill-4m
test-q4k-exact-prefill-4m: $(Q4K_EXACT_PREFILL_BIN)
	@set -e; \
	for threads in 1 4; do \
		for shape in "3 64 512" "4 64 512" "5 70 512" "9 512 1024" "32 512 1024"; do \
			set -- $$shape; \
			CK_NUM_THREADS=4 OMP_NUM_THREADS=1 \
			LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH \
			$(Q4K_EXACT_PREFILL_BIN) --provider 4m \
				--m $$1 --n $$2 --k $$3 --threads $$threads \
				--warmup 1 --iterations 1; \
		done; \
	done

.PHONY: test-q4k-exact-prefill-8m
test-q4k-exact-prefill-8m: $(Q4K_EXACT_PREFILL_BIN)
	@set -e; \
	for threads in 1 4; do \
		for shape in "3 64 512" "4 64 512" "5 70 512" "8 64 512" "9 512 1024" "17 512 1024" "32 512 1024"; do \
			set -- $$shape; \
			CK_NUM_THREADS=4 OMP_NUM_THREADS=1 \
			LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH \
			$(Q4K_EXACT_PREFILL_BIN) --provider 8m \
				--m $$1 --n $$2 --k $$3 --threads $$threads \
				--warmup 1 --iterations 1; \
		done; \
	done

.PHONY: test-q4k-exact-prefill-vnni-x8
test-q4k-exact-prefill-vnni-x8: $(Q4K_EXACT_PREFILL_BIN)
	@if grep -qw avx_vnni /proc/cpuinfo 2>/dev/null; then \
		set -e; \
		for threads in 1 4; do \
			for shape in "3 64 512" "4 64 512" "5 70 512" "17 513 1024" "32 512 1024"; do \
				set -- $$shape; \
				CK_NUM_THREADS=4 OMP_NUM_THREADS=1 \
				LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH \
				$(Q4K_EXACT_PREFILL_BIN) --provider 4m-vnni-x8 \
					--m $$1 --n $$2 --k $$3 --threads $$threads \
					--warmup 1 --iterations 1; \
			done; \
		done; \
	else \
		echo "Q4_K VNNI x8 exact provider: SKIP (AVX-VNNI unavailable)"; \
	fi

$(Q4K_GATEUP_SWIGLU_BIN): $(LIB) benchmarks/bench_q4k_gateup_swiglu.c
	@mkdir -p $(BUILD_DIR)
	$(CC) -O3 -march=native -Iinclude -I$(V8_SRC_DIR) \
		benchmarks/bench_q4k_gateup_swiglu.c \
		-L$(BUILD_DIR) -lckernel_engine -lm -lpthread \
		-Wl,-rpath,$(BUILD_DIR) \
		-o $(Q4K_GATEUP_SWIGLU_BIN)

bench-q4k-gateup-swiglu: $(Q4K_GATEUP_SWIGLU_BIN)
	@echo "Running Q4_K gate_up+SwiGLU fused benchmark..."
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(Q4K_GATEUP_SWIGLU_BIN)

bench-q4k-gateup-swiglu-x16-chunk4-quick: $(Q4K_GATEUP_SWIGLU_BIN)
	@echo "Running Q4_K gate_up+SwiGLU x16 chunk4 benchmark (quick)..."
	CK_Q4K_X16_CHUNK4=1 CK_NUM_THREADS=$${CK_NUM_THREADS:-4} \
		LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(Q4K_GATEUP_SWIGLU_BIN) \
		--M 16 --D 512 --K 1024 --tile-m 8 --warmup 1 --iters 2 --mode x16

$(Q4K_GATEUP_SWIGLU_OMP_BIN): $(LIB) research/q4k_gateup_swiglu/bench_q4k_gateup_swiglu_omp_standalone.c
	@mkdir -p $(BUILD_DIR)
	$(CC) -O3 -march=native -fopenmp -Iinclude -I$(V8_SRC_DIR) \
		research/q4k_gateup_swiglu/bench_q4k_gateup_swiglu_omp_standalone.c \
		-L$(BUILD_DIR) -lckernel_engine -lm -lpthread \
		-Wl,-rpath,$(BUILD_DIR) \
		-o $(Q4K_GATEUP_SWIGLU_OMP_BIN)

bench-q4k-gateup-swiglu-omp: $(Q4K_GATEUP_SWIGLU_OMP_BIN)
	@echo "Running standalone OpenMP Q4_K gate_up+SwiGLU benchmark..."
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(Q4K_GATEUP_SWIGLU_OMP_BIN)

$(QWEN3VL_ENCODER_ATTN_BIN): $(LIB) benchmarks/bench_qwen3vl_encoder_attention.c
	@mkdir -p $(BUILD_DIR)
	$(CC) -O3 -march=native $(AVX_FLAGS) $(SSSE3_FLAGS) -Iinclude -I$(V8_SRC_DIR) \
		benchmarks/bench_qwen3vl_encoder_attention.c \
		-L$(BUILD_DIR) -lckernel_engine -lm -lpthread \
		-Wl,-rpath,$(BUILD_DIR) \
		-o $(QWEN3VL_ENCODER_ATTN_BIN)

bench-qwen3vl-encoder-attention: $(QWEN3VL_ENCODER_ATTN_BIN)
	@echo "Running Qwen3-VL encoder full-attention benchmark..."
	CK_NUM_THREADS=$${CK_NUM_THREADS:-20} \
		LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH \
		$(QWEN3VL_ENCODER_ATTN_BIN) --threads $${CK_NUM_THREADS:-20} --iters $${CK_ATTN_ITERS:-3} --warmup $${CK_ATTN_WARMUP:-1} --tokens $${CK_ATTN_TOKENS:-4032}

$(Q80_FP32_GEMM_BIN): $(LIB) benchmarks/bench_q8_0_fp32_gemm.c
	@mkdir -p $(BUILD_DIR)
	$(CC) -O3 -march=native -Iinclude -I$(V8_SRC_DIR) \
		benchmarks/bench_q8_0_fp32_gemm.c \
		-L$(BUILD_DIR) -lckernel_engine -lm -lpthread \
		-Wl,-rpath,$(BUILD_DIR) \
		-o $(Q80_FP32_GEMM_BIN)

.PHONY: performance-ledger
performance-ledger:
	@$(PYTHON) version/v8/scripts/performance_ledger_v8.py

.PHONY: performance-planner-discovery performance-planner-discover
performance-planner-discovery performance-planner-discover:
	@$(PYTHON) version/v8/scripts/discover_performance_planner_v8.py

# Offline single-core oracle. Preserve the JSONL even on a numerical difference.
.PHONY: performance-plan-gemv
performance-plan-gemv: $(BUILD_DIR)/libckernel_engine.so
	$(CXX) -O3 -std=c++17 -I$(Q4Q6_LLAMA_CPP_DIR)/ggml/include -I$(Q4Q6_LLAMA_CPP_DIR)/ggml/src \
		benchmarks/bench_matched_gemv.cpp -L$(Q4Q6_LLAMA_CPP_BIN_DIR) -lggml-cpu -lggml-base -ldl \
		-o $(BUILD_DIR)/bench_matched_gemv
	@sha256sum $(BUILD_DIR)/libckernel_engine.so $(Q4Q6_LLAMA_CPP_BIN_DIR)/libggml-cpu.so $(Q4Q6_LLAMA_CPP_BIN_DIR)/libggml-base.so >$(BUILD_DIR)/gemv.sha256
	@LD_LIBRARY_PATH=$(Q4Q6_LLAMA_CPP_BIN_DIR):$$LD_LIBRARY_PATH \
		$(BUILD_DIR)/bench_matched_gemv $(BUILD_DIR)/libckernel_engine.so >$(BUILD_DIR)/gemv.jsonl; \
		status=$$?; echo "Matched GEMV results in $(BUILD_DIR)/gemv.jsonl"; exit $$status

# Advisory benchmark only. Build a private trace-enabled copy of the dispatcher.
.PHONY: performance-plan-q4 gate-quantized-projections performance-plan-q4-segments
.PHONY: performance-plan-q6-slab
performance-plan-q6-slab: $(BUILD_DIR)/libckernel_engine.so
	@$(PYTHON) benchmarks/plan_q6_slab.py $(PLAN_ARGS)

.PHONY: performance-plan-precision
performance-plan-precision:
	@$(PYTHON) benchmarks/plan_precision_sensitivity.py $(PLAN_ARGS)

.PHONY: performance-plan-vision-tiles
performance-plan-vision-tiles: $(BUILD_DIR)/libckernel_engine.so
	@$(PYTHON) benchmarks/plan_vision_tiles.py $(PLAN_ARGS)

performance-plan-q4-segments: $(BUILD_DIR)/libckernel_engine.so
	@$(PYTHON) benchmarks/plan_q4_segments.py $(PLAN_ARGS)

performance-plan-q4: $(BUILD_DIR)/libckernel_engine.so
	@$(PYTHON) benchmarks/plan_q4_prefill.py $(PLAN_ARGS)

gate-quantized-projections: $(BUILD_DIR)/libckernel_engine.so
	@OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CK_NUM_THREADS=1 $(PYTHON) benchmarks/gate_quantized_projections.py $(PLAN_ARGS)

.PHONY: performance-plan-q6 performance-plan-placement performance-plan-probe
performance-plan-probe: $(BUILD_DIR)/libckernel_engine.so
	$(CC) -O3 -march=native -fPIC -shared -DCK_Q6_BENCH_TRACE \
		-Iinclude -Iversion/v8/src version/v8/src/ck_parallel_prefill_v8.c benchmarks/q6_bandwidth_probe.c \
		-L$(BUILD_DIR) -lckernel_engine -lpthread -lm -Wl,-rpath,'$$ORIGIN' \
		-o $(BUILD_DIR)/q6_plan_dispatch.so

.PHONY: performance-plan-mixed
$(BUILD_DIR)/mixed_plan_dispatch.so: version/v8/src/ck_parallel_prefill_v8.c $(BUILD_DIR)/libckernel_engine.so
	$(CC) -O3 -march=native -fPIC -shared -DCK_MIXED_PREFILL_PROBE \
		-Iinclude -Iversion/v8/src $< -L$(BUILD_DIR) -lckernel_engine -lpthread -lm \
		-Wl,-rpath,'$$ORIGIN' -o $@

performance-plan-mixed: $(BUILD_DIR)/mixed_plan_dispatch.so
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $(PYTHON) benchmarks/plan_mixed_prefill.py --lib $< --out $(BUILD_DIR)/mixed_prefill.json $(PLAN_ARGS)

.PHONY: performance-plan-lowbit
performance-plan-lowbit: $(BUILD_DIR)/libckernel_engine.so
	@OPENBLAS_NUM_THREADS=1 $(PYTHON) benchmarks/plan_lowbit_prefill.py $(PLAN_ARGS)

performance-plan-placement: performance-plan-probe
	$(PYTHON) benchmarks/plan_cpu_placement.py --out $(BUILD_DIR)/cpu_placement.json $(PLAN_ARGS)

performance-plan-q6: performance-plan-probe
	$(PYTHON) benchmarks/plan_q6_prefill.py --out $(BUILD_DIR)/q6_performance_plan.json $(PLAN_ARGS)

bench-q8-0-fp32-gemm: $(Q80_FP32_GEMM_BIN)
	@echo "Running fp32 x Q8_0 GEMM benchmark..."
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(Q80_FP32_GEMM_BIN)

bench-q8-0-fp32-gemm-quick: $(Q80_FP32_GEMM_BIN)
	@echo "Running fp32 x Q8_0 GEMM benchmark (quick)..."
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(Q80_FP32_GEMM_BIN) --M 128 --N 1024 --K 1024 --iters 2 --warmup 1

# Representative Gemma4-sized Q6_K x Q8_K prefill dispatch benchmark.
# This is benchmark/dispatch coverage, not a correctness gate for every PR.
# It compares token-row splitting against the wide-shape 2D tile scheduler on
# M=1024, N=2560, K=10240 unless overridden by CLI args.
test-q6k-prefill-tile-bench: $(LIB)
	@echo "Running Q6_K x Q8_K prefill tile benchmark (Gemma4-sized)..."
	CK_Q6K_Q8K_SIMD=1 CK_NUM_THREADS=$${CK_NUM_THREADS:-24} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/bench_q6k_prefill_tile.py --iters 4 --warmup 1 --threads $${CK_NUM_THREADS:-24}

test-q6k-prefill-tile-bench-quick: $(LIB)
	@echo "Running Q6_K x Q8_K prefill tile benchmark (quick)..."
	CK_Q6K_Q8K_SIMD=1 CK_NUM_THREADS=$${CK_NUM_THREADS:-12} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/bench_q6k_prefill_tile.py --iters 2 --warmup 1 --threads $${CK_NUM_THREADS:-12}

test-q6k-prefill-routing-exact: $(LIB)
	@echo "Running Q6_K x Q8_K wide-route exactness gate..."
	CK_NUM_THREADS=$${CK_NUM_THREADS:-12} OMP_NUM_THREADS=1 \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/bench_q6k_prefill_tile.py \
		--mode default --m 128 --n 2048 --k 8192 --threads $${CK_NUM_THREADS:-12} \
		--warmup 0 --iters 1 --verify-row-exact --engine-lib $(LIB)

.PHONY: test-qwen36-q6k-m4-performance
test-qwen36-q6k-m4-performance: $(LIB)
	@echo "Running Qwen3.6 Q6_K MLP-down M4 exactness + performance gate..."
	@CK_NUM_THREADS=$${CK_NUM_THREADS:-24} OMP_NUM_THREADS=1 \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/bench_q6k_prefill_tile.py \
			--mode compare-m4 \
			--m $${CK_QWEN36_Q6_M:-23} \
			--n $${CK_QWEN36_Q6_N:-5120} \
			--k $${CK_QWEN36_Q6_K:-17408} \
			--tile-m 8 --tile-n 128 \
			--threads $${CK_NUM_THREADS:-24} \
			--warmup $${CK_QWEN36_Q6_WARMUP:-1} \
			--iters $${CK_QWEN36_Q6_ITERS:-3} \
			--min-m4-speedup $${CK_QWEN36_Q6_MIN_SPEEDUP:-1.05}
	@echo "Running Qwen3.6 Q6_K recurrent-QKV M4 exactness + performance gate..."
	@CK_NUM_THREADS=$${CK_NUM_THREADS:-24} OMP_NUM_THREADS=1 \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/bench_q6k_prefill_tile.py \
			--mode compare-m4 \
			--m $${CK_QWEN36_Q6_RECURRENT_M:-23} \
			--n $${CK_QWEN36_Q6_RECURRENT_N:-10240} \
			--k $${CK_QWEN36_Q6_RECURRENT_K:-5120} \
			--tile-m 8 --tile-n 64 \
			--threads $${CK_NUM_THREADS:-24} \
			--warmup $${CK_QWEN36_Q6_WARMUP:-1} \
			--iters $${CK_QWEN36_Q6_ITERS:-3} \
			--min-m4-speedup $${CK_QWEN36_Q6_RECURRENT_MIN_SPEEDUP:-1.10}

.PHONY: test-q6k-prepared-performance
test-q6k-prepared-performance: $(LIB)
	@echo "Running prepared Q6_K performance gate at the Nanbeige MLP-down shape..."
	@CK_NUM_THREADS=$${CK_NUM_THREADS:-20} OMP_NUM_THREADS=1 \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/bench_q6k_prefill_tile.py \
			--mode compare-prepared --m 128 --n 2560 --k 10496 \
			--threads $${CK_NUM_THREADS:-20} --warmup 1 --iters 4 \
			--min-prepared-speedup $${CK_Q6K_PREPARED_MIN_SPEEDUP:-1.15}

test-q6k-prefill-dispatch-sweep: $(LIB)
	@echo "Running Q6_K x Q8_K prefill dispatch sweep..."
	CK_Q6K_Q8K_SIMD=1 CK_NUM_THREADS=$${CK_NUM_THREADS:-12} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/sweep_q6k_prefill_dispatch.py \
		--threads $${CK_NUM_THREADS:-12} --engine-lib build/libckernel_engine.so \
		--json-out build/q6k_prefill_dispatch_sweep.json

test-q6k-prefill-dispatch-sweep-quick: $(LIB)
	@echo "Running Q6_K x Q8_K prefill dispatch sweep (quick)..."
	CK_Q6K_Q8K_SIMD=1 CK_NUM_THREADS=$${CK_NUM_THREADS:-12} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/sweep_q6k_prefill_dispatch.py --quick \
		--threads $${CK_NUM_THREADS:-12} --engine-lib build/libckernel_engine.so \
		--json-out build/q6k_prefill_dispatch_sweep_quick.json

test-q6k-prefill-dispatch-sweep-avx2:
	@if [ ! -f build_avx2/libckernel_engine.so ]; then \
		echo "SKIP: build_avx2/libckernel_engine.so not found. Run the ISA variant build first."; \
		exit 0; \
	fi
	@echo "Running Q6_K x Q8_K prefill dispatch sweep (AVX2 library)..."
	CK_Q6K_Q8K_SIMD=1 CK_NUM_THREADS=$${CK_NUM_THREADS:-12} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/sweep_q6k_prefill_dispatch.py --quick \
		--threads $${CK_NUM_THREADS:-12} --engine-lib build_avx2/libckernel_engine.so \
		--json-out build/q6k_prefill_dispatch_sweep_avx2.json

test-q6k-prefill-thread-sweep-quick: $(LIB)
	@echo "Running Q6_K x Q8_K prefill thread sweep (quick)..."
	CK_Q6K_Q8K_SIMD=1 OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/sweep_q6k_prefill_dispatch.py \
		--shape $${CK_Q6K_SWEEP_SHAPE:-qwen2_mlp_down} \
		--m-values $${CK_Q6K_SWEEP_M:-128} \
		--thread-values $${CK_Q6K_SWEEP_THREADS:-1,2,4,8,12,24,48} \
		--warmup $${CK_Q6K_SWEEP_WARMUP:-1} \
		--iters $${CK_Q6K_SWEEP_ITERS:-2} \
		--engine-lib build/libckernel_engine.so \
		--json-out build/q6k_prefill_$${CK_Q6K_SWEEP_SHAPE:-qwen2_mlp_down}_thread_sweep.json

test-q4-q5-prefill-dispatch-sweep: $(LIB)
	@echo "Running Q4_K/Q5_0 prefill dispatch sweep..."
	CK_NUM_THREADS=$${CK_NUM_THREADS:-12} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/sweep_q4_q5_prefill_dispatch.py \
		--threads $${CK_NUM_THREADS:-12} --engine-lib build/libckernel_engine.so \
		--json-out build/q4_q5_prefill_dispatch_sweep.json

test-q4-q5-prefill-dispatch-sweep-quick: $(LIB)
	@echo "Running Q4_K/Q5_0 prefill dispatch sweep (quick)..."
	CK_NUM_THREADS=$${CK_NUM_THREADS:-12} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/sweep_q4_q5_prefill_dispatch.py --quick \
		--threads $${CK_NUM_THREADS:-12} --engine-lib build/libckernel_engine.so \
		--json-out build/q4_q5_prefill_dispatch_sweep_quick.json

test-q4-q5-prefill-thread-sweep-quick: $(LIB)
	@echo "Running Q4_K/Q5_0 prefill thread sweep (quick)..."
	OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/sweep_q4_q5_prefill_dispatch.py \
		--shape $${CK_Q4_Q5_SWEEP_SHAPE:-qwen35_gate_up_q4_k} \
		--m-values $${CK_Q4_Q5_SWEEP_M:-128} \
		--thread-values $${CK_Q4_Q5_SWEEP_THREADS:-1,2,4,8,12,24,48} \
		--warmup $${CK_Q4_Q5_SWEEP_WARMUP:-1} \
		--iters $${CK_Q4_Q5_SWEEP_ITERS:-2} \
		--engine-lib build/libckernel_engine.so \
		--json-out build/q4_q5_prefill_$${CK_Q4_Q5_SWEEP_SHAPE:-qwen35_gate_up_q4_k}_thread_sweep.json

profile-v8-prefill-perf-stat: ck-cli-v8
	@echo "Collecting safe perf stat comparison for v8 prefill (CK vs llama.cpp)..."
	CK_NUM_THREADS=$${CK_NUM_THREADS:-12} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
		$(PYTHON) $(PYTHONFLAGS) scripts/perf_stat_v8_prefill_compare.py \
		--engine $${CK_V8_PREFILL_PERF_ENGINE:-both} \
		--prompt $${CK_V8_PREFILL_PERF_PROMPT:-128} \
		--decode $${CK_V8_PREFILL_PERF_DECODE:-1} \
		--threads $${CK_NUM_THREADS:-12}

.PHONY: test-v8-layout-dataflow-audit
test-v8-layout-dataflow-audit:
	@echo "Running v8 layout/dataflow audit contracts..."
	$(PYTHON) $(PYTHONFLAGS) unittest/test_layout_dataflow_audit_v8.py

test-v8-decoder-matrix: ck-cli-v8
	@echo "Running v8 decoder matrix benchmark (CKE vs llama.cpp)..."
	CK_NUM_THREADS=$${CK_NUM_THREADS:-12} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/bench_v8_decoder_matrix.py \
		--models $${CK_V8_DECODER_MODELS:-all} \
		--threads $${CK_NUM_THREADS:-12} \
		--prompt $${CK_V8_DECODER_PROMPT:-512} \
		--decode $${CK_V8_DECODER_DECODE:-128} \
		--repeats $${CK_V8_DECODER_REPEATS:-1} \
		--json-out build/v8_decoder_matrix_t$${CK_NUM_THREADS:-12}_p$${CK_V8_DECODER_PROMPT:-512}_n$${CK_V8_DECODER_DECODE:-128}.json

.PHONY: certify-v8-models test-v8-model-rotation nightly-v8-models
test-v8-model-rotation:
	$(PYTHON) $(PYTHONFLAGS) -m unittest discover -s tests -p test_v8_model_rotation.py
	$(PYTHON) $(PYTHONFLAGS) -m unittest discover -s tests -p test_v8_replay_memory.py

certify-v8-models nightly-v8-models: test-v8-model-rotation $(if $(CK_MODEL_INVENTORY),ck-session-v8 $(BUILD_DIR)/libckernel_engine.so)
	CK_REPLAY_THREADPOOL=1 CK_NUM_THREADS=$${CK_NUM_THREADS:-4} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-4} \
		$(PYTHON) $(PYTHONFLAGS) -m tests.bienenelfe_replay.certify \
		$(if $(filter nightly-v8-models,$@),--nightly --count $${CK_NIGHTLY_MODEL_COUNT:-5},--strict)

test-v8-decoder-matrix-quick: ck-cli-v8
	@echo "Running v8 decoder matrix benchmark (quick, CKE vs llama.cpp)..."
	CK_NUM_THREADS=$${CK_NUM_THREADS:-12} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/bench_v8_decoder_matrix.py \
		--models $${CK_V8_DECODER_MODELS:-qwen35-0.8b-q4_k_m,nanbeige4.1-3b-q4_k_m,qwen2-0.5b-q4_k_m} \
		--threads $${CK_NUM_THREADS:-12} \
		--prompt $${CK_V8_DECODER_PROMPT:-128} \
		--decode $${CK_V8_DECODER_DECODE:-32} \
		--repeats $${CK_V8_DECODER_REPEATS:-1} \
		--json-out build/v8_decoder_matrix_quick_t$${CK_NUM_THREADS:-12}_p$${CK_V8_DECODER_PROMPT:-128}_n$${CK_V8_DECODER_DECODE:-32}.json

test-v8-xeon-decoder-family-sweep: ck-cli-v8
	@echo "Running Xeon Qwen2/Qwen3/Qwen3.5 decoder-family sweep (CKE vs llama.cpp)..."
	CK_NUM_THREADS=$${CK_NUM_THREADS:-24} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/bench_v8_decoder_matrix.py \
		--models qwen2-0.5b-q4_k_m,qwen3-0.6b-q8_0,qwen35-0.8b-q4_k_m \
		--threads $${CK_NUM_THREADS:-24} \
		--prompt $${CK_V8_DECODER_PROMPT:-128} \
		--decode $${CK_V8_DECODER_DECODE:-32} \
		--repeats $${CK_V8_DECODER_REPEATS:-1} \
		--strict \
		--json-out build/v8_xeon_decoder_family_sweep_t$${CK_NUM_THREADS:-24}.json

test-v8-template-circuit-audit:
	@echo "Running v8 template circuit artifact audit tests..."
	@$(PYTHON) -m py_compile version/v8/scripts/audit_template_circuit_v8.py
	@$(PYTHON) -m unittest tests.test_v8_template_circuit_audit -v
	@$(PYTHON) -m unittest tests.test_v8_prefill_codegen -v
	@$(PYTHON) -m unittest tests.test_v8_codegen_bridge.EmbeddedEntryContractTests -v

.PHONY: test-numerical-contracts
test-numerical-contracts: $(LIB)
	@$(PYTHON) -m pytest -q tests/test_v8_numerical_contract_coverage.py tests/test_v8_reduction_preflight.py tests/test_v8_preflight_declarations.py tests/test_v8_translation_validation.py tests/test_v8_wide_decoder.py tests/test_v8_bringup_checklist.py tests/test_v8_checked_chat.py
	@$(PYTHON) -m unittest tests.test_projection_bf16_train_kernel
	@echo "Running v8 numerical contract validation..."
	@$(PYTHON) unittest/test_nvfp4_q8_0.py
	@$(PYTHON) unittest/test_moe_swiglu_q4k_mixed_parallel.py
	@CK_BUILD_DIR="$(BUILD_DIR)" $(PYTHON) -m pytest -q unittest/test_attn_gate_softplus_mul.py
	@$(PYTHON) tests/test_v8_rope_split_direct_parallel.py
	@$(PYTHON) unittest/bf16/test_vision_position_fp32_interp_bf16.py
	@$(MAKE) --no-print-directory test-q4k-exact-prefill-4m
	@$(MAKE) --no-print-directory test-q4k-exact-prefill-8m
	@$(MAKE) --no-print-directory test-q4k-exact-prefill-vnni-x8
	@$(MAKE) --no-print-directory test-q6k-prefill-routing-exact
	@$(PYTHON) -m py_compile version/v8/scripts/resolve_attention_contracts_v8.py
	@$(PYTHON) -m py_compile version/v8/scripts/resolve_numerical_execution_contracts_v8.py
	@$(PYTHON) -m py_compile version/v8/scripts/xray_numerical_parity_v8.py version/v8/scripts/xray_execution_state_v8.py version/v8/scripts/xray_decoder_pytorch_v8.py version/v8/scripts/xray_ck_persistent_replay_v8.py version/v8/scripts/build_xray_checkpoint_manifest_v8.py
	@$(PYTHON) tests/test_v8_attention_contracts.py
	@$(PYTHON) unittest/test_kv_cache_append_bounds.py
	@CK_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $(PYTHON) benchmarks/xray_kv_decode.py \
		--library $(LIB) --contexts 1 256 257 1024 1025 --output $(BUILD_DIR)/kv-decode-xray.json
	@CK_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) benchmarks/xray_kv_decode.py \
		--library $(LIB) --geometry 6 3 70 --contexts 257 1025 --output $(BUILD_DIR)/kv-decode-xray-tail.json
	@$(PYTHON) tests/test_v8_numerical_execution_contracts.py
	@$(PYTHON) unittest/bf16/test_layernorm_storage_contract_bf16.py
	@$(PYTHON) unittest/bf16/test_rmsnorm_pytorch_storage_bf16.py
	@$(PYTHON) unittest/bf16/test_qk_norm_pytorch_storage_bf16.py
	@$(PYTHON) -m pytest -q -rs tests/test_v8_deltanet_chunked_bf16.py
	@$(PYTHON) unittest/bf16/test_gemm_storage_contract_bf16.py
	@$(CC) -O3 -Iinclude -ffunction-sections -fdata-sections \
		src/kernels/gemm_kernels_bf16.c unittest/bf16/test_gemm_nt_bf16_scalar.c \
		-Wl,--gc-sections -lm -o $(BUILD_DIR)/test_gemm_nt_bf16_scalar
	@$(BUILD_DIR)/test_gemm_nt_bf16_scalar
	@$(PYTHON) unittest/bf16/test_gemv_parallel_bf16.py
	@$(PYTHON) unittest/bf16/test_patch_projection_native_bf16.py
	@$(PYTHON) unittest/bf16/test_attention_storage_contract_bf16.py
	@$(PYTHON) unittest/bf16/test_attention_decode_gqa_pytorch_math_bf16.py
	@$(PYTHON) unittest/bf16/test_residual_storage_contract_bf16.py
	@$(PYTHON) unittest/bf16/test_gelu_pytorch_tanh_storage_bf16.py
	@$(PYTHON) unittest/bf16/test_gelu_erf_storage_bf16.py
	@$(PYTHON) unittest/test_rmsnorm_numerical_contract.py
	@$(PYTHON) unittest/test_rmsnorm_strided.py
	@$(PYTHON) unittest/test_nemotron_router.py
	@$(PYTHON) unittest/test_moe_swiglu_expert.py
	@$(PYTHON) unittest/test_moe_swiglu_q4k_q5k.py
	@$(PYTHON) tests/test_v8_qwen35moe_contract.py
	@PYTHONPATH=unittest $(PYTHON) -m pytest -q unittest/test_attention_f16kv_parallel.py
	@$(PYTHON) -m pytest -q unittest/test_q5_0_q8_0_prefill_tiles.py
	@set -e; if [ -n "$${CK_LLAMA_CPP_ROOT:-}" ] && [ -d "$${CK_LLAMA_CPP_ROOT}/build/bin" ]; then \
		$(MAKE) --no-print-directory test-geglu-ggml-native \
			Q4Q6_LLAMA_CPP_DIR="$${CK_LLAMA_CPP_ROOT}" \
			Q4Q6_LLAMA_CPP_BIN_DIR="$${CK_LLAMA_CPP_ROOT}/build/bin" || exit $$?; \
		$(MAKE) --no-print-directory test-ssm-conv-llama-production test-f32-gemm-llama-production \
			Q4Q6_LLAMA_CPP_DIR="$${CK_LLAMA_CPP_ROOT}" \
			Q4Q6_LLAMA_CPP_BIN_DIR="$${CK_LLAMA_CPP_ROOT}/build/bin"; \
		$(MAKE) --no-print-directory test-rmsnorm-llama-production \
			Q4Q6_LLAMA_CPP_DIR="$${CK_LLAMA_CPP_ROOT}" \
			Q4Q6_LLAMA_CPP_BIN_DIR="$${CK_LLAMA_CPP_ROOT}/build/bin"; \
		$(MAKE) --no-print-directory test-recurrent-qk-l2-llama-production \
			Q4Q6_LLAMA_CPP_DIR="$${CK_LLAMA_CPP_ROOT}" \
			Q4Q6_LLAMA_CPP_BIN_DIR="$${CK_LLAMA_CPP_ROOT}/build/bin"; \
		$(MAKE) --no-print-directory test-q5k-q8k-llama-production-quick \
			Q4Q6_LLAMA_CPP_DIR="$${CK_LLAMA_CPP_ROOT}" \
			Q4Q6_LLAMA_CPP_BIN_DIR="$${CK_LLAMA_CPP_ROOT}/build/bin"; \
		$(MAKE) --no-print-directory test-q51-q81-llama-production-quick \
			Q4Q6_LLAMA_CPP_DIR="$${CK_LLAMA_CPP_ROOT}" \
			Q4Q6_LLAMA_CPP_BIN_DIR="$${CK_LLAMA_CPP_ROOT}/build/bin"; \
	else \
		echo "llama.cpp production oracles [SKIP: CK_LLAMA_CPP_ROOT/build/bin unavailable]"; \
	fi
	@PYTHONPATH=unittest CK_NUMERICAL_CAPABILITY_REPORT=version/v8/.cache/reports/mrope_capabilities_latest.json $(PYTHON) -c "import test_vision; test_vision.test_mrope_qk_vision_storage_matrix()"
	@$(PYTHON) tests/test_v8_xray_numerical_parity.py
	@$(PYTHON) -m pytest -q tests/test_v8_long_context_certification.py
	@$(PYTHON) tests/test_v8_xray_decoder_pytorch.py
	@$(PYTHON) tests/test_v8_xray_execution_state.py
	@$(PYTHON) -m pytest -q tests/test_xray_ck_persistent_replay_v8.py
	@$(PYTHON) tests/test_v8_xray_text_recurrent.py
	@$(PYTHON) tests/test_v8_text_prompt_certification.py
	@$(PYTHON) -m unittest tests.test_v8_numerical_replay_fixtures -v
	@$(PYTHON) unittest/test_attention_full.py
	@$(MAKE) --no-print-directory test-fp32-input-attention \
		LLAMA_CPP_DIR="$${V8_QWEN3VL_ENCODER_PARITY_LLAMA_CPP_ROOT:-$${CK_LLAMA_CPP_ROOT:-$(LLAMA_CPP_ABS)}}" \
		CK_ATTN_F16_ORACLE_THREADS="$${CK_NUMERICAL_CONTRACT_THREADS:-1}"
	@mkdir -p build/v8/contracts
	@$(PYTHON) version/v8/scripts/resolve_attention_contracts_v8.py --circuit qwen3_vl_vision --operation vision_encoder.attention --phase prefill --mode bringup --output build/v8/contracts/qwen3vl-vision-prefill.json >/dev/null
	@$(PYTHON) version/v8/scripts/resolve_attention_contracts_v8.py --circuit qwen3vl --operation decoder.attention.fp16_cache --phase decode --mode bringup --output build/v8/contracts/qwen3vl-decode.json >/dev/null
	@$(PYTHON) version/v8/scripts/resolve_attention_contracts_v8.py --circuit qwen3vl --operation decoder.attention.bf16_pytorch --phase prefill --mode bringup --output build/v8/contracts/qwen3vl-bf16-prefill.json >/dev/null
	@$(PYTHON) version/v8/scripts/resolve_attention_contracts_v8.py --circuit qwen3vl --operation decoder.attention.bf16_pytorch --phase decode --mode bringup --output build/v8/contracts/qwen3vl-bf16-decode.json >/dev/null
	@echo "Resolved plans: build/v8/contracts/"

.PHONY: test-v8-command-a-plus-nvfp4
test-v8-command-a-plus-nvfp4: $(LIB)
	@echo "Running Command A+ native NVFP4 and X-ray contracts..."
	@$(PYTHON) unittest/test_nvfp4_q8_0.py
	@$(PYTHON) -m pytest -q \
		tests/test_v8_nvfp4_contract.py \
		tests/test_v8_command_a_plus_contract.py \
		tests/test_v8_command_a_plus_xray_contract.py

.PHONY: certify-qwen35-text-parity
certify-qwen35-text-parity:
	@test -n "$${QWEN35_MODEL_DIR:-}" || { echo "QWEN35_MODEL_DIR is required"; exit 2; }
	@test -n "$${QWEN35_GGUF:-}" || { echo "QWEN35_GGUF is required"; exit 2; }
	@test -n "$${CK_LLAMA_CPP_ROOT:-}" || { echo "CK_LLAMA_CPP_ROOT is required"; exit 2; }
	@$(PYTHON) version/v8/scripts/certify_text_prompt_parity_v8.py \
		--model-dir "$${QWEN35_MODEL_DIR}" \
		--gguf "$${QWEN35_GGUF}" \
		--prompt-set version/v8/test_assets/qwen35_text_parity_prompts.json \
		--output-dir "$${QWEN35_CERT_OUTPUT:-build/qwen35-text-certification}" \
		--ctx-len "$${QWEN35_CTX_LEN:-1034}" \
		--threads "$${CK_NUM_THREADS:-20}"

.PHONY: certify-qwen38-svg-parity
certify-qwen38-svg-parity:
	@test -n "$${QWEN38_MODEL_DIR:-}" || { echo "QWEN38_MODEL_DIR is required"; exit 2; }
	@test -n "$${QWEN38_GGUF:-}" || { echo "QWEN38_GGUF is required"; exit 2; }
	@test -n "$${CK_LLAMA_CPP_ROOT:-}" || { echo "CK_LLAMA_CPP_ROOT is required"; exit 2; }
	@$(PYTHON) version/v8/scripts/certify_text_prompt_parity_v8.py \
		--model-dir "$${QWEN38_MODEL_DIR}" \
		--gguf "$${QWEN38_GGUF}" \
		--prompt-set version/v8/test_assets/qwen38_svg_parity_prompt.json \
		--output-dir "$${QWEN38_CERT_OUTPUT:-build/qwen38-svg-certification}" \
		--ctx-len "$${QWEN38_CTX_LEN:-4096}" \
		--threads "$${CK_NUM_THREADS:-16}"

.PHONY: xray-discover
xray-discover:
	@$(PYTHON) version/v8/scripts/discover_xray_v8.py

.PHONY: test-xray-validator-selftest test-bf16-xray xray-vision-parity test-source-integrity test-v8-dsl-policy test-v8-dsl
test-xray-validator-selftest:
	@echo "Running X-ray injected-fault validator self-test..."
	@mkdir -p build/xray
	@CK_XRAY_SELFTEST_REPORT=build/xray/validator_selftest_report.json \
		$(PYTHON) tests/test_v8_xray_validator_selftest.py

test-bf16-xray:
	@$(PYTHON) -m unittest tests.test_v8_xray_discovery
	@echo "Running bounded numerical X-ray architecture tests..."
	@$(PYTHON) -m py_compile \
		version/v8/scripts/xray_vision_parity_v8.py \
		version/v8/scripts/xray_numerical_parity_v8.py \
		version/v8/scripts/xray_attention_sensitivity_v8.py \
		version/v8/scripts/xray_decoder_pytorch_v8.py \
		version/v8/scripts/xray_execution_state_v8.py \
		version/v8/scripts/xray_ck_persistent_replay_v8.py \
		version/v8/scripts/xray_text_recurrent_v8.py \
		version/v8/scripts/xray_layer_output_sweep_v8.py \
		version/v8/scripts/build_xray_checkpoint_manifest_v8.py \
		version/v8/scripts/xray_qwen3vl_bf16_v8.py \
		version/v8/scripts/xray_qwen3vl_bf16_decoder_v8.py \
		version/v8/scripts/xray_qwen3vl_llamacpp_v8.py \
		version/v8/scripts/compare_multitoken_logits_v8.py \
		version/v8/scripts/normalize_xray_ranking_report_v8.py
	@$(PYTHON) -c 'import json; from jsonschema import Draft202012Validator; Draft202012Validator.check_schema(json.load(open("version/v8/schemas/xray_attention_sensitivity.schema.json", encoding="utf-8")))'
	@$(PYTHON) tests/test_v8_numerical_execution_contracts.py
	@$(PYTHON) tests/test_v8_xray_numerical_parity.py
	@$(PYTHON) -m pytest -q tests/test_v8_command_a_plus_xray_contract.py
	@$(PYTHON) tests/test_v8_xray_decoder_pytorch.py
	@$(PYTHON) tests/test_v8_xray_attention_sensitivity.py
	@$(PYTHON) tests/test_v8_xray_execution_state.py
	@$(PYTHON) -m pytest -q tests/test_xray_ck_persistent_replay_v8.py
	@$(PYTHON) tests/test_v8_xray_text_recurrent.py
	@$(PYTHON) -m pytest -q tests/test_v8_xray_layer_output_sweep.py
	@$(PYTHON) tests/test_v8_xray_vision_interface.py
	@$(PYTHON) tests/test_v8_xray_qwen3vl_bf16_decoder.py
	@$(PYTHON) tests/test_v8_normalize_xray_ranking_report.py
	@$(PYTHON) tests/test_compare_multitoken_logits_v8.py
	@$(PYTHON) version/v8/test_assets/generate_xray_form_fixture_v8.py \
		--output build/xray/public_form_1152x896.ppm

xray-vision-parity:
	@if [ "$(BACKEND)" = "llamacpp" ]; then \
		if [ -z "$(GGUF)" ]; then \
			echo "Usage: make xray-vision-parity BACKEND=llamacpp GGUF=/mmproj.gguf [IMAGE=/form.ppm] [LAYER=0] [REQUIRE_EXACT_REPLAY=1]"; \
			exit 2; \
		fi; \
		$(PYTHON) version/v8/scripts/xray_vision_parity_v8.py --backend llamacpp \
			--gguf "$(GGUF)" $(if $(IMAGE),--image "$(IMAGE)",) \
			--layer "$(if $(LAYER),$(LAYER),0)" --image-max-tokens "$(if $(IMAGE_MAX_TOKENS),$(IMAGE_MAX_TOKENS),1024)" \
			--threads 1 --ck-threads "$${CK_NUM_THREADS:-20}" $(if $(filter 1,$(REQUIRE_EXACT_REPLAY)),--require-exact-replay,) \
			$(if $(XRAY_EXECUTION_MODE),--execution-mode "$(XRAY_EXECUTION_MODE)",) \
			--output-dir "$${XRAY_OUTPUT_DIR:-build/xray/qwen3vl_llamacpp}"; \
	else \
		if [ -z "$(CHECKPOINT)" ] || [ -z "$(RUNTIME_DIR)" ] || [ -z "$(WEIGHTS_BUMP)" ] || [ -z "$(CALL_IR)" ]; then \
			echo "Usage: make xray-vision-parity BACKEND=pytorch CHECKPOINT=/safetensors RUNTIME_DIR=/runtime WEIGHTS_BUMP=/weights.bump CALL_IR=/call.json [IMAGE=/form.ppm]"; \
			exit 2; \
		fi; \
		$(PYTHON) version/v8/scripts/xray_vision_parity_v8.py --backend pytorch \
			--checkpoint "$(CHECKPOINT)" --runtime-dir "$(RUNTIME_DIR)" \
			--weights-bump "$(WEIGHTS_BUMP)" --call-ir "$(CALL_IR)" \
			--image "$${IMAGE:-build/xray/public_form_1152x896.ppm}" \
			--threads "$${CK_NUM_THREADS:-20}" \
			--output-dir "$${XRAY_OUTPUT_DIR:-build/xray/qwen3vl_bf16}"; \
	fi

test-source-integrity:
	@echo "Checking tracked production sources for unresolved merges..."
	@$(PYTHON) scripts/check_source_integrity.py --json-out build/source_integrity_report.json
	@$(PYTHON) -m unittest tests.test_source_integrity -v

# Standard DSL/nightly coverage: fail if the synthetic checkpoint dependencies
# are absent rather than turning RWKV lowering into a skipped PASS.
.PHONY: test-rwkv-world-tokenizer
test-rwkv-world-tokenizer: $(LIB_TOKENIZER)
	@$(PYTHON) $(PYTHONFLAGS) unittest/test_rwkv_world_trie_tokenizer.py

.PHONY: test-v8-rwkv7-lowering
test-v8-rwkv7-lowering:
	@$(PYTHON) -c "import torch, safetensors"
	@$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_safetensors_to_bump.py -k "rwkv7 or declared_layer_scope"
	@$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_context_capacity_override.py tests/test_v8_rwkv7_channelmix_parallel.py tests/test_v8_rwkv7_channelmix_bf16.py tests/test_v8_rwkv7_lora_parallel.py tests/test_v8_rwkv7_context_memory_invariance.py tests/test_v8_rwkv7_context_resolution.py tests/test_v8_rwkv7_generated_rope_allocation.py

.PHONY: test-v8-host-ownership test-v8-reverse-native
test-v8-host-ownership:
	@$(PYTHON) -m unittest discover -s tests -p test_v8_model_host_ownership.py
	@$(PYTHON) version/v8/scripts/report_model_host_ownership_v8.py --check

test-v8-reverse-native:
ifdef CK_REVERSE_NATIVE_JOB_RESULT
	@test -s build/reverse-native/replay.log || { echo "ERROR: reverse-native job evidence missing"; exit 1; }
	@cat build/reverse-native/replay.log
	@test "$(CK_REVERSE_NATIVE_JOB_RESULT)" = success || { echo "ERROR: isolated reverse-native job $(CK_REVERSE_NATIVE_JOB_RESULT)"; exit 1; }
else
	@$(PYTHON) -m unittest -v tests.test_v8_reverse_native
endif

test-v8-dsl-policy: test-source-integrity test-v8-rwkv7-lowering test-server-architecture-v8
	@echo "Running v8 zero-hardcoding DSL policy tests..."
	@$(PYTHON) version/v8/scripts/audit_dsl_policy_v8.py --json-out build/v8/dsl_policy_report.json
	@if git rev-parse --verify -q origin/main >/dev/null 2>&1; then \
	    $(PYTHON) version/v8/scripts/audit_dsl_policy_v8.py --staged --execution-base origin/main; \
	fi
	@$(PYTHON) -m unittest tests.test_execution_boundary tests.test_v8_dsl_policy tests.test_v8_dsl_family_neutrality -v
	@$(PYTHON) -m unittest tests.test_v8_kernel_call_abi -v
	@$(PYTHON) -m unittest tests.test_v8_codegen_capabilities -v
	@$(PYTHON) -m unittest tests.test_v8_sequence_state_contract -v
	@$(PYTHON) -m unittest tests.test_v8_sequence_checkpoint -v
	@$(PYTHON) -m unittest tests.test_v8_two_row_batch_decode -v
	@$(PYTHON) -m unittest tests.test_v8_q4k_decode_m2 -v
	@$(PYTHON) -m unittest tests.test_v8_dsl_nightly_registration -v

# Bounded CPU replays. No publisher checkpoints or model downloads are required.
.PHONY: test-v8-circuit-replay
test-v8-circuit-replay:
	@$(PYTHON) -c 'import torch, safetensors.torch, numpy, jsonschema'
	@OMP_NUM_THREADS=1 CK_NUM_THREADS=4 $(PYTHON) -m pytest -q -rs \
		tests/test_v8_streamed_decoder.py::test_generated_request_composition \
		tests/test_v8_cosmos_action_loop.py::test_generated_action_loop \
		tests/test_v8_granite_docling_vision_stack.py::test_generated_stack_retains_taps_before_final_norm \
		tests/test_v8_parakeet_generated_frontend.py \
		tests/test_v8_qwen3_tts_codec_waveform.py::Qwen3TTSCodecWaveformTest::test_synthetic_generated_pcm_and_recovery \
		tests/test_v8_quantized_write_bounds.py \
		tests/test_v8_gemma4_provider_contracts.py::Gemma4ProviderContractTests::test_vision_patch_projection_follows_stored_weight_dtype \
		tests/test_v8_model_novelty_report.py::V8ModelNoveltyCompositeCircuitTests \
		tests/test_v8_qwen36vl_explicit_circuit.py \
		tests/test_v8_safetensors_to_bump.py::test_nemotron_h_safetensors_to_bump_dry_run_maps_dense_mamba_attention_relu2_without_moe \
		tests/test_v8_safetensors_to_bump.py::test_qwen3vl_safetensors_vision_maps_temporal_patch_split

test-v8-dsl: test-v8-dsl-policy test-numerical-contracts test-v8-template-circuit-audit

v8-model-kernel-inspect:
	@target="$${MODEL:-$${CONFIG:-}}"; \
	if [ -z "$$target" ]; then \
		echo "Usage: make v8-model-kernel-inspect MODEL=/path/to/model-dir-or-config.json"; \
		echo "   or: make v8-model-kernel-inspect CONFIG=/path/to/config.json"; \
		exit 2; \
	fi; \
	$(PYTHON) version/v8/scripts/inspect_model_contract_v8.py "$$target" $${ARGS:-}; \
	rc=$$?; \
	if [ "$$rc" -ne 0 ] && [ "$$rc" -ne 2 ]; then exit "$$rc"; fi

test-v8-gemma4-assistant-e2e:
	@echo "Running v8 Gemma4 assistant synthetic safetensors -> runtime E2E..."
	@$(PYTHON) -m unittest tests.test_v8_gemma4_scaffold.V8Gemma4ScaffoldTests.test_gemma4_assistant_synthetic_checkpoint_generates_runtime -v

test-architecture-contracts: test-v8-template-circuit-audit v8-kernel-map-contracts v8-validate-contracts
	@echo "Collecting architecture contract dashboard summary..."
	@$(PYTHON) version/v8/scripts/collect_architecture_contracts_v8.py --json-out "$(V8_ARCH_CONTRACT_JSON)"

test-v8-gemma4-highmem:
	@echo "Running artifact-backed Gemma4 nightly certification..."
	@CK_NUM_THREADS=$(V8_GEMMA4_CERT_THREADS) OMP_NUM_THREADS=1 \
		$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/run_gemma4_certification_v8.py \
			--model "$(V8_GEMMA4_MODEL)" \
			--work-root "$(V8_GEMMA4_CERT_WORK_ROOT)" \
			--report "$(V8_GEMMA4_CERT_REPORT)" \
			--context-len $(V8_GEMMA4_CONTEXT) \
			--threads $(V8_GEMMA4_CERT_THREADS) \
			--repeatability-runs 3 \
			--min-memory-gb $(V8_GEMMA4_MIN_MEM_GB)

test-v8-nemotron9-highmem:
	@avail_kb=$$(awk '/MemAvailable:/ {print $$2}' /proc/meminfo 2>/dev/null || echo 0); \
	threshold_kb=$$(( $(V8_NEMOTRON9_MIN_MEM_GB) * 1024 * 1024 )); \
	if [ "$$avail_kb" -lt "$$threshold_kb" ]; then \
		avail_gb=$$(( $$avail_kb / 1024 / 1024 )); \
		echo "SKIP: Nemotron Nano 9B v2 v8 certification needs >=$(V8_NEMOTRON9_MIN_MEM_GB) GiB MemAvailable; found $${avail_gb} GiB"; \
	else \
		echo "Running v8 Nemotron Nano 9B v2 high-memory certification..."; \
		V8_NEMOTRON9_MODEL="$(V8_NEMOTRON9_MODEL)" \
		CK_NUM_THREADS=$${CK_NUM_THREADS:-16} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
			$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/run_regression_v8.py \
			--mode full \
			--family nemotron9 \
			--families-manifest version/v8/regression/families_nemotron9_certification.json \
			--prompts-manifest version/v8/regression/prompts_nemotron9_certification.json \
			--run-root "$(V8_NEMOTRON9_CERT_WORK_ROOT)" \
			--report-root "$(V8_NEMOTRON9_CERT_REPORT_ROOT)" \
			--force-rebuild; \
	fi

test-v8-glm4-highmem:
	@avail_kb=$$(awk '/MemAvailable:/ {print $$2}' /proc/meminfo 2>/dev/null || echo 0); \
	threshold_kb=$$(( $(V8_GLM4_MIN_MEM_GB) * 1024 * 1024 )); \
	if [ "$$avail_kb" -lt "$$threshold_kb" ]; then \
		avail_gb=$$(( $$avail_kb / 1024 / 1024 )); \
		echo "SKIP: GLM-4 9B v8 smoke needs >=$(V8_GLM4_MIN_MEM_GB) GiB MemAvailable; found $${avail_gb} GiB"; \
	else \
		echo "Running v8 GLM-4 9B high-memory smoke..."; \
		CK_NUM_THREADS=$${CK_NUM_THREADS:-24} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
			$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/ck_run_v8.py run "$(V8_GLM4_MODEL)" \
			--context-len $(V8_GLM4_CONTEXT) \
			--force-convert --force-compile \
			--prompt "$(V8_GLM4_PROMPT)" \
			--chat-template auto \
			--max-tokens $(V8_GLM4_MAX_TOKENS) \
			--temperature 0.0; \
	fi

test-v8-kimi-highmem:
	@if [ -z "$(strip $(V8_KIMI_MODEL))" ]; then \
		echo "SKIP: Kimi high-memory smoke requires V8_KIMI_MODEL=/path/to/model-or-hf-uri"; \
	else \
		avail_kb=$$(awk '/MemAvailable:/ {print $$2}' /proc/meminfo 2>/dev/null || echo 0); \
		threshold_kb=$$(( $(V8_KIMI_MIN_MEM_GB) * 1024 * 1024 )); \
		if [ "$$avail_kb" -lt "$$threshold_kb" ]; then \
			avail_gb=$$(( $$avail_kb / 1024 / 1024 )); \
			echo "SKIP: Kimi v8 smoke needs >=$(V8_KIMI_MIN_MEM_GB) GiB MemAvailable; found $${avail_gb} GiB"; \
		else \
			echo "Running v8 Kimi high-memory smoke..."; \
			CK_NUM_THREADS=$${CK_NUM_THREADS:-24} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
				$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/ck_run_v8.py run "$(V8_KIMI_MODEL)" \
				--context-len $(V8_KIMI_CONTEXT) \
				--force-convert --force-compile \
				--prompt "$(V8_KIMI_PROMPT)" \
				--chat-template kimi_vl \
				--max-tokens $(V8_KIMI_MAX_TOKENS) \
				--temperature 0.0; \
		fi; \
	fi

test-v8-qwen36-highmem:
	@if [ -z "$(strip $(V8_QWEN36_MODEL))" ]; then \
		echo "SKIP: Qwen3.6 high-memory smoke requires V8_QWEN36_MODEL=/path/to/runtime-or-gguf"; \
	else \
		avail_kb=$$(awk '/MemAvailable:/ {print $$2}' /proc/meminfo 2>/dev/null || echo 0); \
		threshold_kb=$$(( $(V8_QWEN36_MIN_MEM_GB) * 1024 * 1024 )); \
		if [ "$$avail_kb" -lt "$$threshold_kb" ]; then \
			avail_gb=$$(( $$avail_kb / 1024 / 1024 )); \
			echo "SKIP: Qwen3.6-27B v8 smoke needs >=$(V8_QWEN36_MIN_MEM_GB) GiB MemAvailable; found $${avail_gb} GiB"; \
		else \
			echo "Running v8 Qwen3.6-27B coherent-answer smoke..."; \
			CK_V8_COMPILER="$(V8_QWEN36_COMPILER)" \
			CK_BUMP_FORCE_MIXED=1 \
			CK_NUM_THREADS=$${CK_NUM_THREADS:-24} \
			OMP_NUM_THREADS=$${OMP_NUM_THREADS:-24} \
				$(PYTHON) $(PYTHONFLAGS) version/v8/scripts/ck_run_v8.py run "$(V8_QWEN36_MODEL)" \
				--context-len $(V8_QWEN36_CONTEXT) \
				--prompt "$(V8_QWEN36_PROMPT)" \
				--chat-template qwen35 \
				--thinking-mode suppressed \
				--max-tokens $(V8_QWEN36_MAX_TOKENS) \
				--temperature 0.0; \
		fi; \
	fi

profile-v8-prefill-ops: ck-cli-v8
	@echo "Profiling v8 prefill operator costs..."
	CK_NUM_THREADS=$${CK_NUM_THREADS:-12} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/profile_v8_prefill_ops.py \
		--models $${CK_V8_PROFILE_MODELS:-qwen35-0.8b-q4_k_m,nanbeige4.1-3b-q4_k_m,qwen2-0.5b-q4_k_m} \
		--threads $${CK_NUM_THREADS:-12} \
		--prompt $${CK_V8_PROFILE_PROMPT:-512} \
		--decode $${CK_V8_PROFILE_DECODE:-4} \
		--context-len $${CK_V8_PROFILE_CONTEXT:-1024} \
		$${CK_V8_PROFILE_REUSE:+--reuse-runtime} \
		--json-out build/v8_prefill_ops_profile_t$${CK_NUM_THREADS:-12}_p$${CK_V8_PROFILE_PROMPT:-512}.json

.PHONY: bench-v8-family-lab bench-v8-family-lab-quick
bench-v8-family-lab: ck-cli-v8
	@echo "Running resume-safe CKE/llama.cpp family lab sweep..."
	$(PYTHON) $(PYTHONFLAGS) benchmarks/bench_v8_family_lab.py \
		--contexts $${CK_V8_LAB_CONTEXTS:-128,512,1024,2048} \
		--threads $${CK_NUM_THREADS:-20} \
		--decode-tokens $${CK_V8_LAB_DECODE_TOKENS:-64} \
		--prompt-max-tokens $${CK_V8_LAB_OUTPUT_TOKENS:-256} \
		--repetitions $${CK_V8_LAB_REPETITIONS:-3} \
		--profile-limit $${CK_V8_LAB_PROFILE_LIMIT:-3} \
		--output $${CK_V8_LAB_OUTPUT:-/data/cke/results/v8-family-lab/latest} \
		--prepare-runtimes \
		$${CK_V8_LAB_FORCE_PREPARE:+--force-prepare} \
		$${CK_V8_LAB_RESUME:+--resume} \
		$${CK_V8_LAB_PROFILE:+--run-profiles} \
		$${CK_V8_LAB_SYSTEM_PROFILE:+--run-system-profiles}

bench-v8-family-lab-quick: ck-cli-v8
	@echo "Running quick CKE/llama.cpp family lab validation..."
	$(PYTHON) $(PYTHONFLAGS) benchmarks/bench_v8_family_lab.py \
		--model qwen3_06b --contexts 32 --threads $${CK_NUM_THREADS:-20} \
		--decode-tokens 4 --prompt-max-tokens 16 --repetitions 1 \
		--prompt-context 512 \
		--prepare-runtimes \
		--output $${CK_V8_LAB_OUTPUT:-build/v8-family-lab-quick}

profile-v8-prefill-ops-quick: ck-cli-v8
	@echo "Profiling v8 prefill operator costs (quick)..."
	CK_NUM_THREADS=$${CK_NUM_THREADS:-12} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/profile_v8_prefill_ops.py \
		--models $${CK_V8_PROFILE_MODELS:-qwen35-0.8b-q4_k_m,nanbeige4.1-3b-q4_k_m,qwen2-0.5b-q4_k_m} \
		--threads $${CK_NUM_THREADS:-12} \
		--prompt $${CK_V8_PROFILE_PROMPT:-128} \
		--decode $${CK_V8_PROFILE_DECODE:-4} \
		--context-len $${CK_V8_PROFILE_CONTEXT:-1024} \
		--limit $${CK_V8_PROFILE_LIMIT:-10} \
		$${CK_V8_PROFILE_REUSE:+--reuse-runtime} \
		--json-out build/v8_prefill_ops_profile_quick_t$${CK_NUM_THREADS:-12}_p$${CK_V8_PROFILE_PROMPT:-128}.json

qwen3vl-ocr-perf-pipeline:
	@echo "Running deterministic Qwen3-VL OCR perf pipeline..."
	CK_NUM_THREADS=$${CK_NUM_THREADS:-20} OMP_NUM_THREADS=1 \
		$(PYTHON) $(PYTHONFLAGS) benchmarks/qwen3vl_ocr_perf_pipeline.py \
		--threads $${CK_NUM_THREADS:-20} \
		--image-tokens $${CK_QWEN3VL_OCR_IMAGE_TOKENS:-1024} \
		--context-len $${CK_QWEN3VL_OCR_CONTEXT:-1536} \
		--max-tokens $${CK_QWEN3VL_OCR_MAX_TOKENS:-8} \
		$${CK_ENABLE_Q80_FP32_M4N4:+--enable-q80-m4n4} \
		$${CK_ENABLE_Q4K_GATEUP_SWIGLU_X16:+--enable-q4-gateup-x16} \
		$${CK_Q4K_X16_CHUNK4:+--enable-q4-chunk4} \
		$${CK_ATTENTION_QBLOCK4:+--enable-attention-qblock4} \
		$${CK_QWEN3VL_OCR_BASELINE:+--baseline $$CK_QWEN3VL_OCR_BASELINE} \
		--json-out build/qwen3vl_ocr_perf_pipeline.json \
		--md-out build/qwen3vl_ocr_perf_pipeline.md

qwen3vl-ocr-perf-analyze:
	@echo "Analyzing existing Qwen3-VL OCR perf JSON..."
	$(PYTHON) $(PYTHONFLAGS) benchmarks/qwen3vl_ocr_perf_pipeline.py \
		--analyze-existing $${CK_QWEN3VL_OCR_ANALYZE_JSON:-build/v8_qwen3vl_ocr_large_q80m4n4_gatex16_t20.json} \
		$${CK_QWEN3VL_OCR_BASELINE:+--baseline $$CK_QWEN3VL_OCR_BASELINE} \
		--json-out build/qwen3vl_ocr_perf_pipeline.json \
		--md-out build/qwen3vl_ocr_perf_pipeline.md

.PHONY: test-threadpool-parity test-threadpool-parity-quick test-threadpool-parity-verbose bench-q4k-dispatch-matrix bench-q4k-dispatch-matrix-quick bench-q4k-gateup-swiglu-x16-chunk4-quick bench-qwen3vl-encoder-attention bench-q8-0-fp32-gemm bench-q8-0-fp32-gemm-quick test-q6k-prefill-tile-bench test-q6k-prefill-tile-bench-quick test-q6k-prefill-routing-exact test-q6k-prefill-dispatch-sweep test-q6k-prefill-dispatch-sweep-quick test-q6k-prefill-dispatch-sweep-avx2 test-q6k-prefill-thread-sweep-quick test-q4-q5-prefill-dispatch-sweep test-q4-q5-prefill-thread-sweep-quick profile-v8-prefill-perf-stat test-v8-decoder-matrix test-v8-decoder-matrix-quick test-v8-xeon-decoder-family-sweep test-v8-template-circuit-audit v8-model-kernel-inspect test-v8-gemma4-assistant-e2e test-v8-qwen3vl-e2e-smoke test-v8-qwen3vl-ocr-smoke test-v8-gemma4-vision-smoke test-v8-vision-smoke test-v8-model-smoke test-v8-qwen36-contract test-v8-xeon-family-contracts test-v8-xeon-highmem test-v8-qwen36-highmem test-v8-gemma4-highmem test-v8-nemotron9-highmem test-v8-glm4-highmem test-v8-kimi-highmem bench-v8-qwen3vl-ocr bench-v8-qwen3vl-ocr-quick bench-v8-qwen3vl-ocr-fast profile-v8-prefill-ops profile-v8-prefill-ops-quick qwen3vl-ocr-perf-pipeline qwen3vl-ocr-perf-analyze qwen3vl-encoder-prefix-parity

# =============================================================================
# GEMM AVX Benchmark: _avx (SSE4.1) vs _ref (scalar)
# =============================================================================
# Measures speedup of the SSE4.1-based gemm_nt_q8_0_q8_0_avx kernel over the
# scalar _ref fallback. Verifies parity and confirms dispatch routing.
#
# Targets:
#   make test-gemm-avx-bench       Full benchmark (5 configs, 5 iters each)
#   make test-gemm-avx-bench-quick Quick parity + benchmark (3 configs, 3 iters)

GEMM_AVX_BENCH_BIN := $(BUILD_DIR)/test_gemm_avx_bench
HEAD_MAJOR_Q5_LLAMA_BENCH_BIN := $(BUILD_DIR)/test_head_major_q5_llama_bench

$(GEMM_AVX_BENCH_BIN): $(LIB) tests/test_gemm_avx_bench.c
	@mkdir -p $(BUILD_DIR)
	$(CC) -O3 -march=native -Iinclude \
		tests/test_gemm_avx_bench.c \
		-L$(BUILD_DIR) -lckernel_engine -lm \
		-Wl,-rpath,$(BUILD_DIR) \
		-o $(GEMM_AVX_BENCH_BIN)

test-gemm-avx-bench: $(GEMM_AVX_BENCH_BIN)
	@echo "Running GEMM Q8_0 AVX vs scalar benchmark (full)..."
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(GEMM_AVX_BENCH_BIN)

test-gemm-avx-bench-quick: $(GEMM_AVX_BENCH_BIN)
	@echo "Running GEMM Q8_0 AVX vs scalar benchmark (quick)..."
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(GEMM_AVX_BENCH_BIN) --quick

.PHONY: test-gemm-avx-bench test-gemm-avx-bench-quick

$(HEAD_MAJOR_Q5_LLAMA_BENCH_BIN): $(LIB) tests/test_head_major_q5_llama_bench.cpp
	@mkdir -p $(BUILD_DIR)
	$(BENCH_CXX) -O3 -march=native \
		-Iinclude -I$(LLAMA_CPP_DIR)/ggml/include -I$(LLAMA_CPP_DIR)/ggml/src \
		-I$(LLAMA_CPP_DIR)/ggml/src/ggml-cpu \
		-I$(LLAMA_CPP_DIR)/llama.cpp/ggml/include \
		-I$(LLAMA_CPP_DIR)/llama.cpp/ggml/src \
		-I$(LLAMA_CPP_DIR)/llama.cpp/ggml/src/ggml-cpu \
		tests/test_head_major_q5_llama_bench.cpp \
		-L$(BUILD_DIR) -lckernel_engine \
		-L$(LLAMA_CPP_DIR)/build/bin -lggml-cpu -lggml-base -lggml \
		-lm -lpthread -ldl \
		-Wl,-rpath,$(BUILD_DIR) \
		-Wl,-rpath,$(LLAMA_CPP_ABS)/build/bin \
		-o $(HEAD_MAJOR_Q5_LLAMA_BENCH_BIN)

test-head-major-q5-vs-llama: $(HEAD_MAJOR_Q5_LLAMA_BENCH_BIN)
	@echo "Running head-major Q5 CK vs llama.cpp benchmark (full)..."
	LD_LIBRARY_PATH=$(BUILD_DIR):$(LLAMA_CPP_DIR)/build/bin:$$LD_LIBRARY_PATH $(HEAD_MAJOR_Q5_LLAMA_BENCH_BIN)

test-head-major-q5-vs-llama-quick: $(HEAD_MAJOR_Q5_LLAMA_BENCH_BIN)
	@echo "Running head-major Q5 CK vs llama.cpp benchmark (quick)..."
	LD_LIBRARY_PATH=$(BUILD_DIR):$(LLAMA_CPP_DIR)/build/bin:$$LD_LIBRARY_PATH $(HEAD_MAJOR_Q5_LLAMA_BENCH_BIN) --quick

.PHONY: test-head-major-q5-vs-llama test-head-major-q5-vs-llama-quick

# =============================================================================
# Gated DeltaNet ISA benchmark
# =============================================================================
# Targets:
#   make test-deltanet-avx-bench       Full benchmark (4 configs, 15 iters each)
#   make test-deltanet-avx-bench-quick Quick parity + benchmark (3 configs, 5 iters)

DELTANET_AVX_BENCH_BIN := $(BUILD_DIR)/test_deltanet_avx_bench

$(DELTANET_AVX_BENCH_BIN): $(LIB) tests/test_deltanet_avx_bench.c
	@mkdir -p $(BUILD_DIR)
	$(CC) -O3 -march=native -Iinclude \
		tests/test_deltanet_avx_bench.c \
		-L$(BUILD_DIR) -lckernel_engine -lm \
		-Wl,-rpath,$(BUILD_DIR) \
		-o $(DELTANET_AVX_BENCH_BIN)

test-deltanet-avx-bench: $(DELTANET_AVX_BENCH_BIN)
	@echo "Running Gated DeltaNet ISA benchmark (full)..."
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(DELTANET_AVX_BENCH_BIN)

test-deltanet-avx-bench-quick: $(DELTANET_AVX_BENCH_BIN)
	@echo "Running Gated DeltaNet ISA benchmark (quick)..."
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(DELTANET_AVX_BENCH_BIN) --quick

.PHONY: test-deltanet-avx-bench test-deltanet-avx-bench-quick

# =============================================================================
# Gated DeltaNet benchmark: CK vs llama.cpp
# =============================================================================
# Targets:
#   make test-deltanet-vs-llamacpp-bench       Full benchmark (4 configs)
#   make test-deltanet-vs-llamacpp-bench-quick Quick benchmark (3 configs)

DELTANET_LLAMA_BENCH_BIN := $(BUILD_DIR)/test_deltanet_vs_llamacpp_bench

$(DELTANET_LLAMA_BENCH_BIN): $(LIB) $(LLAMA_KERNEL_TEST) tests/test_deltanet_vs_llamacpp_bench.c
	@mkdir -p $(BUILD_DIR)
	$(CC) -O3 -march=native -Iinclude \
		tests/test_deltanet_vs_llamacpp_bench.c \
		-L$(BUILD_DIR) -lckernel_engine \
		-L$(LLAMA_CPP_DIR) -lggml_kernel_test \
		-lm -lpthread \
		-Wl,-rpath,$(PWD)/$(BUILD_DIR) \
		-Wl,-rpath,$(LLAMA_CPP_ABS) \
		-o $(DELTANET_LLAMA_BENCH_BIN)

test-deltanet-vs-llamacpp-bench: $(DELTANET_LLAMA_BENCH_BIN)
	@echo "Running Gated DeltaNet benchmark (CK vs llama.cpp)..."
	LD_LIBRARY_PATH=$(BUILD_DIR):$(LLAMA_CPP_DIR):$$LD_LIBRARY_PATH $(DELTANET_LLAMA_BENCH_BIN)

test-deltanet-vs-llamacpp-bench-quick: $(DELTANET_LLAMA_BENCH_BIN)
	@echo "Running Gated DeltaNet benchmark (CK vs llama.cpp, quick)..."
	LD_LIBRARY_PATH=$(BUILD_DIR):$(LLAMA_CPP_DIR):$$LD_LIBRARY_PATH $(DELTANET_LLAMA_BENCH_BIN) --quick

.PHONY: test-deltanet-vs-llamacpp-bench test-deltanet-vs-llamacpp-bench-quick

# =============================================================================
# OpenMP GEMV Profiling (serial vs parallel)
# =============================================================================
# Full profiling suite: perf stat, flamegraph, cachegrind, VTune, massif
#
# Targets:
#   make test-profile-full              All profiling tools
#   make test-profile-perf              perf stat only (HW counters)
#   make test-profile-flamegraph        Flamegraph comparison
#   make test-profile-cachegrind        Cache behavior analysis
#   make test-profile-vtune             Intel VTune analysis
#   make test-profile-massif            Heap memory profiling

test-profile-full: $(GEMV_OMP_BIN)
	@echo "Running full profiling suite (serial vs OpenMP GEMV)..."
	@./scripts/profile_gemv_omp.sh all

test-profile-perf: $(GEMV_OMP_BIN)
	@echo "Running perf stat comparison..."
	@./scripts/profile_gemv_omp.sh perf

test-profile-flamegraph: $(GEMV_OMP_BIN)
	@echo "Generating serial vs OpenMP flamegraphs..."
	@./scripts/profile_gemv_omp.sh flamegraph

test-profile-cachegrind: $(GEMV_OMP_BIN)
	@echo "Running cachegrind comparison..."
	@./scripts/profile_gemv_omp.sh cachegrind

test-profile-vtune: $(GEMV_OMP_BIN)
	@echo "Running VTune analysis..."
	@./scripts/profile_gemv_omp.sh vtune

test-profile-massif: $(GEMV_OMP_BIN)
	@echo "Running heap profiling comparison..."
	@./scripts/profile_gemv_omp.sh massif

.PHONY: test-profile-full test-profile-perf test-profile-flamegraph
.PHONY: test-profile-cachegrind test-profile-vtune test-profile-massif

all-tests: $(LIB)
	$(MAKE) test
	$(MAKE) layer-parity-scalar TOL=$(ALL_TEST_LAYER_TOL) ARGS="$(ALL_TEST_LAYER_ARGS)"
	$(MAKE) tiny-parity

# Comprehensive test suite (scripts/run_all_tests.sh)
test-quick: $(LIB)
	@./scripts/run_all_tests.sh quick

test-full: $(LIB)
	@./scripts/run_all_tests.sh full

test-stress: $(LIB)
	@./scripts/run_all_tests.sh stress

# Profiling targets
PROFILE_CFLAGS := -O0 -g
PROFILE_PERF_CFLAGS := -O3 -fno-omit-frame-pointer -g
FLASH_ATTN_TK ?= 8192
FLASH_ATTN_H ?= 4
FLASH_ATTN_HKV ?= 4
FLASH_ATTN_DH ?= 64
FLASH_ATTN_ITERS ?= 200
FLASH_ATTN_WARMUP ?= 20
FLASH_ATTN_THREADS ?= $(shell nproc 2>/dev/null || echo 1)

profile-memory: $(BUILD_DIR)
	@echo "Building with debug symbols..."
	$(MAKE) -B $(LIB) CFLAGS="$(PROFILE_CFLAGS) -fPIC $(OPENMP_FLAG) $(WARNING_FLAGS) $(AVX_FLAGS) $(INCLUDES)"
	$(MAKE) tiny-e2e
	@echo "Running Valgrind memcheck..."
	valgrind --leak-check=full --show-leak-kinds=all --track-origins=yes \
		--suppressions=valgrind.supp \
		./build/tiny_model --model-weights build/tiny_weights.bin \
		--tokens build/tiny_tokens.bin --out-logits build/tiny_logits.bin

profile-heap: $(BUILD_DIR)
	@echo "Building with debug symbols..."
	$(MAKE) -B $(LIB) CFLAGS="$(PROFILE_CFLAGS) -fPIC $(OPENMP_FLAG) $(WARNING_FLAGS) $(AVX_FLAGS) $(INCLUDES)"
	$(MAKE) tiny-e2e
	@echo "Running Valgrind massif..."
	valgrind --tool=massif --pages-as-heap=yes --massif-out-file=$(BUILD_DIR)/massif.out \
		./build/tiny_model --model-weights build/tiny_weights.bin \
		--tokens build/tiny_tokens.bin --out-logits build/tiny_logits.bin
	@echo "Heap profile saved to $(BUILD_DIR)/massif.out"
	@echo "View with: ms_print $(BUILD_DIR)/massif.out"

profile-cpu: $(BUILD_DIR)
	@echo "Building with frame pointers..."
	$(MAKE) -B $(LIB) CFLAGS="$(PROFILE_PERF_CFLAGS) -fPIC $(OPENMP_FLAG) $(WARNING_FLAGS) $(AVX_FLAGS) $(INCLUDES)"
	$(MAKE) tiny-e2e
	@echo "Recording with perf..."
	perf record -g -F 99 -o $(BUILD_DIR)/perf.data \
		./build/tiny_model --model-weights build/tiny_weights.bin \
		--tokens build/tiny_tokens.bin --out-logits build/tiny_logits.bin
	@echo "Profile saved to $(BUILD_DIR)/perf.data"
	perf report -i $(BUILD_DIR)/perf.data --stdio --sort=overhead | head -30

profile-flash-attn: $(BUILD_DIR)
	@echo "Building with frame pointers..."
	$(MAKE) -B $(LIB) CFLAGS="$(PROFILE_PERF_CFLAGS) -fPIC $(OPENMP_FLAG) $(WARNING_FLAGS) $(AVX_FLAGS) $(INCLUDES)"
	@echo "Building flash attention microbenchmark..."
	$(CC) $(PROFILE_PERF_CFLAGS) -march=native $(AVX_FLAGS) $(SSSE3_FLAGS) -Iinclude \
		benchmarks/perf_flash_attn_micro.c -L$(BUILD_DIR) -lckernel_engine -lm \
		-o $(BUILD_DIR)/perf_flash_attn_micro
	@echo "Recording with perf..."
	CK_NUM_THREADS=$(FLASH_ATTN_THREADS) LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH \
		perf record -g -F 99 -o $(BUILD_DIR)/perf_flash_attn.perf \
		$(BUILD_DIR)/perf_flash_attn_micro $(FLASH_ATTN_TK) $(FLASH_ATTN_H) $(FLASH_ATTN_HKV) \
		$(FLASH_ATTN_DH) $(FLASH_ATTN_ITERS) $(FLASH_ATTN_WARMUP)
	@echo "Profile saved to $(BUILD_DIR)/perf_flash_attn.perf"
	perf report -i $(BUILD_DIR)/perf_flash_attn.perf --stdio --sort=overhead | head -30

# =============================================================================
# VTune Profiling (Intel Performance Analysis)
# =============================================================================
# Requires: Intel oneAPI VTune (source /opt/intel/oneapi/setvars.sh)

vtune-hotspots:
	@./scripts/vtune_profile.sh hotspots

vtune-memory:
	@./scripts/vtune_profile.sh memory-access

vtune-uarch:
	@./scripts/vtune_profile.sh uarch

vtune-compare:
	@./scripts/vtune_profile.sh compare

vtune-full:
	@./scripts/vtune_profile.sh full

# =============================================================================
# DRAM/Cache Measurement (Fusion Validation)
# =============================================================================
# Measures LLC misses to validate fusion reduces DRAM access

measure-dram:
	@./scripts/measure_dram.sh baseline

measure-dram-fused:
	@./scripts/measure_dram.sh fused

measure-dram-compare:
	@./scripts/measure_dram.sh compare

FLAMEGRAPH_DIR ?= $(HOME)/Programs/FlameGraph

flamegraph: $(BUILD_DIR)/perf.data
	@echo "Generating flamegraph..."
	perf script -i $(BUILD_DIR)/perf.data | $(FLAMEGRAPH_DIR)/stackcollapse-perf.pl | $(FLAMEGRAPH_DIR)/flamegraph.pl > $(BUILD_DIR)/flamegraph.svg
	@echo "Flamegraph saved to $(BUILD_DIR)/flamegraph.svg"

profile-cache: $(BUILD_DIR)
	@echo "Building with debug symbols..."
	$(MAKE) -B $(LIB) CFLAGS="$(PROFILE_CFLAGS) -fPIC $(OPENMP_FLAG) $(WARNING_FLAGS) $(AVX_FLAGS) $(INCLUDES)"
	$(MAKE) tiny-e2e
	@echo "Running Valgrind cachegrind..."
	valgrind --tool=cachegrind --cachegrind-out-file=$(BUILD_DIR)/cachegrind.out \
		./build/tiny_model --model-weights build/tiny_weights.bin \
		--tokens build/tiny_tokens.bin --out-logits build/tiny_logits.bin
	@echo "Cache profile saved to $(BUILD_DIR)/cachegrind.out"
	@echo "View with: cg_annotate $(BUILD_DIR)/cachegrind.out"

small-e2e: $(IR_DEMO) $(LIB)
	$(PYTHON) $(PYTHONFLAGS) scripts/gen_random_bump.py --config $(SMALL_CONFIG) --output $(BUILD_DIR)/small_weights.bin
	$(PYTHON) $(PYTHONFLAGS) scripts/gen_random_tokens.py --config $(SMALL_CONFIG) --output $(BUILD_DIR)/small_tokens.bin
	./$(IR_DEMO) $(SMALL_CONFIG) --emit $(BUILD_DIR)/small_generated.c
	$(CC) $(CFLAGS) -Iinclude $(BUILD_DIR)/small_generated.c $$(cat $(BUILD_DIR)/small_generated.c.kernels) -o $(BUILD_DIR)/small_model -lm
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(BUILD_DIR)/small_model \
	  --model-weights $(BUILD_DIR)/small_weights.bin \
	  --tokens $(BUILD_DIR)/small_tokens.bin \
	  --out-logits $(BUILD_DIR)/small_logits.bin

# ═══════════════════════════════════════════════════════════════════════════════
# VERSION INFO
# ═══════════════════════════════════════════════════════════════════════════════

version:
	@echo ""
	@echo "╔══════════════════════════════════════════════════════════════════════════╗"
	@echo "║  C-Kernel-Engine - Current Version: v5 (Explicit Unrolled Codegen)       ║"
	@echo "╚══════════════════════════════════════════════════════════════════════════╝"
	@echo ""
	@echo "  Quick Start (v5 - Recommended):"
	@echo "    python scripts/ck_run_v5.py run hf://Qwen/Qwen2-0.5B-Instruct-GGUF/qwen2-0_5b-instruct-q4_k_m.gguf"
	@echo ""
	@echo "  Or interactive chat:"
	@echo "    python scripts/ck_chat.py ~/.cache/ck-engine-v5/models/<model>"
	@echo ""
	@echo "  For version history: make version-history"
	@echo "  For all targets:     make help"
	@echo ""

version-history:
	@echo ""
	@echo "╔══════════════════════════════════════════════════════════════════════════╗"
	@echo "║                    C-Kernel-Engine Version History                        ║"
	@echo "╚══════════════════════════════════════════════════════════════════════════╝"
	@echo ""
	@echo "  ┌────────┬─────────────────────────────────────────────────────────────┐"
	@echo "  │ v5     │ CURRENT - Explicit Unrolled Codegen                         │"
	@echo "  │ (2024) │ • Per-layer functions (qwen2_layer_0_decode, ...)           │"
	@echo "  │        │ • Mixed quant support (Q4_K, Q6_K per tensor)               │"
	@echo "  │        │ • Debug/parity hooks for llama.cpp comparison               │"
	@echo "  │        │ • make v5, make demo-v5, python scripts/ck_run_v5.py        │"
	@echo "  ├────────┼─────────────────────────────────────────────────────────────┤"
	@echo "  │ v4     │ LEGACY - Graph-based IR with lowering                       │"
	@echo "  │        │ • GGUF support, Q4_K quantization                           │"
	@echo "  │        │ • make ir-v4, make ir-v4-q4k                                │"
	@echo "  │        │ • Deprecated: use v5 for new projects                       │"
	@echo "  ├────────┼─────────────────────────────────────────────────────────────┤"
	@echo "  │ v2     │ LEGACY - JSON IR with Python codegen                        │"
	@echo "  │        │ • HuggingFace config → IR → C runtime                       │"
	@echo "  │        │ • make ir-v2, make emit-v2                                  │"
	@echo "  │        │ • Deprecated: use v5 for new projects                       │"
	@echo "  ├────────┼─────────────────────────────────────────────────────────────┤"
	@echo "  │ v1     │ LEGACY - Original C codegen                                 │"
	@echo "  │        │ • Direct config → C skeleton                                │"
	@echo "  │        │ • make ck, make emit                                        │"
	@echo "  │        │ • Deprecated: use v5 for new projects                       │"
	@echo "  └────────┴─────────────────────────────────────────────────────────────┘"
	@echo ""
	@echo "  Quantization Formats Supported:"
	@echo "    K-Quants (recommended): Q4_K, Q6_K, Q8_K"
	@echo "    Legacy: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0"
	@echo ""
	@echo "  Parity Testing:"
	@echo "    make llamacpp-parity    - Compare vs llama.cpp/ggml"
	@echo "    make test-attention-sliding - Sliding-window kernel contract"
	@echo "    make layer-parity       - Compare vs PyTorch"
	@echo ""

help:
	@echo "C-Kernel-Engine Make targets:"
	@echo "  make server-discover  Find native C serving policy and verification commands"
	@echo "  make xray-discover    Find X-Ray tools by XRAY_QUERY or use XRAY_FORMAT=json"
	@echo ""
	@echo "  ┌─────────────────────────────────────────────────────────────────────┐"
	@echo "  │  QUICK START (v5 - Recommended)                                     │"
	@echo "  └─────────────────────────────────────────────────────────────────────┘"
	@echo "  make version          Show current version and quick start"
	@echo "  make v5               Show v5 pipeline documentation"
	@echo "  make demo-v5          Run Qwen2-0.5B v5 demo"
	@echo "  python scripts/ck_run_v5.py run <gguf-url-or-path>"
	@echo ""
	@echo "  ┌─────────────────────────────────────────────────────────────────────┐"
	@echo "  │  V6.6 PIPELINE                                                      │"
	@echo "  └─────────────────────────────────────────────────────────────────────┘"
	@echo "  make v6.6            Build v6.6 artifacts"
	@echo "  make v6.6-e2e        Manual E2E sweep (Qwen2/Qwen3/Gemma)"
	@echo "  make v6.6-validate-contracts   Static tooling contract checks"
	@echo "  make v6.6-kernel-map-gate      Kernel-map generator/test/registry gate"
	@echo "  make v6.6-validate-matrix      Dynamic 3-model build matrix (Gemma/Qwen2/Qwen3)"
	@echo "  make v6.6-validate-matrix-nightly  Nightly matrix (skip static preflight + retries)"
	@echo "  make v6.6-validate-matrix-smoke  Matrix + smoke checks"
	@echo "  make v6.6-validate-parity-matrix  Parity matrix (runtime-optional)"
	@echo "  make v6.6-validate-parity-matrix-required  Strict parity matrix (runtime-required)"
	@echo "  make v6.6-validate-longdecode  256-token long-decode stability matrix"
	@echo "  make v6.6-gate       Required v6.6 release gate"
	@echo "  make v6.6-memory-signoff  Emit memory_signoff.json (planner + advanced + KV)"
	@echo "  make v6.6-perf-gate  Perf gate (CK_PROFILE + perf stat + flamegraph + budget checks)"
	@echo "     budget env knobs: CK_V66_PERF_MIN_DECODE_TOK_S, CK_V66_PERF_MIN_IPC, CK_V66_PERF_MAX_CACHE_MISS_RATE, CK_V66_PERF_MAX_BRANCH_MISS_RATE"
	@echo "     runtime mode: V66_PERF_RUNTIME=python|cli  (default: cli)"
	@echo "     chat template: V66_CHAT_TEMPLATE=auto|none|qwen|gemma"
	@echo "     vtune capture: V66_WITH_VTUNE=1|0  (default: 1)"
	@echo "     prep/compile: V66_PREP_WITH_PYTHON=1|0, V66_FORCE_COMPILE=1|0  (defaults: 1,1)"
	@echo "     advanced passthrough: V66_RUN_ARGS='--chat-template none', V66_CLI_ARGS='--no-chat-template'"
	@echo "  make v6.6-help       Show v6.6 HF URLs + commands"
	@echo ""
	@echo "  ┌─────────────────────────────────────────────────────────────────────┐"
	@echo "  │  V8 TRAINING AND LEGACY V7                                          │"
	@echo "  └─────────────────────────────────────────────────────────────────────┘"
	@echo "  make regression-training-fast  v8 gradient and kernel checks"
	@echo "  make regression-training-full  Add the v8 decoder and composition matrix"
	@echo "  make v7-help         Show v7 commands and scope"
	@echo "  make v7-validate-contracts  Static v7 contract checks"
	@echo "  make v7-parity-1tok  Deterministic fp32 1-token parity (C vs PyTorch)"
	@echo "  make v7-gate         Manual legacy correctness gate"
	@echo "  make v7              Alias for v7-gate"
	@echo ""
	@echo "  ┌─────────────────────────────────────────────────────────────────────┐"
	@echo "  │  BUILD                                                              │"
	@echo "  └─────────────────────────────────────────────────────────────────────┘"
	@echo "  make                  Build full engine library ($(LIB))"
	@echo "  make test-libs        Build per-kernel shared libraries"
	@echo "  make ck-cli           Build CLI orchestrator"
	@echo ""
	@echo "  ┌─────────────────────────────────────────────────────────────────────┐"
	@echo "  │  TESTING                                                            │"
	@echo "  └─────────────────────────────────────────────────────────────────────┘"
	@echo "  make test             Run core kernel tests"
	@echo "  make regression-fast  Run promoted v8 family smoke/coherence regression suite"
	@echo "  make regression-fast-arm  Run ARM-focused v8 fast regression suite (context <= 100)"
	@echo "  make v8-regression-fast  Run explicit v8 fast regression suite"
	@echo "  make v7-regression-fast  Run legacy v7 fast regression suite"
	@echo "  make regression-full  Run family regression suite with stitch/parity triage"
	@echo "  make regression-family FAMILY=qwen35  Run regression debug for one family"
	@echo "  make test-attention-sliding  Run sliding-window kernel contract test"
	@echo "  make test-quant       Run quantization kernel tests"
	@echo "  make test-bf16        Run BF16 kernel tests"
	@echo "  make showtests        Show ALL available test targets"
	@echo "  make nightly          Run full test suite"
	@echo ""
	@echo "  Parity Tests:"
	@echo "  make layer-parity         PyTorch parity (fp32/bf16)"
	@echo "  make llamacpp-parity      llama.cpp parity (Q4_K)"
	@echo "  make llamacpp-parity-full llama.cpp kernel parity suite"
	@echo "  make llamacpp-parity-stitched v8 Qwen3-VL stitched parity harness"
	@echo "  make test-qwen3vl-strict-attn-oracle-build verify stitched parity oracle build"
	@echo "  make llamacpp-e2e         llama.cpp end-to-end compatibility suite"
	@echo "  make smollm-train-parity  Full training parity"
	@echo ""
	@echo "  ┌─────────────────────────────────────────────────────────────────────┐"
	@echo "  │  QUANTIZATION                                                       │"
	@echo "  └─────────────────────────────────────────────────────────────────────┘"
	@echo "  make gguf-inspect GGUF=path   Inspect GGUF tensor dtypes"
	@echo "  make gguf-list GGUF=path      List all GGUF tensors"
	@echo "  make gguf-to-bump GGUF=path   Convert GGUF → bump weights"
	@echo ""
	@echo "  ┌─────────────────────────────────────────────────────────────────────┐"
	@echo "  │  REPORTS & STATUS                                                   │"
	@echo "  └─────────────────────────────────────────────────────────────────────┘"
	@echo "  make report           Comprehensive status report"
	@echo "  make version          Current version info"
	@echo "  make version-history  All versions and their features"
	@echo "  make show_config      System hardware topology"
	@echo ""
	@echo "  ┌─────────────────────────────────────────────────────────────────────┐"
	@echo "  │  LEGACY VERSIONS (see: make version-history)                        │"
	@echo "  └─────────────────────────────────────────────────────────────────────┘"
	@echo "  make ir-v4 ...        v4 pipeline (deprecated)"
	@echo "  make ir-v2 ...        v2 pipeline (deprecated)"
	@echo "  make emit ...         v1 pipeline (deprecated)"
	@echo ""
	@echo "  ┌─────────────────────────────────────────────────────────────────────┐"
	@echo "  │  PROFILING                                                          │"
	@echo "  └─────────────────────────────────────────────────────────────────────┘"
	@echo "  make profile-memory   Valgrind memcheck"
	@echo "  make profile-cpu      perf CPU profiler"
	@echo "  make profile-flash-attn  perf flash-attn microbench"
	@echo "  make profile-cache    Valgrind cachegrind"
	@echo "  make flamegraph       Generate SVG flamegraph"
	@echo "  make bench_gemm       GEMM benchmarks (Native/MKL/PyTorch)"
	@echo ""
	@echo "Interactive Tools:"
	@echo "  make ck-server        Build streaming HTTP server (C-based)"
	@echo ""
	@echo "  make clean            Remove all built libraries"

clean:
	rm -rf $(BUILD_DIR)
	rm -f ~/.cache/ck-engine-v5/models/*/libmodel.so
	rm -f ~/.cache/ck-engine-v5/models/*/model.c
	rm -f ~/.cache/ck-engine-v5/models/*/*.o

# =============================================================================
# Parity Testing: CK vs llama.cpp/ggml
# =============================================================================
# Tests individual CK kernels against llama.cpp's ggml implementations.

# Source files for CK parity library
PARITY_SRCS := src/ck_parity_api.c \
               src/ckernel_strict.c \
               src/cpu_features.c \
               src/ck_threadpool.c \
               src/kernels/dequant_kernels.c \
               src/kernels/gemm_kernels_q4k_q8k.c \
               src/kernels/gemm_kernels_q4k_q8k_avx2.c \
               src/kernels/gemm_kernels_q4k_q8k_vnni.c \
               src/kernels/gemm_kernels_q6k_q8k.c \
               src/kernels/gemm_kernels_q4k_sse.c \
               src/kernels/gemm_kernels_q4k_avx.c \
               src/kernels/gemm_kernels_q5_k.c \
               src/kernels/gemm_kernels_q5_0.c \
               src/kernels/gemm_kernels_q5_0_sse_v2.c \
               src/kernels/gemm_kernels_q5_1.c \
               src/kernels/gemm_kernels_q5_1_q8_1.c \
               src/kernels/gemm_kernels_q8_0.c \
               src/kernels/gemm_kernels_q8_0_q8_0_contract.c \
               src/kernels/gemm_kernels_bf16.c \
               src/kernels/audio_kernels.c src/kernels/audio_filterbank.c src/kernels/audio_fbank_kernels.c \
               src/kernels/qk_norm_kernels.c \
               src/kernels/layernorm_kernels.c \
               src/kernels/gemm_kernels.c \
               src/kernels/gemm_microkernel.c \
               src/kernels/gemm_batch_int8.c \
               src/kernels/quantize_row_q8_k_sse.c \
               src/kernels/quantize_row_q8_k_avx.c \
               src/kernels/quantize_row_q8_k_avx2.c \
               src/kernels/quantize_row_q8_k_avx512.c \
               src/kernels/rmsnorm_kernels.c \
               src/kernels/rope_kernels.c \
               src/kernels/swiglu_kernels.c \
               src/kernels/softmax_kernels.c \
               src/kernels/sigmoid_kernels.c \
	               src/kernels/gelu_kernels.c \
	               src/kernels/geglu_kernels.c \
	               src/kernels/attention_kernels.c \
	               src/kernels/attention_kernels_sliding.c \
	               src/kernels/attention_flash_true.c \
	               src/kernels/ssm_kernels.c \
	               src/kernels/hybrid_attention_kernels.c \
	               src/kernels/recurrent_split_kernels.c \
	               src/kernels/recurrent_gate_kernels.c \
	               src/kernels/recurrent_state_kernels.c \
	               src/kernels/recurrent_qk_norm_kernels.c \
	               src/kernels/recurrent_norm_kernels.c \
	               src/kernels/mamba2_kernels.c \
	               src/kernels/deltanet_kernels.c \
               src/kernels/fused/prefill_fused_gemm.c \
               src/kernels/fused/mega_fused_outproj_mlp_prefill.c \
               src/kernels/fused/gemv_fused_quant_bias.c \
               src/kernels/add_kernels_bf16.c

PARITY_LLAMA_SRCS := $(PARITY_SRCS) \
                     src/kernels/attention_oracle_ggml.c

# Build CK parity testing library
$(LIB_PARITY): $(BUILD_DIR) $(PARITY_SRCS)
	$(CC) $(CFLAGS) -shared -o $@ $(PARITY_SRCS) $(LDFLAGS) -lm -lpthread

libck_parity.so: $(LIB_PARITY)
	@echo "Built CK parity library: $(LIB_PARITY)"

$(LIB_PARITY_LLAMA): $(BUILD_DIR) $(PARITY_LLAMA_SRCS) $(LLAMA_KERNEL_TEST)
	$(CC) $(CFLAGS) -DCK_ENABLE_LLAMA_CPP_PARITY=1 \
		-I$(LLAMA_CPP_DIR)/ggml/include -I$(LLAMA_CPP_DIR)/ggml/src \
		-shared -o $@ $(PARITY_LLAMA_SRCS) $(LDFLAGS) -lm -lpthread

libck_parity_llama.so: $(LIB_PARITY_LLAMA)
	@echo "Built llama.cpp-backed CK parity library: $(LIB_PARITY_LLAMA)"

# Build llama.cpp kernel test library
# Requires llama.cpp to be cloned in llama.cpp/ subdirectory
# Prevent the generic test-kernel-% convenience rule from treating this source
# filename as a requested kernel test target.
third_party/diagnostics/llama.cpp/test-kernel-parity.cpp: ;

$(LLAMA_KERNEL_TEST): third_party/diagnostics/llama.cpp/test-kernel-parity.cpp
	@echo "Building llama.cpp kernel test library..."
	@if [ ! -d "$(LLAMA_CPP_DIR)" ]; then \
		echo "ERROR: llama.cpp not found. Clone it first:"; \
		echo "  git clone https://github.com/ggerganov/llama.cpp llama.cpp"; \
		exit 1; \
	fi
	@if [ ! -f "$(LLAMA_CPP_DIR)/build/bin/libggml.so" ] && [ ! -f "$(LLAMA_CPP_DIR)/build/lib/libggml.so" ]; then \
		echo "Building llama.cpp..."; \
		cd $(LLAMA_CPP_DIR) && mkdir -p build && cd build && cmake .. && make -j$$(nproc); \
	fi
	@# Detect library location (build/bin or build/lib)
	cd $(LLAMA_CPP_DIR) && \
	GGML_LIB_DIR=$$(if [ -f build/bin/libggml.so ]; then echo build/bin; else echo build/lib; fi) && \
	$(CXX) -shared -fPIC -o libggml_kernel_test.so \
		"$(CURDIR)/third_party/diagnostics/llama.cpp/test-kernel-parity.cpp" \
		-I ggml/include -I ggml/src \
		-L $$GGML_LIB_DIR -lggml -lggml-cpu -lggml-base -lm -lpthread \
		-Wl,-rpath,$(LLAMA_CPP_ABS)/$$GGML_LIB_DIR

llama_kernel_test: $(LLAMA_KERNEL_TEST)
	@echo "Built llama.cpp kernel test library: $(LLAMA_KERNEL_TEST)"

# Build both parity libraries
parity-libs: $(LIB_PARITY) $(LLAMA_KERNEL_TEST)
	@echo ""
	@echo "Parity testing libraries built:"
	@echo "  CK:        $(LIB_PARITY)"
	@echo "  llama.cpp: $(LLAMA_KERNEL_TEST)"

# Run kernel parity tests
test-kernels: parity-libs
	@echo ""
	@echo "Running kernel parity tests: CK vs llama.cpp/ggml"
	@echo "=================================================="
	$(PYTHON) $(PYTHONFLAGS) scripts/test_kernels_vs_llamacpp.py --all

# Feed identical pre-quantized activation bytes to both backends. This keeps
# Q4_K/Q6_K dot parity independent of FP32 activation quantization behavior.
test-avx2-llama-quant-oracles: parity-libs
	CK_GEMV_WARMUP=1 CK_GEMV_ITERS=3 \
		$(PYTHON) $(PYTHONFLAGS) unittest/test_gemv_kernels_comprehensive.py --quick

test-avx2-no-vnni-llama-quant-oracles: llama_kernel_test
	@$(MAKE) --no-print-directory -B BUILD_DIR=build_avx2_no_vnni \
		AVX_FLAGS="-xAVX2 -mf16c -mssse3" libck_parity.so
	CK_PARITY_LIB=$(CURDIR)/build_avx2_no_vnni/libck_parity.so \
		CK_GEMV_WARMUP=1 CK_GEMV_ITERS=3 \
		$(PYTHON) $(PYTHONFLAGS) unittest/test_gemv_kernels_comprehensive.py --quick

# Run specific kernel test
test-kernel-%: parity-libs
	$(PYTHON) $(PYTHONFLAGS) scripts/test_kernels_vs_llamacpp.py --kernel $*

.PHONY: libck_parity.so libck_parity_llama.so llama_kernel_test parity-libs test-kernels test-avx2-llama-quant-oracles test-avx2-no-vnni-llama-quant-oracles

# Litmus test for full forward pass parity with PyTorch
# ==============================================================================
TEST_HARNESS_SRCS := src/backend_native.c \
	src/ckernel_alloc.c \
	src/ckernel_ir.c \
	src/ckernel_orchestration.c \
	src/ckernel_registry.c \
	src/cpu_features.c \
	src/kernels/attention_kernels.c \
	src/kernels/attention_decode_fused.c \
	src/kernels/gelu_kernels.c \
	src/kernels/gemm_kernels.c \
	src/kernels/gemm_fused_kernels.c \
	src/kernels/mlp_fused_decode.c \
	src/kernels/fused/prefill_fused_gemm.c \
	src/kernels/fused/mega_fused_attention_avx.c \
	src/kernels/fused/mega_fused_attention_prefill.c \
	src/kernels/fused/mega_fused_attention_prefill_q8_0.c \
	src/kernels/fused/mega_fused_outproj_mlp_prefill.c \
	src/kernels/fused/gemv_fused_quant_bias.c \
	src/kernels/gemm_head_major_output.c \
	src/kernels/layout_kernels.c \
	src/kernels/gemm_microkernel.c \
	src/kernels/hybrid_attention_kernels.c \
	src/kernels/layernorm_kernels.c \
	src/kernels/mlp_kernels.c \
	src/kernels/rmsnorm_kernels.c \
	src/kernels/sigmoid_kernels.c \
	src/kernels/relu_kernels.c \
	src/kernels/softmax_kernels.c \
	src/kernels/swiglu_kernels.c \
	src/kernels/rope_kernels.c

.PHONY: litmus-test

litmus-test:
	@echo "--- [Step 1] Generating C Runtime Code ---"
	@make emit OUT=build/generated_model.c
	@echo "\n--- [Step 2] Generating PyTorch Reference Data ---"
	$(PYTHON) $(PYTHONFLAGS) unittest/generate_reference_data.py
	@echo "\n--- [Step 3] Compiling C Test Harness ---"
	$(CC) $(CFLAGS) -Iinclude test_forward_pass.c build/generated_model.c $(TEST_HARNESS_SRCS) -o build/test_forward_pass -lm -lpthread -lrt
	@echo "Compilation complete: build/test_forward_pass"
	@echo "\n--- [Step 4] Running C Test Harness ---"
	./build/test_forward_pass
	@echo "\n--- [Step 5] Comparing C output with PyTorch reference ---"
	$(PYTHON) $(PYTHONFLAGS) unittest/compare_outputs.py

# ============================================================================
# Interactive CLI and Server Tools
# ============================================================================

CK_TOKENIZER := src/ck_tokenizer.c
CK_SERVER := tools/ck_server.c
CK_CLI := tools/ck.c
CK_CLI_V4 := version/legacy/v6.6/tools/ck_v4.c
CK_CLI_V6 := src/v6/ck_cli_v6.c
CK_CLI_V65 := src/v6.5/ck_cli_v6.5.c
CK_CLI_V66 := version/legacy/v6.6/src/ck_cli_v6.6.c
CK_CLI_V7 := version/v7/src/ck_cli_v7.c
CK_CLI_V8 := version/v8/src/ck_cli_v8.c version/v8/src/ck_session_state_v8.c version/v8/src/ck_repl_v8.c
$(BUILD_DIR)/ck-host-v8 $(BUILD_DIR)/ck-cli-v8 $(BUILD_DIR)/libck_session_v8.so: version/v8/src/ck_session_internal_v8.h version/v8/src/ck_repl_v8.h
.PHONY: test-cli-chat-v8
test-cli-chat-v8: ck-cli-v8
	$(PYTHON) -m unittest tests.test_v8_cli_chat_contract

test-native-session-v8 test-native-responses-v8: test-cli-chat-v8
CK_AUDIO_TRANSCRIBE_V8 := version/v8/src/ck_audio_transcribe_v8.c
CK_AUDIO_ENCODER_DECODER_TRANSCRIBE_V8 := version/v8/src/ck_audio_encoder_decoder_transcribe_v8.c
CK_SAMPLER_V8 := version/v8/src/ck_sampler_v8.c
CK_BPE_TRAIN_V8 := version/v8/src/ck_bpe_train.c

# Main orchestrator (ck run, ck list, etc.)
# Suppress format-truncation warnings - paths are validated at runtime
$(BUILD_DIR)/ck: $(BUILD_DIR) $(CK_CLI)
	$(CC) -O2 -Wall -Wno-format-truncation -Wno-stringop-truncation -o $@ $(CK_CLI) -ldl -lm

# v4 CLI (builder/orchestrator)
$(BUILD_DIR)/ck-v4: $(BUILD_DIR) $(CK_CLI_V4)
	$(CC) -O2 -Wall -Wno-format-truncation -Wno-stringop-truncation -o $@ $(CK_CLI_V4) -lm

# Build CLI with all dependencies (library + IR tool)
ck-cli: $(LIB) $(IR_DEMO) $(BUILD_DIR)/ck
	@echo ""
	@echo "  C-Kernel-Engine CLI built: $(BUILD_DIR)/ck"
	@echo "  Dependencies:"
	@echo "    - $(LIB)"
	@echo "    - $(IR_DEMO)"
	@echo ""
	@echo "  Usage:"
	@echo "    ./$(BUILD_DIR)/ck run HuggingFaceTB/SmolLM-135M"
	@echo "    ./$(BUILD_DIR)/ck run https://huggingface.co/Qwen/Qwen2-0.5B --server"
	@echo "    ./$(BUILD_DIR)/ck list"
	@echo "    ./$(BUILD_DIR)/ck help"
	@echo ""
	@echo "  To install system-wide:"
	@echo "    sudo cp $(BUILD_DIR)/ck /usr/local/bin/"
	@echo ""

$(BUILD_DIR)/ck-cli-v5: src/ck_cli_v5.c src/ck_tokenizer_v2.c $(LIB)
	$(CC) $(CFLAGS) -o $@ src/ck_cli_v5.c src/ck_tokenizer_v2.c -L$(BUILD_DIR) -lckernel_engine -ldl -lpthread -Wl,-rpath,$(BUILD_DIR)

ck-cli-v5-native: $(BUILD_DIR)/ck-cli-v5
	@echo "Native V5 CLI built: $<"

$(BUILD_DIR)/ck-cli-v6: $(CK_CLI_V6) $(LIB_TOKENIZER)
	$(CC) $(CFLAGS) -o $@ $(CK_CLI_V6) -L$(BUILD_DIR) -lckernel_tokenizer -ldl -lpthread -Wl,-rpath,$(BUILD_DIR)

ck-cli-v6: $(BUILD_DIR)/ck-cli-v6
	@echo "Native V6 CLI built: $<"

# v6.5 Native CLI (improved REPL with model discovery, chat templates, sampling)
$(BUILD_DIR)/ck-cli-v6.5: $(CK_CLI_V65) $(LIB_TOKENIZER)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -o $@ $(CK_CLI_V65) -L$(BUILD_DIR) -lckernel_tokenizer -ldl -lpthread -lm -Wl,-rpath,$(BUILD_DIR)

ck-cli-v6.5: $(BUILD_DIR)/ck-cli-v6.5
	@echo ""
	@echo "  $(C_CYAN)C-Kernel-Engine v6.5 CLI$(C_RESET)"
	@echo "  Features: Model discovery, Chat templates, Temperature sampling, REPL"
	@echo ""
	@echo "  Usage:"
	@echo "    ./$(BUILD_DIR)/ck-cli-v6.5 --model qwen           # Auto-discover from cache"
	@echo "    ./$(BUILD_DIR)/ck-cli-v6.5 --list                 # List available models"
	@echo "    ./$(BUILD_DIR)/ck-cli-v6.5 <model.so> <weights.bump>"
	@echo ""

# v6.6 Native CLI (fusion-enabled kernels, cache-aware optimization)
$(BUILD_DIR)/ck-cli-v6.6: $(CK_CLI_V66) $(LIB_TOKENIZER)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -o $@ $(CK_CLI_V66) -L$(BUILD_DIR) -lckernel_tokenizer -ldl -lpthread -lm -Wl,-rpath,$(BUILD_DIR)

ck-cli-v6.6: $(BUILD_DIR)/ck-cli-v6.6
	@echo ""
	@echo "  $(C_CYAN)C-Kernel-Engine v6.6 CLI$(C_RESET)"
	@echo "  Features: Fusion kernels, Cache-aware optimization, FP16 KV cache"
	@echo ""
	@echo "  Usage:"
	@echo "    ./$(BUILD_DIR)/ck-cli-v6.6 --model qwen           # Auto-discover from cache"
	@echo "    ./$(BUILD_DIR)/ck-cli-v6.6 --list                 # List available models"
	@echo "    ./$(BUILD_DIR)/ck-cli-v6.6 <model.so> <weights.bump>"
	@echo ""

# v7 Native CLI
$(BUILD_DIR)/ck-cli-v7: $(CK_CLI_V7) $(LIB_TOKENIZER)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -o $@ $(CK_CLI_V7) -L$(BUILD_DIR) -lckernel_tokenizer -ldl -lpthread -lm -Wl,-rpath,$(BUILD_DIR)

ck-cli-v7: $(BUILD_DIR)/ck-cli-v7
	@echo ""
	@echo "  $(C_CYAN)C-Kernel-Engine v7 CLI$(C_RESET)"
	@echo "  Features: Native runtime profiling path, model discovery, chat templates"
	@echo ""
	@echo "  Usage:"
	@echo "    ./$(BUILD_DIR)/ck-cli-v7 --model qwen"
	@echo "    ./$(BUILD_DIR)/ck-cli-v7 --list"
	@echo "    ./$(BUILD_DIR)/ck-cli-v7 <model.so> <weights.bump>"
	@echo ""

# Native HTTP is opt-in. Keep the regular CLI free of HTTP dependencies.
.PHONY: ck-host-v8 ck-host-bundle-v8
# Keep Python and the build tree on the compiler machine. The host loads
# the generated tokenizer beside the executable through its ORIGIN rpath.
CK_HOST_THINKING ?= auto
ck-host-bundle-v8: ck-host-v8
	@test -n "$(CK_HOST_MODEL)" && test -n "$(CK_HOST_DIR)" || \
		{ echo 'Set CK_HOST_MODEL and CK_HOST_DIR (new directory)' >&2; exit 2; }
	mkdir -- "$(CK_HOST_DIR)"
	version/v8/scripts/cks-v8-run run "$(CK_HOST_MODEL)" --run "$(CK_HOST_DIR)" --thinking-mode "$(CK_HOST_THINKING)" --generate-only --generate-visualizer
	test -s "$(CK_HOST_DIR)/ir_report.html"
	install -m 755 "$(BUILD_DIR)/ck-host-v8" "$(CK_HOST_DIR)/ck-host-v8"
	cd "$(CK_HOST_DIR)" && sha256sum ck-host-v8 libmodel.so libckernel_engine.so libckernel_tokenizer.so weights.bump weights_manifest.map ir_report.html > SHA256SUMS

# Publish independent worker and read-only control contexts beside the compiled run.
.PHONY: ck-host-release-v8 stage-host-release-v8
ck-host-release-v8: ck-host-bundle-v8
	@$(MAKE) --no-print-directory stage-host-release-v8

stage-host-release-v8:
	@test -n "$(CK_HOST_DIR)" || { echo 'Set CK_HOST_DIR to a completed bundle' >&2; exit 2; }
	@$(MAKE) --no-print-directory -C server/control node-adapter
	cd "$(CK_HOST_DIR)" && sha256sum -c SHA256SUMS
	$(PYTHON) -m server.native.stage_worker --host "$(BUILD_DIR)/ck-host-v8" --bundle "$(CK_HOST_DIR)"

ck-host-v8: $(BUILD_DIR)/ck-host-v8
.PHONY: test-checked-composition-v8
# These same suites are included in the sequence and training nightly lanes.
test-checked-composition-v8: test-server-architecture-v8 $(LIB)
	$(PYTHON) -c "import torch"  # Require the independent gradient oracle for certification.
	$(PYTHON) -m pytest -q tests/test_sequence_tensors.py -k 'multi_stage or containers or resampler'
	$(PYTHON) -m pytest -q tests/test_v8_circuit_training_lowering.py

.PHONY: check-server-architecture-v8 test-server-architecture-v8 generate-service-defaults-v8
check-server-architecture-v8:
	$(PYTHON) -m version.v8.scripts.audit_server_architecture_v8

test-server-architecture-v8:
	$(PYTHON) -m unittest tests.test_v8_server_architecture

generate-service-defaults-v8:
	$(PYTHON) -c 'from version.v8.scripts.audit_server_architecture_v8 import write_defaults; write_defaults()'

.PHONY: certify-native-embeddings-v8 certify-native-text-v8
certify-native-embeddings-v8: test-server-architecture-v8 ck-host-v8
	@test -n "$(CK_BERT_CHECKPOINT)" -a -n "$(CK_EMBEDDING_PROFILE)" -a -n "$(OUT)" || { echo "Set CK_BERT_CHECKPOINT, CK_EMBEDDING_PROFILE and fresh OUT"; exit 2; }
	$(PYTHON) -m version.v8.scripts.build_embedding_worker_v8 --profile "$(CK_EMBEDDING_PROFILE)" --checkpoint "$(CK_BERT_CHECKPOINT)" --package "$(OUT)/build" --out "$(OUT)/release" --host "$(BUILD_DIR)/ck-host-v8" --tokens $(or $(CAPACITY),32) --batch 2 --storage $(or $(STORAGE),BF16)
	CK_EMBEDDING_RELEASE="$(OUT)/release" CK_BERT_CHECKPOINT="$(CK_BERT_CHECKPOINT)" $(PYTHON) -m tests.certify_native_model embeddings

certify-native-text-v8: test-server-architecture-v8
	@test -n "$(CK_NATIVE_TEXT_BUNDLE)" -a -n "$(CK_NATIVE_TEXT_CIRCUIT)" || { echo "Set CK_NATIVE_TEXT_BUNDLE and CK_NATIVE_TEXT_CIRCUIT"; exit 2; }
	$(PYTHON) -m tests.certify_native_model text

.PHONY: certify-native-speech-v8
certify-native-speech-v8: test-server-architecture-v8 ck-host-v8
	$(PYTHON) -m tests.certify_native_speech

.PHONY: test-native-responses-v8
test-native-responses-v8: test-server-architecture-v8 ck-host-v8 test-native-media-v8
	@test -x build/ck-host-v8
	$(PYTHON) -m unittest server.tests.test_native_responses tests.test_v8_compiled_worker tests.test_v8_audio_filterbank

.PHONY: test-native-media-v8
test-native-media-v8: $(BUILD_DIR)/ck-media-http-test
	$(CC) $(CFLAGS) -UNDEBUG -Iversion/v8/src $(CK_IMAGE_FLAGS) tests/test_v8_native_image_input.c $(CK_MEDIA_SRC) -o $(BUILD_DIR)/ck-image-test $(CK_IMAGE_LIBS) -lm
	$(BUILD_DIR)/ck-image-test
	CK_MEDIA_TEST_HOST="$(abspath $<)" $(PYTHON) -m pytest -q tests/test_v8_native_speech_interfaces.py -k media_contract

# Live acceptance on a disposable, already-running loopback worker.
.PHONY: test-native-agent-clients-v8
test-native-agent-clients-v8:
	@test -n "$(NATIVE_AGENT_PORT)" -a -n "$(NATIVE_AGENT_RUN)" || { echo "set NATIVE_AGENT_PORT and a fresh NATIVE_AGENT_RUN"; exit 2; }
	@result=0; \
	$(PYTHON) -m server.opencode_acceptance --port "$(NATIVE_AGENT_PORT)" --model local --context $(or $(NATIVE_AGENT_CONTEXT),8192) || result=1; \
	$(PYTHON) -m server.qwen_harness_acceptance --endpoint "http://127.0.0.1:$(NATIVE_AGENT_PORT)/v1" --model local --expected-qwen-version "$(or $(NATIVE_QWEN_VERSION),0.25.1)" --run-dir "$(NATIVE_AGENT_RUN)" $(if $(NATIVE_AGENT_IDENTITY),--expected-serving-identity "$(NATIVE_AGENT_IDENTITY)") $(if $(NATIVE_SESSION_SHA256),--expected-session-library-sha256 "$(NATIVE_SESSION_SHA256)") || result=1; \
	exit $$result

# Keep libcrypto optional for ordinary text/speech builds. Decision readers
# need a positive capability check before downloading weights or packing an arena.
.PHONY: ck-decision-host-v8
# Explicit include and linker flags also support unpacked HTTP dependencies.
CK_DECISION_PKGS := libcrypto
ifeq ($(and $(value CK_HOST_CFLAGS),$(value CK_HOST_LIBS)),)
CK_DECISION_PKGS += libmicrohttpd json-c
endif
ck-decision-host-v8:
	@command -v pkg-config >/dev/null || { echo "Decision host requires pkg-config" >&2; exit 1; }
	@for package in $(CK_DECISION_PKGS); do \
		pkg-config --print-errors --exists "$$package" || { echo "Decision host requires $$package development files. Check PKG_CONFIG_PATH." >&2; exit 1; }; \
	done
	@$(MAKE) --no-print-directory -W version/v8/src/ck_decision_host_v8.c ck-host-v8
	@"$(BUILD_DIR)/ck-host-v8" --help 2>&1 | grep -F -- '--decision DIR' || { \
		echo "Cannot load the native Decision host or find --decision. Check runtime library paths." >&2; exit 1; }

CK_HOST_CFLAGS ?= $(shell pkg-config --cflags libmicrohttpd json-c)
CK_HOST_LIBS ?= $(shell pkg-config --libs libmicrohttpd json-c)
# The decision package verifier is optional for audio and text-only installations.
ifneq ($(shell pkg-config --exists libcrypto && echo yes),)
CK_DECISION_SRC := version/v8/src/ck_decision_host_v8.c version/v8/src/ck_text_input_v8.c
CK_DECISION_FLAGS := -DCK_NATIVE_DECISION=1 -DCK_NATIVE_AUTH=1 $(shell pkg-config --cflags libcrypto)
CK_DECISION_LIBS := $(shell pkg-config --libs libcrypto)
endif

# Standalone checked audio requests use the same archive integrity library
# as native service hosts. Paths come from the compiler's working directory.
.PHONY: link-window-request-v8
link-window-request-v8:
	@test -n "$(CK_DECISION_LIBS)" || { echo "Archive verification requires pkg-config libcrypto" >&2; exit 2; }
	cd "$$CK_WINDOW_BUILD" && $(CC) window.o -Wl,--gc-sections -lm $(CK_DECISION_LIBS) -o audio-request

.PHONY: ck-reader-v8
ck-reader-v8: $(BUILD_DIR)/reader.so

$(BUILD_DIR)/reader.so: version/v8/vision/reader.c Makefile
	@mkdir -p $(BUILD_DIR)
	$(CC) -std=c11 -O3 -shared -fPIC -Wall -Wextra -Werror -ffp-contract=off $(CK_HOST_CFLAGS) -o $@ $< $(CK_HOST_LIBS) -ldl -lm

# Optional CPU image codecs. PPM stays available in minimal builds.
CK_IMAGE_CFLAGS ?= $(shell pkg-config --cflags libpng libjpeg 2>/dev/null)
CK_IMAGE_LIBS ?= $(shell pkg-config --libs libpng libjpeg 2>/dev/null)
ifneq ($(strip $(CK_IMAGE_LIBS)),)
CK_IMAGE_FLAGS := -DCK_HTTP_CODECS=1 $(CK_IMAGE_CFLAGS)
endif
CK_MEDIA_SRC := version/v8/media/codecs.c
CK_HTTP_SOURCES := $(CK_MEDIA_SRC) include/ck_media_v8.h version/v8/src/ck_http_document_v8.h version/v8/src/ck_http_stream_v8.h version/v8/src/ck_asr_catalog_v8.h version/v8/src/ck_image_input_v8.h $(CK_CLI_V8) include/ck_features.h version/v8/tts/ck_lexicon_host_v8.c version/v8/src/ck_http_v8.c version/v8/src/ck_http_identity_v8.h version/v8/src/ck_host_digest_v8.h version/v8/src/ck_http_auth_v8.h version/v8/src/ck_http_tools_v8.h include/ck_serving_v8.h include/ck_serving_json_v8.h include/ck_serving_json_v8.def version/v8/src/serving/validation.h version/v8/src/ck_http_batch_v8.c version/v8/src/ck_http_batch_v8.h $(CK_DECISION_SRC) version/v8/src/ck_text_input_v8.h version/v8/src/ck_http_v8.h $(CK_SAMPLER_V8) include/ck_model_abi_v8.h include/ck_token_decoder_v8.h include/ck_sampler_v8.h include/ck_session_v8.h version/v8/src/ck_session_batch_ticket_v8.h include/ckernel_audio.h $(LIB_TOKENIZER) Makefile
$(BUILD_DIR)/ck-media-http-test: CKE_MEDIA_TEST_FLAGS := -DCK_CLI_V8_NO_MAIN -Iversion/v8/src server/tests/fixtures/native_media.c
$(BUILD_DIR)/ck-media-http-test: server/tests/fixtures/native_media.c
# Compile the existing host with one immutable, circuit-selected service binding.
.PHONY: worker-v8 worker-link-v8
worker-v8: check-server-architecture-v8 ck-host-v8
	@test -n "$(PACKAGE)" -a -n "$(OUT)" || { echo 'Set PACKAGE and OUT (new directory)' >&2; exit 2; }
	$(PYTHON) version/v8/scripts/compile_worker_v8.py --package "$(PACKAGE)" --out "$(OUT)" --host "$(BUILD_DIR)/ck-host-v8" $(if $(filter 1,$(IR)),--visualize) $(if $(INPUT_ADAPTER),--input-adapter "$(INPUT_ADAPTER)") $(if $(filter 1,$(BUILD_COMPONENTS)),--build-components) $(if $(WORKER_BACKEND),--backend "$(WORKER_BACKEND)")

worker-link-v8: $(LIB_TOKENIZER)
	@test -n "$(CK_DECISION_LIBS)" || { echo "Worker verification requires pkg-config libcrypto" >&2; exit 2; }
	@test -s "$(WORKER_BUILD)/binding.h"
	$(call link-native-host,$(WORKER_BUILD)/worker,-DCK_BOUND_WORKER -DCK_CLI_V8_NO_MAIN -ffunction-sections -fdata-sections -Xlinker --gc-sections -I$(WORKER_BUILD) -Iversion/v8/src version/v8/src/ck_worker_v8.c $(WORKER_INPUT_SOURCES))

define link-native-host
	$(CC) $(CFLAGS) $(CK_HOST_CFLAGS) $(CK_DECISION_FLAGS) -DCK_NATIVE_HTTP=1 -DCK_NATIVE_SPEECH=1 $(CK_IMAGE_FLAGS) -o $(1) version/v8/tts/ck_lexicon_host_v8.c $(CK_CLI_V8) $(CK_MEDIA_SRC) version/v8/src/ck_http_v8.c version/v8/src/ck_http_batch_v8.c $(CK_DECISION_SRC) $(CK_SAMPLER_V8) \
		-L$(BUILD_DIR) -Wl,--no-as-needed -lckernel_tokenizer -Wl,--as-needed \
		$(2) $(CK_IMAGE_LIBS) $(CK_HOST_LIBS) $(CK_DECISION_LIBS) -ldl -lpthread -lm -Wl,-rpath,'$$ORIGIN'
endef

$(BUILD_DIR)/ck-host-v8 $(BUILD_DIR)/ck-cli-v8 $(BUILD_DIR)/libck_session_v8.so: $(CK_MEDIA_SRC) include/ck_media_v8.h version/v8/src/ck_worker_v8.h version/v8/src/ck_service_defaults_v8.h version/v8/src/ck_worker_audio_input_v8.h include/ck_wave_parse.h

$(BUILD_DIR)/ck-host-v8 $(BUILD_DIR)/ck-media-http-test: $(CK_HTTP_SOURCES)
	@mkdir -p $(BUILD_DIR)
	$(call link-native-host,$@,$(CKE_MEDIA_TEST_FLAGS))

# v8 Native CLI
$(BUILD_DIR)/ck-cli-v8: version/v8/src/ck_image_input_v8.h $(CK_CLI_V8) include/ck_features.h version/v8/tts/ck_lexicon_host_v8.c $(CK_SAMPLER_V8) include/ck_model_abi_v8.h include/ck_token_decoder_v8.h include/ck_sampler_v8.h include/ck_session_v8.h version/v8/src/ck_session_batch_ticket_v8.h include/ckernel_audio.h $(LIB_TOKENIZER) Makefile
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) $(CK_IMAGE_FLAGS) -DCK_NATIVE_SPEECH=1 -o $@ version/v8/tts/ck_lexicon_host_v8.c $(CK_CLI_V8) $(CK_MEDIA_SRC) $(CK_SAMPLER_V8) -L$(BUILD_DIR) \
		-Wl,--no-as-needed -lckernel_tokenizer -Wl,--as-needed \
		$(CK_IMAGE_LIBS) -ldl -lpthread -lm -Wl,-rpath,'$$ORIGIN'

$(BUILD_DIR)/libck_session_v8.so: $(CK_CLI_V8) include/ck_features.h $(CK_SAMPLER_V8) include/ck_model_abi_v8.h include/ck_token_decoder_v8.h include/ck_sampler_v8.h include/ck_session_v8.h version/v8/src/ck_session_batch_ticket_v8.h include/ckernel_audio.h $(LIB_TOKENIZER) Makefile
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -fPIC -shared -DCK_CLI_V8_NO_MAIN=1 -Wl,-soname,libck_session_v8.so \
		-o $@ $(CK_CLI_V8) $(CK_MEDIA_SRC) $(CK_SAMPLER_V8) -L$(BUILD_DIR) \
		-Wl,--no-as-needed -lckernel_tokenizer -Wl,--as-needed \
		-ldl -lpthread -lm -Wl,-rpath,'$$ORIGIN'

# Build one self-contained Linux text session from a trusted generated bundle.
# Only the two data files travel with the executable. Deliberately leave
# dynamic-loader wrappers undefined so any live lookup fails at link time.
V8_STATIC_DIR := $(BUILD_DIR)/static-session
# Select v8's loader and the same C tokenizer as the shared-library session.
V8_STATIC_SRCS := $(filter-out src/ckernel_model_load.c src/ck_tokenizer.c,$(SRCS)) \
	$(SRCS_TOKENIZER) version/v8/src/ckernel_model_load_v8.c \
	$(CK_SAMPLER_V8) $(CK_CLI_V8) $(CK_MEDIA_SRC) version/v8/src/ck_static_chat_v8.c
V8_STATIC_OBJS := $(V8_STATIC_SRCS:%.c=$(V8_STATIC_DIR)/%.o)
V8_STATIC_FLAGS := -ffunction-sections -fdata-sections -Iversion/v8/src \
	-DCK_SESSION_STATIC -DCK_CLI_V8_NO_MAIN=1

$(V8_STATIC_DIR)/%.o: %.c $(BUILD_STAMP) Makefile
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(V8_STATIC_FLAGS) -MMD -MP -c $< -o $@

-include $(V8_STATIC_OBJS:.o=.d)

.PHONY: v8-static-chat
v8-static-chat: $(V8_STATIC_OBJS)
	@test -n "$(BUNDLE)" && test -f "$(BUNDLE)/model_v8.c" || { echo 'Set BUNDLE to a generated v8 text bundle'; exit 1; }
	$(CC) $(CFLAGS) $(V8_STATIC_FLAGS) -static -Wl,--gc-sections \
		-Wl,--wrap=dlopen,--wrap=dlsym,--wrap=dlclose,--wrap=dlmopen \
		-o "$(BUNDLE)/ck-chat-static" "$(BUNDLE)/model_v8.c" $(V8_STATIC_OBJS) -lm -lpthread

ck-cli-v8: $(BUILD_DIR)/ck-cli-v8
	@echo ""
	@echo "  $(C_CYAN)C-Kernel-Engine v8 CLI$(C_RESET)"
	@echo "  Features: Generated capability ABI, text, native audio, multimodal bridge"
	@echo ""
	@echo "  Usage:"
	@echo "    ./$(BUILD_DIR)/ck-cli-v8 --model qwen"
	@echo "    ./$(BUILD_DIR)/ck-cli-v8 --list"
	@echo "    ./$(BUILD_DIR)/ck-cli-v8 <model.so> <weights.bump>"
	@echo ""

$(BUILD_DIR)/ck-audio-transcribe-v8: $(CK_AUDIO_TRANSCRIBE_V8)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -o $@ $(CK_AUDIO_TRANSCRIBE_V8) -ldl

ck-audio-transcribe-v8: $(BUILD_DIR)/ck-audio-transcribe-v8
	@echo "Built: $(BUILD_DIR)/ck-audio-transcribe-v8"

$(BUILD_DIR)/ck-audio-encoder-decoder-transcribe-v8: $(CK_AUDIO_ENCODER_DECODER_TRANSCRIBE_V8)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -o $@ $(CK_AUDIO_ENCODER_DECODER_TRANSCRIBE_V8) -ldl

ck-audio-encoder-decoder-transcribe-v8: $(BUILD_DIR)/ck-audio-encoder-decoder-transcribe-v8
	@echo "Built: $(BUILD_DIR)/ck-audio-encoder-decoder-transcribe-v8"

ck-session-v8: $(BUILD_DIR)/libck_session_v8.so
	@echo "Built: $(BUILD_DIR)/libck_session_v8.so"
	@echo "Header: include/ck_session_v8.h"

$(BUILD_DIR)/ck-bpe-train: $(CK_BPE_TRAIN_V8)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -o $@ $(CK_BPE_TRAIN_V8) -lpthread -lm

ck-bpe-train: $(BUILD_DIR)/ck-bpe-train
	@echo ""
	@echo "  $(C_CYAN)ck-bpe-train$(C_RESET)"
	@echo "  Usage: ./$(BUILD_DIR)/ck-bpe-train --corpus-dir <dir> --out tokenizer.json [--binary-out-dir <dir>]"
	@echo ""

# v4 CLI (Python wrapper for IR v4 pipeline) - LEGACY: use ck-cli-v5 instead
ck-cli-v4: $(LIB)
	@echo ""
	@echo "  $(C_ORANGE)C-Kernel-Engine v4 CLI$(C_RESET)"
	@echo "  Pipeline: download -> convert -> IR v4 -> codegen -> compile -> run"
	@echo ""
	@echo "  Usage:"
	@echo "    python scripts/ck_run_v4.py run HuggingFaceTB/SmolLM-135M"
	@echo "    python scripts/ck_run_v4.py run ./model.gguf --weight-dtype=q4_k"
	@echo "    python scripts/ck_run_v4.py run Qwen/Qwen2-0.5B --generate-only"
	@echo "    python scripts/ck_run_v4.py list"
	@echo "    python scripts/ck_run_v4.py clean"
	@echo ""
	@echo "  Options:"
	@echo "    --weight-dtype=TYPE    Weight type: float32, bf16, q4_k, q4_k_m, q6_k"
	@echo "    --generate-only        Generate C code without running"
	@echo "    --force-convert        Re-convert weights"
	@echo "    --force-compile        Re-generate and recompile"
	@echo ""

# v5 CLI (Python wrapper for IR v5 explicit codegen pipeline)
ck-cli-v5: $(LIB)
	@echo ""
	@echo "  $(C_ORANGE)C-Kernel-Engine v5 CLI$(C_RESET) (Explicit Unrolled Codegen)"
	@echo "  Pipeline: download -> GGUF convert -> IR v5 -> explicit codegen -> compile -> run"
	@echo ""
	@echo "  Usage:"
	@echo "    python scripts/ck_run_v5.py run hf://Qwen/Qwen2-0.5B-Instruct-GGUF/qwen2-0_5b-instruct-q4_k_m.gguf"
	@echo "    python scripts/ck_run_v5.py run ./model.gguf"
	@echo "    python scripts/ck_run_v5.py run MODEL --debug        # Buffer stats after each op"
	@echo "    python scripts/ck_run_v5.py run MODEL --parity       # Save layer outputs for comparison"
	@echo "    python scripts/ck_run_v5.py run MODEL --generate-only"
	@echo "    python scripts/ck_run_v5.py list"
	@echo "    python scripts/ck_run_v5.py clean"
	@echo ""
	@echo "  Options:"
	@echo "    --weight-dtype=TYPE    Weight type: q4_k, q4_k_m, q5_0, q6_k, q8_0"
	@echo "    --debug                Insert debug prints (buffer stats after each op)"
	@echo "    --parity               Save layer outputs for PyTorch/HuggingFace comparison"
	@echo "    --generate-only        Generate C code without running"
	@echo "    --force-convert        Re-convert weights"
	@echo "    --force-compile        Re-generate and recompile"
	@echo ""

# ═══════════════════════════════════════════════════════════════════════════════
# V5 PIPELINE (Explicit Unrolled Codegen)
# ═══════════════════════════════════════════════════════════════════════════════

v5:
	@echo ""
	@echo "  $(C_ORANGE)━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━$(C_RESET)"
	@echo "  $(C_ORANGE)C-Kernel-Engine v5$(C_RESET) - Explicit Unrolled Codegen"
	@echo "  $(C_ORANGE)━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━$(C_RESET)"
	@echo ""
	@echo "  $(C_GREEN)v5 Features:$(C_RESET)"
	@echo "    • Each layer has separate function (qwen2_layer_0_decode, qwen2_layer_1_decode, ...)"
	@echo "    • Explicit kernel names per quant type (gemm_nt_q5_0, gemm_nt_q8_0, gemm_nt_q4_k)"
	@echo "    • Per-layer quant types shown in header comments"
	@echo "    • Easy to insert debug hooks for PyTorch parity testing"
	@echo "    • --debug: Print buffer stats (NaN/Inf/range) after each operation"
	@echo "    • --parity: Save layer outputs to .bin files for comparison"
	@echo ""
	@echo "  $(C_GREEN)Quick Start:$(C_RESET)"
	@echo "    python scripts/ck_run_v5.py run hf://Qwen/Qwen2-0.5B-Instruct-GGUF/qwen2-0_5b-instruct-q4_k_m.gguf"
	@echo ""
	@echo "  $(C_GREEN)Commands:$(C_RESET)"
	@echo "    python scripts/ck_run_v5.py run MODEL              # Full pipeline: download → convert → codegen → compile"
	@echo "    python scripts/ck_run_v5.py run MODEL --debug      # With debug buffer checks"
	@echo "    python scripts/ck_run_v5.py run MODEL --parity     # Save outputs for PyTorch comparison"
	@echo "    python scripts/ck_run_v5.py run MODEL --generate-only  # Generate code, don't run"
	@echo "    python scripts/ck_run_v5.py list                   # List cached v5 models"
	@echo "    python scripts/ck_run_v5.py clean                  # Clean all v5 cache"
	@echo "    python scripts/ck_run_v5.py clean MODEL            # Clean specific model"
	@echo ""
	@echo "  $(C_GREEN)Examples:$(C_RESET)"
	@echo "    # Download Qwen2-0.5B Q4_K_M and generate v5 code:"
	@echo "    python scripts/ck_run_v5.py run hf://Qwen/Qwen2-0.5B-Instruct-GGUF/qwen2-0_5b-instruct-q4_k_m.gguf --generate-only"
	@echo ""
	@echo "    # With debug mode (prints buffer stats after each op):"
	@echo "    python scripts/ck_run_v5.py run MODEL --debug --generate-only"
	@echo ""
	@echo "    # With parity mode (saves .bin files for PyTorch comparison):"
	@echo "    python scripts/ck_run_v5.py run MODEL --parity --generate-only"
	@echo ""
	@echo "  $(C_GREEN)Output Location:$(C_RESET)"
	@echo "    ~/.cache/ck-engine-v5/models/<model-name>/"
	@echo "      ├── generated_*_decode.c   # v5 explicit decode code (24 layers unrolled)"
	@echo "      ├── generated_*_prefill.c  # v5 explicit prefill code"
	@echo "      ├── weights.bump           # Converted weights"
	@echo "      ├── weights_manifest.json  # Per-weight quant types"
	@echo "      └── libmodel.so            # Compiled shared library"
	@echo ""
	@echo "  $(C_GREEN)Makefile Targets:$(C_RESET)"
	@echo "    make v5              # This help"
	@echo "    make demo-v5         # Run full v5 demo with Qwen2-0.5B"
	@echo "    make demo-v5-debug   # Run with --debug enabled"
	@echo ""

# Demo: v5 explicit codegen
demo-v5: $(LIB)
	@echo ""
	@echo "  $(C_ORANGE)Demo: Qwen2-0.5B v5 Explicit Codegen$(C_RESET)"
	@echo "  Generates explicit per-layer kernel calls for mixed Q4_K_M"
	@echo ""
	@python3 scripts/ck_run_v5.py run \
		"hf://Qwen/Qwen2-0.5B-Instruct-GGUF/qwen2-0_5b-instruct-q4_k_m.gguf" \
		--generate-only
	@echo ""
	@echo "  $(C_GREEN)Generated files:$(C_RESET)"
	@ls -la ~/.cache/ck-engine-v5/models/Qwen--Qwen2-0.5B-Instruct-GGUF/generated_*.c 2>/dev/null || true
	@echo ""
	@echo "  $(C_GREEN)Per-layer quant types:$(C_RESET)"
	@head -20 ~/.cache/ck-engine-v5/models/Qwen--Qwen2-0.5B-Instruct-GGUF/generated_qwen2_decode.c 2>/dev/null || true

# Demo: v5 with debug enabled
demo-v5-debug: $(LIB)
	@echo ""
	@echo "  $(C_ORANGE)Demo: Qwen2-0.5B v5 with Debug$(C_RESET)"
	@echo "  Generates code with buffer stats after each operation"
	@echo ""
	@python3 scripts/ck_run_v5.py run \
		"hf://Qwen/Qwen2-0.5B-Instruct-GGUF/qwen2-0_5b-instruct-q4_k_m.gguf" \
		--debug \
		--generate-only \
		--force-compile
	@echo ""
	@echo "  $(C_GREEN)Debug checks in generated code:$(C_RESET)"
	@grep -n "debug_check_buffer" ~/.cache/ck-engine-v5/models/Qwen--Qwen2-0.5B-Instruct-GGUF/generated_qwen2_decode.c 2>/dev/null | head -10 || true

# ═══════════════════════════════════════════════════════════════════════════════
# LEGACY V4 DEMOS (Deprecated - use demo-v5 instead)
# ═══════════════════════════════════════════════════════════════════════════════

# Demo: Download Qwen2-0.5B Q4_K_M GGUF and run end-to-end (LEGACY - use demo-v5)
demo-q4: $(LIB)
	@echo ""
	@echo "  $(C_ORANGE)Demo: Qwen2-0.5B Q4_K_M End-to-End$(C_RESET)"
	@echo "  This will download ~400MB GGUF, convert, compile, and run"
	@echo ""
	@python3 scripts/ck_run_v4.py run \
		"hf://Qwen/Qwen2-0.5B-Instruct-GGUF/qwen2-0_5b-instruct-q4_k_m.gguf" \
		--weight-dtype=q4_k_m \
		--prompt "What is 2+2?" \
		--max-tokens 50

# Demo: Generate code only (no inference)
demo-q4-codegen: $(LIB)
	@echo ""
	@echo "  $(C_ORANGE)Demo: Generate Q4_K code only$(C_RESET)"
	@echo ""
	@python3 scripts/ck_run_v4.py run \
		"hf://Qwen/Qwen2-0.5B-Instruct-GGUF/qwen2-0_5b-instruct-q4_k_m.gguf" \
		--weight-dtype=q4_k_m \
		--generate-only

# ═══════════════════════════════════════════════════════════════════════════════
# TEST TARGETS
# ═══════════════════════════════════════════════════════════════════════════════

# Run kernel unit tests (fast, catches SIMD bugs)
# Note: test-kernels target at line ~1276 runs Python parity tests vs llama.cpp
# This target (test-kernel-unit) runs standalone C kernel unit tests
test-kernel-unit:
	@echo ""
	@echo "  $(C_ORANGE)Running Kernel Unit Tests$(C_RESET)"
	@echo "  Tests Q4_K x Q8_K GEMV kernels (ref, AVX2, VNNI)"
	@echo ""
	@cd unittest && make clean && make
	@cd unittest && ./test_q4k_kernels
	@echo ""
	@echo "  $(C_GREEN)All kernel tests passed!$(C_RESET)"
	@echo ""

# Test quantization kernels on VNNI-capable server (Xeon)
# This MUST be run on the server to catch VNNI bugs
test-quant-server: $(LIB)
	@echo ""
	@echo "  $(C_ORANGE)Quantization Tests for VNNI Server$(C_RESET)"
	@echo "  Run this on Xeon with AVX-512 VNNI!"
	@echo ""
	@echo "  Checking CPU features..."
	@grep -q avx512vnni /proc/cpuinfo && echo "  $(C_GREEN)✓ AVX-512 VNNI detected$(C_RESET)" || \
		(echo "  $(C_RED)✗ WARNING: No VNNI - tests won't validate VNNI code!$(C_RESET)" && exit 1)
	@echo ""
	@echo "  Step 1: C Kernel Tests (standalone, no library)"
	@cd unittest && make clean && make
	@cd unittest && ./test_q4k_kernels --verbose
	@echo ""
	@echo "  Step 2: Python Quant Tests (uses library)"
	@set -e; \
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_quant_kernels.py; \
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_q4_k_q8_k_matvec.py; \
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_q6k_kernels.py; \
	LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH $(PYTHON) $(PYTHONFLAGS) unittest/test_q4_k_quantize.py
	@echo ""
	@echo "  $(C_GREEN)All VNNI quantization tests passed!$(C_RESET)"
	@echo ""

# Run unit tests only (fast, no model download)
test-unit: $(LIB) test-kernels
	@echo ""
	@echo "  $(C_ORANGE)Running Unit Tests$(C_RESET)"
	@echo "  (Auto-escalates to DEBUG mode on failure)"
	@echo ""
	@cd unittest && LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH python3 test_kv_cache_layer_decode.py
	@cd unittest && LD_LIBRARY_PATH=$(BUILD_DIR):$$LD_LIBRARY_PATH python3 test_multi_layer_parity.py

# Full test: download model, convert, compile, run smoke + parity tests
test-v4: $(LIB)
	@echo ""
	@echo "  $(C_ORANGE)Full Test Suite (Qwen2-0.5B Q4_K)$(C_RESET)"
	@echo "  Downloads model, converts, compiles, runs all tests"
	@echo ""
	@python3 scripts/ck_run_v4.py run \
		https://huggingface.co/Qwen/Qwen2-0.5B-Instruct-GGUF \
		--weight-dtype=q4_k \
		--test \
		--test-only

# Full test with force recompile (catches stale build issues)
test-v4-clean: $(LIB)
	@echo ""
	@echo "  $(C_ORANGE)Clean Test (force recompile)$(C_RESET)"
	@echo ""
	@python3 scripts/ck_run_v4.py run \
		https://huggingface.co/Qwen/Qwen2-0.5B-Instruct-GGUF \
		--weight-dtype=q4_k \
		--test \
		--test-only \
		--force-compile \
		--force-convert

.PHONY: test-unit test-v4 test-v4-clean test-kernels test-quant-server

# Generate C code for a model without compiling (for inspection)
# Usage: make generate-model MODEL=HuggingFaceTB/SmolLM-135M
generate-model: $(LIB) $(IR_DEMO) $(BUILD_DIR)/ck
ifndef MODEL
	@echo "Usage: make generate-model MODEL=<model-name>"
	@echo "Example: make generate-model MODEL=HuggingFaceTB/SmolLM-135M"
	@exit 1
endif
	@$(BUILD_DIR)/ck run $(MODEL) --generate-only --verbose

$(BUILD_DIR)/ck_server: $(BUILD_DIR) $(CK_SERVER)
	$(CC) $(CFLAGS) -o $@ $(CK_SERVER) -lpthread

ck-server: $(BUILD_DIR)/ck_server
	@echo "Server built: $(BUILD_DIR)/ck_server"
	@echo "Usage: ./$(BUILD_DIR)/ck_server --port 8080"

# ============================================================================
# System Configuration and Topology
# ============================================================================

SHOW_CONFIG := $(BUILD_DIR)/show_config

$(SHOW_CONFIG): $(BUILD_DIR) src/system_topology.c src/show_config.c include/system_topology.h
	$(CC) -O3 -Wall -Wno-format-truncation -fopenmp -Iinclude -o $@ src/system_topology.c src/show_config.c

show_config: $(SHOW_CONFIG)
	@./$(SHOW_CONFIG)

show-config: show_config

# ============================================================================
# Status and Coverage Reports
# ============================================================================

opt-status:
	@$(PYTHON) scripts/optimization_status.py

opt-pending:
	@$(PYTHON) scripts/optimization_status.py --pending

opt-inference:
	@$(PYTHON) scripts/optimization_status.py --inference

opt-training:
	@$(PYTHON) scripts/optimization_status.py --training

opt-kernels:
	@$(PYTHON) scripts/optimization_status.py --kernels

opt-targets:
	@$(PYTHON) scripts/optimization_status.py --targets

opt-md:
	@$(PYTHON) scripts/optimization_status.py --markdown

kernel-coverage:
	@$(PYTHON) scripts/kernel_coverage.py

kernel-coverage-md:
	@$(PYTHON) scripts/kernel_coverage.py --markdown

.PHONY: test-v8-independent-deployment
test-v8-independent-deployment:
	$(PYTHON) -m pytest -q tests/test_v8_independent_deployment.py

.PHONY: test-gate-contracts
test-gate-contracts:
	@$(PYTHON) scripts/test_coverage.py --audit $(BUILD_DIR)/test-coverage.json $(if $(COVERAGE_BASE),--base $(COVERAGE_BASE))
	@env -u MAKEFLAGS -u MFLAGS -u MAKEOVERRIDES -u PYTHON $(PYTHON) -m unittest tests.test_repository_hygiene tests.test_kernel_oracle_reporting tests.test_backprop_kernel_audit \
		tests.test_verify_nightly_results tests.test_nightly_runner_artifact_status

# Live provider inventory, numerical comparisons and compiler composition.
COVERAGE_DIR ?= $(BUILD_DIR)/coverage
COVERAGE_SCOPE ?= reviewed
COVERAGE_REPORT ?= $(COVERAGE_DIR)/run.json

BACKPROP_DIR ?= $(BUILD_DIR)/backprop
BACKPROP_REPORT ?= $(wildcard $(COVERAGE_REPORT))
BACKPROP_ARGS = --out "$(BACKPROP_DIR)" --role "$(or $(BACKPROP_ROLE),any)" \
        $(if $(BACKPROP_FAMILY),--family "$(BACKPROP_FAMILY)") \
        $(if $(BACKPROP_DTYPE),--dtype "$(BACKPROP_DTYPE)") $(if $(filter 1,$(BACKPROP_DETAILS)),--details)
.PHONY: backprop-kernel-audit backprop-kernel-verify backprop-audit
ifeq ($(strip $(MAKECMDGOALS)),backprop kernel audit)
.PHONY: backprop kernel audit
backprop kernel audit: backprop-kernel-audit
endif
backprop-audit: backprop-kernel-audit
backprop-kernel-audit:
	@$(PYTHON) scripts/backprop_kernel_audit.py $(BACKPROP_ARGS) $(if $(BACKPROP_REPORT),--report "$(BACKPROP_REPORT)")

.PHONY: backprop-training-check
backprop-training-check:
	@$(PYTHON) scripts/backprop_kernel_audit.py $(BACKPROP_ARGS) --require-training-coverage $(if $(BACKPROP_REPORT),--report "$(BACKPROP_REPORT)")

backprop-kernel-verify: $(LIB) libck_parity.so
	@$(PYTHON) scripts/backprop_kernel_audit.py $(BACKPROP_ARGS) --verify

.PHONY: coverage coverage-inventory coverage-report coverage-prs coverage-standards
coverage-standards:
	@$(PYTHON) scripts/coverage_standards.py --out "$(COVERAGE_DIR)/standards" $(if $(filter 1,$(STANDARDS_STRICT)),--strict)

coverage-prs:
	@$(PYTHON) scripts/coverage_prs.py --out "$(COVERAGE_DIR)/pull-requests.json"

coverage-inventory:
	@$(PYTHON) scripts/audit_kernel_oracles.py --out "$(COVERAGE_DIR)/inventory/audit.json" --coverage-dir "$(COVERAGE_DIR)/inventory"

coverage-report:
	@$(PYTHON) scripts/audit_kernel_oracles.py --report "$(COVERAGE_REPORT)" $(foreach path,$(COVERAGE_PLATFORM_REPORTS),--platform-report "$(path)") --out "$(COVERAGE_DIR)/audit.json" --coverage-dir "$(COVERAGE_DIR)" --require-reviewed --scope "$(COVERAGE_SCOPE)"

# Keep private model captures outside the published coverage artifacts.
.PHONY: coverage-stitching
coverage-stitching: $(if $(COVERAGE_VISION_GGUF),$(LIB)) v8-provider-edge-replay test-bf16-xray test-xray-validator-selftest
	@$(PYTHON) -m pytest -q tests/test_v8_activation_xray.py tests/test_v8_xray_operation_bundle.py tests/test_v8_xray_conv_operands.py
ifneq ($(strip $(COVERAGE_VISION_GGUF)),)
	@$(MAKE) xray-vision-parity BACKEND=llamacpp GGUF="$(COVERAGE_VISION_GGUF)" REQUIRE_EXACT_REPLAY=1 XRAY_EXECUTION_MODE="$(or $(XRAY_EXECUTION_MODE),production)"
else
	@echo "Qwen3-VL artifact replay unverified (set COVERAGE_VISION_GGUF and IMAGE to include it)"
endif

COVERAGE_MKL ?= $(if $(MKL_AVAILABLE),1,0)
coverage: coverage-standards coverage-inventory $(LIB) $(LIB_AUDIO) $(LIB_TOKENIZER)
ifeq ($(COVERAGE_MKL),1)
	@$(MAKE) USE_MKL=1 BUILD_DIR="$(BUILD_DIR)/mkl" "$(BUILD_DIR)/mkl/libckernel_engine.so"
endif
	@$(MAKE) test-v8-serving-coverage-inventory test-v8-capability-cases v8-training-capability-ledger-check
	@$(PYTHON) -m pytest -q tests/test_kernel_oracle_audit.py tests/test_kernel_oracle_reporting.py tests/test_v8_numerical_contract_coverage.py tests/test_v8_block_compositions.py tests/test_mixed_prefix_v8.py
	@rm -f "$(COVERAGE_DIR)/run.json"
	@status=0; $(if $(filter 1,$(COVERAGE_MKL)),CK_COVERAGE_MKL_ENGINE="$(abspath $(BUILD_DIR)/mkl/libckernel_engine.so)") $(PYTHON) scripts/nightly_runner.py --reviewed-oracles --json "$(COVERAGE_DIR)/run.json" || status=$$?; \
		$(MAKE) coverage-report COVERAGE_REPORT="$(COVERAGE_DIR)/run.json" || status=1; \
		$(MAKE) coverage-stitching || status=1; \
		if [ "$(COVERAGE_PRS)" = 1 ]; then $(MAKE) coverage-prs || status=1; fi; exit $$status

test-coverage:
	@$(PYTHON) scripts/test_coverage.py

test-coverage-md:
	@$(PYTHON) scripts/test_coverage.py --markdown

# Nightly test runner (runs all tests, doesn't stop on failure)
nightly:
	@$(PYTHON) scripts/nightly_runner.py

nightly-quick:
	@$(PYTHON) scripts/nightly_runner.py --quick

nightly-json:
	@$(PYTHON) scripts/nightly_runner.py --json $(BUILD_DIR)/nightly_report.json

nightly-demo-readiness:
	@$(PYTHON) scripts/nightly_runner.py --profile demo-readiness \
		--json $(BUILD_DIR)/demo-readiness/nightly-latest.json \
		--markdown $(BUILD_DIR)/demo-readiness/nightly-latest.md

.PHONY: certify-v8-long-context certify-v8-engineering-quality
certify-v8-long-context: ck-cli-v8
	@$(PYTHON) version/v8/scripts/run_long_context_certification_v8.py \
		$${V8_LONG_CONTEXT_ARGS:-}

certify-v8-engineering-quality: ck-cli-v8
	@$(PYTHON) version/v8/scripts/run_long_context_certification_v8.py \
		--quality-only --output-dir $(BUILD_DIR)/v8-engineering-quality \
		$${V8_ENGINEERING_QUALITY_ARGS:-}

nightly-baseline:
	@$(PYTHON) scripts/nightly_runner.py --save-baseline

nightly-kernels:
	@$(PYTHON) scripts/nightly_runner.py --category kernels

nightly-bf16: $(LIB) $(LIB_VISION)
	@$(PYTHON) scripts/nightly_runner.py --category bf16

nightly-quant:
	@$(PYTHON) scripts/nightly_runner.py --category quant

nightly-inference:
	@$(PYTHON) scripts/nightly_runner.py --category inference

nightly-parity:
	@$(PYTHON) scripts/nightly_runner.py --category parity

nightly-xeon-e2e:
	@$(PYTHON) scripts/nightly_runner.py --profile xeon-e2e --json $(BUILD_DIR)/nightly_xeon_e2e_report.json

nightly-gemma4-e2e:
	@$(PYTHON) scripts/nightly_runner.py --profile gemma4-e2e --json $(BUILD_DIR)/nightly_gemma4_e2e_report.json

nightly-archive:
	@$(PYTHON) scripts/nightly_runner.py --category archive

nightly-list:
	@$(PYTHON) scripts/nightly_runner.py --list

.PHONY: test-idle-nightly-coordinator
test-idle-nightly-coordinator:
	@$(PYTHON) $(PYTHONFLAGS) -m unittest -v tests.test_idle_nightly_coordinator

.PHONY: nightly nightly-quick nightly-json nightly-demo-readiness nightly-baseline nightly-kernels nightly-bf16 nightly-quant nightly-inference nightly-parity nightly-xeon-e2e nightly-gemma4-e2e nightly-archive nightly-list
.PHONY: test-audio test-audio-v8-contracts test-whisper-e2e-auto test-cohere-transcribe-oracle-auto test-cohere-transcribe-native-auto libckernel_audio.so

# ============================================================================
# Status Reports (reads from version/meta/kernel_meta.json)
# ============================================================================
# Usage:
#   make report        - Full comprehensive report (kernel status, roadmaps, tests)
#   make opt-status    - Quick kernel implementation table with opt levels
#   make opt-pending   - Show what's not done yet
#   make test-coverage - Show test file coverage
#
# To update the report:
#   1. Edit version/meta/kernel_meta.json when you add/modify kernels
#   2. Update "opt_level" arrays when adding SIMD/blocking/parallel
#   3. Run "make report" to see updated status
#
# Optional validation (checks JSON matches source code):
#   make meta-check    - Report discrepancies between JSON and code
# ============================================================================

meta-check:
	@$(PYTHON) scripts/sync_kernel_meta.py --check

meta-sync:
	@$(PYTHON) scripts/sync_kernel_meta.py --update

# Comprehensive report - runs all status reports
report:
	@echo ""
	@echo "╔══════════════════════════════════════════════════════════════════════════════════════════════════╗"
	@echo "║                              C-KERNEL-ENGINE COMPREHENSIVE REPORT                                ║"
	@echo "╚══════════════════════════════════════════════════════════════════════════════════════════════════╝"
	@echo ""
	@echo "┌──────────────────────────────────────────────────────────────────────────────────────────────────┐"
	@echo "│  1. KERNEL IMPLEMENTATION STATUS (with optimization levels)                                      │"
	@echo "│     Legend: A1=AVX1, A5=AVX512, BF=BF16, AM=AMX, +=blocked/parallel/fused, S=scalar              │"
	@echo "└──────────────────────────────────────────────────────────────────────────────────────────────────┘"
	@$(PYTHON) scripts/optimization_status.py --kernels
	@echo ""
	@echo "┌──────────────────────────────────────────────────────────────────────────────────────────────────┐"
	@echo "│  2. INFERENCE OPTIMIZATION ROADMAP                                                               │"
	@echo "└──────────────────────────────────────────────────────────────────────────────────────────────────┘"
	@$(PYTHON) scripts/optimization_status.py --inference
	@echo ""
	@echo "┌──────────────────────────────────────────────────────────────────────────────────────────────────┐"
	@echo "│  3. TRAINING OPTIMIZATION ROADMAP                                                                │"
	@echo "└──────────────────────────────────────────────────────────────────────────────────────────────────┘"
	@$(PYTHON) scripts/optimization_status.py --training
	@echo ""
	@echo "┌──────────────────────────────────────────────────────────────────────────────────────────────────┐"
	@echo "│  4. SINGLE-CORE PRIORITIES & PERFORMANCE TARGETS                                                 │"
	@echo "└──────────────────────────────────────────────────────────────────────────────────────────────────┘"
	@$(PYTHON) scripts/optimization_status.py --single-core
	@$(PYTHON) scripts/optimization_status.py --targets
	@echo ""
	@echo "┌──────────────────────────────────────────────────────────────────────────────────────────────────┐"
	@echo "│  5. QUANTIZATION FORMAT SUPPORT                                                                  │"
	@echo "│     Formats: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 (legacy) | Q4_K, Q6_K, Q8_K (k-quants, recommended)    │"
	@echo "└──────────────────────────────────────────────────────────────────────────────────────────────────┘"
	@echo "  K-Quants (recommended for inference):"
	@echo "    Q4_K  - 4-bit k-quant with super-blocks (most GGUF models use this)"
	@echo "    Q6_K  - 6-bit k-quant (higher quality)"
	@echo "    Q8_K  - 8-bit k-quant (activation quantization)"
	@echo ""
	@echo "  Legacy Formats (for compatibility):"
	@echo "    Q4_0, Q4_1, Q5_0, Q5_1, Q8_0"
	@echo ""
	@echo "  Parity Tests:"
	@echo "    PyTorch: make layer-parity, make smollm-train-parity"
	@echo "    llama.cpp: make llamacpp-parity (requires submodule)"
	@echo ""
	@echo "┌──────────────────────────────────────────────────────────────────────────────────────────────────┐"
	@echo "│  6. TEST COVERAGE                                                                                │"
	@echo "└──────────────────────────────────────────────────────────────────────────────────────────────────┘"
	@$(PYTHON) scripts/test_coverage.py --summary
	@$(PYTHON) scripts/test_coverage.py --missing
	@echo ""
	@echo "┌──────────────────────────────────────────────────────────────────────────────────────────────────┐"
	@echo "│  7. HIGH-PRIORITY PENDING WORK                                                                   │"
	@echo "└──────────────────────────────────────────────────────────────────────────────────────────────────┘"
	@$(PYTHON) scripts/optimization_status.py --pending
	@echo ""
	@echo "╔══════════════════════════════════════════════════════════════════════════════════════════════════╗"
	@echo "║                                        END OF REPORT                                             ║"
	@echo "╚══════════════════════════════════════════════════════════════════════════════════════════════════╝"

# Generate markdown report for documentation
report-md:
	@echo "# C-Kernel-Engine Status Report"
	@echo ""
	@echo "Generated: $$(date)"
	@echo ""
	@$(PYTHON) scripts/kernel_coverage.py --markdown
	@echo ""
	@$(PYTHON) scripts/optimization_status.py --markdown

.PHONY: all clean test test-bf16 test-libs test-quant test-flash-attention test_flash_attention unittest unittest-show show_test help litmus litmus-test test-quick test-full test-stress profile-memory profile-heap profile-cpu profile-flash-attn profile-cache flamegraph ck-cli ck-cli-v4 ck-cli-v5 ck-server generate-model gguf-inspect gguf-list gguf-to-bump gguf-to-bump-v4 hf-to-bump-v4 ir-v4 ir-v4-q4k opt-status opt-pending opt-inference opt-training opt-kernels opt-targets opt-md kernel-coverage kernel-coverage-md test-coverage test-coverage-md meta-check meta-sync meta-init report report-md show_config show-config v5 demo-v5 demo-v5-debug llamacpp-parity llamacpp-parity-full llamacpp-parity-full-all-isa-variants llamacpp-parity-stitched llamacpp-parity-full-stitched showtests version version-history e2e e2e-quick e2e-qwen e2e-smollm e2e-v66 e2e-v66-full v6.6-test-help v6.6-test-quick v6.6-sanity v6.6-test-parity v6.6-test-memory v6.6-test-divergence v6.6-test-nan v6.6-test-all v6.6-test v6.6-download v6.6-kernel-map-regenerate v6.6-kernel-map-gate v6.6-validate-contracts v6.6-validate-matrix v6.6-validate-matrix-nightly v6.6-validate-matrix-smoke v6.6-validate-parity-matrix v6.6-validate-parity-matrix-required v6.6-validate-longdecode v6.6-gate v6.6-build v6.6 v6.6-full v6.6-ir-visualizer v6.6-memory-signoff v6.6-perf-gate v6.6-perf-gate-evaluate v7-help v7-sync-inference v7-infer-run v7-infer-gate v7-validate-contracts v7-parity-1tok v7-train-ir-smoke v7-train-ir-backward v7-train-parity-3 v7-train-parity-5 v7-gate-train v7-gate v7 profile-v6-prepare-runtime profile-v6-decode profile-v6-prefill profile-v6-flamegraph profile-v6-perf-stat profile-v6-vtune profile-v6-cachegrind profile-v6-full profile-v7-prepare-runtime profile-v7-decode profile-v7-prefill profile-v7-flamegraph profile-v7-perf-stat profile-v7-vtune profile-v7-advisor profile-v7-cachegrind profile-v7-full
.PHONY: v7-perf-gate v7-perf-gate-evaluate
.PHONY: v7-inference-smoke
.PHONY: v7-grad-fd v7-replay
.PHONY: regression-fast regression-fast-arm v7-regression-fast v8-regression-fast regression-full regression-family
.PHONY: v7-regression-backprop-fast v7-regression-backprop-full regression-backprop-fast regression-backprop-full
.PHONY: v7-regression-training-fast v7-regression-training-full regression-training-fast regression-training-full training-fast training-full
.PHONY: v7-benchmark-training-fp32-prepare v7-benchmark-training-fp32 benchmark-training-fp32
.PHONY: v7-profile-training-fp32-perf v7-profile-training-fp32-vtune v7-profile-training-fp32-advisor
.PHONY: v7-profile-training-spec19-qwen3-prepare v7-profile-training-spec19-qwen3-parity
.PHONY: v7-profile-training-spec19-qwen3-perf v7-profile-training-spec19-qwen3-vtune v7-profile-training-spec19-qwen3-advisor
.PHONY: v7-backprop-long-epoch v7-backprop-long-epoch-nightly
.PHONY: visualizer visualizer-full v7-ir-visualizer-e2e v7-ir-visualizer-e2e-nightly v8-visualizer-vision-artifacts
.PHONY: v7-visualizer-health v7-visualizer-generated-e2e
.PHONY: v7-dataset-normalize v7-dataset-classify v7-dataset-embeddings v7-dataset-attention v7-dataset-viewer v7-dataset-all
.PHONY: ck-cli-v7 ck-cli-v8 ck-session-v8 ck-bpe-train

# ============================================================================
# v6.6 Test Suite (delegates to version/legacy/v6.6/test/Makefile)
# ============================================================================
# Usage:
#   make v6.6-test-quick        - Quick sanity check
#   make v6.6-test-parity       - Layer-by-layer parity
#   make v6.6-test-memory       - Memory validation
#   make v6.6-test-all          - Run all v6.6 tests
#   make v6.6-download          - Download model
#   make v6.6-build             - Build v6.6 artifacts
#   make v6.6                   - Build v6.6 artifacts (main)
#   make v6.6-e2e               - Manual E2E sweep (Qwen2/Qwen3/Gemma)
# ============================================================================

# Default model used by v6.6 convenience targets.
# Override at invocation time, e.g.:
#   make v6.6-download V66_MODEL='hf://Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf'
V66_MODEL ?= hf://Qwen/Qwen2-0.5B-Instruct-GGUF/qwen2-0_5b-instruct-q4_k_m.gguf
V66_CHAT_TEMPLATE ?= auto
V66_RUN_ARGS ?= $(if $(filter auto,$(V66_CHAT_TEMPLATE)),,--chat-template $(V66_CHAT_TEMPLATE))
V66_PERF_RUNTIME ?= cli
V66_CLI_ARGS ?=
V66_WITH_VTUNE ?= 1
V66_PREP_WITH_PYTHON ?= 1
V66_FORCE_COMPILE ?= 1
V66_FORCE_COMPILE_ARG := $(if $(filter 1,$(V66_FORCE_COMPILE)),--force-compile,)
V66_CLI_TEMPLATE_ARGS = $(if $(filter none,$(V66_CHAT_TEMPLATE)),--no-chat-template,$(if $(findstring --chat-template none,$(V66_RUN_ARGS)),--no-chat-template,))

v6.6-test-help:
	@cd version/legacy/v6.6/test && make help

v6.6-help:
	@echo "=== v6.6 Quick Help ==="
	@echo ""
	@echo "Build v6.6 artifacts:"
	@echo "  make v6.6"
	@echo ""
	@echo "Manual E2E sweep (Qwen2/Qwen3/Gemma):"
	@echo "  make v6.6-e2e"
	@echo ""
	@echo "Required release gate:"
	@echo "  make v6.6-gate"
	@echo "  (kernel-map gate + contracts + matrix-smoke + parity matrix (runtime-optional) + long decode)"
	@echo "  make v6.6-validate-parity-matrix-required"
	@echo "  (strict runtime-required parity matrix for CI/release)"
	@echo ""
	@echo "Manual E2E (HF URLs):"
	@echo "  python3 version/legacy/v6.6/scripts/ck_run_v6_6.py run \\"
	@echo "    \"hf://Qwen/Qwen2-0.5B-Instruct-GGUF/qwen2-0_5b-instruct-q4_k_m.gguf\" \\"
	@echo "    --context-len 1024 --force-compile --prompt \"Hello\" --max-tokens 32"
	@echo "  python3 version/legacy/v6.6/scripts/ck_run_v6_6.py run \\"
	@echo "    \"hf://Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf\" \\"
	@echo "    --context-len 1024 --force-compile --prompt \"Hello\" --max-tokens 32"
	@echo "  python3 version/legacy/v6.6/scripts/ck_run_v6_6.py run \\"
	@echo "    \"hf://unsloth/gemma-3-270m-it-GGUF/gemma-3-270m-it-Q5_K_M.gguf\" \\"
	@echo "    --context-len 1024 --force-compile --prompt \"Hello\" --max-tokens 32"
	@echo ""
	@echo "Docs:"
	@echo "  docs site: v66-legacy.html (v6.6 legacy archive page)"

v6.6-test-quick v6.6-sanity:
	@cd version/legacy/v6.6/test && $(MAKE) quick

v6.6-test-parity:
	@cd version/legacy/v6.6/test && $(MAKE) parity

v6.6-test-memory:
	@cd version/legacy/v6.6/test && $(MAKE) memory

v6.6-test-divergence:
	@cd version/legacy/v6.6/test && $(MAKE) divergence

v6.6-test-nan:
	@cd version/legacy/v6.6/test && $(MAKE) nan

v6.6-test-all:
	@cd version/legacy/v6.6/test && $(MAKE) all

v6.6-test-trace:
	@cd version/legacy/v6.6/test && $(MAKE) trace ARGS=$(ARGS)

v6.6-test: v6.6-test-quick
	@echo "Run 'make v6.6-test-all' for comprehensive testing"

v6.6-download:
	@$(PYTHON) version/legacy/v6.6/scripts/ck_run_v6_6.py run "$(V66_MODEL)" --inspect-only

v6.6-kernel-map-regenerate:
	@$(PYTHON) version/legacy/v6.6/scripts/gen_kernel_registry_from_maps.py

v6.6-kernel-map-gate:
	@$(PYTHON) version/legacy/v6.6/scripts/gen_kernel_registry_from_maps.py --check
	@$(PYTHON) version/legacy/v6.6/kernel_maps/check_kernel_map_sync.py
	@$(PYTHON) version/legacy/v6.6/scripts/validate_kernel_registry.py

validate-registry:
	@echo "Validating kernel registry..."
	@$(PYTHON) version/legacy/v6.6/scripts/validate_kernel_registry.py
	@if [ $$? -ne 0 ]; then \
		echo "Registry validation failed"; \
		exit 1; \
	fi

v6.6-validate-contracts:
	@$(PYTHON) version/legacy/v6.6/scripts/validate_tooling_contracts.py --json-out version/legacy/v6.6/tools/contract_report_latest.json

v6.6-validate-matrix:
	@$(PYTHON) version/legacy/v6.6/scripts/validate_model_matrix_v6_6.py --allow-download --require-all --json-out version/legacy/v6.6/tools/model_matrix_report_latest.json

# Nightly matrix variant:
# - skips static preflight that is already covered by v6.6-validate-contracts
# - allows extra retries for transient build/cache fetch issues
# - keeps nightly as compatibility coverage instead of requiring every legacy row
#   to be present in every runner/cache state
v6.6-validate-matrix-nightly:
	@$(PYTHON) version/legacy/v6.6/scripts/validate_model_matrix_v6_6.py --allow-download --skip-static-contracts --retries 3 --retry-backoff-sec 5 --json-out version/legacy/v6.6/tools/model_matrix_report_latest.json

v6.6-validate-matrix-smoke:
	@$(PYTHON) version/legacy/v6.6/scripts/validate_model_matrix_v6_6.py --allow-download --with-smoke --require-all --json-out version/legacy/v6.6/tools/model_matrix_report_latest.json

# Runtime-optional parity pass for local developer gates.
# If llama runtime is missing, rows are SKIP and this target still exits 0.
v6.6-validate-parity-matrix:
	@$(PYTHON) version/legacy/v6.6/scripts/validate_parity_matrix_v6_6.py --allow-download --json-out version/legacy/v6.6/tools/parity_matrix_report_latest.json

v6.6-validate-parity-matrix-required:
	@$(PYTHON) version/legacy/v6.6/scripts/validate_parity_matrix_v6_6.py --allow-download --require-runtime --require-all --json-out version/legacy/v6.6/tools/parity_matrix_report_latest.json

v6.6-validate-longdecode:
	@$(PYTHON) version/legacy/v6.6/scripts/validate_long_decode_stability_v6_6.py --allow-download --require-all --json-out version/legacy/v6.6/tools/long_decode_report_latest.json

v6.6-gate:
	@$(MAKE) --no-print-directory v6.6-kernel-map-gate
	@$(PYTHON) version/legacy/v6.6/scripts/validate_tooling_contracts.py --strict --json-out version/legacy/v6.6/tools/contract_report_latest.json
	@$(PYTHON) version/legacy/v6.6/scripts/validate_model_matrix_v6_6.py --allow-download --with-smoke --require-all --skip-static-contracts --json-out version/legacy/v6.6/tools/model_matrix_report_latest.json
	@$(PYTHON) version/legacy/v6.6/scripts/validate_parity_matrix_v6_6.py --allow-download --json-out version/legacy/v6.6/tools/parity_matrix_report_latest.json
	@$(PYTHON) version/legacy/v6.6/scripts/validate_long_decode_stability_v6_6.py --allow-download --require-all --json-out version/legacy/v6.6/tools/long_decode_report_latest.json

v6.6-build: validate-registry v6.6-gate
	@$(PYTHON) version/legacy/v6.6/scripts/ck_run_v6_6.py run "$(V66_MODEL)" --generate-only $(V66_FORCE_COMPILE_ARG) --context-len 128 --max-tokens 1 --prompt "Hello"

v6.6: v6.6-build

v6.6-e2e:
	@./scripts/e2e_manual_v66.sh

v6.6-full: v6.6-download v6.6-build v6.6-test-all

V7_MODEL ?= hf://Qwen/Qwen2-0.5B-Instruct-GGUF/qwen2-0_5b-instruct-q4_k_m.gguf
V7_SMOKE_MODEL_GEMMA ?= hf://unsloth/gemma-3-270m-it-GGUF/gemma-3-270m-it-Q5_K_M.gguf
V7_SMOKE_MODEL_QWEN2 ?= hf://Qwen/Qwen2-0.5B-Instruct-GGUF/qwen2-0_5b-instruct-q4_k_m.gguf
V7_SMOKE_MODEL_QWEN3 ?= hf://Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf
V7_REQUIREMENTS ?= version/v7/requirements.txt
V7_VENV_PY ?= .venv/bin/python
V7_VENV_STAMP ?= .venv/.v7_requirements.stamp
V7_DOCTOR_SCRIPT ?= version/v7/scripts/v7_doctor.py
V7_DOCTOR_SH ?= version/v7/scripts/v7_doctor.sh
V7_CHAT_TEMPLATE ?= auto
V7_WEIGHT_DTYPE ?=
V7_WEIGHT_DTYPE_ARG := $(if $(strip $(V7_WEIGHT_DTYPE)),--weight-dtype $(V7_WEIGHT_DTYPE),)
V7_RUN_ARGS ?= $(V7_WEIGHT_DTYPE_ARG) $(if $(filter auto,$(V7_CHAT_TEMPLATE)),,--chat-template $(V7_CHAT_TEMPLATE))
V7_PERF_RUNTIME ?= cli
V7_CLI_ARGS ?=
V7_WITH_VTUNE ?= 1
V7_WITH_ADVISOR ?= 1
V7_VTUNE_DEEP ?= 1
V7_PREP_WITH_PYTHON ?= 1
V7_FORCE_COMPILE ?= 1
V7_FORCE_COMPILE_ARG := $(if $(filter 1,$(V7_FORCE_COMPILE)),--force-compile,)
V7_FORCE_CONVERT ?= 1
V7_FORCE_CONVERT_ARG := $(if $(filter 1,$(V7_FORCE_CONVERT)),--force-convert,)
V7_AUTO_OPEN ?= 1
V7_DEMO_CONTEXT ?= 1024
V7_DEMO_PROMPT ?= Hello
V7_DEMO_MAX_TOKENS ?= 16
V7_CAPTURE_CONTEXT ?= 1024
V7_CAPTURE_PROMPT ?= Hello
V7_CAPTURE_MAX_TOKENS ?= 1
V7_REPORT_DIR ?= version/v7/.cache/reports
V7_CLI_TEMPLATE_ARGS = $(if $(filter none,$(V7_CHAT_TEMPLATE)),--no-chat-template,$(if $(findstring --chat-template none,$(V7_RUN_ARGS)),--no-chat-template,))
V8_MODEL ?= hf://Qwen/Qwen2-0.5B-Instruct-GGUF/qwen2-0_5b-instruct-q4_k_m.gguf
V8_CHAT_TEMPLATE ?= auto
V8_WEIGHT_DTYPE ?=
V8_WEIGHT_DTYPE_ARG := $(if $(strip $(V8_WEIGHT_DTYPE)),--weight-dtype $(V8_WEIGHT_DTYPE),)
V8_RUN_ARGS ?= $(V8_WEIGHT_DTYPE_ARG) $(if $(filter auto,$(V8_CHAT_TEMPLATE)),,--chat-template $(V8_CHAT_TEMPLATE))
V8_PERF_RUNTIME ?= cli
V8_CLI_ARGS ?=
V8_WITH_VTUNE ?= 1
V8_WITH_ADVISOR ?= 1
V8_VTUNE_DEEP ?= 1
V8_PREP_WITH_PYTHON ?= 1
V8_FORCE_COMPILE ?= 1
V8_FORCE_COMPILE_ARG := $(if $(filter 1,$(V8_FORCE_COMPILE)),--force-compile,)
V8_FORCE_CONVERT ?= 1
V8_FORCE_CONVERT_ARG := $(if $(filter 1,$(V8_FORCE_CONVERT)),--force-convert,)
V8_AUTO_OPEN ?= 1
V8_DEMO_CONTEXT ?= 1024
V8_DEMO_PROMPT ?= Hello
V8_DEMO_MAX_TOKENS ?= 16
V8_CAPTURE_CONTEXT ?= 1024
V8_CAPTURE_PROMPT ?= Hello
V8_CAPTURE_MAX_TOKENS ?= 1
V8_REPORT_DIR ?= version/v8/.cache/reports
V8_ARCH_CONTRACT_JSON ?= $(V8_REPORT_DIR)/architecture_contracts_latest.json
V8_CLI_TEMPLATE_ARGS = $(if $(filter none,$(V8_CHAT_TEMPLATE)),--no-chat-template,$(if $(findstring --chat-template none,$(V8_RUN_ARGS)),--no-chat-template,))
V7_TRAIN_MANIFEST ?=
V7_TRAIN_MAX_LAYERS ?= 2
V7_TRAIN_ALLOW_PARTIAL ?= 0
V7_TRAIN_STRICT_UNRESOLVED ?= 1
V7_TRAIN_CHECKPOINT_POLICY ?= none
V7_TRAIN_CODEGEN_IR2 ?= $(V7_REPORT_DIR)/ir2_train_backward_latest.json
V7_TRAIN_CODEGEN_OUT ?= $(V7_REPORT_DIR)/generated_train_runtime_v7.c
V7_TRAIN_CODEGEN_SUMMARY ?= $(V7_REPORT_DIR)/generated_train_runtime_v7_summary.json
V7_TRAIN_CODEGEN_OBJ ?= $(V7_REPORT_DIR)/generated_train_runtime_v7.o
V7_TRAIN_LAYOUT_OUT ?= $(V7_REPORT_DIR)/layout_train_latest.json
V7_TRAIN_LAYOUT_AUDIT ?= $(V7_REPORT_DIR)/layout_train_audit_latest.json
V7_TINY_OUT_DIR ?= version/v7/runs/tiny_init
V7_TINY_SEED ?= 42
V7_TINY_LAYERS ?= 2
V7_TINY_VOCAB ?= 256
V7_TINY_EMBED ?= 128
V7_TINY_HIDDEN ?= 256
V7_TINY_HEADS ?= 8
V7_TINY_KV_HEADS ?= 4
V7_TINY_CTX ?= 128
V7_KERNEL_PARITY_OPT_JSON ?= $(V7_REPORT_DIR)/optimizer_parity_latest.json
V7_KERNEL_PARITY_GEMM_JSON ?= $(V7_REPORT_DIR)/gemm_backward_shape_sweep_latest.json
V7_KERNEL_PARITY_RMS_SWIGLU_JSON ?= $(V7_REPORT_DIR)/rms_swiglu_backward_parity_latest.json
V7_GATE_WITH_KERNEL_PARITY ?= 1
V7_KERNEL_PARITY_QK_STRICT_ISA ?= 0
V7_KERNEL_PARITY_QK_JSON ?= $(V7_REPORT_DIR)/qk_norm_backward_parity_isa_latest.json
V7_KERNEL_PARITY_QK_JSON_STRICT ?= $(V7_REPORT_DIR)/qk_norm_backward_parity_isa_strict_latest.json
V7_TRAIN_LONG_HORIZON_EPOCHS ?= 3
V7_TRAIN_LONG_HORIZON_SEQ_LEN ?= 8
V7_TRAIN_LONG_HORIZON_TOTAL_TOKENS ?= 4096
V7_TRAIN_LONG_HORIZON_GRAD_ACCUM ?= 8
V7_TRAIN_LONG_HORIZON_VOCAB ?= 1024
V7_TRAIN_LONG_HORIZON_D_MODEL ?= 256
V7_TRAIN_LONG_HORIZON_HIDDEN ?= 1024
V7_TRAIN_LONG_HORIZON_LR ?= 5e-4
V7_TRAIN_LONG_HORIZON_SEED ?= 42
V7_TRAIN_LONG_HORIZON_TEXT ?= Hello!
V7_TRAIN_LONG_HORIZON_LOSS_TOL ?= 2e-5
V7_TRAIN_LONG_HORIZON_PARAM_TOL ?= 3e-5
V7_TRAIN_LONG_HORIZON_DIAG_EVERY ?= 10
V7_TRAIN_LONG_HORIZON_JSON ?= $(V7_REPORT_DIR)/train_parity_long_horizon_latest.json
V7_TRAIN_DRIFT_SMOKE_STEPS ?= 70
V7_TRAIN_DRIFT_SMOKE_JSON ?= $(V7_REPORT_DIR)/train_parity_drift_smoke_latest.json
V7_TRAIN_PROD_MAX_GRAD_NORM ?= 1.0
V7_TRAIN_ENFORCE_PROD_SAFETY ?= 1
V7_TRAIN_ALLOW_UNSAFE_ADAMW_LR ?= 0
V7_TRAIN_PROD_SAFETY_FLAGS := $(if $(filter 1,$(V7_TRAIN_ENFORCE_PROD_SAFETY)),--enforce-production-safety,) $(if $(filter 1,$(V7_TRAIN_ALLOW_UNSAFE_ADAMW_LR)),--allow-unsafe-adamw-lr,)
V7_TRAIN_DRIFT_LOCALIZE_STEP ?= 65
V7_TRAIN_DRIFT_LOCALIZE_TOL ?= 1e-6
V7_TRAIN_DRIFT_LOCALIZE_SOURCE ?= ck
V7_TRAIN_DRIFT_LOCALIZE_MAX_STEPS ?= 80
V7_TRAIN_DRIFT_LOCALIZE_JSON ?= $(V7_REPORT_DIR)/train_parity_drift_localize_latest.json
V7_TRAIN_REALISTIC_STEPS ?= 320
V7_TRAIN_REALISTIC_TEXT ?= The quick brown fox jumps over the lazy dog. In optimization practice, stable gradients and careful clipping matter. Diverse token windows reduce periodic aliasing and expose long-horizon drift sooner.
V7_TRAIN_REALISTIC_JSON ?= $(V7_REPORT_DIR)/train_parity_realistic_long_horizon_latest.json
V7_TRAIN_RUNTIME_PARITY_RUN_DIR ?= /tmp/v7_runtime_parity
V7_TRAIN_RUNTIME_PARITY_EPOCHS ?= 5
V7_TRAIN_RUNTIME_PARITY_SEQ_LEN ?= $(V7_TRAIN_LONG_HORIZON_SEQ_LEN)
V7_TRAIN_RUNTIME_PARITY_TOTAL_TOKENS ?= $(V7_TRAIN_LONG_HORIZON_TOTAL_TOKENS)
V7_TRAIN_RUNTIME_PARITY_GRAD_ACCUM ?= $(V7_TRAIN_LONG_HORIZON_GRAD_ACCUM)
V7_TRAIN_RUNTIME_PARITY_VOCAB ?= $(V7_TRAIN_LONG_HORIZON_VOCAB)
V7_TRAIN_RUNTIME_PARITY_D_MODEL ?= $(V7_TRAIN_LONG_HORIZON_D_MODEL)
V7_TRAIN_RUNTIME_PARITY_HIDDEN ?= $(V7_TRAIN_LONG_HORIZON_HIDDEN)
V7_TRAIN_RUNTIME_PARITY_SEED ?= $(V7_TRAIN_LONG_HORIZON_SEED)
V7_TRAIN_RUNTIME_PARITY_EVERY ?= $(V7_TRAIN_RUNTIME_PARITY_GRAD_ACCUM)
V7_TRAIN_RUNTIME_PARITY_STRESS_LR ?= 1e-3
V7_TRAIN_RUNTIME_PARITY_STRESS_TEXT ?= $(V7_TRAIN_LONG_HORIZON_TEXT)
V7_TRAIN_RUNTIME_PARITY_STRESS_JSON ?= $(V7_REPORT_DIR)/train_runtime_parity_stress_latest.json
V7_TRAIN_RUNTIME_PARITY_REALISTIC_LR ?= 5e-4
V7_TRAIN_RUNTIME_PARITY_REALISTIC_TEXT ?= $(V7_TRAIN_REALISTIC_TEXT)
V7_TRAIN_RUNTIME_PARITY_REALISTIC_JSON ?= $(V7_REPORT_DIR)/train_runtime_parity_realistic_latest.json
V7_TRAIN_RUNTIME_PARITY_DUMP_ON_DRIFT ?= 0
V7_TRAIN_RUNTIME_PARITY_DUMP_FLAG := $(if $(filter 1,$(V7_TRAIN_RUNTIME_PARITY_DUMP_ON_DRIFT)),--dump-on-drift,)
V7_TRAIN_RUNTIME_PARITY_BITWISE ?= 0
V7_TRAIN_RUNTIME_PARITY_BITWISE_FLAG := $(if $(filter 1,$(V7_TRAIN_RUNTIME_PARITY_BITWISE)),--bitwise-parity,)
V7_BACKPROP_LONG_EPOCH_MODE ?= smoke
V7_BACKPROP_LONG_EPOCH_NIGHTLY_MODE ?= smoke
V7_GATE_WITH_LONG_HORIZON_PARITY ?= 1
V7_GATE_WITH_BPE_TRAIN_PARITY ?= 1
V7_GATE_WITH_REPLAY_ACCUM ?= 1
V7_GATE_WITH_BACKPROP_PLUMBING ?= 1
V7_GATE_WITH_BACKPROP_STITCH_RUNTIME ?= 1
V7_GATE_WITH_SVG_OVERFIT ?= 0
V7_BPE_TRAIN_PARITY_JSON ?= $(V7_REPORT_DIR)/v7_bpe_train_parity_latest.json
V7_SVG_OVERFIT_JSON ?= $(V7_REPORT_DIR)/svg_overfit_regression_latest.json
V7_BACKPROP_PLUMBING_JSON ?= $(V7_REPORT_DIR)/backprop_plumbing_latest.json
V7_BACKPROP_STITCH_JSON ?= $(V7_REPORT_DIR)/backprop_stitch_runtime_latest.json
V7_BACKPROP_STITCH_ACCUM_JSON ?= $(V7_REPORT_DIR)/backprop_stitch_runtime_accum_latest.json
V7_BACKPROP_STITCH_DUMP_CHECK_TOPK ?= 32
V7_BACKPROP_STITCH_RUN_DIR ?= /tmp/v7_backprop_stitch_runtime
V7_BACKPROP_STITCH_ACCUM ?= 4
V7_BACKPROP_STITCH_TOTAL_TOKENS ?= 32
V7_BACKPROP_PLUMBING_RUNTIME_REPORT ?=
V7_BACKPROP_PLUMBING_RUNTIME_SUMMARY ?=
V7_BACKPROP_MATRIX_REPORT_ROOT ?= $(V7_REPORT_DIR)/backprop_family_matrix
V7_TRAIN_BENCHMARK_SCRIPT ?= version/v7/scripts/benchmark_train_fp32_v7.py
V7_TRAIN_BENCHMARK_CACHE_DIR ?= version/v7/.cache/models
V7_TRAIN_BENCHMARK_REPORT_ROOT ?= $(V7_REPORT_DIR)/train_benchmark_fp32
V7_TRAIN_BENCHMARK_JSON ?= $(V7_TRAIN_BENCHMARK_REPORT_ROOT)/v7_train_benchmark_fp32_latest.json
V7_TRAIN_BENCHMARK_MD ?= $(V7_TRAIN_BENCHMARK_REPORT_ROOT)/v7_train_benchmark_fp32_latest.md
V7_TRAIN_BENCHMARK_RUN_DIR ?= version/v7/.cache/models/train/benchmark_fp32_canonical
V7_TRAIN_BENCHMARK_TEMPLATE ?= qwen3
V7_TRAIN_BENCHMARK_INIT ?= xavier_uniform
V7_TRAIN_BENCHMARK_LAYERS ?= 1
V7_TRAIN_BENCHMARK_VOCAB ?= 1024
V7_TRAIN_BENCHMARK_D_MODEL ?= 256
V7_TRAIN_BENCHMARK_HIDDEN ?= 1024
V7_TRAIN_BENCHMARK_NUM_HEADS ?= 8
V7_TRAIN_BENCHMARK_NUM_KV_HEADS ?= 4
V7_TRAIN_BENCHMARK_CONTEXT_LEN ?= 128
V7_TRAIN_BENCHMARK_SEQ_LEN ?= 8
V7_TRAIN_BENCHMARK_TOTAL_TOKENS ?= 2048
V7_TRAIN_BENCHMARK_GRAD_ACCUM ?= 8
V7_TRAIN_BENCHMARK_EPOCHS ?= 1
V7_TRAIN_BENCHMARK_LR ?= 5e-4
V7_TRAIN_BENCHMARK_THREADS ?= 8
V7_TRAIN_BENCHMARK_SEED ?= 42
V7_TRAIN_BENCHMARK_PROMPT ?= Hello!
V7_TRAIN_BENCHMARK_BRIDGE ?= legacy
V7_TRAIN_BENCHMARK_CHECKPOINT ?= none
V7_TRAIN_BENCHMARK_AFFINITY ?=
V7_TRAIN_SPEC19_QWEN3_CACHE_DIR ?= version/v7/.cache/models
V7_TRAIN_SPEC19_QWEN3_REPORT_ROOT ?= $(V7_REPORT_DIR)/train_profile_spec19_qwen3
V7_TRAIN_SPEC19_QWEN3_RUN_DIR ?= version/v7/.cache/models/train/spec19_qwen3_profile_l3_d192_h384_ctx768
V7_TRAIN_SPEC19_QWEN3_TEMPLATE ?= qwen3
V7_TRAIN_SPEC19_QWEN3_INIT ?= xavier_uniform
V7_TRAIN_SPEC19_QWEN3_LAYERS ?= 3
V7_TRAIN_SPEC19_QWEN3_VOCAB ?= 1024
V7_TRAIN_SPEC19_QWEN3_D_MODEL ?= 192
V7_TRAIN_SPEC19_QWEN3_HIDDEN ?= 384
V7_TRAIN_SPEC19_QWEN3_NUM_HEADS ?= 8
V7_TRAIN_SPEC19_QWEN3_NUM_KV_HEADS ?= 4
V7_TRAIN_SPEC19_QWEN3_CONTEXT_LEN ?= 768
V7_TRAIN_SPEC19_QWEN3_SEQ_LEN ?= 32
V7_TRAIN_SPEC19_QWEN3_TOTAL_TOKENS ?= 4096
V7_TRAIN_SPEC19_QWEN3_GRAD_ACCUM ?= 4
V7_TRAIN_SPEC19_QWEN3_EPOCHS ?= 1
V7_TRAIN_SPEC19_QWEN3_LR ?= 5e-4
V7_TRAIN_SPEC19_QWEN3_THREADS ?= 8
V7_TRAIN_SPEC19_QWEN3_SEED ?= 42
V7_TRAIN_SPEC19_QWEN3_PROMPT ?= Hello!
V7_TRAIN_SPEC19_QWEN3_BRIDGE ?= legacy
V7_TRAIN_SPEC19_QWEN3_CHECKPOINT ?= none
V7_TRAIN_SPEC19_QWEN3_PARITY_PROFILE ?= strict
V7_TRAIN_SPEC19_QWEN3_PARITY_JSON ?= $(V7_TRAIN_SPEC19_QWEN3_REPORT_ROOT)/parity/training_parity_regimen_latest.json
V7_TRAIN_SPEC19_QWEN3_PARITY_MD ?= $(V7_TRAIN_SPEC19_QWEN3_REPORT_ROOT)/parity/training_parity_regimen_latest.md
V7_TRAIN_SPEC19_QWEN3_PARITY_LOGS ?= $(V7_TRAIN_SPEC19_QWEN3_REPORT_ROOT)/parity/training_parity_regimen_logs
V7_TRAIN_SPEC19_QWEN3_PARITY_FORCE ?= 0
V7_BACKPROP_MATRIX_JSON ?= $(V7_BACKPROP_MATRIX_REPORT_ROOT)/v7_backprop_family_matrix_latest.json
V7_BACKPROP_MATRIX_MD ?= $(V7_BACKPROP_MATRIX_REPORT_ROOT)/v7_backprop_family_matrix_latest.md
V7_BACKPROP_MATRIX_EXTENDED ?= 0
V7_BACKPROP_MATRIX_CACHE_DIR ?= version/v7/.cache
V7_BACKPROP_MATRIX_FORCE ?= 0
V7_BACKPROP_MATRIX_FAMILIES ?=
BACKPROP_LATEST_VERSION ?= v8
BACKPROP_FAST_TARGET ?= $(BACKPROP_LATEST_VERSION)-regression-backprop-fast
BACKPROP_FULL_TARGET ?= $(BACKPROP_LATEST_VERSION)-regression-backprop-full
V7_VISUALIZER_E2E_MODEL ?= $(if $(wildcard $(HOME)/.cache/ck-engine-v7/models/Qwen--Qwen3-0.6B-GGUF),$(HOME)/.cache/ck-engine-v7/models/Qwen--Qwen3-0.6B-GGUF,$(if $(wildcard $(HOME)/.cache/ck-engine-v7/models/Qwen--Qwen2-0.5B-Instruct-GGUF),$(HOME)/.cache/ck-engine-v7/models/Qwen--Qwen2-0.5B-Instruct-GGUF,$(V7_SMOKE_MODEL_QWEN2)))
V7_VISUALIZER_E2E_CONTEXT ?= 1024
V7_VISUALIZER_E2E_MAX_TOKENS ?= 1
V7_VISUALIZER_E2E_JSON ?= $(V7_REPORT_DIR)/ir_visualizer_e2e_latest.json
V7_VISUALIZER_E2E_FORCE_COMPILE ?= 1
V7_VISUALIZER_E2E_FORCE_CONVERT ?= 1
V7_VISUALIZER_E2E_WITH_TRAIN ?= 0
V7_VISUALIZER_E2E_SKIP_INFERENCE_PARITY ?= 0
V7_RUNBOOK_E2E_RUN ?= /tmp/v7_runbook_e2e_v7
V7_RUNBOOK_E2E_MODE ?= smoke
V7_RUNBOOK_E2E_DATA ?= version/v7/data/svg_assets_train.txt
V7_RUNBOOK_E2E_JSON ?= $(V7_REPORT_DIR)/runbook_e2e_latest.json
V7_CKTOP_RUN ?= /tmp/v7_runtime_parity
V7_PIPELINE_RUN ?= /tmp/v7_pipeline_run
V7_PIPELINE_TOKENIZER ?= byte
V7_PIPELINE_DATASET_REPEATS ?= 10
V7_PIPELINE_EPOCHS ?= 10
V7_PIPELINE_SEQ_LEN ?= 32
V7_PIPELINE_TOTAL_TOKENS ?= 1024
V7_PIPELINE_GRAD_ACCUM ?= 1
V7_PIPELINE_LR ?= 5e-4
V7_PIPELINE_WITH_TORCH ?= 1
V7_PIPELINE_OPEN_VIS ?= 1
V7_PIPELINE_WORK_DIR ?=
V7_PIPELINE_JSON ?= $(V7_REPORT_DIR)/train_data_pipeline_latest.json
V7_STABILIZATION_RUN_ROOT ?=
V7_STABILIZATION_DATA ?= version/v7/data/svg_assets_train.txt
V7_STABILIZATION_LAYERS ?= 1,2,3,4
V7_STABILIZATION_TOKEN_BUDGETS ?= 2048,4096
V7_STABILIZATION_SEQ_LEN ?= 16
V7_STABILIZATION_GRAD_ACCUM_SWEEP ?= 2,4,8
V7_STABILIZATION_SWEEP_EPOCHS ?= 2
V7_STABILIZATION_FORWARD_EPOCHS ?= 10
V7_STABILIZATION_VOCAB ?= 256
V7_STABILIZATION_D_MODEL ?= 64
V7_STABILIZATION_HIDDEN ?= 128
V7_STABILIZATION_LR ?= 1e-3
V7_STABILIZATION_SEED ?= 42
V7_STABILIZATION_LOSS_TOL ?= 2e-5
V7_STABILIZATION_PARAM_TOL ?= 3e-5
V7_STABILIZATION_CK_LOSS_BACKEND ?= c_ptref
V7_STABILIZATION_RUNTIME_CHECKS ?= 1
V7_STABILIZATION_BACKEND_XRAY ?= 1
V7_STABILIZATION_FORCE ?= 1
V7_STABILIZATION_MAIN_RUN_DIR ?=
V7_STABILIZATION_FAMILY_TEMPLATES ?= qwen2
V7_STABILIZATION_JSON ?= $(V7_REPORT_DIR)/training_stabilization_scorecard_latest.json
V7_STABILIZATION_MD ?= $(V7_REPORT_DIR)/training_stabilization_scorecard_latest.md
V7_STABILIZATION_HISTORY ?= $(V7_REPORT_DIR)/training_stabilization_history.jsonl

.PHONY: v7-init v7-doctor v7-demo-runtime v7-capture-artifacts v7-profile-dashboard \
	v7-qk-norm-backward-parity v7-qk-norm-backward-parity-isa v7-qk-norm-backward-parity-isa-strict v7-rms-swiglu-backward-parity \
	v7-kernel-parity-train v7-init-tiny v7-train-layout-smoke v7-train-memory-audit v7-train-codegen v7-train-compile-smoke v7-train-c-smoke \
	v7-train-parity-drift-smoke v7-train-parity-drift-localize v7-train-parity-long-horizon v7-train-parity-long-horizon-realistic \
	v7-train-runtime-parity-prepare v7-train-runtime-parity-stress v7-train-runtime-parity-realistic v7-train-runtime-parity-long-horizon \
	v7-backprop-long-epoch v7-backprop-long-epoch-nightly v7-backprop-production-ready test-v7-bpe-train-parity v7-replay-accum \
	v7-backprop-plumbing v7-backprop-stitch-runtime v7-backprop-stitch-runtime-accum test-v7-svg-overfit-regression \
	v7-train-data-pipeline v7-stabilization-nightly v7-ir-visualizer-e2e v7-runbook-e2e v7-kernel-map-contracts \
	v7-ctop v7-ctop-demo

.PHONY: v8-init v8-doctor v8-capture-artifacts v8-capture-artifacts-run v8-profile-dashboard v8-profile-dashboard-run \
	v8-compile-train-runtime v8-training-certify-fp32 v8-training-workflow-fp32 v8-training-matrix-fp32 v8-training-matrix-nightly v8-training-composition-fp32 v8-training-composition-nightly v8-training-capability-ledger-check v8-training-python-authoring-smoke v8-regression-fast v8-regression-full v8-regression-family

v7-help:
	@echo "=== v7 Training Foundation (fp32 correctness-first) ==="
	@echo ""
	@echo "Targets:"
	@echo "  make v7-init"
	@echo "  make v7-doctor"
	@echo "  make v7-demo-runtime V7_MODEL=$(V7_SMOKE_MODEL_QWEN3)"
	@echo "  make v7-capture-artifacts V7_MODEL=$(V7_SMOKE_MODEL_QWEN3)"
	@echo "  make v7-profile-dashboard V7_MODEL=$(V7_SMOKE_MODEL_QWEN3)"
	@echo "  make v7-sync-inference"
	@echo "  make v7-infer-run"
	@echo "  make v7-infer-gate"
	@echo "  make v7-inference-smoke"
	@echo "  make v7-perf-gate"
	@echo "  make profile-v7-full"
	@echo "  make profile-v7-advisor"
	@echo "  make visualizer"
	@echo "  make visualizer-full"
	@echo "  make v7-runbook-e2e"
	@echo "  make v7-validate-contracts"
	@echo "  make v7-parity-1tok"
	@echo "  make v7-qk-norm-backward-parity"
	@echo "  make v7-qk-norm-backward-parity-isa"
	@echo "  make v7-qk-norm-backward-parity-isa-strict"
	@echo "  make v7-rms-swiglu-backward-parity"
	@echo "  make v7-kernel-parity-train"
	@echo "  make v7-train-ir-smoke"
	@echo "  make v7-train-ir-backward"
	@echo "  make v7-train-layout-smoke"
	@echo "  make v7-train-memory-audit"
	@echo "  make v7-train-codegen"
	@echo "  make v7-train-compile-smoke"
	@echo "  make v7-init-tiny"
	@echo "  make v7-grad-fd"
	@echo "  make v7-replay"
	@echo "  make v7-replay-accum"
	@echo "  make v7-backprop-plumbing"
	@echo "  make v7-backprop-stitch-runtime"
	@echo "  make v7-backprop-stitch-runtime-accum"
	@echo "  make v7-train-parity-3"
	@echo "  make v7-train-parity-5"
	@echo "  make test-v7-bpe-train-parity"
	@echo "  make test-v7-svg-overfit-regression"
	@echo "  make v7-train-data-pipeline"
	@echo "  make v7-stabilization-nightly"
	@echo "     knobs: V7_PIPELINE_TOKENIZER=byte|bpe V7_PIPELINE_WITH_TORCH=0|1 V7_PIPELINE_OPEN_VIS=0|1 (default: 1)"
	@echo "     knobs: V7_STABILIZATION_LAYERS=1,2,3,4 V7_STABILIZATION_TOKEN_BUDGETS=2048,4096 V7_STABILIZATION_GRAD_ACCUM_SWEEP=2,4,8 V7_STABILIZATION_FAMILY_TEMPLATES=qwen2 V7_STABILIZATION_MAIN_RUN_DIR=/path/to/run"
	@echo "  make v7-train-parity-drift-smoke"
	@echo "  make v7-train-parity-drift-localize"
	@echo "  make v7-train-parity-long-horizon"
	@echo "  make v7-train-parity-long-horizon-realistic"
	@echo "  make v7-train-runtime-parity-stress"
	@echo "  make v7-train-runtime-parity-realistic"
	@echo "  make v7-train-runtime-parity-long-horizon"
	@echo "  make v7-ctop"
	@echo "  make v7-ctop-demo"
	@echo "  make v7-backprop-long-epoch"
	@echo "  make v7-backprop-long-epoch-nightly"
	@echo "  make v7-backprop-production-ready"
	@echo "  make regression-training-fast"
	@echo "  make regression-training-full"
	@echo "  make training-fast"
	@echo "  make training-full"
	@echo "  make v7-benchmark-training-fp32"
	@echo "  make v7-profile-training-fp32-perf"
	@echo "  make v7-profile-training-fp32-vtune"
	@echo "  make v7-profile-training-fp32-advisor"
	@echo "  make v7-profile-training-spec19-qwen3-parity"
	@echo "  make v7-profile-training-spec19-qwen3-perf"
	@echo "  make v7-profile-training-spec19-qwen3-vtune"
	@echo "  make v7-profile-training-spec19-qwen3-advisor"
	@echo "  make regression-backprop-fast"
	@echo "  make regression-backprop-full"
	@echo "  make v7-regression-backprop-fast"
	@echo "  make v7-regression-backprop-full"
	@echo "  make v7-regression-training-fast"
	@echo "  make v7-regression-training-full"
	@echo "  make v7-gate-train"
	@echo "  make v7-gate"
	@echo "  make v7"
	@echo ""
	@echo "Notes:"
	@echo "  - inference baseline is v7-named under version/v7/"
	@echo "  - run v7-sync-inference only when intentionally re-syncing from version/legacy/v6.6"
	@echo "  - v7.0 scope: deterministic fp32 correctness only"
	@echo "  - v7.2 scope: bf16, optimization, threaded fast mode"
	@echo "  - reports written to $(V7_REPORT_DIR)/*.json"
	@echo "  - v7-train-ir-smoke resolves manifest automatically if V7_TRAIN_MANIFEST is unset"
	@echo "  - training IR always reads from weights_manifest.json (generated by converter/init script)"
	@echo "  - v7-train-codegen emits compile-ready C runtime from IR2 backward artifact"
	@echo "  - v7-train-layout-smoke emits layout_train + overlap/bounds audit from IR2 tensor metadata"
	@echo "  - v7-stabilization-nightly runs tokenizer gates (ascii_bpe+bpe roundtrip exact) + parity matrix over depth/token budgets"
	@echo "  - default is strict: V7_TRAIN_STRICT_UNRESOLVED=1 and V7_TRAIN_ALLOW_PARTIAL=0"
	@echo "  - v7-kernel-parity-train uses ISA matrix by default; set V7_KERNEL_PARITY_QK_STRICT_ISA=1 for strict ISA fallback failures"
	@echo "  - set V7_TRAIN_ALLOW_PARTIAL=1 only while iterating unfinished grad-rules"
	@echo "  - long-horizon drift smoke is enforced in v7-gate-train by default (V7_GATE_WITH_LONG_HORIZON_PARITY=1)"
	@echo "  - backprop plumbing audit is enabled in v7-gate-train by default (V7_GATE_WITH_BACKPROP_PLUMBING=1)"
	@echo "  - one-step runtime stitch smoke is enabled in v7-gate-train by default (V7_GATE_WITH_BACKPROP_STITCH_RUNTIME=1)"
	@echo "  - production train safety defaults: max-grad-norm=$(V7_TRAIN_PROD_MAX_GRAD_NORM), enforce=$(V7_TRAIN_ENFORCE_PROD_SAFETY)"
	@echo "  - v7-backprop-long-epoch defaults to smoke mode (set V7_BACKPROP_LONG_EPOCH_MODE=full for full horizon)"
	@echo "  - runtime parity bitwise diagnostics: set V7_TRAIN_RUNTIME_PARITY_BITWISE=1 (forces --bitwise-parity)"
	@echo "  - training regression: regression-training-fast is the stable entrypoint and currently routes to $(BACKPROP_FAST_TARGET)"
	@echo "  - compatibility aliases regression-backprop-fast and training-fast route to the same fast training checks"
	@echo "  - versioned v7-regression-training-* and older backprop-named targets remain compatibility shims"
	@echo "  - manual v7 fast matrix covers qwen2/qwen3/gemma/nanbeige; full adds qwen35"
	@echo "  - family override for smoke/triage: V7_BACKPROP_MATRIX_FAMILIES=qwen3 or qwen2,qwen3"
	@echo "  - canonical CK-vs-Torch train benchmark: make v7-benchmark-training-fp32"
	@echo "  - locked workload profiler captures: make v7-profile-training-fp32-perf|vtune|advisor"
	@echo "  - spec19/qwen3 profiler lane: make v7-profile-training-spec19-qwen3-parity before perf|vtune|advisor"
	@echo "  - spec19 parity order is A1/A4 Python-oracle first, then D/E/F generated C runtime checks"
	@echo "  - live terminal monitor: make v7-ctop RUN=/tmp/v7_runtime_parity (or use v7-ctop-demo)"
	@echo "  - profiling toggles: V7_WITH_VTUNE=$(V7_WITH_VTUNE), V7_WITH_ADVISOR=$(V7_WITH_ADVISOR), V7_VTUNE_DEEP=$(V7_VTUNE_DEEP)"

$(V7_VENV_PY):
	@echo "Creating repo-local v7 virtualenv in .venv"
	@python3 -m venv .venv

$(V7_VENV_STAMP): $(V7_REQUIREMENTS) | $(V7_VENV_PY)
	@echo "Installing v7 Python dependencies from $(V7_REQUIREMENTS)"
	@$(V7_VENV_PY) -m pip install --upgrade pip
	@$(V7_VENV_PY) -m pip install -r $(V7_REQUIREMENTS)
	@touch $(V7_VENV_STAMP)

v7-doctor:
	@bash $(V7_DOCTOR_SH)

v7-init: $(V7_VENV_STAMP)
	@echo "v7 env ready: $(V7_VENV_PY)"
	@bash $(V7_DOCTOR_SH) || true
	@echo "Next:"
	@echo "  make v7-doctor"
	@echo "  make v7-demo-runtime V7_MODEL=$(V7_SMOKE_MODEL_QWEN3)"
	@echo "  make v7-capture-artifacts V7_MODEL=$(V7_SMOKE_MODEL_QWEN3)"
	@echo "  make v7-profile-dashboard V7_MODEL=$(V7_SMOKE_MODEL_QWEN3)"

v7-demo-runtime: v7-init
	@echo "Running v7 runtime demo for $(V7_MODEL)"
	@$(PYTHON) version/v7/scripts/ck_run_v7.py run "$(V7_MODEL)" \
		$(V7_FORCE_COMPILE_ARG) $(V7_FORCE_CONVERT_ARG) \
		--context-len $(V7_DEMO_CONTEXT) \
		--prompt "$(V7_DEMO_PROMPT)" --max-tokens $(V7_DEMO_MAX_TOKENS) \
		$(V7_RUN_ARGS)

v7-capture-artifacts: v7-init
	@echo "Capturing v7 operator artifacts for $(V7_MODEL)"
	@$(PYTHON) version/v7/scripts/ck_run_v7.py run "$(V7_MODEL)" \
		$(V7_FORCE_COMPILE_ARG) $(V7_FORCE_CONVERT_ARG) \
		--generate-only --generate-visualizer \
		--context-len $(V7_CAPTURE_CONTEXT) \
		--prompt "$(V7_CAPTURE_PROMPT)" --max-tokens $(V7_CAPTURE_MAX_TOKENS) \
		$(V7_RUN_ARGS)
	@cache_models="$${CK_CACHE_DIR:-$$HOME/.cache/ck-engine-v7/models}"; \
		model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V7_SCRIPT) --model-input "$(V7_MODEL)" )"; \
		report_path="$$model_dir/ir_report.html"; \
		hub_html="$$cache_models/ir_hub.html"; \
		hub_index="$$cache_models/runs_hub_index.json"; \
		$(PYTHON) version/v7/tools/open_ir_visualizer.py --generate --run "$$model_dir" --html-only --strict-run-artifacts --output "$$report_path"; \
		$(PYTHON) version/v7/tools/open_ir_hub.py --models-root "$$cache_models" --output "$$hub_html" --index-out "$$hub_index"; \
		echo "[OK] run dir: $$model_dir"; \
		echo "[OK] report: $$report_path"; \
		echo "[OK] hub: $$hub_html"; \
		if [ "$(V7_AUTO_OPEN)" = "1" ] && command -v xdg-open >/dev/null 2>&1; then \
			xdg-open "$$report_path" >/dev/null 2>&1 || true; \
			xdg-open "$$hub_html" >/dev/null 2>&1 || true; \
		fi

v7-capture-artifacts-run: v7-init
	@if [ -z "$(RUN)" ]; then \
		echo "Set RUN=/path/to/run"; \
		exit 2; \
	fi
	@$(MAKE) --no-print-directory v7-capture-artifacts V7_MODEL="$(RUN)" V7_AUTO_OPEN=$(V7_AUTO_OPEN) V7_FORCE_COMPILE=$(V7_FORCE_COMPILE) V7_FORCE_CONVERT=$(V7_FORCE_CONVERT) V7_CHAT_TEMPLATE="$(V7_CHAT_TEMPLATE)" V7_WEIGHT_DTYPE="$(V7_WEIGHT_DTYPE)"

v7-profile-dashboard: v7-init
	@echo "Capturing v7 profiling dashboard for $(V7_MODEL)"
	@$(MAKE) --no-print-directory v7-capture-artifacts V7_MODEL="$(V7_MODEL)" V7_AUTO_OPEN=0 V7_FORCE_COMPILE=$(V7_FORCE_COMPILE) V7_FORCE_CONVERT=$(V7_FORCE_CONVERT) V7_CHAT_TEMPLATE="$(V7_CHAT_TEMPLATE)" V7_WEIGHT_DTYPE="$(V7_WEIGHT_DTYPE)"
	@$(MAKE) --no-print-directory profile-v7-prepare-runtime V7_MODEL="$(V7_MODEL)" V7_FORCE_COMPILE=$(V7_FORCE_COMPILE) V7_PERF_RUNTIME=$(V7_PERF_RUNTIME) V7_CHAT_TEMPLATE="$(V7_CHAT_TEMPLATE)" V7_WEIGHT_DTYPE="$(V7_WEIGHT_DTYPE)"
	@$(MAKE) --no-print-directory profile-v7-decode V7_MODEL="$(V7_MODEL)" V7_FORCE_COMPILE=0 V7_PERF_RUNTIME=$(V7_PERF_RUNTIME) V7_CHAT_TEMPLATE="$(V7_CHAT_TEMPLATE)" V7_WEIGHT_DTYPE="$(V7_WEIGHT_DTYPE)"
	@$(MAKE) --no-print-directory profile-v7-perf-stat V7_MODEL="$(V7_MODEL)" V7_FORCE_COMPILE=0 V7_PERF_RUNTIME=$(V7_PERF_RUNTIME) V7_CHAT_TEMPLATE="$(V7_CHAT_TEMPLATE)" V7_WEIGHT_DTYPE="$(V7_WEIGHT_DTYPE)"
	@$(MAKE) --no-print-directory profile-v7-flamegraph-decode V7_MODEL="$(V7_MODEL)" V7_FORCE_COMPILE=0 V7_PERF_RUNTIME=$(V7_PERF_RUNTIME) V7_CHAT_TEMPLATE="$(V7_CHAT_TEMPLATE)" V7_WEIGHT_DTYPE="$(V7_WEIGHT_DTYPE)"
	@if command -v valgrind >/dev/null 2>&1 && command -v cg_merge >/dev/null 2>&1 && command -v cg_annotate >/dev/null 2>&1; then \
		$(MAKE) --no-print-directory profile-v7-cachegrind V7_MODEL="$(V7_MODEL)" V7_CHAT_TEMPLATE="$(V7_CHAT_TEMPLATE)" V7_WEIGHT_DTYPE="$(V7_WEIGHT_DTYPE)"; \
	else \
		echo "SKIP: cachegrind capture requires valgrind + cg_merge + cg_annotate"; \
	fi
	@$(MAKE) --no-print-directory v7-perf-gate-evaluate V7_MODEL="$(V7_MODEL)"
	@cache_models="$${CK_CACHE_DIR:-$$HOME/.cache/ck-engine-v7/models}"; \
		model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V7_SCRIPT) --model-input "$(V7_MODEL)" )"; \
		report_path="$$model_dir/ir_report.html"; \
		hub_html="$$cache_models/ir_hub.html"; \
		hub_index="$$cache_models/runs_hub_index.json"; \
		$(PYTHON) version/v7/tools/open_ir_visualizer.py --generate --run "$$model_dir" --html-only --strict-run-artifacts --output "$$report_path"; \
		$(PYTHON) version/v7/tools/open_ir_hub.py --models-root "$$cache_models" --output "$$hub_html" --index-out "$$hub_index"; \
		echo "[OK] profiled run dir: $$model_dir"; \
		echo "[OK] profiled report: $$report_path"; \
		echo "[OK] profiled hub: $$hub_html"; \
		if [ "$(V7_AUTO_OPEN)" = "1" ] && command -v xdg-open >/dev/null 2>&1; then \
			xdg-open "$$report_path" >/dev/null 2>&1 || true; \
			xdg-open "$$hub_html" >/dev/null 2>&1 || true; \
		fi

v7-profile-dashboard-run: v7-init
	@if [ -z "$(RUN)" ]; then \
		echo "Set RUN=/path/to/run"; \
		exit 2; \
	fi
	@$(MAKE) --no-print-directory v7-profile-dashboard V7_MODEL="$(RUN)" V7_AUTO_OPEN=$(V7_AUTO_OPEN) V7_FORCE_COMPILE=$(V7_FORCE_COMPILE) V7_FORCE_CONVERT=$(V7_FORCE_CONVERT) V7_PERF_RUNTIME=$(V7_PERF_RUNTIME) V7_CHAT_TEMPLATE="$(V7_CHAT_TEMPLATE)" V7_WEIGHT_DTYPE="$(V7_WEIGHT_DTYPE)"

v8-init:
	@$(MAKE) --no-print-directory v7-init

v8-doctor:
	@$(MAKE) --no-print-directory v7-doctor

v8-capture-artifacts: v8-init
	@echo "Capturing v8 operator artifacts for $(V8_MODEL)"
	@$(PYTHON) version/v8/scripts/ck_run_v8.py run "$(V8_MODEL)" \
		$(V8_FORCE_COMPILE_ARG) $(V8_FORCE_CONVERT_ARG) \
		--generate-only --generate-visualizer \
		--context-len $(V8_CAPTURE_CONTEXT) \
		--prompt "$(V8_CAPTURE_PROMPT)" --max-tokens $(V8_CAPTURE_MAX_TOKENS) \
		$(V8_RUN_ARGS)
	@cache_models="$${CK_CACHE_DIR:-$$HOME/.cache/ck-engine-v8/models}"; \
		model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V8_SCRIPT) --model-input "$(V8_MODEL)" )"; \
		report_path="$$model_dir/ir_report.html"; \
		hub_html="$$cache_models/ir_hub.html"; \
		hub_index="$$cache_models/runs_hub_index.json"; \
		$(PYTHON) version/v8/tools/open_ir_visualizer_v8.py --generate --run "$$model_dir" --html-only --strict-run-artifacts --output "$$report_path"; \
		$(PYTHON) version/v8/tools/open_ir_hub_v8.py --models-root "$$cache_models" --output "$$hub_html" --index-out "$$hub_index"; \
		echo "[OK] run dir: $$model_dir"; \
		echo "[OK] report: $$report_path"; \
		echo "[OK] hub: $$hub_html"; \
		if [ "$(V8_AUTO_OPEN)" = "1" ] && command -v xdg-open >/dev/null 2>&1; then \
			xdg-open "$$report_path" >/dev/null 2>&1 || true; \
			xdg-open "$$hub_html" >/dev/null 2>&1 || true; \
		fi

v8-capture-artifacts-run:
	@if [ -z "$(RUN)" ]; then \
		echo "Set RUN=/path/to/run"; \
		exit 2; \
	fi
	@$(MAKE) --no-print-directory v8-capture-artifacts V8_MODEL="$(RUN)" V8_AUTO_OPEN=$(V8_AUTO_OPEN) V8_FORCE_COMPILE=$(V8_FORCE_COMPILE) V8_FORCE_CONVERT=$(V8_FORCE_CONVERT) V8_CHAT_TEMPLATE="$(V8_CHAT_TEMPLATE)" V8_WEIGHT_DTYPE="$(V8_WEIGHT_DTYPE)"

v8-profile-dashboard: v8-init
	@echo "Capturing v8 profiling dashboard for $(V8_MODEL)"
	@$(MAKE) --no-print-directory v8-capture-artifacts V8_MODEL="$(V8_MODEL)" V8_AUTO_OPEN=0 V8_FORCE_COMPILE=$(V8_FORCE_COMPILE) V8_FORCE_CONVERT=$(V8_FORCE_CONVERT) V8_CHAT_TEMPLATE="$(V8_CHAT_TEMPLATE)" V8_WEIGHT_DTYPE="$(V8_WEIGHT_DTYPE)"
	@$(MAKE) --no-print-directory profile-v8-prepare-runtime V8_MODEL="$(V8_MODEL)" V8_FORCE_COMPILE=$(V8_FORCE_COMPILE) V8_PERF_RUNTIME=$(V8_PERF_RUNTIME) V8_CHAT_TEMPLATE="$(V8_CHAT_TEMPLATE)" V8_WEIGHT_DTYPE="$(V8_WEIGHT_DTYPE)"
	@$(MAKE) --no-print-directory profile-v8-decode V8_MODEL="$(V8_MODEL)" V8_FORCE_COMPILE=0 V8_PERF_RUNTIME=$(V8_PERF_RUNTIME) V8_CHAT_TEMPLATE="$(V8_CHAT_TEMPLATE)" V8_WEIGHT_DTYPE="$(V8_WEIGHT_DTYPE)"
	@$(MAKE) --no-print-directory profile-v8-perf-stat V8_MODEL="$(V8_MODEL)" V8_FORCE_COMPILE=0 V8_PERF_RUNTIME=$(V8_PERF_RUNTIME) V8_CHAT_TEMPLATE="$(V8_CHAT_TEMPLATE)" V8_WEIGHT_DTYPE="$(V8_WEIGHT_DTYPE)"
	@$(MAKE) --no-print-directory profile-v8-flamegraph-decode V8_MODEL="$(V8_MODEL)" V8_FORCE_COMPILE=0 V8_PERF_RUNTIME=$(V8_PERF_RUNTIME) V8_CHAT_TEMPLATE="$(V8_CHAT_TEMPLATE)" V8_WEIGHT_DTYPE="$(V8_WEIGHT_DTYPE)"
	@if command -v valgrind >/dev/null 2>&1 && command -v cg_merge >/dev/null 2>&1 && command -v cg_annotate >/dev/null 2>&1; then \
		$(MAKE) --no-print-directory profile-v8-cachegrind V8_MODEL="$(V8_MODEL)" V8_CHAT_TEMPLATE="$(V8_CHAT_TEMPLATE)" V8_WEIGHT_DTYPE="$(V8_WEIGHT_DTYPE)"; \
	else \
		echo "SKIP: cachegrind capture requires valgrind + cg_merge + cg_annotate"; \
	fi
	@$(MAKE) --no-print-directory v8-perf-gate-evaluate V8_MODEL="$(V8_MODEL)"
	@cache_models="$${CK_CACHE_DIR:-$$HOME/.cache/ck-engine-v8/models}"; \
		model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V8_SCRIPT) --model-input "$(V8_MODEL)" )"; \
		report_path="$$model_dir/ir_report.html"; \
		hub_html="$$cache_models/ir_hub.html"; \
		hub_index="$$cache_models/runs_hub_index.json"; \
		$(PYTHON) version/v8/tools/open_ir_visualizer_v8.py --generate --run "$$model_dir" --html-only --strict-run-artifacts --output "$$report_path"; \
		$(PYTHON) version/v8/tools/open_ir_hub_v8.py --models-root "$$cache_models" --output "$$hub_html" --index-out "$$hub_index"; \
		echo "[OK] profiled run dir: $$model_dir"; \
		echo "[OK] profiled report: $$report_path"; \
		echo "[OK] profiled hub: $$hub_html"; \
		if [ "$(V8_AUTO_OPEN)" = "1" ] && command -v xdg-open >/dev/null 2>&1; then \
			xdg-open "$$report_path" >/dev/null 2>&1 || true; \
			xdg-open "$$hub_html" >/dev/null 2>&1 || true; \
		fi

v8-profile-dashboard-run:
	@if [ -z "$(RUN)" ]; then \
		echo "Set RUN=/path/to/run"; \
		exit 2; \
	fi
	@$(MAKE) --no-print-directory v8-profile-dashboard V8_MODEL="$(RUN)" V8_AUTO_OPEN=$(V8_AUTO_OPEN) V8_FORCE_COMPILE=$(V8_FORCE_COMPILE) V8_FORCE_CONVERT=$(V8_FORCE_CONVERT) V8_PERF_RUNTIME=$(V8_PERF_RUNTIME) V8_CHAT_TEMPLATE="$(V8_CHAT_TEMPLATE)" V8_WEIGHT_DTYPE="$(V8_WEIGHT_DTYPE)"

v8-compile-train-runtime:
	@if [ -z "$(RUN)" ]; then \
		echo "Set RUN=/path/to/run"; \
		exit 2; \
	fi
	@CK_CACHE_DIR="$${CK_CACHE_DIR:-$$HOME/.cache/ck-engine-v8/models}" $(PYTHON) tests/init_tiny_train_model_v8.py --output-dir "$(RUN)" --generate-runtime

V8_TRAIN_CERT_REPORT ?= version/v8/.cache/reports/training_certification_latest.json
V8_TRAIN_CERT_RUN_DIR ?= version/v8/.cache/training_certification/fp32_dense_2layer

.PHONY: v8-training-gradient-gate
v8-training-gradient-gate: $(LIB)
	@$(PYTHON) -m pytest -q tests/test_v8_training_layout_bounds.py
	@$(PYTHON) -m pytest -q -o junit_family=legacy --junitxml="$(V8_TRAIN_CERT_REPORT).mail.xml" tests/test_v8_deltanet_mail.py
	@$(PYTHON) -c "import torch, pytest"
	@$(PYTHON) -m pytest -q --junitxml="$(V8_TRAIN_CERT_REPORT).gradients.xml" tests/test_v8_clef_joint_training.py tests/test_v8_training_float_inputs.py tests/test_v8_hyper_training.py \
		tests/test_v8_decoder_lora_training.py tests/test_v8_lora_training.py tests/test_v8_packed_lora_training.py \
		tests/test_v8_gradient_gate.py tests/test_v8_gradient_circuit.py \
		tests/test_v8_circuit_training_lowering.py::CircuitTrainingTests::test_native_non_model_specific_composition
	@$(PYTHON) version/v8/scripts/check_gradient_gate_v8.py "$(V8_TRAIN_CERT_REPORT).gradients.xml"

v8-training-certify-fp32: $(LIB) v8-training-gradient-gate
	@$(PYTHON) -m pytest -q tests/test_v8_activation_xray.py
	@$(PYTHON) -m pytest -q tests/test_v8_muon_training.py
	@$(PYTHON) -m unittest tests.test_v8_training_ownership tests.test_v8_encoder_bridge_training
	@$(PYTHON) version/v8/scripts/run_training_certification_v8.py \
		--activation-xray --run-dir "$(V8_TRAIN_CERT_RUN_DIR)" \
		--json-out "$(V8_TRAIN_CERT_REPORT)"

V8_TRAIN_WORKFLOW_REPORT ?= version/v8/.cache/reports/training_workflow_latest.json
V8_TRAIN_WORKFLOW_RUN_DIR ?= version/v8/.cache/training_workflow/qwen3_4layer_fp32

v8-training-workflow-fp32:
	@$(PYTHON) version/v8/scripts/run_training_workflow_v8.py \
		--run-dir "$(V8_TRAIN_WORKFLOW_RUN_DIR)" \
		--json-out "$(V8_TRAIN_WORKFLOW_REPORT)"

V8_TRAIN_PYTHON_RUN_DIR ?= version/v8/.cache/python_authoring/english_fixture

v8-training-python-authoring-smoke:
	@$(PYTHON) -m unittest tests.test_v8_python_authoring
	@$(PYTHON) -m unittest tests.test_v8_training_capability_ledger
	@$(PYTHON) -m unittest tests.test_v8_training_composition
	@node --test tests/test_v8_training_visualizer_identity.mjs
	@$(PYTHON) version/v8/examples/python_authoring_tiny_lm_v8.py \
		--run-dir "$(V8_TRAIN_PYTHON_RUN_DIR)"
	@$(PYTHON) version/v8/scripts/run_training_composition_v8.py --preflight-only \
		--run-root "$(V8_TRAIN_PYTHON_RUN_DIR)/composition-preflight" \
		--json-out "$(V8_TRAIN_PYTHON_RUN_DIR)/composition-preflight.json"

V8_TRAIN_COMPOSITION_RUN_ROOT ?= version/v8/.cache/training_composition
V8_TRAIN_COMPOSITION_REPORT ?= version/v8/.cache/reports/training_composition_latest.json

v8-training-composition-fp32:
	@$(PYTHON) version/v8/scripts/run_training_composition_v8.py \
		--run-root "$(V8_TRAIN_COMPOSITION_RUN_ROOT)" --json-out "$(V8_TRAIN_COMPOSITION_REPORT)"

v8-training-composition-nightly:
	@$(PYTHON) version/v8/scripts/run_training_composition_v8.py --case 2l_gqa_tail \
		--run-root "$(V8_TRAIN_COMPOSITION_RUN_ROOT)/nightly" --json-out "$(V8_TRAIN_COMPOSITION_REPORT)"

v8-training-capability-ledger-check:
	@$(PYTHON) version/v8/scripts/build_training_capability_ledger_v8.py --check

V8_TRAIN_MATRIX_REPORT ?= version/v8/.cache/reports/training_matrix_latest.json
V8_TRAIN_MATRIX_RUN_ROOT ?= version/v8/.cache/training_matrix

v8-training-matrix-fp32:
	@$(PYTHON) version/v8/scripts/run_training_matrix_v8.py \
		--run-root "$(V8_TRAIN_MATRIX_RUN_ROOT)" \
		--json-out "$(V8_TRAIN_MATRIX_REPORT)"

# The existing nightly already covers the two-layer and four-layer dense lanes.
# Add one bounded BPE/GQA case automatically; keep the complete depth sweep manual.
.PHONY: test-v8-packed-lora
test-v8-packed-lora: $(LIB)
	@$(PYTHON) -c "import numpy, torch"
	@$(PYTHON) -m pytest -q tests/test_v8_packed_lora_training.py

v8-training-matrix-nightly: test-v8-packed-lora test-v8-bpe-train-parity
	@$(PYTHON) version/v8/scripts/run_training_matrix_v8.py \
		--profile 6l_gqa --epochs 2 --grad-accum 2 \
		--max-train-tokens 128 --max-validation-tokens 64 \
		--case-timeout 1200 \
		--run-root "$(V8_TRAIN_MATRIX_RUN_ROOT)/nightly" \
		--json-out "$(V8_TRAIN_MATRIX_REPORT)"

v7-ctop:
	@RUN_DIR="$(if $(RUN),$(RUN),$(V7_CKTOP_RUN))"; \
	$(PYTHON) version/v7/tools/cktop_v7.py --run "$$RUN_DIR"

v7-ctop-demo:
	@RUN_DIR="$(if $(RUN),$(RUN),$(V7_CKTOP_RUN))"; \
	$(PYTHON) version/v7/tools/cktop_v7.py --run "$$RUN_DIR" --demo

v7-sync-inference:
	@$(PYTHON) version/v7/scripts/sync_v7_inference_baseline.py

v7-infer-run:
	@$(PYTHON) version/v7/scripts/ck_run_v7.py run "$(V7_MODEL)" --force-compile --context-len 1024 --prompt "Hello" --max-tokens 16

v7-infer-gate:
	@$(PYTHON) version/v7/scripts/gen_kernel_registry_from_maps.py --check
	@$(PYTHON) version/v7/kernel_maps/check_kernel_map_sync.py
	@$(PYTHON) version/v7/scripts/validate_kernel_registry.py
	@$(PYTHON) version/v7/scripts/ck_run_v7.py run "$(V7_MODEL)" --generate-only --profile --force-compile --context-len 128 --max-tokens 1 --prompt "Hello"

v7-inference-smoke:
	@$(PYTHON) version/v7/scripts/ck_run_v7.py run "$(V7_SMOKE_MODEL_GEMMA)" --context-len 1024 --force-compile --force-convert --chat-template none --generate-only --prompt "hi" --max-tokens 1
	@$(PYTHON) version/v7/scripts/ck_run_v7.py run "$(V7_SMOKE_MODEL_QWEN2)" --context-len 1024 --force-compile --force-convert --chat-template none --generate-only --prompt "hi" --max-tokens 1
	@$(PYTHON) version/v7/scripts/ck_run_v7.py run "$(V7_SMOKE_MODEL_QWEN3)" --context-len 1024 --force-compile --force-convert --chat-template none --generate-only --prompt "hi" --max-tokens 1

v7-validate-contracts:
	@$(PYTHON) version/v7/scripts/validate_v7_contracts.py --strict --training-mode --json-out $(V7_REPORT_DIR)/contract_report_latest.json
	@$(PYTHON) version/v7/scripts/validate_tooling_contracts.py --strict --json-out $(V7_REPORT_DIR)/tooling_contract_report_latest.json
	@$(MAKE) --no-print-directory v7-kernel-map-contracts

v7-kernel-map-contracts:
	@$(PYTHON) version/v7/kernel_maps/check_kernel_map_sync.py
	@$(PYTHON) version/v7/kernel_maps/validate_kernel_maps.py --json-out $(V7_REPORT_DIR)/kernel_map_validation_latest.json
	@$(PYTHON) -m unittest tests.test_v7_kernel_map_validator tests.test_v7_kernel_map_contracts tests.test_deltanet_registry_v7

test-v7-dsl-policy:
	@echo "Running v7 training/backprop zero-hardcoding policy tests..."
	@$(PYTHON) version/v8/scripts/audit_dsl_policy_v8.py --policy version/v7/dsl_policy.json --json-out build/v7/dsl_policy_report.json
	@$(PYTHON) -m unittest tests.test_v7_dsl_policy -v

v7-regression-fast: test-v7-dsl-policy
	@echo "Running v7 regression fast suite..."
	@$(PYTHON) version/v7/scripts/run_regression_v7.py --mode fast --force-rebuild $(REGRESSION_ARGS)

.PHONY: test-v8-serving-coverage-inventory
test-v8-serving-coverage-inventory:
	@$(PYTHON) version/v8/scripts/build_serving_coverage_inventory_v8.py --check

v8-regression-fast: test-v8-dsl-policy test-v8-artifact-compile-matrix v8-training-python-authoring-smoke test-v8-serving-coverage-inventory
	@$(PYTHON) -m unittest tests.test_run_regression_v8 tests.test_mtp_sources tests.test_v8_qwen36_contract
	@echo "Running v8 regression fast suite..."
	@$(PYTHON) version/v8/scripts/run_regression_v8.py --mode fast --force-rebuild $(REGRESSION_ARGS)

regression-fast: v8-regression-fast

V8_ARM_REGRESSION_MANIFEST ?= version/v8/regression/families_arm.json

.PHONY: test-v8-arm-runtime
test-v8-arm-runtime: $(LIB)
	@$(PYTHON) -m pytest -q unittest/test_bump_alloc_mixed.py unittest/test_v8_arm_q4k_oracle.py unittest/test_hyper_connection_quantized.py unittest/test_moe_swiglu_q4k_q5k.py
	@$(PYTHON) -c 'import ctypes, os; ctypes.CDLL("$(abspath $(LIB))", mode=os.RTLD_NOW)'

.PHONY: test-v8-arm-model-smoke
test-v8-arm-model-smoke: test-v8-arm-runtime ck-cli-v8
	@test -n "$(CK_ARM_MODEL_DIR)" || { echo "Set CK_ARM_MODEL_DIR to a generated v8 model directory"; exit 2; }
	@CK_BUMP_FORCE_MIXED=1 CK_DISABLE_TOKENIZER=1 CK_DISABLE_FULL_BPE_TOKENIZER=1 \
		$(BUILD_DIR)/ck-cli-v8 \
		--lib "$(CK_ARM_MODEL_DIR)/libmodel.so" \
		--weights "$(CK_ARM_MODEL_DIR)/weights.bump" \
		--manifest "$(CK_ARM_MODEL_DIR)/weights_manifest.map" \
		--context $${CK_ARM_CONTEXT:-100} --max-tokens 2 \
		--prompt-tokens 2,3 --timing

regression-fast-arm: test-v8-arm-runtime
	@echo "Running ARM-focused v8 regression fast suite..."
	@$(PYTHON) version/v8/scripts/run_regression_v8.py --mode fast --force-rebuild --families-manifest "$(V8_ARM_REGRESSION_MANIFEST)" $(REGRESSION_ARGS)

v8-regression-full:
	@echo "Running v8 regression full suite..."
	@$(PYTHON) version/v8/scripts/run_regression_v8.py --mode full $(REGRESSION_ARGS)

regression-full: v8-regression-full

v8-regression-family:
	@if [ -z "$(FAMILY)" ]; then \
		echo "Usage: make regression-family FAMILY=<family_id>"; \
		exit 2; \
	fi
	@echo "Running v8 regression for family: $(FAMILY)"
	@$(PYTHON) version/v8/scripts/run_regression_v8.py --mode full --family "$(FAMILY)" $(REGRESSION_ARGS)

regression-family: v8-regression-family

v8-validate-contracts:
	@$(MAKE) --no-print-directory v8-visualizer-health
	@$(PYTHON) -m py_compile \
		version/v8/scripts/ck_run_v8.py \
		version/v8/scripts/eval_stage_v8.py \
		version/v8/tools/open_ir_hub_v8.py \
		version/v8/tools/open_ir_visualizer_v8.py

v8-kernel-map-contracts: test-kernel-maps
	@$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_generated_prefill_bindings.py
	@$(PYTHON) -m unittest tests.test_build_ir_v8_scaffold

.PHONY: test-kernel-maps test-v8-kernel-allocations v8-kernel-registry-freshness v8-model-memory-plans-nightly

# Aggregate kernel-map gate: interface audit ratchet, provider-selection,
# call-ABI, shared-provider migration tests, and registry freshness. Emits the
# audit report consumed by the nightly kernel-map burn-down summary.
V8_KERNEL_INTERFACE_AUDIT_REPORT := version/v8/.cache/reports/kernel_interface_audit_latest.json
V8_KERNEL_ALLOCATION_AUDIT_REPORT := version/v8/.cache/reports/kernel_allocation_audit_latest.json

test-kernel-maps:
	@echo "Running v8 kernel-map gate (audit, selection, ABI, migration, registry freshness)..."
	@mkdir -p version/v8/.cache/reports
	@$(PYTHON) version/v8/scripts/audit_kernel_map_interfaces_v8.py --json > $(V8_KERNEL_INTERFACE_AUDIT_REPORT)
	@$(PYTHON) version/v8/scripts/audit_kernel_map_interfaces_v8.py --check
	@$(MAKE) --no-print-directory test-v8-kernel-allocations
	@$(PYTHON) $(PYTHONFLAGS) -m pytest -q \
		tests/test_v8_circuit_interface_validation.py \
		tests/test_v8_kernel_dispatch_policy.py \
		tests/test_v8_performance_planner.py \
		tests/test_v8_performance_discovery.py \
		tests/test_v8_repo_workflow.py \
		tests/test_v8_kernel_allocation_audit.py \
		tests/test_v8_quantized_write_bounds.py \
		tests/test_v8_provider_selection.py \
		tests/test_v8_moe_expert_reuse_contract.py \
		tests/test_v8_kernel_call_abi.py \
		tests/test_v8_shared_provider_migration.py \
		tests/test_v8_build_diagnostics.py \
		tests/test_v8_prefill_independent_row_parallel.py \
		tests/test_v8_codegen_hidden_exports.py \
		tests/test_v8_geglu_parallel_alias.py \
		tests/test_v8_rope_split_direct_parallel.py \
		tests/test_v8_numerical_execution_contracts.py
	@$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_gemma4_provider_contracts.py
	@$(PYTHON) $(PYTHONFLAGS) -m pytest -q -rs \
		tests/test_v8_attention_ranges_checked.py \
		tests/test_v8_relative_position_terms.py \
		tests/test_v8_bf16_panel_projection.py \
		tests/test_v8_sam_connected_attention.py \
		tests/test_v8_unlimited_ocr_bridge.py \
		tests/test_v8_sam_full_stack.py \
		tests/test_v8_unlimited_ocr_clip.py \
		tests/test_v8_unlimited_ocr_dense_prefill.py \
		tests/test_v8_unlimited_ocr_routed_prefill.py \
		tests/test_v8_unlimited_ocr_prefill_logits.py \
		tests/test_v8_unlimited_svg.py \
		tests/test_v8_granite_docling_decoder.py \
		tests/test_v8_granite_docling_text_logits.py \
		tests/test_v8_granite_docling_receipt.py \
		tests/test_v8_granite_docling_reader.py \
		tests/test_v8_packed_question_layout.py \
		tests/test_v8_bison_backbone_ingress.py \
		tests/test_v8_bison_generated_layer.py \
		tests/test_v8_nemotron_decision.py \
		tests/test_v8_sigma_bf16_block.py \
		tests/test_v8_sigma_bf16_denoiser_stack.py \
		tests/test_v8_sigma_native_step.py \
		tests/test_v8_sigma_native_session.py \
		tests/test_v8_drama3_bf16_tower.py \
		tests/test_v8_drama3_bf16_codebook_frame.py \
		tests/test_v8_groundhog_moe.py \
		tests/test_v8_groundhog_score_providers.py \
		tests/test_v8_safetensors_to_bump.py::test_gemma4_per_layer_gqa_geometry_survives_import_and_lowering
	@$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_gemm_f16_clipped_n8.py
	@$(PYTHON) $(PYTHONFLAGS) -m pytest -q tests/test_v8_gemma4_bf16_reduction_oracle.py
	@$(MAKE) --no-print-directory v8-kernel-registry-freshness

test-v8-kernel-allocations:
	@mkdir -p version/v8/.cache/reports
	@$(PYTHON) version/v8/scripts/audit_kernel_allocations_v8.py --json > $(V8_KERNEL_ALLOCATION_AUDIT_REPORT)
	@$(PYTHON) version/v8/scripts/audit_kernel_allocations_v8.py --check

.PHONY: v8-provider-integration v8-provider-generated v8-provider-ownership v8-provider-selection v8-provider-shards v8-provider-circuits
v8-provider-integration: v8-provider-generated v8-provider-ownership v8-provider-selection v8-provider-shards v8-provider-circuits

v8-provider-generated: v8-kernel-registry-freshness v8-training-capability-ledger-check test-v8-serving-coverage-inventory test-v8-shared-reductions
	@$(PYTHON) version/v8/scripts/audit_kernel_map_interfaces_v8.py --check
	@$(PYTHON) -m pytest -q tests/test_v8_reduction_preflight.py::test_all_builtin_circuit_sites tests/test_v8_preflight_declarations.py

.PHONY: test-v8-shared-reductions
test-v8-shared-reductions:
	@$(PYTHON) -m pytest -q tests/test_v8_reduction_preflight.py -k 'shared or diagnostic_builders'

v8-provider-ownership:
	$(PYTHON) version/v8/scripts/report_model_host_ownership_v8.py --check

.PHONY: test-provider-matrix test-provider-matrix-ggml bench-provider-matrix
$(BUILD_DIR)/probes.so: unittest/provider_matrix_legacy.c src/ckernel_orchestration.c src/kernels/fused/mega_fused_attention_decode_q5_0.c $(LIB)
	$(CC) -Iinclude -O2 -fPIC -ffunction-sections -fdata-sections -fvisibility=hidden -c $< -o $(BUILD_DIR)/probes.o
	$(CC) -Iinclude -O2 -fPIC -shared -Wl,--gc-sections,-z,defs $(BUILD_DIR)/probes.o \
		src/kernels/fused/mega_fused_attention_decode_q5_0.c -L$(BUILD_DIR) -lckernel_engine -lm -o $@

PROVIDER_MATRIX_RUN = CK_BUILD_DIR="$(BUILD_DIR)" CK_NUM_THREADS=$${CK_NUM_THREADS:-2} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} $(PYTHON) unittest/test_provider_matrix.py
test-provider-matrix: $(BUILD_DIR)/probes.so
	$(PYTHON) -m unittest tests.test_provider_matrix_contract
	$(PROVIDER_MATRIX_RUN) --json $(BUILD_DIR)/provider-matrix.json

bench-provider-matrix: $(BUILD_DIR)/probes.so
	$(PROVIDER_MATRIX_RUN) --bench --json $(BUILD_DIR)/provider-times.json $(if $(PROVIDER_BASELINE),--baseline "$(PROVIDER_BASELINE)")

# Rebuild against the selected oracle even if its path changed without a newer timestamp.
test-provider-matrix-ggml: $(LIB)
	$(CC) -shared -fPIC -O2 -I$(Q4Q6_LLAMA_CPP_DIR)/ggml/include -I$(Q4Q6_LLAMA_CPP_DIR)/ggml/src \
		unittest/provider_matrix_ggml.c -L$(Q4Q6_LLAMA_CPP_BIN_DIR) -lggml-cpu -lggml-base -lm \
		-Wl,-rpath,$(abspath $(Q4Q6_LLAMA_CPP_BIN_DIR)),-z,defs -o $(BUILD_DIR)/matrix_ggml.so
	$(PROVIDER_MATRIX_RUN) --ggml --json $(BUILD_DIR)/provider-ggml.json
	CK_BUILD_DIR="$(BUILD_DIR)" CK_NUM_THREADS=$${CK_NUM_THREADS:-2} OMP_NUM_THREADS=$${OMP_NUM_THREADS:-1} $(PYTHON) unittest/test_provider_ggml_graphs.py --json $(BUILD_DIR)/provider-graphs.json

.PHONY: test-packed-input-gradients
test-packed-input-gradients: $(LIB)
	@CK_BUILD_DIR="$(BUILD_DIR)" $(PYTHON) unittest/test_packed_input_gradients.py

.PHONY: test-v8-quant-oracles
test-v8-quant-oracles: $(LIB_QUANT)
	$(PYTHON) -m pytest -q unittest/test_quant_kernels.py unittest/test_q8_k_quantize_parity.py

v8-provider-selection: test-v8-quant-oracles
	$(PYTHON) -m pytest -q tests/test_v8_provider_consumer_gate.py tests/test_v8_generated_decision_abi.py \
		unittest/test_audio_upsample_arithmetic.py tests/test_v8_xray_kernel_ledger.py
	$(PYTHON) -m unittest tests.test_v8_kernel_call_abi tests.test_v8_codegen_capabilities

v8-provider-shards:
	$(PYTHON) -m pytest -q tests/test_v8_safetensors_to_bump.py -k "shard_inventory or decision_readout_sidecar"

v8-provider-circuits:
	$(PYTHON) -m pytest -q tests/test_v8_long_context_certification.py tests/test_v8_safetensors_to_bump.py::test_qwen3vl_safetensors_auto_text_ignores_vision
	$(PYTHON) -m pytest -q tests/test_v8_linear_rows_bf16_checked.py::test_generated_projection_consumer_edge
	$(PYTHON) tests/test_v8_attention_contracts.py
	$(PYTHON) -m pytest -q tests/test_v8_attention_decode_append_checked.py
	$(PYTHON) -m pytest -q tests/test_v8_checked_bundle_policy.py
	$(PYTHON) -m unittest tests.test_v8_gguf_source_integrity tests.test_v8_template_circuit_audit tests.test_v8_xray_operation_bundle

.PHONY: v8-regenerate-provider-inventories v8-regenerate-kernel-registry
v8-regenerate-provider-inventories: v8-regenerate-kernel-registry
	@$(PYTHON) version/v8/scripts/build_training_capability_ledger_v8.py
	@$(PYTHON) version/v8/scripts/build_serving_coverage_inventory_v8.py

v8-regenerate-kernel-registry:
	@$(PYTHON) -c "import sys; sys.path.insert(0, 'version/v8/scripts'); import ck_run_v8; ck_run_v8.step_regenerate_kernel_registry(force=True)"
	@$(PYTHON) version/v8/scripts/generate_kernel_dispatch_policy_v8.py

v8-kernel-registry-freshness: v8-regenerate-kernel-registry
	@git diff --exit-code -- version/v8/kernel_maps/KERNEL_REGISTRY.json || { \
		echo "FAIL: KERNEL_REGISTRY.json is stale; regenerate via ck_run_v8.step_regenerate_kernel_registry"; \
		exit 1; \
	}
	@git diff --exit-code -- version/v8/src/ck_kernel_dispatch_policy_v8.inc || { \
		echo "FAIL: ck_kernel_dispatch_policy_v8.inc is stale; regenerate via generate_kernel_dispatch_policy_v8.py"; \
		exit 1; \
	}

v8-model-memory-plans-nightly:
	@$(PYTHON) -m pytest -q tests/test_v8_activation_bounds.py tests/test_v8_model_memory_plan_nightly.py
	@echo "Certifying v8 model memory plans without code generation or inference..."
	@$(PYTHON) version/v8/scripts/certify_model_memory_plans_v8.py

v8-kernel-map-gate:
	@$(MAKE) --no-print-directory v8-kernel-map-contracts

.PHONY: validate-pr-metadata validate-change-metadata

# Validate a PR body against the Change Metadata CI gate before opening/editing a PR.
# Usage: make validate-pr-metadata BODY=path/to/pr-body.md
validate-pr-metadata:
	@test -n "$(BODY)" || { echo "Usage: make validate-pr-metadata BODY=path/to/pr-body.md"; exit 2; }
	@$(PYTHON) scripts/validate_change_metadata.py pr --body-file "$(BODY)"

# Validate commit metadata for this branch's range (same rules as the CI gate).
validate-change-metadata:
	@git fetch -q origin main 2>/dev/null || true
	@$(PYTHON) scripts/validate_change_metadata.py commits --base "$$(git merge-base refs/remotes/origin/main HEAD 2>/dev/null || git merge-base HEAD~1 HEAD)" --head HEAD

v8-parity-1tok: $(LIB)
	@$(PYTHON) tests/run_parity_1token_v8.py --json-out $(V8_REPORT_DIR)/parity_1token_latest.json

V8_KERNEL_PARITY_OPT_JSON ?= $(V8_REPORT_DIR)/optimizer_parity_latest.json
V8_KERNEL_PARITY_GEMM_JSON ?= $(V8_REPORT_DIR)/gemm_backward_shape_sweep_latest.json
V8_KERNEL_PARITY_RMS_SWIGLU_JSON ?= $(V8_REPORT_DIR)/rms_swiglu_backward_parity_latest.json
V8_KERNEL_PARITY_QK_STRICT_ISA ?= 0
V8_KERNEL_PARITY_QK_JSON ?= $(V8_REPORT_DIR)/qk_norm_backward_parity_isa_latest.json
V8_KERNEL_PARITY_QK_JSON_STRICT ?= $(V8_REPORT_DIR)/qk_norm_backward_parity_isa_strict_latest.json

v8-qk-norm-backward-parity:
	@$(PYTHON) tests/check_qk_norm_backward_parity_v8.py --json-out $(V8_REPORT_DIR)/qk_norm_backward_parity_latest.json

v8-kernel-parity-train:
	@$(PYTHON) tests/check_optimizer_parity_v8.py --json-out $(V8_KERNEL_PARITY_OPT_JSON)
	@if [ "$(V8_KERNEL_PARITY_QK_STRICT_ISA)" = "1" ]; then \
		$(PYTHON) tests/check_qk_norm_backward_parity_v8.py --isa-matrix --strict-isa --json-out $(V8_KERNEL_PARITY_QK_JSON_STRICT); \
	else \
		$(PYTHON) tests/check_qk_norm_backward_parity_v8.py --isa-matrix --json-out $(V8_KERNEL_PARITY_QK_JSON); \
	fi
	@$(PYTHON) tests/check_rms_swiglu_backward_parity_v8.py --require-fast --json-out $(V8_KERNEL_PARITY_RMS_SWIGLU_JSON)
	@$(PYTHON) tests/check_gemm_backward_parity_v8.py --json-out $(V8_KERNEL_PARITY_GEMM_JSON)

V8_TRAIN_LONG_HORIZON_EPOCHS ?= 3
V8_TRAIN_LONG_HORIZON_SEQ_LEN ?= 8
V8_TRAIN_LONG_HORIZON_TOTAL_TOKENS ?= 4096
V8_TRAIN_LONG_HORIZON_GRAD_ACCUM ?= 8
V8_TRAIN_LONG_HORIZON_VOCAB ?= 1024
V8_TRAIN_LONG_HORIZON_D_MODEL ?= 256
V8_TRAIN_LONG_HORIZON_HIDDEN ?= 1024
V8_TRAIN_LONG_HORIZON_LR ?= 5e-4
V8_TRAIN_LONG_HORIZON_SEED ?= 42
V8_TRAIN_LONG_HORIZON_TEXT ?= Hello!
V8_TRAIN_LONG_HORIZON_LOSS_TOL ?= 2e-5
V8_TRAIN_LONG_HORIZON_PARAM_TOL ?= 3e-5
V8_TRAIN_LONG_HORIZON_DIAG_EVERY ?= 10
V8_TRAIN_LONG_HORIZON_JSON ?= $(V8_REPORT_DIR)/train_parity_long_horizon_latest.json
V8_TRAIN_DRIFT_SMOKE_STEPS ?= 70
V8_TRAIN_DRIFT_SMOKE_JSON ?= $(V8_REPORT_DIR)/train_parity_drift_smoke_latest.json
V8_TRAIN_PROD_MAX_GRAD_NORM ?= 1.0
V8_TRAIN_ENFORCE_PROD_SAFETY ?= 1
V8_TRAIN_ALLOW_UNSAFE_ADAMW_LR ?= 0
V8_TRAIN_PROD_SAFETY_FLAGS := $(if $(filter 1,$(V8_TRAIN_ENFORCE_PROD_SAFETY)),--enforce-production-safety,) $(if $(filter 1,$(V8_TRAIN_ALLOW_UNSAFE_ADAMW_LR)),--allow-unsafe-adamw-lr,)

v8-train-parity-3: $(LIB)
	@$(PYTHON) tests/train_parity_epochs_v8.py --epochs 3 --json-out $(V8_REPORT_DIR)/train_parity_epochs_3_latest.json

v8-train-parity-5: $(LIB)
	@$(PYTHON) tests/train_parity_epochs_v8.py --epochs 5 --json-out $(V8_REPORT_DIR)/train_parity_epochs_5_latest.json


v8-train-parity-drift-smoke: $(LIB)
	@$(PYTHON) tests/train_parity_epochs_v8.py \
		--epochs $(V8_TRAIN_LONG_HORIZON_EPOCHS) \
		--seq-len $(V8_TRAIN_LONG_HORIZON_SEQ_LEN) \
		--total-tokens $(V8_TRAIN_LONG_HORIZON_TOTAL_TOKENS) \
		--grad-accum $(V8_TRAIN_LONG_HORIZON_GRAD_ACCUM) \
		--optimizer adamw \
		--lr $(V8_TRAIN_LONG_HORIZON_LR) \
		--seed $(V8_TRAIN_LONG_HORIZON_SEED) \
		--vocab $(V8_TRAIN_LONG_HORIZON_VOCAB) \
		--d-model $(V8_TRAIN_LONG_HORIZON_D_MODEL) \
		--hidden $(V8_TRAIN_LONG_HORIZON_HIDDEN) \
		--loss-tol $(V8_TRAIN_LONG_HORIZON_LOSS_TOL) \
		--param-tol $(V8_TRAIN_LONG_HORIZON_PARAM_TOL) \
		--diag-every $(V8_TRAIN_LONG_HORIZON_DIAG_EVERY) \
		--max-grad-norm $(V8_TRAIN_PROD_MAX_GRAD_NORM) \
		--unsafe-adamw-lr-threshold 1e-3 \
		$(V8_TRAIN_PROD_SAFETY_FLAGS) \
		--max-steps $(V8_TRAIN_DRIFT_SMOKE_STEPS) \
		--train-text "$(V8_TRAIN_LONG_HORIZON_TEXT)" \
		--json-out "$(V8_TRAIN_DRIFT_SMOKE_JSON)"

v8-train-parity-long-horizon: $(LIB)
	@$(PYTHON) tests/train_parity_epochs_v8.py \
		--epochs $(V8_TRAIN_LONG_HORIZON_EPOCHS) \
		--seq-len $(V8_TRAIN_LONG_HORIZON_SEQ_LEN) \
		--total-tokens $(V8_TRAIN_LONG_HORIZON_TOTAL_TOKENS) \
		--grad-accum $(V8_TRAIN_LONG_HORIZON_GRAD_ACCUM) \
		--optimizer adamw \
		--lr $(V8_TRAIN_LONG_HORIZON_LR) \
		--seed $(V8_TRAIN_LONG_HORIZON_SEED) \
		--vocab $(V8_TRAIN_LONG_HORIZON_VOCAB) \
		--d-model $(V8_TRAIN_LONG_HORIZON_D_MODEL) \
		--hidden $(V8_TRAIN_LONG_HORIZON_HIDDEN) \
		--loss-tol $(V8_TRAIN_LONG_HORIZON_LOSS_TOL) \
		--param-tol $(V8_TRAIN_LONG_HORIZON_PARAM_TOL) \
		--diag-every $(V8_TRAIN_LONG_HORIZON_DIAG_EVERY) \
		--max-grad-norm $(V8_TRAIN_PROD_MAX_GRAD_NORM) \
		--unsafe-adamw-lr-threshold 1e-3 \
		$(V8_TRAIN_PROD_SAFETY_FLAGS) \
		--train-text "$(V8_TRAIN_LONG_HORIZON_TEXT)" \
		--json-out "$(V8_TRAIN_LONG_HORIZON_JSON)"

test-v8-bpe-train-parity: tokenizer ck-bpe-train
	@$(PYTHON) tests/test_bpe_train_parity_v8.py --json-out "$(V8_REPORT_DIR)/bpe_train_parity_latest.json"

v8-gate-train:
	@$(MAKE) --no-print-directory v8-regression-backprop-fast
	@$(MAKE) --no-print-directory v8-validate-contracts
	@$(MAKE) --no-print-directory v8-kernel-map-gate

v8-gate:
	@$(MAKE) --no-print-directory v8-validate-contracts
	@$(MAKE) --no-print-directory v8-kernel-map-gate
	@$(MAKE) --no-print-directory v8-regression-fast

v7-parity-1tok:
	@$(PYTHON) version/v7/scripts/run_parity_1token_v7.py --json-out $(V7_REPORT_DIR)/parity_1token_latest.json

v7-qk-norm-backward-parity:
	@$(PYTHON) version/v7/scripts/check_qk_norm_backward_parity_v7.py --json-out $(V7_REPORT_DIR)/qk_norm_backward_parity_latest.json

v7-qk-norm-backward-parity-isa:
	@$(PYTHON) version/v7/scripts/check_qk_norm_backward_parity_v7.py --isa-matrix --json-out $(V7_REPORT_DIR)/qk_norm_backward_parity_isa_latest.json

v7-qk-norm-backward-parity-isa-strict:
	@$(PYTHON) version/v7/scripts/check_qk_norm_backward_parity_v7.py --isa-matrix --strict-isa --json-out $(V7_REPORT_DIR)/qk_norm_backward_parity_isa_strict_latest.json

v7-rms-swiglu-backward-parity:
	@$(PYTHON) version/v7/scripts/check_rms_swiglu_backward_parity_v7.py --require-fast --json-out $(V7_KERNEL_PARITY_RMS_SWIGLU_JSON)

v7-kernel-parity-train:
	@$(PYTHON) version/v7/scripts/check_optimizer_parity_v7.py --json-out $(V7_KERNEL_PARITY_OPT_JSON)
	@if [ "$(V7_KERNEL_PARITY_QK_STRICT_ISA)" = "1" ]; then \
		$(PYTHON) version/v7/scripts/check_qk_norm_backward_parity_v7.py --isa-matrix --strict-isa --json-out $(V7_KERNEL_PARITY_QK_JSON_STRICT); \
	else \
		$(PYTHON) version/v7/scripts/check_qk_norm_backward_parity_v7.py --isa-matrix --json-out $(V7_KERNEL_PARITY_QK_JSON); \
	fi
	@$(PYTHON) version/v7/scripts/check_rms_swiglu_backward_parity_v7.py --require-fast --json-out $(V7_KERNEL_PARITY_RMS_SWIGLU_JSON)
	@$(PYTHON) version/v7/scripts/check_gemm_backward_parity_v7.py --json-out $(V7_KERNEL_PARITY_GEMM_JSON)

v7-train-parity-3:
	@$(PYTHON) version/v7/scripts/train_parity_epochs_v7.py --epochs 3 --json-out $(V7_REPORT_DIR)/train_parity_epochs_3_latest.json

v7-train-parity-5:
	@$(PYTHON) version/v7/scripts/train_parity_epochs_v7.py --epochs 5 --json-out $(V7_REPORT_DIR)/train_parity_epochs_5_latest.json


v7-train-parity-drift-smoke:
	@$(PYTHON) version/v7/scripts/train_parity_epochs_v7.py \
		--epochs $(V7_TRAIN_LONG_HORIZON_EPOCHS) \
		--seq-len $(V7_TRAIN_LONG_HORIZON_SEQ_LEN) \
		--total-tokens $(V7_TRAIN_LONG_HORIZON_TOTAL_TOKENS) \
		--grad-accum $(V7_TRAIN_LONG_HORIZON_GRAD_ACCUM) \
		--optimizer adamw \
		--lr $(V7_TRAIN_LONG_HORIZON_LR) \
		--seed $(V7_TRAIN_LONG_HORIZON_SEED) \
		--vocab $(V7_TRAIN_LONG_HORIZON_VOCAB) \
		--d-model $(V7_TRAIN_LONG_HORIZON_D_MODEL) \
		--hidden $(V7_TRAIN_LONG_HORIZON_HIDDEN) \
		--loss-tol $(V7_TRAIN_LONG_HORIZON_LOSS_TOL) \
		--param-tol $(V7_TRAIN_LONG_HORIZON_PARAM_TOL) \
		--diag-every $(V7_TRAIN_LONG_HORIZON_DIAG_EVERY) \
		--max-grad-norm $(V7_TRAIN_PROD_MAX_GRAD_NORM) \
		--unsafe-adamw-lr-threshold 1e-3 \
		$(V7_TRAIN_PROD_SAFETY_FLAGS) \
		--max-steps $(V7_TRAIN_DRIFT_SMOKE_STEPS) \
		--train-text "$(V7_TRAIN_LONG_HORIZON_TEXT)" \
		--json-out "$(V7_TRAIN_DRIFT_SMOKE_JSON)"


v7-train-parity-drift-localize:
	@$(PYTHON) version/v7/scripts/train_parity_epochs_v7.py \
		--epochs $(V7_TRAIN_LONG_HORIZON_EPOCHS) \
		--seq-len $(V7_TRAIN_LONG_HORIZON_SEQ_LEN) \
		--total-tokens $(V7_TRAIN_LONG_HORIZON_TOTAL_TOKENS) \
		--grad-accum $(V7_TRAIN_LONG_HORIZON_GRAD_ACCUM) \
		--optimizer adamw \
		--lr $(V7_TRAIN_LONG_HORIZON_LR) \
		--seed $(V7_TRAIN_LONG_HORIZON_SEED) \
		--vocab $(V7_TRAIN_LONG_HORIZON_VOCAB) \
		--d-model $(V7_TRAIN_LONG_HORIZON_D_MODEL) \
		--hidden $(V7_TRAIN_LONG_HORIZON_HIDDEN) \
		--loss-tol $(V7_TRAIN_LONG_HORIZON_LOSS_TOL) \
		--param-tol $(V7_TRAIN_LONG_HORIZON_PARAM_TOL) \
		--diag-every $(V7_TRAIN_LONG_HORIZON_DIAG_EVERY) \
		--max-grad-norm $(V7_TRAIN_PROD_MAX_GRAD_NORM) \
		--unsafe-adamw-lr-threshold 1e-3 \
		$(V7_TRAIN_PROD_SAFETY_FLAGS) \
		--max-steps $(V7_TRAIN_DRIFT_LOCALIZE_MAX_STEPS) \
		--train-text "$(V7_TRAIN_LONG_HORIZON_TEXT)" \
		--ck-rmsnorm-backend c --ck-swiglu-backend c --ck-loss-backend c \
		--drift-localize-step $(V7_TRAIN_DRIFT_LOCALIZE_STEP) \
		--drift-localize-tol $(V7_TRAIN_DRIFT_LOCALIZE_TOL) \
		--drift-localize-source $(V7_TRAIN_DRIFT_LOCALIZE_SOURCE) \
		--json-out "$(V7_TRAIN_DRIFT_LOCALIZE_JSON)"

v7-train-parity-long-horizon:
	@$(PYTHON) version/v7/scripts/train_parity_epochs_v7.py \
		--epochs $(V7_TRAIN_LONG_HORIZON_EPOCHS) \
		--seq-len $(V7_TRAIN_LONG_HORIZON_SEQ_LEN) \
		--total-tokens $(V7_TRAIN_LONG_HORIZON_TOTAL_TOKENS) \
		--grad-accum $(V7_TRAIN_LONG_HORIZON_GRAD_ACCUM) \
		--optimizer adamw \
		--lr $(V7_TRAIN_LONG_HORIZON_LR) \
		--seed $(V7_TRAIN_LONG_HORIZON_SEED) \
		--vocab $(V7_TRAIN_LONG_HORIZON_VOCAB) \
		--d-model $(V7_TRAIN_LONG_HORIZON_D_MODEL) \
		--hidden $(V7_TRAIN_LONG_HORIZON_HIDDEN) \
		--loss-tol $(V7_TRAIN_LONG_HORIZON_LOSS_TOL) \
		--param-tol $(V7_TRAIN_LONG_HORIZON_PARAM_TOL) \
		--diag-every $(V7_TRAIN_LONG_HORIZON_DIAG_EVERY) \
		--max-grad-norm $(V7_TRAIN_PROD_MAX_GRAD_NORM) \
		--unsafe-adamw-lr-threshold 1e-3 \
		$(V7_TRAIN_PROD_SAFETY_FLAGS) \
		--train-text "$(V7_TRAIN_LONG_HORIZON_TEXT)" \
		--json-out "$(V7_TRAIN_LONG_HORIZON_JSON)"


v7-train-parity-long-horizon-realistic:
	@$(PYTHON) version/v7/scripts/train_parity_epochs_v7.py \
		--epochs $(V7_TRAIN_LONG_HORIZON_EPOCHS) \
		--seq-len $(V7_TRAIN_LONG_HORIZON_SEQ_LEN) \
		--total-tokens $(V7_TRAIN_LONG_HORIZON_TOTAL_TOKENS) \
		--grad-accum $(V7_TRAIN_LONG_HORIZON_GRAD_ACCUM) \
		--optimizer adamw \
		--lr $(V7_TRAIN_LONG_HORIZON_LR) \
		--seed $(V7_TRAIN_LONG_HORIZON_SEED) \
		--vocab $(V7_TRAIN_LONG_HORIZON_VOCAB) \
		--d-model $(V7_TRAIN_LONG_HORIZON_D_MODEL) \
		--hidden $(V7_TRAIN_LONG_HORIZON_HIDDEN) \
		--loss-tol $(V7_TRAIN_LONG_HORIZON_LOSS_TOL) \
		--param-tol $(V7_TRAIN_LONG_HORIZON_PARAM_TOL) \
		--diag-every $(V7_TRAIN_LONG_HORIZON_DIAG_EVERY) \
		--max-grad-norm $(V7_TRAIN_PROD_MAX_GRAD_NORM) \
		--unsafe-adamw-lr-threshold 1e-3 \
		$(V7_TRAIN_PROD_SAFETY_FLAGS) \
		--max-steps $(V7_TRAIN_REALISTIC_STEPS) \
		--train-text "$(V7_TRAIN_REALISTIC_TEXT)" \
		--json-out "$(V7_TRAIN_REALISTIC_JSON)"

v7-train-runtime-parity-prepare:
	@set -e; \
	mkdir -p "$(V7_TRAIN_RUNTIME_PARITY_RUN_DIR)"; \
	if [ -f "$(V7_TRAIN_RUNTIME_PARITY_RUN_DIR)/weights.bump" ] && [ -f "$(V7_TRAIN_RUNTIME_PARITY_RUN_DIR)/weights_manifest.json" ]; then \
		echo "v7-train-runtime-parity-prepare: using existing run dir $(V7_TRAIN_RUNTIME_PARITY_RUN_DIR)"; \
	else \
		echo "v7-train-runtime-parity-prepare: initializing run dir $(V7_TRAIN_RUNTIME_PARITY_RUN_DIR)"; \
		$(PYTHON) version/v7/scripts/ck_run_v7.py init \
			--run "$(V7_TRAIN_RUNTIME_PARITY_RUN_DIR)" \
			--train-seed $(V7_TRAIN_RUNTIME_PARITY_SEED) \
			--layers $(V7_TRAIN_MAX_LAYERS) \
			--vocab-size $(V7_TRAIN_RUNTIME_PARITY_VOCAB) \
			--embed-dim $(V7_TRAIN_RUNTIME_PARITY_D_MODEL) \
			--hidden-dim $(V7_TRAIN_RUNTIME_PARITY_HIDDEN) \
			--context-len $(V7_TINY_CTX); \
	fi

v7-train-runtime-parity-stress: v7-train-runtime-parity-prepare
	@$(PYTHON) version/v7/scripts/ck_run_v7.py train \
		--run "$(V7_TRAIN_RUNTIME_PARITY_RUN_DIR)" \
		--backend ck \
		--train-epochs $(V7_TRAIN_RUNTIME_PARITY_EPOCHS) \
		--train-seq-len $(V7_TRAIN_RUNTIME_PARITY_SEQ_LEN) \
		--train-total-tokens $(V7_TRAIN_RUNTIME_PARITY_TOTAL_TOKENS) \
		--train-grad-accum $(V7_TRAIN_RUNTIME_PARITY_GRAD_ACCUM) \
		--train-optimizer adamw \
		--train-lr $(V7_TRAIN_RUNTIME_PARITY_STRESS_LR) \
		--train-max-grad-norm 0 \
		--enforce-production-safety \
		--allow-unsafe-adamw-lr \
		--train-unsafe-adamw-lr-threshold 1e-3 \
		--train-seed $(V7_TRAIN_RUNTIME_PARITY_SEED) \
		--train-vocab $(V7_TRAIN_RUNTIME_PARITY_VOCAB) \
		--train-d-model $(V7_TRAIN_RUNTIME_PARITY_D_MODEL) \
		--train-hidden $(V7_TRAIN_RUNTIME_PARITY_HIDDEN) \
		--train-loss-tol $(V7_TRAIN_LONG_HORIZON_LOSS_TOL) \
		--train-param-tol $(V7_TRAIN_LONG_HORIZON_PARAM_TOL) \
		--prompt "$(V7_TRAIN_RUNTIME_PARITY_STRESS_TEXT)" \
		--parity-on \
		--parity-every $(V7_TRAIN_RUNTIME_PARITY_EVERY) \
		$(V7_TRAIN_RUNTIME_PARITY_BITWISE_FLAG) \
		$(V7_TRAIN_RUNTIME_PARITY_DUMP_FLAG) --train-json-out "$(V7_TRAIN_RUNTIME_PARITY_STRESS_JSON)"

v7-train-runtime-parity-realistic: v7-train-runtime-parity-prepare
	@$(PYTHON) version/v7/scripts/ck_run_v7.py train \
		--run "$(V7_TRAIN_RUNTIME_PARITY_RUN_DIR)" \
		--backend ck \
		--train-epochs $(V7_TRAIN_RUNTIME_PARITY_EPOCHS) \
		--train-seq-len $(V7_TRAIN_RUNTIME_PARITY_SEQ_LEN) \
		--train-total-tokens $(V7_TRAIN_RUNTIME_PARITY_TOTAL_TOKENS) \
		--train-grad-accum $(V7_TRAIN_RUNTIME_PARITY_GRAD_ACCUM) \
		--train-optimizer adamw \
		--train-lr $(V7_TRAIN_RUNTIME_PARITY_REALISTIC_LR) \
		--train-max-grad-norm $(V7_TRAIN_PROD_MAX_GRAD_NORM) \
		--enforce-production-safety \
		--train-unsafe-adamw-lr-threshold 1e-3 \
		--train-seed $(V7_TRAIN_RUNTIME_PARITY_SEED) \
		--train-vocab $(V7_TRAIN_RUNTIME_PARITY_VOCAB) \
		--train-d-model $(V7_TRAIN_RUNTIME_PARITY_D_MODEL) \
		--train-hidden $(V7_TRAIN_RUNTIME_PARITY_HIDDEN) \
		--train-loss-tol $(V7_TRAIN_LONG_HORIZON_LOSS_TOL) \
		--train-param-tol $(V7_TRAIN_LONG_HORIZON_PARAM_TOL) \
		--prompt "$(V7_TRAIN_RUNTIME_PARITY_REALISTIC_TEXT)" \
		--parity-on \
		--parity-every $(V7_TRAIN_RUNTIME_PARITY_EVERY) \
		$(V7_TRAIN_RUNTIME_PARITY_BITWISE_FLAG) \
		$(V7_TRAIN_RUNTIME_PARITY_DUMP_FLAG) --train-json-out "$(V7_TRAIN_RUNTIME_PARITY_REALISTIC_JSON)"

v7-train-runtime-parity-long-horizon:
	@set -e; \
	echo "v7-train-runtime-parity-long-horizon: realistic"; \
	$(MAKE) --no-print-directory v7-train-runtime-parity-realistic; \
	echo "v7-train-runtime-parity-long-horizon: stress"; \
	$(MAKE) --no-print-directory v7-train-runtime-parity-stress

v7-backprop-long-epoch:
	@if [ "$(V7_BACKPROP_LONG_EPOCH_MODE)" = "full" ]; then \
		echo "v7-backprop-long-epoch: full horizon"; \
		$(MAKE) --no-print-directory v7-train-parity-long-horizon; \
	else \
		echo "v7-backprop-long-epoch: drift smoke"; \
		$(MAKE) --no-print-directory v7-train-parity-drift-smoke; \
	fi

v7-backprop-long-epoch-nightly:
	@set -e; \
	echo "v7-backprop-long-epoch-nightly: realistic long-horizon blocker"; \
	$(MAKE) --no-print-directory v7-train-parity-long-horizon-realistic; \
	echo "v7-backprop-long-epoch-nightly: hello stress monitor (non-blocking)"; \
	if ! $(MAKE) --no-print-directory v7-train-parity-drift-smoke; then \
		echo "WARNING: hello stress monitor failed (non-blocking nightly signal)"; \
	fi

v7-backprop-production-ready:
	@set -e; \
	echo "v7-backprop-production-ready: v7-gate-train + nightly long-horizon with production safety"; \
	$(MAKE) --no-print-directory v7-gate-train V7_TRAIN_ENFORCE_PROD_SAFETY=1; \
	$(MAKE) --no-print-directory v7-backprop-long-epoch-nightly V7_TRAIN_ENFORCE_PROD_SAFETY=1


v7-train-ir-smoke:
	@set -e; \
	manifest="$$V7_TRAIN_MANIFEST"; \
	if [ -z "$$manifest" ]; then \
		manifest="$$( $(PYTHON) version/v7/scripts/resolve_train_manifest_v7.py )" || { \
			echo "ERROR: could not resolve train manifest. Set V7_TRAIN_MANIFEST=/path/to/weights_manifest.json"; exit 1; }; \
	fi; \
	if [ ! -f "$$manifest" ]; then \
		echo "ERROR: manifest not found: $$manifest"; exit 1; \
	fi; \
	model_dir="$$(dirname "$$manifest")"; \
	model_tag="$$(basename "$$model_dir" | tr ' /' '__')"; \
	report_dir="$(V7_REPORT_DIR)"; \
	mkdir -p "$$report_dir"; \
	ir1_out="$$report_dir/ir1_train_forward_$${model_tag}.json"; \
	ir2_out="$$report_dir/ir2_train_backward_$${model_tag}.json"; \
	sum_out="$$report_dir/ir2_train_summary_$${model_tag}.json"; \
	inv_out="$$report_dir/ir_train_invariants_$${model_tag}.json"; \
	layout_out="$$report_dir/layout_train_$${model_tag}.json"; \
	layout_audit_out="$$report_dir/layout_train_audit_$${model_tag}.json"; \
	strict_flag=""; \
	if [ "$(V7_TRAIN_STRICT_UNRESOLVED)" = "1" ]; then strict_flag="--strict"; fi; \
	partial_flag=""; \
	if [ "$(V7_TRAIN_ALLOW_PARTIAL)" = "1" ]; then partial_flag="--allow-partial"; fi; \
	inv_flag=""; \
	if [ "$(V7_TRAIN_STRICT_UNRESOLVED)" = "1" ]; then inv_flag="--strict-unresolved"; fi; \
	inv_partial_flag=""; \
	if [ "$(V7_TRAIN_ALLOW_PARTIAL)" = "1" ]; then inv_partial_flag="--allow-partial"; fi; \
	echo "Using train manifest: $$manifest"; \
	$(PYTHON) version/v7/scripts/build_ir_train_v7.py --manifest "$$manifest" --output "$$ir1_out" --max-layers $(V7_TRAIN_MAX_LAYERS) --report-out "$$report_dir/ir1_train_latest.json"; \
	$(PYTHON) version/v7/scripts/lower_ir2_backward_v7.py --ir1 "$$ir1_out" --output "$$ir2_out" --checkpoint-policy "$(V7_TRAIN_CHECKPOINT_POLICY)" $$strict_flag $$partial_flag --summary-out "$$sum_out"; \
	$(PYTHON) version/v7/scripts/validate_ir_train_invariants_v7.py --ir1 "$$ir1_out" --ir2 "$$ir2_out" --output "$$inv_out" $$inv_flag $$inv_partial_flag; \
	$(PYTHON) version/v7/scripts/generate_train_layout_v7.py --ir2 "$$ir2_out" --manifest "$$manifest" --output "$$layout_out" --align-bytes 64 $$strict_flag; \
	$(PYTHON) version/v7/scripts/validate_train_memory_layout_v7.py --layout "$$layout_out" --ir2 "$$ir2_out" --output "$$layout_audit_out" $$strict_flag; \
	cp "$$ir1_out" "$$report_dir/ir1_train_forward_latest.json"; \
	cp "$$ir2_out" "$$report_dir/ir2_train_backward_latest.json"; \
	cp "$$sum_out" "$$report_dir/ir2_train_summary_latest.json"; \
	cp "$$inv_out" "$$report_dir/ir_train_invariants_latest.json"; \
	cp "$$layout_out" "$$report_dir/layout_train_latest.json"; \
	cp "$$layout_audit_out" "$$report_dir/layout_train_audit_latest.json"; \
	echo "v7 train IR smoke complete: model=$$model_tag"

v7-train-ir-backward: v7-train-ir-smoke

v7-train-layout-smoke: v7-train-ir-smoke
	@echo "layout_train emitted at $(V7_TRAIN_LAYOUT_OUT)"
	@echo "layout_train audit at $(V7_TRAIN_LAYOUT_AUDIT)"

v7-train-memory-audit: v7-train-layout-smoke
	@$(PYTHON) version/v7/scripts/validate_train_memory_layout_v7.py \
		--layout "$(V7_TRAIN_LAYOUT_OUT)" \
		--ir2 "$(V7_TRAIN_CODEGEN_IR2)" \
		--output "$(V7_TRAIN_LAYOUT_AUDIT)" \
		$(if $(filter 1,$(V7_TRAIN_STRICT_UNRESOLVED)),--strict,)

v7-train-codegen: v7-train-memory-audit
	@set -e; \
	manifest="$$V7_TRAIN_MANIFEST"; \
	if [ -z "$$manifest" ]; then \
		manifest="$$( $(PYTHON) version/v7/scripts/resolve_train_manifest_v7.py )" || { \
			echo "ERROR: could not resolve train manifest. Set V7_TRAIN_MANIFEST=/path/to/weights_manifest.json"; exit 1; }; \
	fi; \
	$(PYTHON) version/v7/scripts/codegen_train_runtime_v7.py \
		--ir2 "$(V7_TRAIN_CODEGEN_IR2)" \
		--manifest "$$manifest" \
		--layout "$(V7_TRAIN_LAYOUT_OUT)" \
		--output "$(V7_TRAIN_CODEGEN_OUT)" \
		--summary-out "$(V7_TRAIN_CODEGEN_SUMMARY)"

v7-train-compile-smoke: v7-train-codegen
	@mkdir -p $(V7_REPORT_DIR)
	@$(CC) -std=c11 -O2 -Iinclude -c "$(V7_TRAIN_CODEGEN_OUT)" -o "$(V7_TRAIN_CODEGEN_OBJ)"
	@echo "Compiled training runtime object: $(V7_TRAIN_CODEGEN_OBJ)"

v7-train-c-smoke: v7-train-compile-smoke

v7-init-tiny:
	@$(PYTHON) version/v7/scripts/init_tiny_train_model_v7.py \
		--output-dir "$(V7_TINY_OUT_DIR)" \
		--seed $(V7_TINY_SEED) \
		--layers $(V7_TINY_LAYERS) \
		--vocab-size $(V7_TINY_VOCAB) \
		--embed-dim $(V7_TINY_EMBED) \
		--hidden-dim $(V7_TINY_HIDDEN) \
		--num-heads $(V7_TINY_HEADS) \
		--num-kv-heads $(V7_TINY_KV_HEADS) \
		--context-len $(V7_TINY_CTX)

v7-grad-fd:
	@$(PYTHON) version/v7/scripts/check_fd_gradients_v7.py --json-out $(V7_REPORT_DIR)/fd_gradients_latest.json

v7-replay:
	@$(PYTHON) version/v7/scripts/check_replay_determinism_v7.py --json-out $(V7_REPORT_DIR)/replay_determinism_latest.json

v7-replay-accum:
	@$(PYTHON) version/v7/scripts/check_runtime_replay_accum_v7.py --json-out $(V7_REPORT_DIR)/replay_accum_latest.json

v7-regression-backprop-fast:
	@extra_flags=""; \
	if [ "$(V7_BACKPROP_MATRIX_FORCE)" = "1" ]; then extra_flags="$$extra_flags --force"; fi; \
	if [ -n "$(V7_BACKPROP_MATRIX_CACHE_DIR)" ]; then extra_flags="$$extra_flags --cache-dir $(V7_BACKPROP_MATRIX_CACHE_DIR)"; fi; \
	if [ -n "$(V7_BACKPROP_MATRIX_FAMILIES)" ]; then extra_flags="$$extra_flags --families $(V7_BACKPROP_MATRIX_FAMILIES)"; fi; \
	if [ "$(V7_BACKPROP_MATRIX_EXTENDED)" = "1" ]; then extra_flags="$$extra_flags --extended-checks"; fi; \
	$(PYTHON) version/v7/scripts/run_backprop_family_matrix_v7.py \
		--mode fast \
		--report-root "$(V7_BACKPROP_MATRIX_REPORT_ROOT)/fast" \
		--json-out "$(V7_BACKPROP_MATRIX_REPORT_ROOT)/fast/v7_backprop_family_matrix_latest.json" \
		--md-out "$(V7_BACKPROP_MATRIX_REPORT_ROOT)/fast/v7_backprop_family_matrix_latest.md" \
		$$extra_flags

v7-regression-backprop-full:
	@extra_flags=""; \
	if [ "$(V7_BACKPROP_MATRIX_FORCE)" = "1" ]; then extra_flags="$$extra_flags --force"; fi; \
	if [ -n "$(V7_BACKPROP_MATRIX_CACHE_DIR)" ]; then extra_flags="$$extra_flags --cache-dir $(V7_BACKPROP_MATRIX_CACHE_DIR)"; fi; \
	if [ -n "$(V7_BACKPROP_MATRIX_FAMILIES)" ]; then extra_flags="$$extra_flags --families $(V7_BACKPROP_MATRIX_FAMILIES)"; fi; \
	if [ "$(V7_BACKPROP_MATRIX_EXTENDED)" = "1" ]; then extra_flags="$$extra_flags --extended-checks"; fi; \
	$(PYTHON) version/v7/scripts/run_backprop_family_matrix_v7.py \
		--mode full \
		--report-root "$(V7_BACKPROP_MATRIX_REPORT_ROOT)/full" \
		--json-out "$(V7_BACKPROP_MATRIX_REPORT_ROOT)/full/v7_backprop_family_matrix_latest.json" \
		--md-out "$(V7_BACKPROP_MATRIX_REPORT_ROOT)/full/v7_backprop_family_matrix_latest.md" \
		$$extra_flags

.PHONY: v8-regression-backprop-fast v8-regression-backprop-full v8-regression-training-fast v8-regression-training-full
v8-regression-backprop-fast: v8-training-certify-fp32 v8-kernel-parity-train

v8-regression-backprop-full: v8-regression-backprop-fast v8-training-matrix-fp32 v8-training-composition-fp32

v8-regression-training-fast: v8-regression-backprop-fast

v8-regression-training-full: v8-regression-backprop-full

regression-backprop-fast: $(BACKPROP_FAST_TARGET)

regression-backprop-full: $(BACKPROP_FULL_TARGET)

v7-regression-training-fast: v7-regression-backprop-fast

v7-regression-training-full: v7-regression-backprop-full

regression-training-fast: $(BACKPROP_FAST_TARGET)

regression-training-full: $(BACKPROP_FULL_TARGET)

training-fast: $(BACKPROP_FAST_TARGET)

training-full: $(BACKPROP_FULL_TARGET)

v7-benchmark-training-fp32-prepare:
	@mkdir -p "$(V7_TRAIN_BENCHMARK_REPORT_ROOT)"
	@CK_CACHE_DIR="$(V7_TRAIN_BENCHMARK_CACHE_DIR)" \
	CK_NUM_THREADS="$(V7_TRAIN_BENCHMARK_THREADS)" \
	OMP_NUM_THREADS="$(V7_TRAIN_BENCHMARK_THREADS)" \
	MKL_NUM_THREADS="$(V7_TRAIN_BENCHMARK_THREADS)" \
	OPENBLAS_NUM_THREADS="$(V7_TRAIN_BENCHMARK_THREADS)" \
	NUMEXPR_NUM_THREADS="$(V7_TRAIN_BENCHMARK_THREADS)" \
	OMP_PROC_BIND=close \
	OMP_PLACES=cores \
	$(PYTHON) version/v7/scripts/ck_run_v7.py init \
		--run "$(V7_TRAIN_BENCHMARK_RUN_DIR)" \
		--init "$(V7_TRAIN_BENCHMARK_INIT)" \
		--train-seed "$(V7_TRAIN_BENCHMARK_SEED)" \
		--layers "$(V7_TRAIN_BENCHMARK_LAYERS)" \
		--vocab-size "$(V7_TRAIN_BENCHMARK_VOCAB)" \
		--embed-dim "$(V7_TRAIN_BENCHMARK_D_MODEL)" \
		--hidden-dim "$(V7_TRAIN_BENCHMARK_HIDDEN)" \
		--num-heads "$(V7_TRAIN_BENCHMARK_NUM_HEADS)" \
		--num-kv-heads "$(V7_TRAIN_BENCHMARK_NUM_KV_HEADS)" \
		--context-len "$(V7_TRAIN_BENCHMARK_CONTEXT_LEN)" \
		--template "$(V7_TRAIN_BENCHMARK_TEMPLATE)" \
		--train-bridge-lowering "$(V7_TRAIN_BENCHMARK_BRIDGE)" \
		--train-checkpoint-policy "$(V7_TRAIN_BENCHMARK_CHECKPOINT)"

v7-benchmark-training-fp32:
	@mkdir -p "$(V7_TRAIN_BENCHMARK_REPORT_ROOT)"
	@$(PYTHON) "$(V7_TRAIN_BENCHMARK_SCRIPT)" \
		--run-dir "$(V7_TRAIN_BENCHMARK_RUN_DIR)" \
		--report-root "$(V7_TRAIN_BENCHMARK_REPORT_ROOT)" \
		--json-out "$(V7_TRAIN_BENCHMARK_JSON)" \
		--md-out "$(V7_TRAIN_BENCHMARK_MD)" \
		--template "$(V7_TRAIN_BENCHMARK_TEMPLATE)" \
		--init "$(V7_TRAIN_BENCHMARK_INIT)" \
		--layers "$(V7_TRAIN_BENCHMARK_LAYERS)" \
		--vocab-size "$(V7_TRAIN_BENCHMARK_VOCAB)" \
		--d-model "$(V7_TRAIN_BENCHMARK_D_MODEL)" \
		--hidden "$(V7_TRAIN_BENCHMARK_HIDDEN)" \
		--num-heads "$(V7_TRAIN_BENCHMARK_NUM_HEADS)" \
		--num-kv-heads "$(V7_TRAIN_BENCHMARK_NUM_KV_HEADS)" \
		--context-len "$(V7_TRAIN_BENCHMARK_CONTEXT_LEN)" \
		--epochs "$(V7_TRAIN_BENCHMARK_EPOCHS)" \
		--seq-len "$(V7_TRAIN_BENCHMARK_SEQ_LEN)" \
		--total-tokens "$(V7_TRAIN_BENCHMARK_TOTAL_TOKENS)" \
		--grad-accum "$(V7_TRAIN_BENCHMARK_GRAD_ACCUM)" \
		--lr "$(V7_TRAIN_BENCHMARK_LR)" \
		--seed "$(V7_TRAIN_BENCHMARK_SEED)" \
		--threads "$(V7_TRAIN_BENCHMARK_THREADS)" \
		--prompt "$(V7_TRAIN_BENCHMARK_PROMPT)" \
		--train-bridge-lowering "$(V7_TRAIN_BENCHMARK_BRIDGE)" \
		--train-checkpoint-policy "$(V7_TRAIN_BENCHMARK_CHECKPOINT)" \
		$(if $(strip $(V7_TRAIN_BENCHMARK_AFFINITY)),--affinity-cpulist "$(V7_TRAIN_BENCHMARK_AFFINITY)",)

benchmark-training-fp32: v7-benchmark-training-fp32

v7-profile-training-fp32-perf: v7-benchmark-training-fp32-prepare
	@mkdir -p "$(V7_TRAIN_BENCHMARK_REPORT_ROOT)/perf"
	@CK_CACHE_DIR="$(V7_TRAIN_BENCHMARK_CACHE_DIR)" \
	CK_NUM_THREADS="$(V7_TRAIN_BENCHMARK_THREADS)" \
	OMP_NUM_THREADS="$(V7_TRAIN_BENCHMARK_THREADS)" \
	MKL_NUM_THREADS="$(V7_TRAIN_BENCHMARK_THREADS)" \
	OPENBLAS_NUM_THREADS="$(V7_TRAIN_BENCHMARK_THREADS)" \
	NUMEXPR_NUM_THREADS="$(V7_TRAIN_BENCHMARK_THREADS)" \
	OMP_PROC_BIND=close \
	OMP_PLACES=cores \
	perf stat -d -d -d -o "$(V7_TRAIN_BENCHMARK_REPORT_ROOT)/perf/perf_stat.txt" -- \
	$(PYTHON) version/v7/scripts/ck_run_v7.py train \
		--run "$(V7_TRAIN_BENCHMARK_RUN_DIR)" \
		--backend ck \
		--train-epochs "$(V7_TRAIN_BENCHMARK_EPOCHS)" \
		--train-seq-len "$(V7_TRAIN_BENCHMARK_SEQ_LEN)" \
		--train-total-tokens "$(V7_TRAIN_BENCHMARK_TOTAL_TOKENS)" \
		--train-grad-accum "$(V7_TRAIN_BENCHMARK_GRAD_ACCUM)" \
		--train-lr "$(V7_TRAIN_BENCHMARK_LR)" \
		--train-seed "$(V7_TRAIN_BENCHMARK_SEED)" \
		--train-vocab "$(V7_TRAIN_BENCHMARK_VOCAB)" \
		--train-d-model "$(V7_TRAIN_BENCHMARK_D_MODEL)" \
		--train-hidden "$(V7_TRAIN_BENCHMARK_HIDDEN)" \
		--prompt "$(V7_TRAIN_BENCHMARK_PROMPT)" \
		--profile-train none \
		--train-json-out "$(V7_TRAIN_BENCHMARK_REPORT_ROOT)/perf/v7_train_benchmark_fp32_perf.json" \
		--train-bridge-lowering "$(V7_TRAIN_BENCHMARK_BRIDGE)" \
		--train-checkpoint-policy "$(V7_TRAIN_BENCHMARK_CHECKPOINT)"

v7-profile-training-fp32-vtune: v7-benchmark-training-fp32-prepare
	@mkdir -p "$(V7_TRAIN_BENCHMARK_REPORT_ROOT)/vtune"
	@CK_CACHE_DIR="$(V7_TRAIN_BENCHMARK_CACHE_DIR)" \
	CK_NUM_THREADS="$(V7_TRAIN_BENCHMARK_THREADS)" \
	OMP_NUM_THREADS="$(V7_TRAIN_BENCHMARK_THREADS)" \
	MKL_NUM_THREADS="$(V7_TRAIN_BENCHMARK_THREADS)" \
	OPENBLAS_NUM_THREADS="$(V7_TRAIN_BENCHMARK_THREADS)" \
	NUMEXPR_NUM_THREADS="$(V7_TRAIN_BENCHMARK_THREADS)" \
	OMP_PROC_BIND=close \
	OMP_PLACES=cores \
	vtune -collect hotspots -result-dir "$(V7_TRAIN_BENCHMARK_REPORT_ROOT)/vtune/hotspots" -quiet -- \
	$(PYTHON) version/v7/scripts/ck_run_v7.py train \
		--run "$(V7_TRAIN_BENCHMARK_RUN_DIR)" \
		--backend ck \
		--train-epochs "$(V7_TRAIN_BENCHMARK_EPOCHS)" \
		--train-seq-len "$(V7_TRAIN_BENCHMARK_SEQ_LEN)" \
		--train-total-tokens "$(V7_TRAIN_BENCHMARK_TOTAL_TOKENS)" \
		--train-grad-accum "$(V7_TRAIN_BENCHMARK_GRAD_ACCUM)" \
		--train-lr "$(V7_TRAIN_BENCHMARK_LR)" \
		--train-seed "$(V7_TRAIN_BENCHMARK_SEED)" \
		--train-vocab "$(V7_TRAIN_BENCHMARK_VOCAB)" \
		--train-d-model "$(V7_TRAIN_BENCHMARK_D_MODEL)" \
		--train-hidden "$(V7_TRAIN_BENCHMARK_HIDDEN)" \
		--prompt "$(V7_TRAIN_BENCHMARK_PROMPT)" \
		--profile-train none \
		--train-json-out "$(V7_TRAIN_BENCHMARK_REPORT_ROOT)/vtune/v7_train_benchmark_fp32_vtune.json" \
		--train-bridge-lowering "$(V7_TRAIN_BENCHMARK_BRIDGE)" \
		--train-checkpoint-policy "$(V7_TRAIN_BENCHMARK_CHECKPOINT)"
	@vtune -report summary -r "$(V7_TRAIN_BENCHMARK_REPORT_ROOT)/vtune/hotspots" -format text \
		-report-output "$(V7_TRAIN_BENCHMARK_REPORT_ROOT)/vtune/vtune_summary.txt" >/dev/null 2>&1 || true

v7-profile-training-fp32-advisor: v7-benchmark-training-fp32-prepare
	@mkdir -p "$(V7_TRAIN_BENCHMARK_REPORT_ROOT)/advisor"
	@CK_CACHE_DIR="$(V7_TRAIN_BENCHMARK_CACHE_DIR)" \
	CK_NUM_THREADS="$(V7_TRAIN_BENCHMARK_THREADS)" \
	OMP_NUM_THREADS="$(V7_TRAIN_BENCHMARK_THREADS)" \
	MKL_NUM_THREADS="$(V7_TRAIN_BENCHMARK_THREADS)" \
	OPENBLAS_NUM_THREADS="$(V7_TRAIN_BENCHMARK_THREADS)" \
	NUMEXPR_NUM_THREADS="$(V7_TRAIN_BENCHMARK_THREADS)" \
	OMP_PROC_BIND=close \
	OMP_PLACES=cores \
	advisor --collect=roofline --project-dir "$(V7_TRAIN_BENCHMARK_REPORT_ROOT)/advisor/roofline" -- \
	$(PYTHON) version/v7/scripts/ck_run_v7.py train \
		--run "$(V7_TRAIN_BENCHMARK_RUN_DIR)" \
		--backend ck \
		--train-epochs "$(V7_TRAIN_BENCHMARK_EPOCHS)" \
		--train-seq-len "$(V7_TRAIN_BENCHMARK_SEQ_LEN)" \
		--train-total-tokens "$(V7_TRAIN_BENCHMARK_TOTAL_TOKENS)" \
		--train-grad-accum "$(V7_TRAIN_BENCHMARK_GRAD_ACCUM)" \
		--train-lr "$(V7_TRAIN_BENCHMARK_LR)" \
		--train-seed "$(V7_TRAIN_BENCHMARK_SEED)" \
		--train-vocab "$(V7_TRAIN_BENCHMARK_VOCAB)" \
		--train-d-model "$(V7_TRAIN_BENCHMARK_D_MODEL)" \
		--train-hidden "$(V7_TRAIN_BENCHMARK_HIDDEN)" \
		--prompt "$(V7_TRAIN_BENCHMARK_PROMPT)" \
		--profile-train none \
		--train-json-out "$(V7_TRAIN_BENCHMARK_REPORT_ROOT)/advisor/v7_train_benchmark_fp32_advisor.json" \
		--train-bridge-lowering "$(V7_TRAIN_BENCHMARK_BRIDGE)" \
		--train-checkpoint-policy "$(V7_TRAIN_BENCHMARK_CHECKPOINT)"

v7-profile-training-spec19-qwen3-prepare:
	@mkdir -p "$(V7_TRAIN_SPEC19_QWEN3_REPORT_ROOT)"
	@CK_CACHE_DIR="$(V7_TRAIN_SPEC19_QWEN3_CACHE_DIR)" \
	CK_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	OMP_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	MKL_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	OPENBLAS_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	NUMEXPR_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	OMP_PROC_BIND=close \
	OMP_PLACES=cores \
	$(PYTHON) version/v7/scripts/ck_run_v7.py init \
		--run "$(V7_TRAIN_SPEC19_QWEN3_RUN_DIR)" \
		--init "$(V7_TRAIN_SPEC19_QWEN3_INIT)" \
		--train-seed "$(V7_TRAIN_SPEC19_QWEN3_SEED)" \
		--layers "$(V7_TRAIN_SPEC19_QWEN3_LAYERS)" \
		--vocab-size "$(V7_TRAIN_SPEC19_QWEN3_VOCAB)" \
		--embed-dim "$(V7_TRAIN_SPEC19_QWEN3_D_MODEL)" \
		--hidden-dim "$(V7_TRAIN_SPEC19_QWEN3_HIDDEN)" \
		--num-heads "$(V7_TRAIN_SPEC19_QWEN3_NUM_HEADS)" \
		--num-kv-heads "$(V7_TRAIN_SPEC19_QWEN3_NUM_KV_HEADS)" \
		--context-len "$(V7_TRAIN_SPEC19_QWEN3_CONTEXT_LEN)" \
		--template "$(V7_TRAIN_SPEC19_QWEN3_TEMPLATE)" \
		--train-bridge-lowering "$(V7_TRAIN_SPEC19_QWEN3_BRIDGE)" \
		--train-checkpoint-policy "$(V7_TRAIN_SPEC19_QWEN3_CHECKPOINT)"

v7-profile-training-spec19-qwen3-parity: v7-profile-training-spec19-qwen3-prepare
	@mkdir -p "$(dir $(V7_TRAIN_SPEC19_QWEN3_PARITY_JSON))" "$(V7_TRAIN_SPEC19_QWEN3_PARITY_LOGS)"
	@extra_flags=""; \
	if [ "$(V7_TRAIN_SPEC19_QWEN3_PARITY_FORCE)" = "1" ]; then extra_flags="$$extra_flags --force"; fi; \
	CK_CACHE_DIR="$(V7_TRAIN_SPEC19_QWEN3_CACHE_DIR)" \
	CK_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	OMP_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	MKL_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	OPENBLAS_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	NUMEXPR_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	OMP_PROC_BIND=close \
	OMP_PLACES=cores \
	$(PYTHON) version/v7/scripts/run_training_parity_regimen_v7.py \
		--run-dir "$(V7_TRAIN_SPEC19_QWEN3_RUN_DIR)" \
		--family qwen3 \
		--template "$(V7_TRAIN_SPEC19_QWEN3_TEMPLATE)" \
		--stage-profile "$(V7_TRAIN_SPEC19_QWEN3_PARITY_PROFILE)" \
		--seq-len "$(V7_TRAIN_SPEC19_QWEN3_SEQ_LEN)" \
		--vocab "$(V7_TRAIN_SPEC19_QWEN3_VOCAB)" \
		--d-model "$(V7_TRAIN_SPEC19_QWEN3_D_MODEL)" \
		--hidden "$(V7_TRAIN_SPEC19_QWEN3_HIDDEN)" \
		--num-layers "$(V7_TRAIN_SPEC19_QWEN3_LAYERS)" \
		--lr "$(V7_TRAIN_SPEC19_QWEN3_LR)" \
		--seed "$(V7_TRAIN_SPEC19_QWEN3_SEED)" \
		--json-out "$(V7_TRAIN_SPEC19_QWEN3_PARITY_JSON)" \
		--md-out "$(V7_TRAIN_SPEC19_QWEN3_PARITY_MD)" \
		--logs-dir "$(V7_TRAIN_SPEC19_QWEN3_PARITY_LOGS)" \
		$$extra_flags

v7-profile-training-spec19-qwen3-perf: v7-profile-training-spec19-qwen3-parity
	@mkdir -p "$(V7_TRAIN_SPEC19_QWEN3_REPORT_ROOT)/perf"
	@CK_CACHE_DIR="$(V7_TRAIN_SPEC19_QWEN3_CACHE_DIR)" \
	CK_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	OMP_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	MKL_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	OPENBLAS_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	NUMEXPR_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	OMP_PROC_BIND=close \
	OMP_PLACES=cores \
	perf stat -d -d -d -o "$(V7_TRAIN_SPEC19_QWEN3_REPORT_ROOT)/perf/perf_stat.txt" -- \
	$(PYTHON) version/v7/scripts/ck_run_v7.py train \
		--run "$(V7_TRAIN_SPEC19_QWEN3_RUN_DIR)" \
		--backend ck \
		--train-epochs "$(V7_TRAIN_SPEC19_QWEN3_EPOCHS)" \
		--train-seq-len "$(V7_TRAIN_SPEC19_QWEN3_SEQ_LEN)" \
		--train-total-tokens "$(V7_TRAIN_SPEC19_QWEN3_TOTAL_TOKENS)" \
		--train-grad-accum "$(V7_TRAIN_SPEC19_QWEN3_GRAD_ACCUM)" \
		--train-lr "$(V7_TRAIN_SPEC19_QWEN3_LR)" \
		--train-seed "$(V7_TRAIN_SPEC19_QWEN3_SEED)" \
		--train-vocab "$(V7_TRAIN_SPEC19_QWEN3_VOCAB)" \
		--train-d-model "$(V7_TRAIN_SPEC19_QWEN3_D_MODEL)" \
		--train-hidden "$(V7_TRAIN_SPEC19_QWEN3_HIDDEN)" \
		--prompt "$(V7_TRAIN_SPEC19_QWEN3_PROMPT)" \
		--profile-train none \
		--train-json-out "$(V7_TRAIN_SPEC19_QWEN3_REPORT_ROOT)/perf/v7_train_spec19_qwen3_perf.json" \
		--train-bridge-lowering "$(V7_TRAIN_SPEC19_QWEN3_BRIDGE)" \
		--train-checkpoint-policy "$(V7_TRAIN_SPEC19_QWEN3_CHECKPOINT)"

v7-profile-training-spec19-qwen3-vtune: v7-profile-training-spec19-qwen3-parity
	@mkdir -p "$(V7_TRAIN_SPEC19_QWEN3_REPORT_ROOT)/vtune"
	@CK_CACHE_DIR="$(V7_TRAIN_SPEC19_QWEN3_CACHE_DIR)" \
	CK_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	OMP_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	MKL_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	OPENBLAS_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	NUMEXPR_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	OMP_PROC_BIND=close \
	OMP_PLACES=cores \
	vtune -collect hotspots -result-dir "$(V7_TRAIN_SPEC19_QWEN3_REPORT_ROOT)/vtune/hotspots" -quiet -- \
	$(PYTHON) version/v7/scripts/ck_run_v7.py train \
		--run "$(V7_TRAIN_SPEC19_QWEN3_RUN_DIR)" \
		--backend ck \
		--train-epochs "$(V7_TRAIN_SPEC19_QWEN3_EPOCHS)" \
		--train-seq-len "$(V7_TRAIN_SPEC19_QWEN3_SEQ_LEN)" \
		--train-total-tokens "$(V7_TRAIN_SPEC19_QWEN3_TOTAL_TOKENS)" \
		--train-grad-accum "$(V7_TRAIN_SPEC19_QWEN3_GRAD_ACCUM)" \
		--train-lr "$(V7_TRAIN_SPEC19_QWEN3_LR)" \
		--train-seed "$(V7_TRAIN_SPEC19_QWEN3_SEED)" \
		--train-vocab "$(V7_TRAIN_SPEC19_QWEN3_VOCAB)" \
		--train-d-model "$(V7_TRAIN_SPEC19_QWEN3_D_MODEL)" \
		--train-hidden "$(V7_TRAIN_SPEC19_QWEN3_HIDDEN)" \
		--prompt "$(V7_TRAIN_SPEC19_QWEN3_PROMPT)" \
		--profile-train none \
		--train-json-out "$(V7_TRAIN_SPEC19_QWEN3_REPORT_ROOT)/vtune/v7_train_spec19_qwen3_vtune.json" \
		--train-bridge-lowering "$(V7_TRAIN_SPEC19_QWEN3_BRIDGE)" \
		--train-checkpoint-policy "$(V7_TRAIN_SPEC19_QWEN3_CHECKPOINT)"
	@vtune -report summary -r "$(V7_TRAIN_SPEC19_QWEN3_REPORT_ROOT)/vtune/hotspots" -format text \
		-report-output "$(V7_TRAIN_SPEC19_QWEN3_REPORT_ROOT)/vtune/vtune_summary.txt" >/dev/null 2>&1 || true

v7-profile-training-spec19-qwen3-advisor: v7-profile-training-spec19-qwen3-parity
	@mkdir -p "$(V7_TRAIN_SPEC19_QWEN3_REPORT_ROOT)/advisor"
	@CK_CACHE_DIR="$(V7_TRAIN_SPEC19_QWEN3_CACHE_DIR)" \
	CK_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	OMP_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	MKL_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	OPENBLAS_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	NUMEXPR_NUM_THREADS="$(V7_TRAIN_SPEC19_QWEN3_THREADS)" \
	OMP_PROC_BIND=close \
	OMP_PLACES=cores \
	advisor --collect=roofline --project-dir "$(V7_TRAIN_SPEC19_QWEN3_REPORT_ROOT)/advisor/roofline" -- \
	$(PYTHON) version/v7/scripts/ck_run_v7.py train \
		--run "$(V7_TRAIN_SPEC19_QWEN3_RUN_DIR)" \
		--backend ck \
		--train-epochs "$(V7_TRAIN_SPEC19_QWEN3_EPOCHS)" \
		--train-seq-len "$(V7_TRAIN_SPEC19_QWEN3_SEQ_LEN)" \
		--train-total-tokens "$(V7_TRAIN_SPEC19_QWEN3_TOTAL_TOKENS)" \
		--train-grad-accum "$(V7_TRAIN_SPEC19_QWEN3_GRAD_ACCUM)" \
		--train-lr "$(V7_TRAIN_SPEC19_QWEN3_LR)" \
		--train-seed "$(V7_TRAIN_SPEC19_QWEN3_SEED)" \
		--train-vocab "$(V7_TRAIN_SPEC19_QWEN3_VOCAB)" \
		--train-d-model "$(V7_TRAIN_SPEC19_QWEN3_D_MODEL)" \
		--train-hidden "$(V7_TRAIN_SPEC19_QWEN3_HIDDEN)" \
		--prompt "$(V7_TRAIN_SPEC19_QWEN3_PROMPT)" \
		--profile-train none \
		--train-json-out "$(V7_TRAIN_SPEC19_QWEN3_REPORT_ROOT)/advisor/v7_train_spec19_qwen3_advisor.json" \
		--train-bridge-lowering "$(V7_TRAIN_SPEC19_QWEN3_BRIDGE)" \
		--train-checkpoint-policy "$(V7_TRAIN_SPEC19_QWEN3_CHECKPOINT)"
v7-backprop-plumbing:
	@set -e; \
	manifest="$$V7_TRAIN_MANIFEST"; \
	if [ -z "$$manifest" ]; then \
		manifest="$$( $(PYTHON) version/v7/scripts/resolve_train_manifest_v7.py )" || { \
			echo "ERROR: could not resolve train manifest. Set V7_TRAIN_MANIFEST=/path/to/weights_manifest.json"; exit 1; }; \
	fi; \
	if [ ! -f "$$manifest" ]; then \
		echo "ERROR: manifest not found: $$manifest"; exit 1; \
	fi; \
	if [ ! -f "$(V7_TRAIN_CODEGEN_IR2)" ] || [ ! -f "$(V7_TRAIN_LAYOUT_OUT)" ]; then \
		echo "v7-backprop-plumbing: IR2/layout not found; running v7-train-layout-smoke first"; \
		$(MAKE) --no-print-directory v7-train-layout-smoke; \
	fi; \
	runtime_report_args=""; \
	if [ -n "$(V7_BACKPROP_PLUMBING_RUNTIME_REPORT)" ] && [ -f "$(V7_BACKPROP_PLUMBING_RUNTIME_REPORT)" ]; then \
		runtime_report_args="--runtime-report $(V7_BACKPROP_PLUMBING_RUNTIME_REPORT)"; \
	fi; \
	runtime_summary="$(V7_BACKPROP_PLUMBING_RUNTIME_SUMMARY)"; \
	if [ -z "$$runtime_summary" ] && [ -f "$(V7_TRAIN_CODEGEN_SUMMARY)" ]; then \
		runtime_summary="$(V7_TRAIN_CODEGEN_SUMMARY)"; \
	fi; \
	runtime_summary_args=""; \
	if [ -n "$$runtime_summary" ] && [ -f "$$runtime_summary" ]; then \
		runtime_summary_args="--runtime-summary $$runtime_summary"; \
	fi; \
	$(PYTHON) version/v7/scripts/check_backprop_plumbing_v7.py \
		--ir2 "$(V7_TRAIN_CODEGEN_IR2)" \
		--layout "$(V7_TRAIN_LAYOUT_OUT)" \
		--manifest "$$manifest" \
		$$runtime_report_args \
		$$runtime_summary_args \
		$(if $(filter 1,$(V7_TRAIN_STRICT_UNRESOLVED)),--strict,) \
		--json-out "$(V7_BACKPROP_PLUMBING_JSON)"

v7-backprop-stitch-runtime:
	@$(PYTHON) version/v7/scripts/check_backprop_stitch_runtime_v7.py --keep-run-dir "$(V7_BACKPROP_STITCH_RUN_DIR)" --dump-check-topk "$(V7_BACKPROP_STITCH_DUMP_CHECK_TOPK)" --json-out "$(V7_BACKPROP_STITCH_JSON)"

v7-backprop-stitch-runtime-accum:
	@$(PYTHON) version/v7/scripts/check_backprop_stitch_runtime_v7.py --keep-run-dir "$(V7_BACKPROP_STITCH_RUN_DIR)" --grad-accum "$(V7_BACKPROP_STITCH_ACCUM)" --total-tokens "$(V7_BACKPROP_STITCH_TOTAL_TOKENS)" --dump-check-topk "$(V7_BACKPROP_STITCH_DUMP_CHECK_TOPK)" --json-out "$(V7_BACKPROP_STITCH_ACCUM_JSON)"

test-v7-bpe-train-parity: tokenizer ck-bpe-train
	@$(PYTHON) version/v7/scripts/test_bpe_train_parity_v7.py --json-out "$(V7_BPE_TRAIN_PARITY_JSON)"

test-v7-svg-overfit-regression:
	@$(PYTHON) version/v7/scripts/test_svg_overfit_regression_v7.py --json-out "$(V7_SVG_OVERFIT_JSON)"

visualizer: v7-ir-visualizer-e2e

v7-visualizer-health:
	@echo "Running visualizer health checks..."
	@$(PYTHON) version/v7/scripts/test_visualizer_health_v7.py --source --json-out $(V7_REPORT_DIR)/visualizer_health_latest.json
	@echo "Running visualizer JS unit tests..."
	@$(PYTHON) version/v7/scripts/test_visualizer_js_units_v7.py --json-out $(V7_REPORT_DIR)/visualizer_js_units_latest.json

v7-visualizer-generated-e2e:
	@echo "Running Level 3 generated-file E2E..."
	@$(PYTHON) version/v7/scripts/test_visualizer_generated_e2e_v7.py \
		$(if $(RUN),--run $(RUN),) \
		--json-out $(V7_REPORT_DIR)/visualizer_generated_e2e_latest.json

.PHONY: ir-gallery
ir-gallery: ## Archive standalone v8 reports and browse all circuit templates
	@$(PYTHON) version/v8/tools/ir_gallery.py $(if $(IR_ROOT),--root "$(IR_ROOT)") $(if $(IR_OUT),--out "$(IR_OUT)") $(if $(filter 1,$(OPEN)),--open)

.PHONY: test-v8-ir-browser
test-v8-ir-browser:
	@PYTHON="$(PYTHON)" node tests/test_v8_ir_operator.cjs $(if $(RUN),"$(RUN)/ir_report.html",)

v8-visualizer-health:
	@$(PYTHON) -m pytest -q tests/test_v8_ir_visualizer_discovery.py tests/test_v8_ir_gallery.py tests/test_v8_cachegrind_artifacts.py
	@echo "Running visualizer health checks..."
	@$(PYTHON) version/v8/scripts/test_visualizer_health_v8.py --source --json-out $(V8_REPORT_DIR)/visualizer_health_latest.json
	@echo "Running visualizer JS unit tests..."
	@$(PYTHON) version/v8/scripts/test_visualizer_js_units_v8.py --json-out $(V8_REPORT_DIR)/visualizer_js_units_latest.json

v8-visualizer-generated-e2e:
	@echo "Running Level 3 generated-file E2E..."
	@$(PYTHON) version/v8/scripts/test_visualizer_generated_e2e_v8.py \
		$(if $(RUN),--run $(RUN),) \
		--json-out $(V8_REPORT_DIR)/visualizer_generated_e2e_latest.json

v8-visualizer-vision-artifacts:
	@echo "Running v8 vision visualizer artifact harness..."
	@mkdir -p $(V8_REPORT_DIR)
	@$(PYTHON) version/v8/scripts/test_visualizer_vision_artifacts_v8.py \
		--json-out $(V8_REPORT_DIR)/vision_visualizer_latest.json

# ── Dataset Pipeline Targets ─────────────────────────────────────────────────
# Usage: make v7-dataset-all RUN=~/.cache/ck-engine-v7/models/train/<run_name>
# Each target maps to a tab in the Dataset Viewer.  See the Pipeline Map
# in the Preflight tab for the full script → artifact → tab mapping.
#
#   Target                  │ Artifact                            │ DV Tab
#   ────────────────────────┼─────────────────────────────────────┼───────────────
#   v7-dataset-normalize    │ normalized_assets_manifest.json     │ Vocabulary, Quality
#   v7-dataset-classify     │ asset_classification_manifest.json  │ Classification, Browse, Gallery
#   v7-dataset-embeddings   │ embeddings.json                     │ Embeddings
#   v7-dataset-attention    │ attention.json                      │ Attention
#   v7-dataset-viewer       │ dataset_viewer.html                 │ All tabs
#   v7-dataset-all          │ normalize+classify+embed+attn+viewer │ All tabs
#
V7_DATASET_RUN ?= $(RUN)

v7-dataset-normalize:
	@test -n "$(V7_DATASET_RUN)" || { echo "Usage: make v7-dataset-normalize RUN=<run_dir>"; exit 1; }
	$(PYTHON) version/v7/scripts/dataset/normalize_svg_assets_v7.py --workspace "$(V7_DATASET_RUN)/dataset" --force

v7-dataset-classify:
	@test -n "$(V7_DATASET_RUN)" || { echo "Usage: make v7-dataset-classify RUN=<run_dir>"; exit 1; }
	$(PYTHON) version/v7/scripts/dataset/classify_svg_assets_v7.py --workspace "$(V7_DATASET_RUN)/dataset" --force

v7-dataset-embeddings:
	@test -n "$(V7_DATASET_RUN)" || { echo "Usage: make v7-dataset-embeddings RUN=<run_dir>"; exit 1; }
	$(PYTHON) version/v7/tools/export_embeddings.py "$(V7_DATASET_RUN)"

v7-dataset-attention:
	@test -n "$(V7_DATASET_RUN)" || { echo "Usage: make v7-dataset-attention RUN=<run_dir>"; exit 1; }
	$(PYTHON) version/v7/tools/export_attention.py "$(V7_DATASET_RUN)" --probe

v7-dataset-viewer:
	@test -n "$(V7_DATASET_RUN)" || { echo "Usage: make v7-dataset-viewer RUN=<run_dir>"; exit 1; }
	$(PYTHON) version/v7/scripts/dataset/build_svg_dataset_visualizer_v7.py \
		--workspace "$(V7_DATASET_RUN)/dataset" \
		--output "$(V7_DATASET_RUN)/dataset_viewer.html"

v7-dataset-all:
	@test -n "$(V7_DATASET_RUN)" || { echo "Usage: make v7-dataset-all RUN=<run_dir>"; exit 1; }
	@echo "── Normalize ──"
	-$(PYTHON) version/v7/scripts/dataset/normalize_svg_assets_v7.py --workspace "$(V7_DATASET_RUN)/dataset" --force 2>&1 || echo "  ⏭ normalize skipped (may not apply to structured-atoms workspaces)"
	@echo "── Classify ──"
	-$(PYTHON) version/v7/scripts/dataset/classify_svg_assets_v7.py --workspace "$(V7_DATASET_RUN)/dataset" --force 2>&1 || echo "  ⏭ classify skipped (may not apply to structured-atoms workspaces)"
	@echo "── Embeddings + Attention + Viewer ──"
	$(PYTHON) version/v7/tools/prepare_run_viewer.py "$(V7_DATASET_RUN)" --force

visualizer-full:
	@$(MAKE) --no-print-directory v7-ir-visualizer-e2e V7_VISUALIZER_E2E_WITH_TRAIN=1

v7-ir-visualizer-e2e-nightly:
	@$(MAKE) --no-print-directory v7-ir-visualizer-e2e V7_VISUALIZER_E2E_WITH_TRAIN=1 V7_VISUALIZER_E2E_SKIP_INFERENCE_PARITY=1

v7-runbook-e2e:
	@$(PYTHON) version/v7/scripts/test_v7_runbook_e2e_v7.py \
		--run-dir "$(V7_RUNBOOK_E2E_RUN)" \
		--mode "$(V7_RUNBOOK_E2E_MODE)" \
		--data "$(V7_RUNBOOK_E2E_DATA)" \
		--json-out "$(V7_RUNBOOK_E2E_JSON)"

v7-ir-visualizer-e2e:
	@set -e; \
	extra_flags=""; \
	if [ "$(V7_VISUALIZER_E2E_FORCE_COMPILE)" = "1" ]; then extra_flags="$$extra_flags --force-compile"; fi; \
	if [ "$(V7_VISUALIZER_E2E_FORCE_CONVERT)" = "1" ]; then extra_flags="$$extra_flags --force-convert"; fi; \
	if [ "$(V7_VISUALIZER_E2E_WITH_TRAIN)" = "1" ]; then extra_flags="$$extra_flags --with-train-runtime"; fi; \
	if [ "$(V7_VISUALIZER_E2E_SKIP_INFERENCE_PARITY)" = "1" ]; then extra_flags="$$extra_flags --skip-inference-parity"; fi; \
	$(PYTHON) version/v7/scripts/test_ir_visualizer_e2e_v7.py \
		--model-input "$(V7_VISUALIZER_E2E_MODEL)" \
		--context-len "$(V7_VISUALIZER_E2E_CONTEXT)" \
		--max-tokens "$(V7_VISUALIZER_E2E_MAX_TOKENS)" \
		--json-out "$(V7_VISUALIZER_E2E_JSON)" \
		$$extra_flags

v7-train-data-pipeline:
	@RUN_DIR="$(if $(RUN),$(RUN),$(V7_PIPELINE_RUN))"; \
	WORK_DIR="$(if $(V7_PIPELINE_WORK_DIR),$(V7_PIPELINE_WORK_DIR),$$RUN_DIR/.ck_pipeline/latest)"; \
	$(PYTHON) version/v7/scripts/train_data_pipeline_v7.py \
		--run "$$RUN_DIR" \
		--init-if-missing \
		--tokenizer "$(V7_PIPELINE_TOKENIZER)" \
		--dataset-repeats "$(V7_PIPELINE_DATASET_REPEATS)" \
		--epochs "$(V7_PIPELINE_EPOCHS)" \
		--seq-len "$(V7_PIPELINE_SEQ_LEN)" \
		--total-tokens "$(V7_PIPELINE_TOTAL_TOKENS)" \
		--grad-accum "$(V7_PIPELINE_GRAD_ACCUM)" \
		--lr "$(V7_PIPELINE_LR)" \
		--work-dir "$$WORK_DIR" \
		--json-out "$(V7_PIPELINE_JSON)" \
		$(if $(filter 1,$(V7_PIPELINE_WITH_TORCH)),--with-torch-ref,) \
		$(if $(filter 0,$(V7_PIPELINE_OPEN_VIS)),--no-open-visualizer,--open-visualizer)

v7-stabilization-nightly:
	@set -e; \
	extra_flags=""; \
	if [ "$(V7_STABILIZATION_RUNTIME_CHECKS)" != "1" ]; then extra_flags="$$extra_flags --no-runtime-checks"; fi; \
	if [ "$(V7_STABILIZATION_BACKEND_XRAY)" != "1" ]; then extra_flags="$$extra_flags --no-backend-xray"; fi; \
	if [ "$(V7_STABILIZATION_FORCE)" = "1" ]; then extra_flags="$$extra_flags --force-regimen"; fi; \
	if [ -n "$(V7_STABILIZATION_RUN_ROOT)" ]; then extra_flags="$$extra_flags --run-root $(V7_STABILIZATION_RUN_ROOT)"; fi; \
	if [ -n "$(V7_STABILIZATION_MAIN_RUN_DIR)" ]; then extra_flags="$$extra_flags --main-run-dir $(V7_STABILIZATION_MAIN_RUN_DIR)"; fi; \
	if [ -n "$(V7_STABILIZATION_FAMILY_TEMPLATES)" ]; then extra_flags="$$extra_flags --family-templates $(V7_STABILIZATION_FAMILY_TEMPLATES)"; fi; \
	$(PYTHON) version/v7/scripts/run_v7_stabilization_nightly_v7.py \
		--dataset "$(V7_STABILIZATION_DATA)" \
		--layers "$(V7_STABILIZATION_LAYERS)" \
		--token-budgets "$(V7_STABILIZATION_TOKEN_BUDGETS)" \
		--seq-len "$(V7_STABILIZATION_SEQ_LEN)" \
		--grad-accum-sweep "$(V7_STABILIZATION_GRAD_ACCUM_SWEEP)" \
		--sweep-epochs "$(V7_STABILIZATION_SWEEP_EPOCHS)" \
		--forward-epochs "$(V7_STABILIZATION_FORWARD_EPOCHS)" \
		--vocab "$(V7_STABILIZATION_VOCAB)" \
		--d-model "$(V7_STABILIZATION_D_MODEL)" \
		--hidden "$(V7_STABILIZATION_HIDDEN)" \
		--lr "$(V7_STABILIZATION_LR)" \
		--seed "$(V7_STABILIZATION_SEED)" \
		--loss-tol "$(V7_STABILIZATION_LOSS_TOL)" \
		--param-tol "$(V7_STABILIZATION_PARAM_TOL)" \
		--ck-loss-backend "$(V7_STABILIZATION_CK_LOSS_BACKEND)" \
		--json-out "$(V7_STABILIZATION_JSON)" \
		--md-out "$(V7_STABILIZATION_MD)" \
		--history-jsonl "$(V7_STABILIZATION_HISTORY)" \
		$$extra_flags

v7-gate-train:
	@$(MAKE) --no-print-directory v7-inference-smoke
	@$(MAKE) --no-print-directory v7-validate-contracts
	@$(MAKE) --no-print-directory v7-train-ir-smoke
	@$(MAKE) --no-print-directory v7-train-memory-audit
	@$(MAKE) --no-print-directory v7-train-compile-smoke
	@$(MAKE) --no-print-directory v7-parity-1tok
	@$(MAKE) --no-print-directory v7-grad-fd
	@$(MAKE) --no-print-directory v7-train-parity-3
	@if [ "$(V7_GATE_WITH_BACKPROP_PLUMBING)" = "1" ]; then \
		echo "v7-gate-train: running backprop plumbing audit"; \
		$(MAKE) --no-print-directory v7-backprop-plumbing; \
	else \
		echo "v7-gate-train: skip backprop plumbing audit (set V7_GATE_WITH_BACKPROP_PLUMBING=1 to enable)"; \
	fi
	@if [ "$(V7_GATE_WITH_BACKPROP_STITCH_RUNTIME)" = "1" ]; then \
		echo "v7-gate-train: running one-step runtime stitch smoke"; \
		$(MAKE) --no-print-directory v7-backprop-stitch-runtime; \
	else \
		echo "v7-gate-train: skip one-step runtime stitch smoke (set V7_GATE_WITH_BACKPROP_STITCH_RUNTIME=1 to enable)"; \
	fi
	@if [ "$(V7_GATE_WITH_LONG_HORIZON_PARITY)" = "1" ]; then \
		echo "v7-gate-train: running long-horizon drift smoke"; \
		$(MAKE) --no-print-directory v7-train-parity-drift-smoke; \
	else \
		echo "v7-gate-train: skip long-horizon drift smoke (set V7_GATE_WITH_LONG_HORIZON_PARITY=1 to enable)"; \
	fi
	@if [ "$(V7_GATE_WITH_KERNEL_PARITY)" = "1" ]; then \
		echo "v7-gate-train: running training-kernel parity suite"; \
		$(MAKE) --no-print-directory v7-kernel-parity-train; \
	else \
		echo "v7-gate-train: skip training-kernel parity suite (set V7_GATE_WITH_KERNEL_PARITY=1 to enable)"; \
	fi
	@if [ "$(V7_GATE_WITH_BPE_TRAIN_PARITY)" = "1" ]; then \
		echo "v7-gate-train: running bpe-train parity gate"; \
		$(MAKE) --no-print-directory test-v7-bpe-train-parity; \
	else \
		echo "v7-gate-train: skip bpe-train parity gate (set V7_GATE_WITH_BPE_TRAIN_PARITY=1 to enable)"; \
	fi
	@if [ "$(V7_GATE_WITH_SVG_OVERFIT)" = "1" ]; then \
		echo "v7-gate-train: running svg-overfit regression gate"; \
		$(MAKE) --no-print-directory test-v7-svg-overfit-regression; \
	else \
		echo "v7-gate-train: skip svg-overfit regression gate (set V7_GATE_WITH_SVG_OVERFIT=1 to enable)"; \
	fi
	@if [ "$(V7_GATE_WITH_REPLAY_ACCUM)" = "1" ]; then \
		echo "v7-gate-train: running runtime replay accum gate"; \
		$(MAKE) --no-print-directory v7-replay-accum; \
	else \
		echo "v7-gate-train: skip runtime replay accum gate (set V7_GATE_WITH_REPLAY_ACCUM=1 to enable)"; \
	fi
	@$(MAKE) --no-print-directory v7-replay

v7-gate:
	@$(MAKE) --no-print-directory v7-validate-contracts
	@$(MAKE) --no-print-directory v7-parity-1tok

v7: v7-gate

v6.6-ir-visualizer:
	@if command -v python3 >/dev/null 2>&1; then \
		echo "Opening IR visualizer..."; \
		python3 -m http.server 8080 --directory version/legacy/v6.6/tools & \
		sleep 2 && xdg-open http://localhost:8080/ir_visualizer.html 2>/dev/null || \
		open http://localhost:8080/ir_visualizer.html 2>/dev/null || \
		echo "Open http://localhost:8080/ir_visualizer.html in your browser"; \
	fi

# IR Visualizer - New v6.6 targets
.PHONY: vis vis-generate vis-list

vis:
	@echo "Opening IR visualizer..."
	@python version/legacy/v6.6/tools/open_ir_visualizer.py

vis-list:
	@echo "Available models in cache:"
	@python version/legacy/v6.6/tools/open_ir_visualizer.py --list

vis-%:
	@echo "Opening IR visualizer for $*..."
	@python version/legacy/v6.6/tools/open_ir_visualizer.py $*

# =============================================================================
# V6.6 Comprehensive Profiling
# =============================================================================

PROFILE_V6_SCRIPT := version/legacy/v6.6/scripts/ck_run_v6_6.py
PERF_ARTIFACTS_V6_SCRIPT := version/legacy/v6.6/scripts/perf_artifacts_v6_6.py
VTUNE_ARTIFACTS_V6_SCRIPT := version/legacy/v6.6/scripts/vtune_artifacts_v6_6.py
MEMORY_SIGNOFF_V6_SCRIPT := version/legacy/v6.6/scripts/memory_signoff_v6_6.py
PERF_GATE_V6_SCRIPT := version/legacy/v6.6/scripts/perf_gate_v6_6.py
RESOLVE_MODEL_DIR_V6_SCRIPT := version/legacy/v6.6/scripts/resolve_model_dir_v6_6.py
PROFILE_V6_SUMMARY_SCRIPT := version/legacy/v6.6/scripts/generate_profile_summary_v6_6.py
PROFILE_V6_PERF_DATA ?= build/ck_v6_perf.data
PROFILE_V6_PERF_FOLDED ?= build/ck_v6_perf.folded
PROFILE_V6_FLAMEGRAPH_SVG ?= build/flamegraph_v6.svg
PROFILE_V6_PERF_STAT_TXT ?= build/ck_v6_perf_stat.txt
PROFILE_V6_DEBUG_CFLAGS ?= -fno-omit-frame-pointer -g
PROFILE_V6_CALLGRAPH ?= dwarf,16384
PROFILE_V6_COMPILER ?= gcc
PROFILE_V6_VTUNE_TEXT ?= build/ck_v6_vtune_hotspots.txt
PROFILE_V6_VTUNE_CSV ?= build/ck_v6_vtune_hotspots.csv

PROFILE_V7_SCRIPT := version/v7/scripts/ck_run_v7.py
PERF_ARTIFACTS_V7_SCRIPT := version/v7/scripts/perf_artifacts_v7.py
VTUNE_ARTIFACTS_V7_SCRIPT := version/v7/scripts/vtune_artifacts_v7.py
ADVISOR_ARTIFACTS_V7_SCRIPT := version/v7/scripts/advisor_artifacts_v7.py
MEMORY_SIGNOFF_V7_SCRIPT := version/v7/scripts/memory_signoff_v7.py
PERF_GATE_V7_SCRIPT := version/v7/scripts/perf_gate_v7.py
PERF_GATE_V8_SCRIPT := version/v8/scripts/perf_gate_v8.py
LIKWID_PROFILE_V8_SCRIPT := version/v8/scripts/likwid_profile_v8.py
RESOLVE_MODEL_DIR_V7_SCRIPT := version/v7/scripts/resolve_model_dir_v7.py
RESOLVE_MODEL_DIR_V8_SCRIPT := version/v8/scripts/resolve_model_dir_v8.py
PROFILE_V7_SUMMARY_SCRIPT := version/v7/scripts/generate_profile_summary_v7.py
PROFILE_V7_PERF_DATA ?= build/ck_v7_perf.data
PROFILE_V7_PERF_FOLDED ?= build/ck_v7_perf.folded
PROFILE_V7_FLAMEGRAPH_SVG ?= build/flamegraph_v7.svg
V7_FLAMEGRAPH_MODE ?= decode
PROFILE_V7_PERF_STAT_TXT ?= build/ck_v7_perf_stat.txt
PROFILE_V7_DEBUG_CFLAGS ?= -fno-omit-frame-pointer -g
PROFILE_V7_CALLGRAPH ?= dwarf,16384
PROFILE_V7_COMPILER ?= gcc
PROFILE_V7_VTUNE_TEXT ?= build/ck_v7_vtune_hotspots.txt
PROFILE_V7_VTUNE_CSV ?= build/ck_v7_vtune_hotspots.csv
PROFILE_V7_VTUNE_MEMORY_TEXT ?= build/ck_v7_vtune_memory_summary.txt
PROFILE_V7_VTUNE_MEMORY_CSV ?= build/ck_v7_vtune_memory_summary.csv
PROFILE_V7_VTUNE_UARCH_TEXT ?= build/ck_v7_vtune_uarch_summary.txt
PROFILE_V7_VTUNE_UARCH_CSV ?= build/ck_v7_vtune_uarch_summary.csv
PROFILE_V7_ADVISOR_TEXT ?= build/ck_v7_advisor_roofline.txt
PROFILE_V7_ADVISOR_CSV ?= build/ck_v7_advisor_roofline.csv
PROFILE_V7_ADVISOR_HTML ?= build/ck_v7_advisor_roofline.html
PROFILE_V7_CACHEGRIND_RUNNER := scripts/run_cachegrind_tree.sh
V8_FLAMEGRAPH_MODE ?= decode
PROFILE_V8_PERF_DATA ?= build/ck_v8_perf.data
PROFILE_V8_PERF_FOLDED ?= build/ck_v8_perf.folded
PROFILE_V8_FLAMEGRAPH_SVG ?= build/flamegraph_v8.svg
PROFILE_V8_PERF_STAT_TXT ?= build/ck_v8_perf_stat.txt
PROFILE_V8_VTUNE_TEXT ?= build/ck_v8_vtune_hotspots.txt
PROFILE_V8_VTUNE_CSV ?= build/ck_v8_vtune_hotspots.csv
PROFILE_V8_VTUNE_MEMORY_TEXT ?= build/ck_v8_vtune_memory_summary.txt
PROFILE_V8_VTUNE_MEMORY_CSV ?= build/ck_v8_vtune_memory_summary.csv
PROFILE_V8_VTUNE_UARCH_TEXT ?= build/ck_v8_vtune_uarch_summary.txt
PROFILE_V8_VTUNE_UARCH_CSV ?= build/ck_v8_vtune_uarch_summary.csv
PROFILE_V8_ADVISOR_TEXT ?= build/ck_v8_advisor_roofline.txt
PROFILE_V8_ADVISOR_CSV ?= build/ck_v8_advisor_roofline.csv
PROFILE_V8_ADVISOR_HTML ?= build/ck_v8_advisor_roofline.html
PROFILE_V8_CACHEGRIND_OUT ?= build/cachegrind_v8.out
PROFILE_V8_CACHEGRIND_ANNOTATE ?= build/cachegrind_v8_annotated.txt
V8_LIKWID_GROUPS ?= auto
V8_LIKWID_MAX_GROUPS ?= 2
V8_LIKWID_CPUS ?= auto
V8_LIKWID_THREADS ?= 1
V8_LIKWID_PLOT ?=
PROFILE_V8_SCRIPT := version/v8/scripts/ck_run_v8.py
PERF_ARTIFACTS_V8_SCRIPT := version/v8/scripts/perf_artifacts_v8.py
VTUNE_ARTIFACTS_V8_SCRIPT := version/v8/scripts/vtune_artifacts_v8.py
ADVISOR_ARTIFACTS_V8_SCRIPT := version/v8/scripts/advisor_artifacts_v8.py
PROFILE_V8_SUMMARY_SCRIPT := version/v8/scripts/generate_profile_summary_v8.py
PROFILE_V8_DEBUG_CFLAGS ?= -fno-omit-frame-pointer -g
PROFILE_V8_CALLGRAPH ?= dwarf,16384
PROFILE_V8_COMPILER ?= gcc
PROFILE_V8_CACHEGRIND_RUNNER := scripts/run_cachegrind_tree.sh
# Resolve the same v8 runtime for every CLI profiler and propagate build errors.
define prepare_profile_cli_v8
model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V8_SCRIPT) --model-input "$(V8_MODEL)" )" || exit $$?; \
if [ "$(V8_FORCE_COMPILE)" = 1 ] || [ ! -s "$$model_dir/libmodel.so" ] || [ ! -s "$$model_dir/weights.bump" ] || ldd "$$model_dir/libmodel.so" 2>/dev/null | grep -q 'libimf.*not found'; then \
    CK_PROFILE=1 CK_V8_COMPILER="$(PROFILE_V8_COMPILER)" CK_V8_EXTRA_CFLAGS="$(PROFILE_V8_DEBUG_CFLAGS)" \
    $(PYTHON) $(PROFILE_V8_SCRIPT) run "$(V8_MODEL)" --generate-only --profile $(V8_FORCE_COMPILE_ARG) \
        --context-len 1024 --prompt "Hello" --max-tokens 1 $(V8_RUN_ARGS) || exit $$?; \
    model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V8_SCRIPT) --model-input "$(V8_MODEL)" )" || exit $$?; \
fi; \
runtime_dir="$$model_dir"; \
$(MAKE) --no-print-directory ck-cli-v8 CFLAGS="$(CFLAGS) $(PROFILE_V8_DEBUG_CFLAGS)" || exit $$?
endef

profile-v6-prepare-runtime:
	@if [ "$(V66_PREP_WITH_PYTHON)" != "1" ]; then \
		echo "SKIP: python prep disabled (V66_PREP_WITH_PYTHON=$(V66_PREP_WITH_PYTHON))"; \
	else \
		prep_model="$(V66_MODEL)"; \
		if [ -d "$$prep_model" ]; then \
			gguf_path="$$(find "$$prep_model" -maxdepth 1 -type f -name '*.gguf' | head -n 1)"; \
			if [ -n "$$gguf_path" ]; then prep_model="$$gguf_path"; fi; \
		fi; \
		echo "Preparing runtime via ck_run_v6_6.py (model=$$prep_model, force_compile=$(V66_FORCE_COMPILE))"; \
		CK_PROFILE=1 \
		CK_V6_COMPILER="$(PROFILE_V6_COMPILER)" \
		CK_V6_EXTRA_CFLAGS="$(PROFILE_V6_DEBUG_CFLAGS)" \
		$(PYTHON) $(PROFILE_V6_SCRIPT) run \
			"$$prep_model" \
			--generate-only \
			--profile \
			$(V66_FORCE_COMPILE_ARG) \
			--context-len 1024 --prompt "Hello" --max-tokens 1 \
			$(V66_RUN_ARGS); \
	fi

profile-v6-decode:
	@if [ "$(V66_PERF_RUNTIME)" = "cli" ]; then \
		model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V6_SCRIPT) --model-input "$(V66_MODEL)" )"; \
		needs_regen=0; regen_reason=""; \
		if [ ! -f "$$model_dir/libmodel.so" ] || [ ! -f "$$model_dir/weights.bump" ]; then \
			needs_regen=1; regen_reason="missing libmodel.so or weights.bump"; \
		elif ldd "$$model_dir/libmodel.so" 2>/dev/null | grep -q "libimf.so => not found"; then \
			needs_regen=1; regen_reason="libimf missing (rebuild with gcc)"; \
		fi; \
		if [ "$$needs_regen" -eq 0 ]; then \
			echo "Using existing compiled runtime in $$model_dir"; \
		else \
			echo "Regenerating runtime in $$model_dir ($$regen_reason)"; \
			regen_model="$(V66_MODEL)"; \
			if [ -d "$$regen_model" ]; then \
				gguf_path="$$(find "$$regen_model" -maxdepth 1 -type f -name '*.gguf' | head -n 1)"; \
				if [ -n "$$gguf_path" ]; then regen_model="$$gguf_path"; fi; \
			fi; \
			CK_PROFILE=1 \
			CK_V6_COMPILER="$(PROFILE_V6_COMPILER)" \
			CK_V6_EXTRA_CFLAGS="$(PROFILE_V6_DEBUG_CFLAGS)" \
				$(PYTHON) $(PROFILE_V6_SCRIPT) run \
					"$$regen_model" \
					--generate-only --profile $(V66_FORCE_COMPILE_ARG) \
					--context-len 1024 --prompt "Hello" --max-tokens 1 \
					$(V66_RUN_ARGS); \
				model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V6_SCRIPT) --model-input "$$regen_model" )"; \
			fi; \
		$(MAKE) --no-print-directory ck-cli-v6.6 CFLAGS="$(CFLAGS) $(PROFILE_V6_DEBUG_CFLAGS)"; \
		CK_PROFILE=1 \
		CK_PROFILE_CSV="$$model_dir/profile_decode.csv" \
		CK_PROFILE_JSON="$$model_dir/profile_decode.json" \
		./build/ck-cli-v6.6 "$$model_dir/libmodel.so" "$$model_dir/weights.bump" \
			--prompt "The quick brown fox" --max-tokens 32 --timing \
			$(V66_CLI_TEMPLATE_ARGS) $(V66_CLI_ARGS); \
		$(PYTHON) $(PROFILE_V6_SUMMARY_SCRIPT) --work-dir "$$model_dir"; \
	else \
		CK_PROFILE=1 \
		CK_V6_COMPILER="$(PROFILE_V6_COMPILER)" \
		$(PYTHON) $(PROFILE_V6_SCRIPT) run \
			"$(V66_MODEL)" \
			--profile $(V66_FORCE_COMPILE_ARG) \
			--prompt "The quick brown fox" --max-tokens 32 \
			$(V66_RUN_ARGS); \
	fi
	@echo "Profile data saved in model cache directory"

profile-v6-prefill:
	@if [ "$(V66_PERF_RUNTIME)" = "cli" ]; then \
		model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V6_SCRIPT) --model-input "$(V66_MODEL)" )"; \
		needs_regen=0; regen_reason=""; \
		if [ ! -f "$$model_dir/libmodel.so" ] || [ ! -f "$$model_dir/weights.bump" ]; then \
			needs_regen=1; regen_reason="missing libmodel.so or weights.bump"; \
		elif ldd "$$model_dir/libmodel.so" 2>/dev/null | grep -q "libimf.so => not found"; then \
			needs_regen=1; regen_reason="libimf missing (rebuild with gcc)"; \
		fi; \
		if [ "$$needs_regen" -eq 0 ]; then \
			echo "Using existing compiled runtime in $$model_dir"; \
		else \
			echo "Regenerating runtime in $$model_dir ($$regen_reason)"; \
			regen_model="$(V66_MODEL)"; \
			if [ -d "$$regen_model" ]; then \
				gguf_path="$$(find "$$regen_model" -maxdepth 1 -type f -name '*.gguf' | head -n 1)"; \
				if [ -n "$$gguf_path" ]; then regen_model="$$gguf_path"; fi; \
			fi; \
			CK_PROFILE=1 \
			CK_V6_COMPILER="$(PROFILE_V6_COMPILER)" \
			CK_V6_EXTRA_CFLAGS="$(PROFILE_V6_DEBUG_CFLAGS)" \
				$(PYTHON) $(PROFILE_V6_SCRIPT) run \
					"$$regen_model" \
					--generate-only --profile $(V66_FORCE_COMPILE_ARG) \
					--context-len 1024 --prompt "Hello" --max-tokens 1 \
					$(V66_RUN_ARGS); \
				model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V6_SCRIPT) --model-input "$$regen_model" )"; \
			fi; \
		$(MAKE) --no-print-directory ck-cli-v6.6 CFLAGS="$(CFLAGS) $(PROFILE_V6_DEBUG_CFLAGS)"; \
		CK_PROFILE=1 \
		CK_PROFILE_CSV="$$model_dir/profile_decode.csv" \
		CK_PROFILE_JSON="$$model_dir/profile_decode.json" \
		./build/ck-cli-v6.6 "$$model_dir/libmodel.so" "$$model_dir/weights.bump" \
			--prompt "Explain the theory of relativity in simple terms" --max-tokens 1 --timing \
			$(V66_CLI_TEMPLATE_ARGS) $(V66_CLI_ARGS); \
		$(PYTHON) $(PROFILE_V6_SUMMARY_SCRIPT) --work-dir "$$model_dir"; \
	else \
		CK_PROFILE=1 \
		CK_V6_COMPILER="$(PROFILE_V6_COMPILER)" \
		$(PYTHON) $(PROFILE_V6_SCRIPT) run \
			"$(V66_MODEL)" \
			--profile $(V66_FORCE_COMPILE_ARG) \
			--prompt "Explain the theory of relativity in simple terms" \
			--max-tokens 1 \
			$(V66_RUN_ARGS); \
	fi
	@echo "Profile data saved in model cache directory"

profile-v6-flamegraph:
	@if ! command -v perf >/dev/null 2>&1; then \
		echo "SKIP: perf not installed"; \
	elif [ ! -x ./FlameGraph/stackcollapse-perf.pl ] || [ ! -x ./FlameGraph/flamegraph.pl ]; then \
		echo "SKIP: FlameGraph tools missing (expected ./FlameGraph/stackcollapse-perf.pl and ./FlameGraph/flamegraph.pl)"; \
	else \
		mkdir -p build; \
		if [ "$(V66_PERF_RUNTIME)" = "cli" ]; then \
			model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V6_SCRIPT) --model-input "$(V66_MODEL)" )"; \
			needs_regen=0; regen_reason=""; \
			if [ ! -f "$$model_dir/libmodel.so" ] || [ ! -f "$$model_dir/weights.bump" ]; then \
				needs_regen=1; regen_reason="missing libmodel.so or weights.bump"; \
			elif ldd "$$model_dir/libmodel.so" 2>/dev/null | grep -q "libimf.so => not found"; then \
				needs_regen=1; regen_reason="libimf missing (rebuild with gcc)"; \
			fi; \
			if [ "$$needs_regen" -eq 0 ]; then \
				echo "Using existing compiled runtime in $$model_dir"; \
			else \
				echo "Regenerating runtime in $$model_dir ($$regen_reason)"; \
				regen_model="$(V66_MODEL)"; \
				if [ -d "$$regen_model" ]; then \
					gguf_path="$$(find "$$regen_model" -maxdepth 1 -type f -name '*.gguf' | head -n 1)"; \
					if [ -n "$$gguf_path" ]; then regen_model="$$gguf_path"; fi; \
				fi; \
				CK_PROFILE=1 \
				CK_V6_COMPILER="$(PROFILE_V6_COMPILER)" \
				CK_V6_EXTRA_CFLAGS="$(PROFILE_V6_DEBUG_CFLAGS)" \
				$(PYTHON) $(PROFILE_V6_SCRIPT) run \
					"$$regen_model" \
					--generate-only --profile $(V66_FORCE_COMPILE_ARG) \
					--context-len 1024 --prompt "Hello" --max-tokens 1 \
					$(V66_RUN_ARGS); \
				model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V6_SCRIPT) --model-input "$$regen_model" )"; \
			fi; \
			$(MAKE) --no-print-directory ck-cli-v6.6 CFLAGS="$(CFLAGS) $(PROFILE_V6_DEBUG_CFLAGS)"; \
			perf record --all-user -F 999 --call-graph $(PROFILE_V6_CALLGRAPH) -o $(PROFILE_V6_PERF_DATA) -- \
				./build/ck-cli-v6.6 "$$model_dir/libmodel.so" "$$model_dir/weights.bump" \
				--prompt "The quick brown fox" --max-tokens 32 --timing \
				$(V66_CLI_TEMPLATE_ARGS) $(V66_CLI_ARGS); \
		else \
			CK_V6_COMPILER="$(PROFILE_V6_COMPILER)" \
			CK_V6_EXTRA_CFLAGS="$(PROFILE_V6_DEBUG_CFLAGS)" \
			perf record --all-user -F 999 --call-graph $(PROFILE_V6_CALLGRAPH) -o $(PROFILE_V6_PERF_DATA) -- \
			$(PYTHON) $(PROFILE_V6_SCRIPT) run \
				"$(V66_MODEL)" \
				$(V66_FORCE_COMPILE_ARG) \
				--prompt "The quick brown fox" --max-tokens 32 \
				$(V66_RUN_ARGS); \
		fi; \
		perf script -i $(PROFILE_V6_PERF_DATA) | \
			./FlameGraph/stackcollapse-perf.pl | \
			tee $(PROFILE_V6_PERF_FOLDED) | \
			./FlameGraph/flamegraph.pl --title="CK v6.6 Decode" > $(PROFILE_V6_FLAMEGRAPH_SVG); \
		$(PYTHON) $(PERF_ARTIFACTS_V6_SCRIPT) \
			--model-input "$(V66_MODEL)" \
			--perf-data $(PROFILE_V6_PERF_DATA) \
			--folded $(PROFILE_V6_PERF_FOLDED) \
			--flamegraph-svg $(PROFILE_V6_FLAMEGRAPH_SVG); \
	fi

profile-v6-perf-stat:
	@if ! command -v perf >/dev/null 2>&1; then \
		echo "SKIP: perf not installed"; \
	else \
		mkdir -p build; \
		if [ "$(V66_PERF_RUNTIME)" = "cli" ]; then \
			model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V6_SCRIPT) --model-input "$(V66_MODEL)" )"; \
			needs_regen=0; regen_reason=""; \
			if [ ! -f "$$model_dir/libmodel.so" ] || [ ! -f "$$model_dir/weights.bump" ]; then \
				needs_regen=1; regen_reason="missing libmodel.so or weights.bump"; \
			elif ldd "$$model_dir/libmodel.so" 2>/dev/null | grep -q "libimf.so => not found"; then \
				needs_regen=1; regen_reason="libimf missing (rebuild with gcc)"; \
			fi; \
			if [ "$$needs_regen" -eq 0 ]; then \
				echo "Using existing compiled runtime in $$model_dir"; \
			else \
				echo "Regenerating runtime in $$model_dir ($$regen_reason)"; \
				regen_model="$(V66_MODEL)"; \
				if [ -d "$$regen_model" ]; then \
					gguf_path="$$(find "$$regen_model" -maxdepth 1 -type f -name '*.gguf' | head -n 1)"; \
					if [ -n "$$gguf_path" ]; then regen_model="$$gguf_path"; fi; \
				fi; \
				CK_PROFILE=1 \
				CK_V6_COMPILER="$(PROFILE_V6_COMPILER)" \
				CK_V6_EXTRA_CFLAGS="$(PROFILE_V6_DEBUG_CFLAGS)" \
				$(PYTHON) $(PROFILE_V6_SCRIPT) run \
					"$$regen_model" \
					--generate-only --profile $(V66_FORCE_COMPILE_ARG) \
					--context-len 1024 --prompt "Hello" --max-tokens 1 \
					$(V66_RUN_ARGS); \
				model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V6_SCRIPT) --model-input "$$regen_model" )"; \
			fi; \
			$(MAKE) --no-print-directory ck-cli-v6.6 CFLAGS="$(CFLAGS) $(PROFILE_V6_DEBUG_CFLAGS)"; \
			perf stat --all-user -e cycles,instructions,cache-references,cache-misses,\
LLC-loads,LLC-load-misses,LLC-stores,LLC-store-misses,\
branches,branch-misses,stalled-cycles-frontend,stalled-cycles-backend \
				./build/ck-cli-v6.6 "$$model_dir/libmodel.so" "$$model_dir/weights.bump" \
				--prompt "The quick brown fox" --max-tokens 32 --timing \
				$(V66_CLI_TEMPLATE_ARGS) $(V66_CLI_ARGS) \
				2> $(PROFILE_V6_PERF_STAT_TXT); \
		else \
			CK_V6_COMPILER="$(PROFILE_V6_COMPILER)" \
			perf stat --all-user -e cycles,instructions,cache-references,cache-misses,\
LLC-loads,LLC-load-misses,LLC-stores,LLC-store-misses,\
branches,branch-misses,stalled-cycles-frontend,stalled-cycles-backend \
			$(PYTHON) $(PROFILE_V6_SCRIPT) run \
				"$(V66_MODEL)" \
				--context-len 1024 --prompt "The quick brown fox" --max-tokens 32 \
				$(V66_RUN_ARGS) \
				2> $(PROFILE_V6_PERF_STAT_TXT); \
		fi; \
		cat $(PROFILE_V6_PERF_STAT_TXT); \
		$(PYTHON) $(PERF_ARTIFACTS_V6_SCRIPT) \
			--model-input "$(V66_MODEL)" \
			--perf-stat $(PROFILE_V6_PERF_STAT_TXT); \
	fi

profile-v6-cachegrind:
	valgrind --tool=cachegrind --cachegrind-out-file=build/cachegrind_v6.out \
	$(PYTHON) $(PROFILE_V6_SCRIPT) run \
		hf://Qwen/Qwen2-0.5B-Instruct-GGUF/qwen2-0_5b-instruct-q4_k_m.gguf \
		--context-len 1024 --prompt "Hello" --max-tokens 4
	cg_annotate build/cachegrind_v6.out > build/cachegrind_v6_annotated.txt

profile-v6-vtune:
	@if [ "$(V66_WITH_VTUNE)" != "1" ]; then \
		echo "SKIP: VTune probe disabled (V66_WITH_VTUNE=$(V66_WITH_VTUNE))"; \
	elif ! command -v vtune >/dev/null 2>&1; then \
		echo "SKIP: vtune not installed"; \
	elif [ -r /proc/sys/kernel/yama/ptrace_scope ] && [ "$$(cat /proc/sys/kernel/yama/ptrace_scope)" -gt 0 ]; then \
		echo "SKIP: vtune blocked by kernel.yama.ptrace_scope=$$(cat /proc/sys/kernel/yama/ptrace_scope)"; \
		echo "      run: sudo sysctl -w kernel.yama.ptrace_scope=0"; \
	else \
		mkdir -p build; \
		vtune_result="build/ck_v6_vtune_$$(date +%Y%m%d_%H%M%S)"; \
		if [ "$(V66_PERF_RUNTIME)" = "cli" ]; then \
			model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V6_SCRIPT) --model-input "$(V66_MODEL)" )"; \
			needs_regen=0; regen_reason=""; \
			if [ ! -f "$$model_dir/libmodel.so" ] || [ ! -f "$$model_dir/weights.bump" ]; then \
				needs_regen=1; regen_reason="missing libmodel.so or weights.bump"; \
			elif ldd "$$model_dir/libmodel.so" 2>/dev/null | grep -q "libimf.so => not found"; then \
				needs_regen=1; regen_reason="libimf missing (rebuild with gcc)"; \
			fi; \
			if [ "$$needs_regen" -eq 0 ]; then \
				echo "Using existing compiled runtime in $$model_dir"; \
			else \
				echo "Regenerating runtime in $$model_dir ($$regen_reason)"; \
				regen_model="$(V66_MODEL)"; \
				if [ -d "$$regen_model" ]; then \
					gguf_path="$$(find "$$regen_model" -maxdepth 1 -type f -name '*.gguf' | head -n 1)"; \
					if [ -n "$$gguf_path" ]; then regen_model="$$gguf_path"; fi; \
				fi; \
				CK_PROFILE=1 \
				CK_V6_COMPILER="$(PROFILE_V6_COMPILER)" \
				CK_V6_EXTRA_CFLAGS="$(PROFILE_V6_DEBUG_CFLAGS)" \
				$(PYTHON) $(PROFILE_V6_SCRIPT) run \
					"$$regen_model" \
					--generate-only --profile $(V66_FORCE_COMPILE_ARG) \
					--context-len 1024 --prompt "Hello" --max-tokens 1 \
					$(V66_RUN_ARGS); \
				model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V6_SCRIPT) --model-input "$$regen_model" )"; \
			fi; \
			$(MAKE) --no-print-directory ck-cli-v6.6 CFLAGS="$(CFLAGS) $(PROFILE_V6_DEBUG_CFLAGS)"; \
			vtune -collect hotspots -result-dir "$$vtune_result" -quiet -- \
				./build/ck-cli-v6.6 "$$model_dir/libmodel.so" "$$model_dir/weights.bump" \
				--prompt "The quick brown fox" --max-tokens 32 --timing \
				$(V66_CLI_TEMPLATE_ARGS) $(V66_CLI_ARGS) || { \
					echo "SKIP: vtune collect failed for CLI runtime"; \
					exit 0; \
				}; \
		else \
			CK_V6_COMPILER="$(PROFILE_V6_COMPILER)" \
			CK_V6_EXTRA_CFLAGS="$(PROFILE_V6_DEBUG_CFLAGS)" \
			vtune -collect hotspots -result-dir "$$vtune_result" -quiet -- \
			$(PYTHON) $(PROFILE_V6_SCRIPT) run \
				"$(V66_MODEL)" \
				$(V66_FORCE_COMPILE_ARG) \
				--prompt "The quick brown fox" --max-tokens 32 \
				$(V66_RUN_ARGS) || { \
					echo "SKIP: vtune collect failed for python runtime"; \
					exit 0; \
				}; \
		fi; \
		vtune -report hotspots -result-dir "$$vtune_result" -format text -report-output $(PROFILE_V6_VTUNE_TEXT) >/dev/null 2>&1 || true; \
		vtune -report hotspots -result-dir "$$vtune_result" -format csv -report-output $(PROFILE_V6_VTUNE_CSV) >/dev/null 2>&1 || true; \
		$(PYTHON) $(VTUNE_ARTIFACTS_V6_SCRIPT) \
			--model-input "$(V66_MODEL)" \
			--result-dir "$$vtune_result" \
			--report-text $(PROFILE_V6_VTUNE_TEXT) \
			--report-csv $(PROFILE_V6_VTUNE_CSV); \
	fi

profile-v6-full:
	$(MAKE) profile-v6-prepare-runtime
	$(MAKE) profile-v6-decode
	$(MAKE) profile-v6-prefill
	$(MAKE) profile-v6-perf-stat
	$(MAKE) profile-v6-flamegraph
	$(MAKE) profile-v6-vtune

# v7 native profiling targets.
profile-v7-prepare-runtime:
	@if [ "$(V7_PREP_WITH_PYTHON)" != "1" ]; then \
		echo "SKIP: python prep disabled (V7_PREP_WITH_PYTHON=$(V7_PREP_WITH_PYTHON))"; \
	else \
		prep_model="$(V7_MODEL)"; \
		# Keep explicit model directory stable; do not remap to *.gguf stem cache dir. \
		echo "Preparing runtime via ck_run_v7.py (model=$$prep_model, force_compile=$(V7_FORCE_COMPILE))"; \
		CK_PROFILE=1 \
		CK_V7_COMPILER="$(PROFILE_V7_COMPILER)" \
		CK_V7_EXTRA_CFLAGS="$(PROFILE_V7_DEBUG_CFLAGS)" \
		$(PYTHON) $(PROFILE_V7_SCRIPT) run \
			"$$prep_model" \
			--generate-only \
			--profile \
			$(V7_FORCE_COMPILE_ARG) \
			--context-len 1024 --prompt "Hello" --max-tokens 1 \
			$(V7_RUN_ARGS); \
	fi

profile-v7-decode:
	@if [ "$(V7_PERF_RUNTIME)" = "cli" ]; then \
		model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V7_SCRIPT) --model-input "$(V7_MODEL)" )"; \
		runtime_dir="$$model_dir"; \
		if [ -f "$$model_dir/.ck_build/libmodel.so" ] && [ -f "$$model_dir/.ck_build/weights.bump" ]; then \
			runtime_dir="$$model_dir/.ck_build"; \
		fi; \
		needs_regen=0; regen_reason=""; \
		if [ "$(V7_FORCE_COMPILE)" = "1" ]; then \
			needs_regen=1; regen_reason="V7_FORCE_COMPILE=1"; \
		fi; \
		if [ ! -f "$$runtime_dir/libmodel.so" ] || [ ! -f "$$runtime_dir/weights.bump" ]; then \
			needs_regen=1; regen_reason="missing libmodel.so or weights.bump"; \
		elif ldd "$$runtime_dir/libmodel.so" 2>/dev/null | grep -q "libimf.so => not found"; then \
			needs_regen=1; regen_reason="libimf missing (rebuild with gcc)"; \
		fi; \
		if [ "$$needs_regen" -eq 0 ]; then \
			echo "Using existing compiled runtime in $$runtime_dir"; \
		else \
			echo "Regenerating runtime in $$model_dir ($$regen_reason)"; \
			regen_model="$(V7_MODEL)"; \
			# Keep explicit model directory stable; do not remap to *.gguf stem cache dir. \
			CK_PROFILE=1 \
			CK_V7_COMPILER="$(PROFILE_V7_COMPILER)" \
			CK_V7_EXTRA_CFLAGS="$(PROFILE_V7_DEBUG_CFLAGS)" \
			$(PYTHON) $(PROFILE_V7_SCRIPT) run \
				"$$regen_model" \
				--generate-only --profile $(V7_FORCE_COMPILE_ARG) \
				--context-len 1024 --prompt "Hello" --max-tokens 1 \
				$(V7_RUN_ARGS); \
			model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V7_SCRIPT) --model-input "$$regen_model" )"; \
			runtime_dir="$$model_dir"; \
			if [ -f "$$model_dir/.ck_build/libmodel.so" ] && [ -f "$$model_dir/.ck_build/weights.bump" ]; then \
				runtime_dir="$$model_dir/.ck_build"; \
			fi; \
		fi; \
		$(MAKE) --no-print-directory ck-cli-v7 CFLAGS="$(CFLAGS) $(PROFILE_V7_DEBUG_CFLAGS)"; \
			decode_log="$$model_dir/profile_decode_run.log"; \
			CK_PROFILE=1 \
			CK_PROFILE_CSV="$$runtime_dir/profile_decode.csv" \
			CK_PROFILE_JSON="$$runtime_dir/profile_decode.json" \
			./build/ck-cli-v7 "$$runtime_dir/libmodel.so" "$$runtime_dir/weights.bump" \
				--prompt "The quick brown fox" --max-tokens 32 --timing --quiet-output \
					$(V7_CLI_TEMPLATE_ARGS) $(V7_CLI_ARGS) > "$$decode_log" 2>&1; \
			cli_rc=$$?; \
			if [ "$$cli_rc" -ne 0 ]; then \
				echo "ERROR: decode profiling run failed (rc=$$cli_rc). Log: $$decode_log"; \
				tail -n 80 "$$decode_log" || true; \
				echo "Hint: if you see libimf.so errors, run: source /opt/intel/oneapi/setvars.sh"; \
				exit "$$cli_rc"; \
			fi; \
			if [ ! -s "$$runtime_dir/profile_decode.csv" ]; then \
				echo "ERROR: missing $$runtime_dir/profile_decode.csv after decode profiling run. Log: $$decode_log"; \
				tail -n 80 "$$decode_log" || true; \
				exit 1; \
			fi; \
			$(PYTHON) $(PROFILE_V7_SUMMARY_SCRIPT) --work-dir "$$model_dir"; \
	else \
		CK_PROFILE=1 \
		CK_V7_COMPILER="$(PROFILE_V7_COMPILER)" \
		$(PYTHON) $(PROFILE_V7_SCRIPT) run \
			"$(V7_MODEL)" \
			--profile $(V7_FORCE_COMPILE_ARG) \
			--prompt "The quick brown fox" --max-tokens 32 \
			$(V7_RUN_ARGS); \
	fi
	@echo "Profile data saved in model cache directory"

profile-v7-prefill:
	@if [ "$(V7_PERF_RUNTIME)" = "cli" ]; then \
		model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V7_SCRIPT) --model-input "$(V7_MODEL)" )"; \
		runtime_dir="$$model_dir"; \
		if [ -f "$$model_dir/.ck_build/libmodel.so" ] && [ -f "$$model_dir/.ck_build/weights.bump" ]; then \
			runtime_dir="$$model_dir/.ck_build"; \
		fi; \
		needs_regen=0; regen_reason=""; \
		if [ "$(V7_FORCE_COMPILE)" = "1" ]; then \
			needs_regen=1; regen_reason="V7_FORCE_COMPILE=1"; \
		fi; \
		if [ ! -f "$$runtime_dir/libmodel.so" ] || [ ! -f "$$runtime_dir/weights.bump" ]; then \
			needs_regen=1; regen_reason="missing libmodel.so or weights.bump"; \
		elif ldd "$$runtime_dir/libmodel.so" 2>/dev/null | grep -q "libimf.so => not found"; then \
			needs_regen=1; regen_reason="libimf missing (rebuild with gcc)"; \
		fi; \
		if [ "$$needs_regen" -eq 0 ]; then \
			echo "Using existing compiled runtime in $$runtime_dir"; \
		else \
			echo "Regenerating runtime in $$model_dir ($$regen_reason)"; \
			regen_model="$(V7_MODEL)"; \
			# Keep explicit model directory stable; do not remap to *.gguf stem cache dir. \
			CK_PROFILE=1 \
			CK_V7_COMPILER="$(PROFILE_V7_COMPILER)" \
			CK_V7_EXTRA_CFLAGS="$(PROFILE_V7_DEBUG_CFLAGS)" \
			$(PYTHON) $(PROFILE_V7_SCRIPT) run \
				"$$regen_model" \
				--generate-only --profile $(V7_FORCE_COMPILE_ARG) \
				--context-len 1024 --prompt "Hello" --max-tokens 1 \
				$(V7_RUN_ARGS); \
			model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V7_SCRIPT) --model-input "$$regen_model" )"; \
			runtime_dir="$$model_dir"; \
			if [ -f "$$model_dir/.ck_build/libmodel.so" ] && [ -f "$$model_dir/.ck_build/weights.bump" ]; then \
				runtime_dir="$$model_dir/.ck_build"; \
			fi; \
		fi; \
		$(MAKE) --no-print-directory ck-cli-v7 CFLAGS="$(CFLAGS) $(PROFILE_V7_DEBUG_CFLAGS)"; \
		CK_PROFILE=1 \
		CK_PROFILE_CSV="$$runtime_dir/profile_decode.csv" \
		CK_PROFILE_JSON="$$runtime_dir/profile_decode.json" \
		./build/ck-cli-v7 "$$runtime_dir/libmodel.so" "$$runtime_dir/weights.bump" \
			--prompt "Explain the theory of relativity in simple terms" --max-tokens 1 --timing --quiet-output \
				$(V7_CLI_TEMPLATE_ARGS) $(V7_CLI_ARGS) > /dev/null 2>&1; \
		$(PYTHON) $(PROFILE_V7_SUMMARY_SCRIPT) --work-dir "$$model_dir"; \
	else \
		CK_PROFILE=1 \
		CK_V7_COMPILER="$(PROFILE_V7_COMPILER)" \
		$(PYTHON) $(PROFILE_V7_SCRIPT) run \
			"$(V7_MODEL)" \
			--profile $(V7_FORCE_COMPILE_ARG) \
			--prompt "Explain the theory of relativity in simple terms" \
			--max-tokens 1 \
			$(V7_RUN_ARGS); \
	fi
	@echo "Profile data saved in model cache directory"

profile-v7-flamegraph:
	@if ! command -v perf >/dev/null 2>&1; then \
		echo "SKIP: perf not installed"; \
	elif [ ! -x ./FlameGraph/stackcollapse-perf.pl ] || [ ! -x ./FlameGraph/flamegraph.pl ]; then \
		echo "SKIP: FlameGraph tools missing (expected ./FlameGraph/stackcollapse-perf.pl and ./FlameGraph/flamegraph.pl)"; \
	else \
		mkdir -p build; \
		fg_mode="$(V7_FLAMEGRAPH_MODE)"; \
		if [ "$$fg_mode" != "prefill" ]; then fg_mode="decode"; fi; \
		if [ "$$fg_mode" = "prefill" ]; then \
			fg_prompt="Explain the theory of relativity in simple terms"; \
			fg_max_tokens=1; \
			fg_title="CK v7 Prefill"; \
			fg_perf_data="build/ck_v7_perf_prefill.data"; \
			fg_perf_folded="build/ck_v7_perf_prefill.folded"; \
			fg_svg="build/flamegraph_v7_prefill.svg"; \
		else \
			fg_prompt="The quick brown fox"; \
			fg_max_tokens=32; \
			fg_title="CK v7 Decode"; \
			fg_perf_data="$(PROFILE_V7_PERF_DATA)"; \
			fg_perf_folded="$(PROFILE_V7_PERF_FOLDED)"; \
			fg_svg="$(PROFILE_V7_FLAMEGRAPH_SVG)"; \
		fi; \
		echo "profile-v7-flamegraph mode=$$fg_mode output=$$fg_svg"; \
		if [ "$(V7_PERF_RUNTIME)" = "cli" ]; then \
			model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V7_SCRIPT) --model-input "$(V7_MODEL)" )"; \
		runtime_dir="$$model_dir"; \
		if [ -f "$$model_dir/.ck_build/libmodel.so" ] && [ -f "$$model_dir/.ck_build/weights.bump" ]; then \
			runtime_dir="$$model_dir/.ck_build"; \
		fi; \
				needs_regen=0; regen_reason=""; \
				if [ "$(V7_FORCE_COMPILE)" = "1" ]; then \
					needs_regen=1; regen_reason="V7_FORCE_COMPILE=1"; \
				fi; \
				if [ ! -f "$$runtime_dir/libmodel.so" ] || [ ! -f "$$runtime_dir/weights.bump" ]; then \
					needs_regen=1; regen_reason="missing libmodel.so or weights.bump"; \
				elif ldd "$$runtime_dir/libmodel.so" 2>/dev/null | grep -q "libimf.so => not found"; then \
					needs_regen=1; regen_reason="libimf missing (rebuild with gcc)"; \
				fi; \
			if [ "$$needs_regen" -eq 0 ]; then \
				echo "Using existing compiled runtime in $$runtime_dir"; \
			else \
				echo "Regenerating runtime in $$model_dir ($$regen_reason)"; \
				regen_model="$(V7_MODEL)"; \
				# Keep explicit model directory stable; do not remap to *.gguf stem cache dir. \
				CK_PROFILE=1 \
				CK_V7_COMPILER="$(PROFILE_V7_COMPILER)" \
				CK_V7_EXTRA_CFLAGS="$(PROFILE_V7_DEBUG_CFLAGS)" \
				$(PYTHON) $(PROFILE_V7_SCRIPT) run \
					"$$regen_model" \
					--generate-only --profile $(V7_FORCE_COMPILE_ARG) \
					--context-len 1024 --prompt "Hello" --max-tokens 1 \
					$(V7_RUN_ARGS); \
				model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V7_SCRIPT) --model-input "$$regen_model" )"; \
			runtime_dir="$$model_dir"; \
			if [ -f "$$model_dir/.ck_build/libmodel.so" ] && [ -f "$$model_dir/.ck_build/weights.bump" ]; then \
				runtime_dir="$$model_dir/.ck_build"; \
			fi; \
			fi; \
			$(MAKE) --no-print-directory ck-cli-v7 CFLAGS="$(CFLAGS) $(PROFILE_V7_DEBUG_CFLAGS)"; \
			perf record --all-user -F 999 --call-graph $(PROFILE_V7_CALLGRAPH) -o "$$fg_perf_data" -- \
				./build/ck-cli-v7 "$$runtime_dir/libmodel.so" "$$runtime_dir/weights.bump" \
				--prompt "$$fg_prompt" --max-tokens "$$fg_max_tokens" --timing --quiet-output \
				$(V7_CLI_TEMPLATE_ARGS) $(V7_CLI_ARGS) > /dev/null; \
		else \
			CK_V7_COMPILER="$(PROFILE_V7_COMPILER)" \
			CK_V7_EXTRA_CFLAGS="$(PROFILE_V7_DEBUG_CFLAGS)" \
			perf record --all-user -F 999 --call-graph $(PROFILE_V7_CALLGRAPH) -o "$$fg_perf_data" -- \
			$(PYTHON) $(PROFILE_V7_SCRIPT) run \
				"$(V7_MODEL)" \
				$(V7_FORCE_COMPILE_ARG) \
				--prompt "$$fg_prompt" --max-tokens "$$fg_max_tokens" \
				$(V7_RUN_ARGS); \
		fi; \
		perf script -i "$$fg_perf_data" | \
			./FlameGraph/stackcollapse-perf.pl | \
			tee "$$fg_perf_folded" | \
			./FlameGraph/flamegraph.pl --title="$$fg_title" > "$$fg_svg"; \
		$(PYTHON) $(PERF_ARTIFACTS_V7_SCRIPT) \
			--model-input "$(V7_MODEL)" \
			--perf-data "$$fg_perf_data" \
			--folded "$$fg_perf_folded" \
			--flamegraph-svg "$$fg_svg" \
			--mode "$$fg_mode"; \
	fi

profile-v7-flamegraph-decode:
	@$(MAKE) --no-print-directory profile-v7-flamegraph V7_FLAMEGRAPH_MODE=decode

profile-v7-flamegraph-prefill:
	@$(MAKE) --no-print-directory profile-v7-flamegraph V7_FLAMEGRAPH_MODE=prefill

.PHONY: profile-v7-flamegraph profile-v7-flamegraph-decode profile-v7-flamegraph-prefill

profile-v7-perf-stat:
	@if ! command -v perf >/dev/null 2>&1; then \
		echo "SKIP: perf not installed"; \
	else \
		mkdir -p build; \
		perf_events="cycles,instructions,cache-references,cache-misses,LLC-loads,LLC-load-misses,LLC-stores,LLC-store-misses,branches,branch-misses,stalled-cycles-frontend,stalled-cycles-backend,dTLB-loads,dTLB-load-misses,dTLB-stores,dTLB-store-misses,iTLB-load-misses,minor-faults,major-faults"; \
		if perf list 2>/dev/null | grep -q "dtlb_load_misses.walk_completed"; then \
			perf_events="$$perf_events,cpu_core/dtlb_load_misses.walk_completed/,cpu_core/dtlb_store_misses.walk_completed/,cpu_core/itlb_misses.walk_completed/,cpu_core/dtlb_load_misses.stlb_hit/,cpu_core/itlb_misses.stlb_hit/"; \
		fi; \
		if [ "$(V7_PERF_RUNTIME)" = "cli" ]; then \
			model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V7_SCRIPT) --model-input "$(V7_MODEL)" )"; \
		runtime_dir="$$model_dir"; \
		if [ -f "$$model_dir/.ck_build/libmodel.so" ] && [ -f "$$model_dir/.ck_build/weights.bump" ]; then \
			runtime_dir="$$model_dir/.ck_build"; \
		fi; \
				needs_regen=0; regen_reason=""; \
				if [ "$(V7_FORCE_COMPILE)" = "1" ]; then \
					needs_regen=1; regen_reason="V7_FORCE_COMPILE=1"; \
				fi; \
				if [ ! -f "$$runtime_dir/libmodel.so" ] || [ ! -f "$$runtime_dir/weights.bump" ]; then \
					needs_regen=1; regen_reason="missing libmodel.so or weights.bump"; \
				elif ldd "$$runtime_dir/libmodel.so" 2>/dev/null | grep -q "libimf.so => not found"; then \
					needs_regen=1; regen_reason="libimf missing (rebuild with gcc)"; \
				fi; \
			if [ "$$needs_regen" -eq 0 ]; then \
				echo "Using existing compiled runtime in $$runtime_dir"; \
			else \
				echo "Regenerating runtime in $$model_dir ($$regen_reason)"; \
				regen_model="$(V7_MODEL)"; \
				# Keep explicit model directory stable; do not remap to *.gguf stem cache dir. \
				CK_PROFILE=1 \
				CK_V7_COMPILER="$(PROFILE_V7_COMPILER)" \
				CK_V7_EXTRA_CFLAGS="$(PROFILE_V7_DEBUG_CFLAGS)" \
				$(PYTHON) $(PROFILE_V7_SCRIPT) run \
					"$$regen_model" \
					--generate-only --profile $(V7_FORCE_COMPILE_ARG) \
					--context-len 1024 --prompt "Hello" --max-tokens 1 \
					$(V7_RUN_ARGS); \
				model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V7_SCRIPT) --model-input "$$regen_model" )"; \
			runtime_dir="$$model_dir"; \
			if [ -f "$$model_dir/.ck_build/libmodel.so" ] && [ -f "$$model_dir/.ck_build/weights.bump" ]; then \
				runtime_dir="$$model_dir/.ck_build"; \
			fi; \
			fi; \
			$(MAKE) --no-print-directory ck-cli-v7 CFLAGS="$(CFLAGS) $(PROFILE_V7_DEBUG_CFLAGS)"; \
			perf stat --all-user -e "$$perf_events" \
				./build/ck-cli-v7 "$$runtime_dir/libmodel.so" "$$runtime_dir/weights.bump" \
				--prompt "The quick brown fox" --max-tokens 32 --timing --quiet-output \
				$(V7_CLI_TEMPLATE_ARGS) $(V7_CLI_ARGS) > /dev/null \
				2> $(PROFILE_V7_PERF_STAT_TXT); \
		else \
			CK_V7_COMPILER="$(PROFILE_V7_COMPILER)" \
			perf stat --all-user -e "$$perf_events" \
			$(PYTHON) $(PROFILE_V7_SCRIPT) run \
				"$(V7_MODEL)" \
				--context-len 1024 --prompt "The quick brown fox" --max-tokens 32 \
				$(V7_RUN_ARGS) \
				2> $(PROFILE_V7_PERF_STAT_TXT); \
		fi; \
		cat $(PROFILE_V7_PERF_STAT_TXT); \
		$(PYTHON) $(PERF_ARTIFACTS_V7_SCRIPT) \
			--model-input "$(V7_MODEL)" \
			--perf-stat $(PROFILE_V7_PERF_STAT_TXT); \
	fi

profile-v7-cachegrind:
	$(PROFILE_V7_CACHEGRIND_RUNNER) \
		build/cachegrind_v7.out build/cachegrind_v7_annotated.txt -- \
		$(PYTHON) $(PROFILE_V7_SCRIPT) run \
		"$(V7_MODEL)" \
		--context-len 1024 --prompt "Hello" --max-tokens 4 $(V7_RUN_ARGS)


profile-v7-vtune:
	@if [ "$(V7_WITH_VTUNE)" != "1" ]; then \
		echo "SKIP: VTune probe disabled (V7_WITH_VTUNE=$(V7_WITH_VTUNE))"; \
	elif ! command -v vtune >/dev/null 2>&1; then \
		echo "SKIP: vtune not installed"; \
	elif [ -r /proc/sys/kernel/yama/ptrace_scope ] && [ "$$(cat /proc/sys/kernel/yama/ptrace_scope)" -gt 0 ]; then \
		echo "SKIP: vtune blocked by kernel.yama.ptrace_scope=$$(cat /proc/sys/kernel/yama/ptrace_scope)"; \
		echo "      run: sudo sysctl -w kernel.yama.ptrace_scope=0"; \
	else \
		mkdir -p build; \
		vtune_hot_result="build/ck_v7_vtune_hotspots_$$(date +%Y%m%d_%H%M%S)"; \
		vtune_mem_result=""; \
		vtune_uarch_result=""; \
		if [ "$(V7_PERF_RUNTIME)" = "cli" ]; then \
			model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V7_SCRIPT) --model-input "$(V7_MODEL)" )"; \
		runtime_dir="$$model_dir"; \
		if [ -f "$$model_dir/.ck_build/libmodel.so" ] && [ -f "$$model_dir/.ck_build/weights.bump" ]; then \
			runtime_dir="$$model_dir/.ck_build"; \
		fi; \
				needs_regen=0; regen_reason=""; \
				if [ "$(V7_FORCE_COMPILE)" = "1" ]; then \
					needs_regen=1; regen_reason="V7_FORCE_COMPILE=1"; \
				fi; \
				if [ ! -f "$$runtime_dir/libmodel.so" ] || [ ! -f "$$runtime_dir/weights.bump" ]; then \
					needs_regen=1; regen_reason="missing libmodel.so or weights.bump"; \
				elif ldd "$$runtime_dir/libmodel.so" 2>/dev/null | grep -q "libimf.so => not found"; then \
					needs_regen=1; regen_reason="libimf missing (rebuild with gcc)"; \
				fi; \
			if [ "$$needs_regen" -eq 0 ]; then \
				echo "Using existing compiled runtime in $$runtime_dir"; \
			else \
				echo "Regenerating runtime in $$model_dir ($$regen_reason)"; \
				regen_model="$(V7_MODEL)"; \
				# Keep explicit model directory stable; do not remap to *.gguf stem cache dir. \
				CK_PROFILE=1 \
				CK_V7_COMPILER="$(PROFILE_V7_COMPILER)" \
				CK_V7_EXTRA_CFLAGS="$(PROFILE_V7_DEBUG_CFLAGS)" \
				$(PYTHON) $(PROFILE_V7_SCRIPT) run \
					"$$regen_model" \
					--generate-only --profile $(V7_FORCE_COMPILE_ARG) \
					--context-len 1024 --prompt "Hello" --max-tokens 1 \
					$(V7_RUN_ARGS); \
				model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V7_SCRIPT) --model-input "$$regen_model" )"; \
			runtime_dir="$$model_dir"; \
			if [ -f "$$model_dir/.ck_build/libmodel.so" ] && [ -f "$$model_dir/.ck_build/weights.bump" ]; then \
				runtime_dir="$$model_dir/.ck_build"; \
			fi; \
			fi; \
			$(MAKE) --no-print-directory ck-cli-v7 CFLAGS="$(CFLAGS) $(PROFILE_V7_DEBUG_CFLAGS)"; \
			vtune -collect hotspots -result-dir "$$vtune_hot_result" -quiet -- \
				./build/ck-cli-v7 "$$runtime_dir/libmodel.so" "$$runtime_dir/weights.bump" \
				--prompt "The quick brown fox" --max-tokens 32 --timing --quiet-output \
				$(V7_CLI_TEMPLATE_ARGS) $(V7_CLI_ARGS) > /dev/null || { \
					echo "SKIP: vtune collect failed for CLI runtime"; \
					exit 0; \
				}; \
			if [ "$(V7_VTUNE_DEEP)" = "1" ]; then \
				vtune_mem_result="build/ck_v7_vtune_memory_$$(date +%Y%m%d_%H%M%S)"; \
				vtune -collect memory-access -result-dir "$$vtune_mem_result" -quiet -- \
					./build/ck-cli-v7 "$$runtime_dir/libmodel.so" "$$runtime_dir/weights.bump" \
					--prompt "The quick brown fox" --max-tokens 32 --timing --quiet-output \
				$(V7_CLI_TEMPLATE_ARGS) $(V7_CLI_ARGS) > /dev/null || { \
						echo "WARN: vtune memory-access collect failed"; \
						vtune_mem_result=""; \
					}; \
				vtune_uarch_result="build/ck_v7_vtune_uarch_$$(date +%Y%m%d_%H%M%S)"; \
				vtune -collect uarch-exploration -result-dir "$$vtune_uarch_result" -quiet -- \
					./build/ck-cli-v7 "$$runtime_dir/libmodel.so" "$$runtime_dir/weights.bump" \
					--prompt "The quick brown fox" --max-tokens 32 --timing --quiet-output \
				$(V7_CLI_TEMPLATE_ARGS) $(V7_CLI_ARGS) > /dev/null || { \
						echo "WARN: vtune uarch-exploration collect failed"; \
						vtune_uarch_result=""; \
					}; \
			fi; \
		else \
			CK_V7_COMPILER="$(PROFILE_V7_COMPILER)" \
			CK_V7_EXTRA_CFLAGS="$(PROFILE_V7_DEBUG_CFLAGS)" \
			vtune -collect hotspots -result-dir "$$vtune_hot_result" -quiet -- \
			$(PYTHON) $(PROFILE_V7_SCRIPT) run \
				"$(V7_MODEL)" \
				$(V7_FORCE_COMPILE_ARG) \
				--prompt "The quick brown fox" --max-tokens 32 \
				$(V7_RUN_ARGS) || { \
					echo "SKIP: vtune collect failed for python runtime"; \
					exit 0; \
				}; \
			if [ "$(V7_VTUNE_DEEP)" = "1" ]; then \
				vtune_mem_result="build/ck_v7_vtune_memory_$$(date +%Y%m%d_%H%M%S)"; \
				vtune -collect memory-access -result-dir "$$vtune_mem_result" -quiet -- \
					$(PYTHON) $(PROFILE_V7_SCRIPT) run \
					"$(V7_MODEL)" \
					$(V7_FORCE_COMPILE_ARG) \
					--prompt "The quick brown fox" --max-tokens 32 \
					$(V7_RUN_ARGS) || { \
						echo "WARN: vtune memory-access collect failed"; \
						vtune_mem_result=""; \
					}; \
				vtune_uarch_result="build/ck_v7_vtune_uarch_$$(date +%Y%m%d_%H%M%S)"; \
				vtune -collect uarch-exploration -result-dir "$$vtune_uarch_result" -quiet -- \
					$(PYTHON) $(PROFILE_V7_SCRIPT) run \
					"$(V7_MODEL)" \
					$(V7_FORCE_COMPILE_ARG) \
					--prompt "The quick brown fox" --max-tokens 32 \
					$(V7_RUN_ARGS) || { \
						echo "WARN: vtune uarch-exploration collect failed"; \
						vtune_uarch_result=""; \
					}; \
			fi; \
		fi; \
		vtune -report hotspots -result-dir "$$vtune_hot_result" -format text -report-output $(PROFILE_V7_VTUNE_TEXT) >/dev/null 2>&1 || true; \
		vtune -report hotspots -result-dir "$$vtune_hot_result" -format csv -report-output $(PROFILE_V7_VTUNE_CSV) >/dev/null 2>&1 || true; \
		extra_args=""; \
		if [ -n "$$vtune_mem_result" ]; then \
			vtune -report summary -result-dir "$$vtune_mem_result" -format text -report-output $(PROFILE_V7_VTUNE_MEMORY_TEXT) >/dev/null 2>&1 || true; \
			vtune -report summary -result-dir "$$vtune_mem_result" -format csv -report-output $(PROFILE_V7_VTUNE_MEMORY_CSV) >/dev/null 2>&1 || true; \
			extra_args="$$extra_args --analysis-name memory-access --analysis-result-dir $$vtune_mem_result --analysis-report-text $(PROFILE_V7_VTUNE_MEMORY_TEXT) --analysis-report-csv $(PROFILE_V7_VTUNE_MEMORY_CSV)"; \
		fi; \
		if [ -n "$$vtune_uarch_result" ]; then \
			vtune -report summary -result-dir "$$vtune_uarch_result" -format text -report-output $(PROFILE_V7_VTUNE_UARCH_TEXT) >/dev/null 2>&1 || true; \
			vtune -report summary -result-dir "$$vtune_uarch_result" -format csv -report-output $(PROFILE_V7_VTUNE_UARCH_CSV) >/dev/null 2>&1 || true; \
			extra_args="$$extra_args --analysis-name uarch-exploration --analysis-result-dir $$vtune_uarch_result --analysis-report-text $(PROFILE_V7_VTUNE_UARCH_TEXT) --analysis-report-csv $(PROFILE_V7_VTUNE_UARCH_CSV)"; \
		fi; \
		$(PYTHON) $(VTUNE_ARTIFACTS_V7_SCRIPT) \
			--model-input "$(V7_MODEL)" \
			--result-dir "$$vtune_hot_result" \
			--report-text $(PROFILE_V7_VTUNE_TEXT) \
			--report-csv $(PROFILE_V7_VTUNE_CSV) \
			$$extra_args; \
	fi

profile-v7-advisor:
	@if [ "$(V7_WITH_ADVISOR)" != "1" ]; then \
		echo "SKIP: Advisor probe disabled (V7_WITH_ADVISOR=$(V7_WITH_ADVISOR))"; \
	elif ! command -v advisor >/dev/null 2>&1; then \
		echo "SKIP: advisor not installed"; \
	else \
		mkdir -p build; \
		advisor_result="build/ck_v7_advisor_$$(date +%Y%m%d_%H%M%S)"; \
		if [ "$(V7_PERF_RUNTIME)" = "cli" ]; then \
			model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V7_SCRIPT) --model-input "$(V7_MODEL)" )"; \
			runtime_dir="$$model_dir"; \
			if [ -f "$$model_dir/.ck_build/libmodel.so" ] && [ -f "$$model_dir/.ck_build/weights.bump" ]; then \
				runtime_dir="$$model_dir/.ck_build"; \
			fi; \
				needs_regen=0; regen_reason=""; \
				if [ "$(V7_FORCE_COMPILE)" = "1" ]; then \
					needs_regen=1; regen_reason="V7_FORCE_COMPILE=1"; \
				fi; \
				if [ ! -f "$$runtime_dir/libmodel.so" ] || [ ! -f "$$runtime_dir/weights.bump" ]; then \
					needs_regen=1; regen_reason="missing libmodel.so or weights.bump"; \
				elif ldd "$$runtime_dir/libmodel.so" 2>/dev/null | grep -q "libimf.so => not found"; then \
					needs_regen=1; regen_reason="libimf missing (rebuild with gcc)"; \
				fi; \
			if [ "$$needs_regen" -eq 0 ]; then \
				echo "Using existing compiled runtime in $$runtime_dir"; \
			else \
				echo "Regenerating runtime in $$model_dir ($$regen_reason)"; \
				regen_model="$(V7_MODEL)"; \
				# Keep explicit model directory stable; do not remap to *.gguf stem cache dir. \
				CK_PROFILE=1 \
				CK_V7_COMPILER="$(PROFILE_V7_COMPILER)" \
				CK_V7_EXTRA_CFLAGS="$(PROFILE_V7_DEBUG_CFLAGS)" \
				$(PYTHON) $(PROFILE_V7_SCRIPT) run \
					"$$regen_model" \
					--generate-only --profile $(V7_FORCE_COMPILE_ARG) \
					--context-len 1024 --prompt "Hello" --max-tokens 1 \
					$(V7_RUN_ARGS); \
				model_dir="$$( $(PYTHON) $(RESOLVE_MODEL_DIR_V7_SCRIPT) --model-input "$$regen_model" )"; \
				runtime_dir="$$model_dir"; \
				if [ -f "$$model_dir/.ck_build/libmodel.so" ] && [ -f "$$model_dir/.ck_build/weights.bump" ]; then \
					runtime_dir="$$model_dir/.ck_build"; \
				fi; \
			fi; \
			$(MAKE) --no-print-directory ck-cli-v7 CFLAGS="$(CFLAGS) $(PROFILE_V7_DEBUG_CFLAGS)"; \
			advisor --collect=roofline --project-dir "$$advisor_result" -- \
				./build/ck-cli-v7 "$$runtime_dir/libmodel.so" "$$runtime_dir/weights.bump" \
				--prompt "The quick brown fox" --max-tokens 32 --timing --quiet-output \
				$(V7_CLI_TEMPLATE_ARGS) $(V7_CLI_ARGS) || { \
					echo "SKIP: advisor collect failed for CLI runtime"; \
					exit 0; \
				}; \
		else \
			CK_V7_COMPILER="$(PROFILE_V7_COMPILER)" \
			CK_V7_EXTRA_CFLAGS="$(PROFILE_V7_DEBUG_CFLAGS)" \
			advisor --collect=roofline --project-dir "$$advisor_result" -- \
			$(PYTHON) $(PROFILE_V7_SCRIPT) run \
				"$(V7_MODEL)" \
				$(V7_FORCE_COMPILE_ARG) \
				--prompt "The quick brown fox" --max-tokens 32 \
				$(V7_RUN_ARGS) || { \
					echo "SKIP: advisor collect failed for python runtime"; \
					exit 0; \
				}; \
		fi; \
		advisor --report=roofline --project-dir "$$advisor_result" --format=text --report-output $(PROFILE_V7_ADVISOR_TEXT) >/dev/null 2>&1 || true; \
		advisor --report=roofline --project-dir "$$advisor_result" --format=csv --report-output $(PROFILE_V7_ADVISOR_CSV) >/dev/null 2>&1 || true; \
		advisor --report=roofline --project-dir "$$advisor_result" --format=html --report-output $(PROFILE_V7_ADVISOR_HTML) >/dev/null 2>&1 || true; \
		advisor_args=""; \
		if [ -f "$(PROFILE_V7_ADVISOR_TEXT)" ]; then advisor_args="$$advisor_args --report-text $(PROFILE_V7_ADVISOR_TEXT)"; fi; \
		if [ -f "$(PROFILE_V7_ADVISOR_CSV)" ]; then advisor_args="$$advisor_args --report-csv $(PROFILE_V7_ADVISOR_CSV)"; fi; \
		if [ -f "$(PROFILE_V7_ADVISOR_HTML)" ]; then advisor_args="$$advisor_args --report-html $(PROFILE_V7_ADVISOR_HTML)"; fi; \
		$(PYTHON) $(ADVISOR_ARTIFACTS_V7_SCRIPT) \
			--model-input "$(V7_MODEL)" \
			--project-dir "$$advisor_result" \
			$$advisor_args; \
	fi

profile-v7-full:
	@$(MAKE) --no-print-directory profile-v7-prepare-runtime
	@$(MAKE) --no-print-directory profile-v7-decode
	@$(MAKE) --no-print-directory profile-v7-prefill
	@$(MAKE) --no-print-directory profile-v7-perf-stat
	@$(MAKE) --no-print-directory profile-v7-flamegraph-decode
	@$(MAKE) --no-print-directory profile-v7-flamegraph-prefill
	@$(MAKE) --no-print-directory profile-v7-vtune
	@$(MAKE) --no-print-directory profile-v7-advisor
	@echo "=== Open visualizer: version/v7/tools/ir_visualizer.html ==="
	@echo "=== Load folder from model cache to see Profile tab ==="

.PHONY: profile-v8-prepare-runtime profile-v8-decode profile-v8-prefill profile-v8-flamegraph \
	profile-v8-flamegraph-decode profile-v8-flamegraph-prefill profile-v8-perf-stat profile-v8-cachegrind \
	profile-v8-vtune profile-v8-advisor profile-v8-likwid profile-v8-full v8-perf-gate v8-perf-gate-evaluate

profile-v8-prepare-runtime:
	@if [ "$(V8_PREP_WITH_PYTHON)" != "1" ]; then \
		echo "SKIP: python prep disabled (V8_PREP_WITH_PYTHON=$(V8_PREP_WITH_PYTHON))"; \
	else \
		prep_model="$(V8_MODEL)"; \
		# Keep explicit model directory stable; do not remap to *.gguf stem cache dir. \
		echo "Preparing runtime via ck_run_v8.py (model=$$prep_model, force_compile=$(V8_FORCE_COMPILE))"; \
		CK_PROFILE=1 \
		CK_V8_COMPILER="$(PROFILE_V8_COMPILER)" \
		CK_V8_EXTRA_CFLAGS="$(PROFILE_V8_DEBUG_CFLAGS)" \
		$(PYTHON) $(PROFILE_V8_SCRIPT) run \
			"$$prep_model" \
			--generate-only \
			--profile \
			$(V8_FORCE_COMPILE_ARG) \
			--context-len 1024 --prompt "Hello" --max-tokens 1 \
			$(V8_RUN_ARGS); \
	fi

profile-v8-decode profile-v8-prefill:
	@set -e; mode="$(@:profile-v8-%=%)"; \
	if [ "$$mode" = decode ]; then \
		prompt="The quick brown fox"; tokens=32; \
	else \
		prompt="Explain the theory of relativity in simple terms"; tokens=1; \
	fi; \
	if [ "$(V8_PERF_RUNTIME)" = cli ]; then \
		$(prepare_profile_cli_v8); \
		log="$$runtime_dir/profile_$${mode}_run.log"; \
		capture=$$(mktemp -d "$$runtime_dir/.profile-XXXXXX"); \
		trap 'rm -rf "$$capture"' EXIT; \
		CK_PROFILE=1 CK_PROFILE_CSV="$$capture/run.csv" CK_PROFILE_JSON="$$capture/run.json" \
			./build/ck-cli-v8 "$$runtime_dir/libmodel.so" "$$runtime_dir/weights.bump" \
			--prompt "$$prompt" --max-tokens "$$tokens" --timing --quiet-output \
			$(V8_CLI_TEMPLATE_ARGS) $(V8_CLI_ARGS) > "$$log" 2>&1 || { tail -80 "$$log"; exit 1; }; \
		if [ ! -s "$$capture/run.csv" ] || [ ! -s "$$capture/run.json" ]; then \
			echo "Missing profile capture. Rebuild with V8_FORCE_COMPILE=1. See $$log"; exit 1; \
		fi; \
		$(PYTHON) $(PROFILE_V8_SUMMARY_SCRIPT) --work-dir "$$runtime_dir" --csv "$$capture/run.csv" --out "$$capture/summary.json"; \
		mv "$$capture/run.csv" "$$runtime_dir/profile_$$mode.csv"; \
		mv "$$capture/run.json" "$$runtime_dir/profile_$$mode.json"; \
		mv "$$capture/summary.json" "$$runtime_dir/profile_summary.json"; \
	else \
		CK_PROFILE=1 CK_V8_COMPILER="$(PROFILE_V8_COMPILER)" \
			$(PYTHON) $(PROFILE_V8_SCRIPT) run "$(V8_MODEL)" --profile $(V8_FORCE_COMPILE_ARG) \
			--prompt "$$prompt" --max-tokens "$$tokens" $(V8_RUN_ARGS); \
	fi

profile-v8-flamegraph:
	@if ! command -v perf >/dev/null 2>&1; then \
		echo "SKIP: perf not installed"; \
	elif [ ! -x ./FlameGraph/stackcollapse-perf.pl ] || [ ! -x ./FlameGraph/flamegraph.pl ]; then \
		echo "SKIP: FlameGraph tools missing (expected ./FlameGraph/stackcollapse-perf.pl and ./FlameGraph/flamegraph.pl)"; \
	else \
		mkdir -p build; \
		fg_mode="$(V8_FLAMEGRAPH_MODE)"; \
		if [ "$$fg_mode" != "prefill" ]; then fg_mode="decode"; fi; \
		if [ "$$fg_mode" = "prefill" ]; then \
			fg_prompt="Explain the theory of relativity in simple terms"; \
			fg_max_tokens=1; \
			fg_title="CK v8 Prefill"; \
			fg_perf_data="build/ck_v8_perf_prefill.data"; \
			fg_perf_folded="build/ck_v8_perf_prefill.folded"; \
			fg_svg="build/flamegraph_v8_prefill.svg"; \
		else \
			fg_prompt="The quick brown fox"; \
			fg_max_tokens=32; \
			fg_title="CK v8 Decode"; \
			fg_perf_data="$(PROFILE_V8_PERF_DATA)"; \
			fg_perf_folded="$(PROFILE_V8_PERF_FOLDED)"; \
			fg_svg="$(PROFILE_V8_FLAMEGRAPH_SVG)"; \
		fi; \
		echo "profile-v8-flamegraph mode=$$fg_mode output=$$fg_svg"; \
		if [ "$(V8_PERF_RUNTIME)" = "cli" ]; then \
			$(prepare_profile_cli_v8); \
			perf record --all-user -F 999 --call-graph $(PROFILE_V8_CALLGRAPH) -o "$$fg_perf_data" -- \
				./build/ck-cli-v8 "$$runtime_dir/libmodel.so" "$$runtime_dir/weights.bump" \
				--prompt "$$fg_prompt" --max-tokens "$$fg_max_tokens" --timing --quiet-output \
				$(V8_CLI_TEMPLATE_ARGS) $(V8_CLI_ARGS) > /dev/null; \
		else \
			CK_V8_COMPILER="$(PROFILE_V8_COMPILER)" \
			CK_V8_EXTRA_CFLAGS="$(PROFILE_V8_DEBUG_CFLAGS)" \
			perf record --all-user -F 999 --call-graph $(PROFILE_V8_CALLGRAPH) -o "$$fg_perf_data" -- \
			$(PYTHON) $(PROFILE_V8_SCRIPT) run \
				"$(V8_MODEL)" \
				$(V8_FORCE_COMPILE_ARG) \
				--prompt "$$fg_prompt" --max-tokens "$$fg_max_tokens" \
				$(V8_RUN_ARGS); \
		fi; \
		perf script -i "$$fg_perf_data" | \
			./FlameGraph/stackcollapse-perf.pl | \
			tee "$$fg_perf_folded" | \
			./FlameGraph/flamegraph.pl --title="$$fg_title" > "$$fg_svg"; \
		$(PYTHON) $(PERF_ARTIFACTS_V8_SCRIPT) \
			--model-input "$(V8_MODEL)" \
			--perf-data "$$fg_perf_data" \
			--folded "$$fg_perf_folded" \
			--flamegraph-svg "$$fg_svg" \
			--mode "$$fg_mode"; \
	fi

profile-v8-flamegraph-decode:
	@$(MAKE) --no-print-directory profile-v8-flamegraph V8_FLAMEGRAPH_MODE=decode

profile-v8-flamegraph-prefill:
	@$(MAKE) --no-print-directory profile-v8-flamegraph V8_FLAMEGRAPH_MODE=prefill

.PHONY: profile-v8-flamegraph profile-v8-flamegraph-decode profile-v8-flamegraph-prefill

profile-v8-perf-stat:
	@if ! command -v perf >/dev/null 2>&1; then \
		echo "SKIP: perf not installed"; \
	else \
		mkdir -p build; \
		perf_events="cycles,instructions,cache-references,cache-misses,LLC-loads,LLC-load-misses,LLC-stores,LLC-store-misses,branches,branch-misses,stalled-cycles-frontend,stalled-cycles-backend,dTLB-loads,dTLB-load-misses,dTLB-stores,dTLB-store-misses,iTLB-load-misses,minor-faults,major-faults"; \
		if perf list 2>/dev/null | grep -q "dtlb_load_misses.walk_completed"; then \
			perf_events="$$perf_events,cpu_core/dtlb_load_misses.walk_completed/,cpu_core/dtlb_store_misses.walk_completed/,cpu_core/itlb_misses.walk_completed/,cpu_core/dtlb_load_misses.stlb_hit/,cpu_core/itlb_misses.stlb_hit/"; \
		fi; \
		if [ "$(V8_PERF_RUNTIME)" = "cli" ]; then \
			$(prepare_profile_cli_v8); \
			perf stat --all-user -e "$$perf_events" \
				./build/ck-cli-v8 "$$runtime_dir/libmodel.so" "$$runtime_dir/weights.bump" \
				--prompt "The quick brown fox" --max-tokens 32 --timing --quiet-output \
				$(V8_CLI_TEMPLATE_ARGS) $(V8_CLI_ARGS) > /dev/null \
				2> $(PROFILE_V8_PERF_STAT_TXT) || exit $$?; \
		else \
			CK_V8_COMPILER="$(PROFILE_V8_COMPILER)" \
			perf stat --all-user -e "$$perf_events" \
			$(PYTHON) $(PROFILE_V8_SCRIPT) run \
				"$(V8_MODEL)" \
				--context-len 1024 --prompt "The quick brown fox" --max-tokens 32 \
				$(V8_RUN_ARGS) \
				2> $(PROFILE_V8_PERF_STAT_TXT) || exit $$?; \
		fi; \
		cat $(PROFILE_V8_PERF_STAT_TXT); \
		$(PYTHON) $(PERF_ARTIFACTS_V8_SCRIPT) \
			--model-input "$(V8_MODEL)" \
			--perf-stat $(PROFILE_V8_PERF_STAT_TXT); \
	fi

profile-v8-cachegrind:
	$(PROFILE_V8_CACHEGRIND_RUNNER) \
		"$(PROFILE_V8_CACHEGRIND_OUT)" "$(PROFILE_V8_CACHEGRIND_ANNOTATE)" -- \
		$(PYTHON) $(PROFILE_V8_SCRIPT) run \
		"$(V8_MODEL)" \
		--context-len 1024 --prompt "Hello" --max-tokens 4 $(V8_RUN_ARGS)


profile-v8-vtune:
	@if [ "$(V8_WITH_VTUNE)" != "1" ]; then \
		echo "SKIP: VTune probe disabled (V8_WITH_VTUNE=$(V8_WITH_VTUNE))"; \
	elif ! command -v vtune >/dev/null 2>&1; then \
		echo "SKIP: vtune not installed"; \
	elif [ -r /proc/sys/kernel/yama/ptrace_scope ] && [ "$$(cat /proc/sys/kernel/yama/ptrace_scope)" -gt 0 ]; then \
		echo "SKIP: vtune blocked by kernel.yama.ptrace_scope=$$(cat /proc/sys/kernel/yama/ptrace_scope)"; \
		echo "      run: sudo sysctl -w kernel.yama.ptrace_scope=0"; \
	else \
		mkdir -p build; \
		vtune_hot_result="build/ck_v8_vtune_hotspots_$$(date +%Y%m%d_%H%M%S)"; \
		vtune_mem_result=""; \
		vtune_uarch_result=""; \
		if [ "$(V8_PERF_RUNTIME)" = "cli" ]; then \
			$(prepare_profile_cli_v8); \
			vtune -collect hotspots -result-dir "$$vtune_hot_result" -quiet -- \
				./build/ck-cli-v8 "$$runtime_dir/libmodel.so" "$$runtime_dir/weights.bump" \
				--prompt "The quick brown fox" --max-tokens 32 --timing --quiet-output \
				$(V8_CLI_TEMPLATE_ARGS) $(V8_CLI_ARGS) > /dev/null || { \
					echo "SKIP: vtune collect failed for CLI runtime"; \
					exit 0; \
				}; \
			if [ "$(V8_VTUNE_DEEP)" = "1" ]; then \
				vtune_mem_result="build/ck_v8_vtune_memory_$$(date +%Y%m%d_%H%M%S)"; \
				vtune -collect memory-access -result-dir "$$vtune_mem_result" -quiet -- \
					./build/ck-cli-v8 "$$runtime_dir/libmodel.so" "$$runtime_dir/weights.bump" \
					--prompt "The quick brown fox" --max-tokens 32 --timing --quiet-output \
				$(V8_CLI_TEMPLATE_ARGS) $(V8_CLI_ARGS) > /dev/null || { \
						echo "WARN: vtune memory-access collect failed"; \
						vtune_mem_result=""; \
					}; \
				vtune_uarch_result="build/ck_v8_vtune_uarch_$$(date +%Y%m%d_%H%M%S)"; \
				vtune -collect uarch-exploration -result-dir "$$vtune_uarch_result" -quiet -- \
					./build/ck-cli-v8 "$$runtime_dir/libmodel.so" "$$runtime_dir/weights.bump" \
					--prompt "The quick brown fox" --max-tokens 32 --timing --quiet-output \
				$(V8_CLI_TEMPLATE_ARGS) $(V8_CLI_ARGS) > /dev/null || { \
						echo "WARN: vtune uarch-exploration collect failed"; \
						vtune_uarch_result=""; \
					}; \
			fi; \
		else \
			CK_V8_COMPILER="$(PROFILE_V8_COMPILER)" \
			CK_V8_EXTRA_CFLAGS="$(PROFILE_V8_DEBUG_CFLAGS)" \
			vtune -collect hotspots -result-dir "$$vtune_hot_result" -quiet -- \
			$(PYTHON) $(PROFILE_V8_SCRIPT) run \
				"$(V8_MODEL)" \
				$(V8_FORCE_COMPILE_ARG) \
				--prompt "The quick brown fox" --max-tokens 32 \
				$(V8_RUN_ARGS) || { \
					echo "SKIP: vtune collect failed for python runtime"; \
					exit 0; \
				}; \
			if [ "$(V8_VTUNE_DEEP)" = "1" ]; then \
				vtune_mem_result="build/ck_v8_vtune_memory_$$(date +%Y%m%d_%H%M%S)"; \
				vtune -collect memory-access -result-dir "$$vtune_mem_result" -quiet -- \
					$(PYTHON) $(PROFILE_V8_SCRIPT) run \
					"$(V8_MODEL)" \
					$(V8_FORCE_COMPILE_ARG) \
					--prompt "The quick brown fox" --max-tokens 32 \
					$(V8_RUN_ARGS) || { \
						echo "WARN: vtune memory-access collect failed"; \
						vtune_mem_result=""; \
					}; \
				vtune_uarch_result="build/ck_v8_vtune_uarch_$$(date +%Y%m%d_%H%M%S)"; \
				vtune -collect uarch-exploration -result-dir "$$vtune_uarch_result" -quiet -- \
					$(PYTHON) $(PROFILE_V8_SCRIPT) run \
					"$(V8_MODEL)" \
					$(V8_FORCE_COMPILE_ARG) \
					--prompt "The quick brown fox" --max-tokens 32 \
					$(V8_RUN_ARGS) || { \
						echo "WARN: vtune uarch-exploration collect failed"; \
						vtune_uarch_result=""; \
					}; \
			fi; \
		fi; \
		vtune -report hotspots -result-dir "$$vtune_hot_result" -format text -report-output $(PROFILE_V8_VTUNE_TEXT) >/dev/null 2>&1 || true; \
		vtune -report hotspots -result-dir "$$vtune_hot_result" -format csv -report-output $(PROFILE_V8_VTUNE_CSV) >/dev/null 2>&1 || true; \
		extra_args=""; \
		if [ -n "$$vtune_mem_result" ]; then \
			vtune -report summary -result-dir "$$vtune_mem_result" -format text -report-output $(PROFILE_V8_VTUNE_MEMORY_TEXT) >/dev/null 2>&1 || true; \
			vtune -report summary -result-dir "$$vtune_mem_result" -format csv -report-output $(PROFILE_V8_VTUNE_MEMORY_CSV) >/dev/null 2>&1 || true; \
			extra_args="$$extra_args --analysis-name memory-access --analysis-result-dir $$vtune_mem_result --analysis-report-text $(PROFILE_V8_VTUNE_MEMORY_TEXT) --analysis-report-csv $(PROFILE_V8_VTUNE_MEMORY_CSV)"; \
		fi; \
		if [ -n "$$vtune_uarch_result" ]; then \
			vtune -report summary -result-dir "$$vtune_uarch_result" -format text -report-output $(PROFILE_V8_VTUNE_UARCH_TEXT) >/dev/null 2>&1 || true; \
			vtune -report summary -result-dir "$$vtune_uarch_result" -format csv -report-output $(PROFILE_V8_VTUNE_UARCH_CSV) >/dev/null 2>&1 || true; \
			extra_args="$$extra_args --analysis-name uarch-exploration --analysis-result-dir $$vtune_uarch_result --analysis-report-text $(PROFILE_V8_VTUNE_UARCH_TEXT) --analysis-report-csv $(PROFILE_V8_VTUNE_UARCH_CSV)"; \
		fi; \
		$(PYTHON) $(VTUNE_ARTIFACTS_V8_SCRIPT) \
			--model-input "$(V8_MODEL)" \
			--result-dir "$$vtune_hot_result" \
			--report-text $(PROFILE_V8_VTUNE_TEXT) \
			--report-csv $(PROFILE_V8_VTUNE_CSV) \
			$$extra_args; \
	fi

profile-v8-advisor:
	@if [ "$(V8_WITH_ADVISOR)" != "1" ]; then \
		echo "SKIP: Advisor probe disabled (V8_WITH_ADVISOR=$(V8_WITH_ADVISOR))"; \
	elif ! command -v advisor >/dev/null 2>&1; then \
		echo "SKIP: advisor not installed"; \
	else \
		mkdir -p build; \
		advisor_result="build/ck_v8_advisor_$$(date +%Y%m%d_%H%M%S)"; \
		if [ "$(V8_PERF_RUNTIME)" = "cli" ]; then \
			$(prepare_profile_cli_v8); \
			advisor --collect=roofline --project-dir "$$advisor_result" -- \
				./build/ck-cli-v8 "$$runtime_dir/libmodel.so" "$$runtime_dir/weights.bump" \
				--prompt "The quick brown fox" --max-tokens 32 --timing --quiet-output \
				$(V8_CLI_TEMPLATE_ARGS) $(V8_CLI_ARGS) || { \
					echo "SKIP: advisor collect failed for CLI runtime"; \
					exit 0; \
				}; \
		else \
			CK_V8_COMPILER="$(PROFILE_V8_COMPILER)" \
			CK_V8_EXTRA_CFLAGS="$(PROFILE_V8_DEBUG_CFLAGS)" \
			advisor --collect=roofline --project-dir "$$advisor_result" -- \
			$(PYTHON) $(PROFILE_V8_SCRIPT) run \
				"$(V8_MODEL)" \
				$(V8_FORCE_COMPILE_ARG) \
				--prompt "The quick brown fox" --max-tokens 32 \
				$(V8_RUN_ARGS) || { \
					echo "SKIP: advisor collect failed for python runtime"; \
					exit 0; \
				}; \
		fi; \
		advisor --report=roofline --project-dir "$$advisor_result" --format=text --report-output $(PROFILE_V8_ADVISOR_TEXT) >/dev/null 2>&1 || true; \
		advisor --report=roofline --project-dir "$$advisor_result" --format=csv --report-output $(PROFILE_V8_ADVISOR_CSV) >/dev/null 2>&1 || true; \
		advisor --report=roofline --project-dir "$$advisor_result" --format=html --report-output $(PROFILE_V8_ADVISOR_HTML) >/dev/null 2>&1 || true; \
		advisor_args=""; \
		if [ -f "$(PROFILE_V8_ADVISOR_TEXT)" ]; then advisor_args="$$advisor_args --report-text $(PROFILE_V8_ADVISOR_TEXT)"; fi; \
		if [ -f "$(PROFILE_V8_ADVISOR_CSV)" ]; then advisor_args="$$advisor_args --report-csv $(PROFILE_V8_ADVISOR_CSV)"; fi; \
		if [ -f "$(PROFILE_V8_ADVISOR_HTML)" ]; then advisor_args="$$advisor_args --report-html $(PROFILE_V8_ADVISOR_HTML)"; fi; \
		$(PYTHON) $(ADVISOR_ARTIFACTS_V8_SCRIPT) \
			--model-input "$(V8_MODEL)" \
			--project-dir "$$advisor_result" \
			$$advisor_args; \
	fi

profile-v8-likwid:
	@if ! command -v likwid-perfctr >/dev/null 2>&1; then \
		echo "SKIP: profile-v8-likwid (likwid-perfctr not installed)"; \
	elif [ "$(V8_PERF_RUNTIME)" != "cli" ]; then \
		echo "SKIP: profile-v8-likwid currently requires V8_PERF_RUNTIME=cli"; \
	else \
		$(MAKE) --no-print-directory profile-v8-prepare-runtime; \
		$(MAKE) --no-print-directory ck-cli-v8 CFLAGS="$(CFLAGS) $(PROFILE_V8_DEBUG_CFLAGS)"; \
		model_dir="$$( CK_CACHE_DIR="$${CK_CACHE_DIR:-$$HOME/.cache/ck-engine-v8/models}" $(PYTHON) $(RESOLVE_MODEL_DIR_V8_SCRIPT) --model-input "$(V8_MODEL)" )"; \
		runtime_dir="$$model_dir"; \
		for candidate in "$$model_dir/.ck_build" "$$model_dir/.ck_build_v8"; do \
			if [ -f "$$candidate/libmodel.so" ] && [ -f "$$candidate/weights.bump" ]; then runtime_dir="$$candidate"; break; fi; \
		done; \
		if [ ! -f "$$runtime_dir/libmodel.so" ] || [ ! -f "$$runtime_dir/weights.bump" ]; then \
			echo "ERROR: LIKWID profile runtime is missing in $$model_dir"; \
			exit 1; \
		fi; \
		CK_NUM_THREADS="$(V8_LIKWID_THREADS)" $(PYTHON) $(LIKWID_PROFILE_V8_SCRIPT) \
			--output-dir "$$runtime_dir" \
			--groups "$(V8_LIKWID_GROUPS)" \
			--max-groups "$(V8_LIKWID_MAX_GROUPS)" \
			--cpus "$(V8_LIKWID_CPUS)" \
			--threads "$(V8_LIKWID_THREADS)" \
			--require-output "Loading:" \
			--require-output "prefill " \
			$(if $(strip $(V8_LIKWID_PLOT)),--plot-artifact "$(V8_LIKWID_PLOT)",) \
			-- ./build/ck-cli-v8 "$$runtime_dir/libmodel.so" "$$runtime_dir/weights.bump" \
				--prompt "The quick brown fox" --max-tokens 32 --timing --quiet-output \
				$(V8_CLI_TEMPLATE_ARGS) $(V8_CLI_ARGS); \
	fi

profile-v8-full:
	@$(MAKE) --no-print-directory profile-v8-prepare-runtime
	@$(MAKE) --no-print-directory profile-v8-decode
	@$(MAKE) --no-print-directory profile-v8-prefill
	@$(MAKE) --no-print-directory profile-v8-perf-stat
	@$(MAKE) --no-print-directory profile-v8-flamegraph-decode
	@$(MAKE) --no-print-directory profile-v8-flamegraph-prefill
	@$(MAKE) --no-print-directory profile-v8-vtune
	@$(MAKE) --no-print-directory profile-v8-advisor
	@$(MAKE) --no-print-directory profile-v8-likwid || true
	@echo "=== Open visualizer: version/v8/tools/ir_visualizer.html ==="
	@echo "=== Load folder from model cache to see Profile tab ==="

v8-perf-gate:
	@if ! command -v perf >/dev/null 2>&1; then \
		echo "SKIP: v8-perf-gate (perf not installed)"; \
	elif [ ! -x ./FlameGraph/stackcollapse-perf.pl ] || [ ! -x ./FlameGraph/flamegraph.pl ]; then \
		echo "SKIP: v8-perf-gate (FlameGraph tools missing)"; \
	else \
		$(MAKE) --no-print-directory profile-v8-prepare-runtime; \
		$(MAKE) --no-print-directory profile-v8-decode; \
		$(MAKE) --no-print-directory profile-v8-perf-stat; \
		$(MAKE) --no-print-directory profile-v8-flamegraph-decode; \
		$(MAKE) --no-print-directory profile-v8-flamegraph-prefill; \
		$(MAKE) --no-print-directory profile-v8-vtune || true; \
		$(MAKE) --no-print-directory profile-v8-advisor || true; \
		$(MAKE) --no-print-directory v8-perf-gate-evaluate; \
	fi

v8-perf-gate-evaluate:
	@CK_CACHE_DIR="$${CK_CACHE_DIR:-$$HOME/.cache/ck-engine-v8/models}" $(PYTHON) $(PERF_GATE_V8_SCRIPT) --model-input "$(V8_MODEL)"

v6.6-memory-signoff:
	@$(PYTHON) version/legacy/v6.6/scripts/ck_run_v6_6.py run "$(V66_MODEL)" --generate-only $(V66_FORCE_COMPILE_ARG) --context-len 128 --max-tokens 1 --prompt "Hello" $(V66_RUN_ARGS)
	@$(PYTHON) $(MEMORY_SIGNOFF_V6_SCRIPT) --model-input "$(V66_MODEL)"

v6.6-perf-gate:
	@if ! command -v perf >/dev/null 2>&1; then \
		echo "SKIP: v6.6-perf-gate (perf not installed)"; \
	elif [ ! -x ./FlameGraph/stackcollapse-perf.pl ] || [ ! -x ./FlameGraph/flamegraph.pl ]; then \
		echo "SKIP: v6.6-perf-gate (FlameGraph tools missing)"; \
	else \
		$(MAKE) --no-print-directory profile-v6-prepare-runtime; \
		$(MAKE) --no-print-directory profile-v6-decode; \
		$(MAKE) --no-print-directory profile-v6-perf-stat; \
		$(MAKE) --no-print-directory profile-v6-flamegraph; \
		$(MAKE) --no-print-directory profile-v6-vtune || true; \
		$(MAKE) --no-print-directory v6.6-perf-gate-evaluate; \
	fi

v6.6-perf-gate-evaluate:
	@$(PYTHON) $(PERF_GATE_V6_SCRIPT) --model-input "$(V66_MODEL)"

# v7 perf gate.
v7-perf-gate:
	@if ! command -v perf >/dev/null 2>&1; then \
		echo "SKIP: v7-perf-gate (perf not installed)"; \
	elif [ ! -x ./FlameGraph/stackcollapse-perf.pl ] || [ ! -x ./FlameGraph/flamegraph.pl ]; then \
		echo "SKIP: v7-perf-gate (FlameGraph tools missing)"; \
	else \
		$(MAKE) --no-print-directory profile-v7-prepare-runtime; \
		$(MAKE) --no-print-directory profile-v7-decode; \
		$(MAKE) --no-print-directory profile-v7-perf-stat; \
		$(MAKE) --no-print-directory profile-v7-flamegraph-decode; \
		$(MAKE) --no-print-directory profile-v7-flamegraph-prefill; \
		$(MAKE) --no-print-directory profile-v7-vtune || true; \
		$(MAKE) --no-print-directory profile-v7-advisor || true; \
		$(MAKE) --no-print-directory v7-perf-gate-evaluate; \
	fi

v7-perf-gate-evaluate:
	@$(PYTHON) $(PERF_GATE_V7_SCRIPT) --model-input "$(V7_MODEL)"

v7-memory-signoff:
	@$(PYTHON) $(MEMORY_SIGNOFF_V7_SCRIPT) --model-input "$(V7_MODEL)" --gate-profile inference

# =============================================================================
# Thread Pool Tests
# =============================================================================

TEST_THREADPOOL := $(BUILD_DIR)/test_threadpool

THREADPOOL_CFLAGS := -O3 -fPIC $(WARNING_FLAGS) $(ARCH_DEFINES) $(AVX_FLAGS) $(SSSE3_FLAGS) $(INCLUDES)

$(TEST_THREADPOOL): tests/test_threadpool.c src/ck_threadpool.c src/ckernel_strict.c include/ck_threadpool.h
	@mkdir -p $(BUILD_DIR)
	$(CC) $(THREADPOOL_CFLAGS) -o $@ tests/test_threadpool.c src/ck_threadpool.c src/ckernel_strict.c \
		-Iinclude -lpthread -lm

test-threadpool: $(TEST_THREADPOOL)
	@echo ""
	@echo "========================================"
	@echo "  Thread Pool Unit Tests"
	@echo "========================================"
	./$(TEST_THREADPOOL)

bench-threadpool: $(TEST_THREADPOOL)
	@echo ""
	@echo "========================================"
	@echo "  Thread Pool Benchmark"
	@echo "========================================"
	./$(TEST_THREADPOOL) --bench

.PHONY: test-threadpool bench-threadpool

.PHONY: v8-provider-edge-replay
v8-provider-integration: v8-provider-edge-replay v8-provider-merge-consumers
.PHONY: v8-provider-merge-consumers
v8-provider-merge-consumers:
	@if git rev-parse -q --verify MERGE_HEAD >/dev/null; then \
		$(PYTHON) scripts/check_provider_consumers.py --changed-since HEAD --staged; \
	fi

v8-provider-edge-replay:
	$(PYTHON) -m pytest -q \
		tests/test_v8_cosmos_camera_policy_step.py::test_camera_conditions_the_native_joint_policy_step \
		tests/test_v8_unlimited_ocr_bridge.py::test_generated_bridge_rejects_old_features_and_frames_rows

.PHONY: xray-prefix
xray-prefix:
	@$(PYTHON) -m tests.replay_checked_prefixes --model "$(MODEL)" \
	    --artifacts "$(ARTIFACTS)" $(if $(REPORT),--report "$(REPORT)") \
	    $(if $(ROUNDS),profile,compare) "$(UPSTREAM)" $(if $(ROUNDS),--rounds "$(ROUNDS)")

.PHONY: bringup-checklist
bringup-checklist:
	@$(PYTHON) version/v8/scripts/bringup_checklist_v8.py $(if $(ACTION),$(ACTION),verify) --model "$(MODEL)" $(BRINGUP_ARGS)

.PHONY: show-ai-families ai-compatibility
show-ai-families ai-compatibility:
	@$(PYTHON) version/v8/scripts/ai_families_v8.py --model "$(if $(MODEL),$(MODEL),all)" $(FAMILY_ARGS)

# Explicit asset-backed certification. The ordinary nightly keeps reporting
# unavailable rows when these four generated artifacts are absent.
.PHONY: test-kokoro-whisper-assets
test-kokoro-whisper-assets:
	@$(PYTHON) -c 'import os, sys; from tests.test_v8_kokoro_whisper_roundtrip import REQUIRED_ENV; missing = [k for k in REQUIRED_ENV if not os.getenv(k)]; sys.exit("Missing assets " + ", ".join(missing) if missing else 0)'
	@CKE_TTS_RUN_WHISPER_ROUNDTRIP=1 CKE_TTS_RUN_NUMBER_TEXT_FULL=1 $(PYTHON) -m unittest tests.test_v8_kokoro_whisper_roundtrip.KokoroWhisperRoundTripTest.test_generated_speech_round_trip

.PHONY: v8-intellect4-preflight
v8-intellect4-preflight:
	@$(PYTHON) -m version.v8.scripts.intellect4_preflight
	@$(PYTHON) -m pytest -q tests/test_v8_low_bit_projection.py tests/test_v8_intellect4_expert.py tests/test_v8_intellect4_router.py tests/test_v8_intellect4_streams.py tests/test_v8_intellect4_planner.py tests/test_v8_intellect4_decode.py tests/test_v8_intellect4_precision.py tests/test_v8_intellect4_native.py

.PHONY: performance-plan-intellect4
performance-plan-intellect4:
	@$(PYTHON) -m benchmarks.plan_intellect4 $(PLAN_ARGS)
