#!/bin/bash
# scripts/run_parity_smoketest.sh
#
# Parity smoketest comparing C-Kernel-Engine against llama.cpp
# Runs as part of nightly CI to catch kernel regressions
#
# Usage:
#   ./scripts/run_parity_smoketest.sh              # Full test
#   ./scripts/run_parity_smoketest.sh --quick      # Quick kernel tests only
#   ./scripts/run_parity_smoketest.sh --kernels    # Kernel-level only
#   ./scripts/run_parity_smoketest.sh --skip-build # Skip llama.cpp build

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
LLAMA_DIR="${LLAMA_CPP_DIR:-$ROOT_DIR/llama.cpp}"
PATCHES_DIR="$ROOT_DIR/third_party/diagnostics/llama.cpp"
BUILD_DIR="$ROOT_DIR/build"
if [[ -z "${PYTHON_BIN:-}" && -x "$ROOT_DIR/.venv/bin/python" ]]; then
    PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
else
    PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

# Default options
QUICK_MODE=false
KERNELS_ONLY=false
SKIP_BUILD=false
SKIP_TESTS=false
FORCE_REBUILD=false
VERBOSE=false
PERF_MODE=false
PERF_LARGE=false
REQUIRE_KERNEL_PARITY=false
REFERENCE_QUANTIZATION=false

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --quick)
            QUICK_MODE=true
            shift
            ;;
        --kernels)
            KERNELS_ONLY=true
            shift
            ;;
        --skip-build)
            SKIP_BUILD=true
            shift
            ;;
        --skip-tests)
            SKIP_TESTS=true
            shift
            ;;
        --require-kernel-parity)
            REQUIRE_KERNEL_PARITY=true
            shift
            ;;
        --reference-quantization)
            REFERENCE_QUANTIZATION=true
            shift
            ;;
        --force-rebuild)
            FORCE_REBUILD=true
            shift
            ;;
        --verbose|-v)
            VERBOSE=true
            shift
            ;;
        --perf)
            PERF_MODE=true
            shift
            ;;
        --perf-large)
            PERF_MODE=true
            PERF_LARGE=true
            shift
            ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --quick         Run quick kernel tests only (~30s)"
            echo "  --kernels       Run kernel-level tests only (no full model)"
            echo "  --perf          Run performance benchmarks (CK vs llama.cpp)"
            echo "  --perf-large    Run performance benchmarks with 7B model dimensions"
            echo "  --skip-build    Skip llama.cpp build step (assume already built)"
            echo "  --skip-tests    Build only, don't run tests"
            echo "  --require-kernel-parity  Fail if the llama.cpp or CK kernel helper is unavailable"
            echo "  --reference-quantization  Build ggml-quants.c with separate multiply and round (CMake 3.19+)"
            echo "  --force-rebuild Force rebuild of llama.cpp (clean build)"
            echo "  --verbose       Verbose output"
            echo "  --help          Show this help"
            echo ""
            echo "Environment variables:"
            echo "  LLAMA_CPP_COMMIT  Pin to specific llama.cpp commit (default: repo llama.cpp gitlink)"
            echo ""
            echo "CI Usage:"
            echo "  # Fresh clone, checkout, build, and test:"
            echo "  ./scripts/run_parity_smoketest.sh"
            echo ""
            echo "  # Use specific commit:"
            echo "  LLAMA_CPP_COMMIT=abc123 ./scripts/run_parity_smoketest.sh"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log_step() {
    echo -e "${GREEN}[STEP]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[PASS]${NC} $1"
}

echo "=============================================="
echo "  C-Kernel-Engine Parity Smoketest"
echo "=============================================="
echo ""
echo "Root directory: $ROOT_DIR"
echo "Quick mode: $QUICK_MODE"
echo "Kernels only: $KERNELS_ONLY"
echo ""

# Track results
# Note: Use assignment form to avoid ((0)) returning exit code 1 with set -e
TESTS_PASSED=0
TESTS_FAILED=0
TESTS_SKIPPED=0

incr_passed()  { TESTS_PASSED=$((TESTS_PASSED + 1)); }
incr_failed()  { TESTS_FAILED=$((TESTS_FAILED + 1)); }
incr_skipped() { TESTS_SKIPPED=$((TESTS_SKIPPED + 1)); }

# Pinned llama.cpp commit for reproducible parity testing
# Update this when upgrading llama.cpp version
DEFAULT_LLAMA_CPP_COMMIT="$(git -C "$ROOT_DIR" ls-tree HEAD third_party/oracles/llama.cpp 2>/dev/null | awk '{print $3}')"
if [ -z "$DEFAULT_LLAMA_CPP_COMMIT" ]; then
    DEFAULT_LLAMA_CPP_COMMIT="c0c90515ab6c9f3c891e6a8e138d6f5a55d83c61"
fi
LLAMA_CPP_COMMIT="${LLAMA_CPP_COMMIT:-$DEFAULT_LLAMA_CPP_COMMIT}"
LLAMA_CPP_REPO="https://github.com/ggerganov/llama.cpp.git"

if [ -e "$LLAMA_DIR/.git" ]; then
    ACTUAL_LLAMA_CPP_COMMIT="$(git -C "$LLAMA_DIR" rev-parse HEAD)"
    if [ "$ACTUAL_LLAMA_CPP_COMMIT" != "$LLAMA_CPP_COMMIT" ]; then
        log_error "llama.cpp revision $ACTUAL_LLAMA_CPP_COMMIT does not match required $LLAMA_CPP_COMMIT"
        exit 1
    fi
fi

# Auto-detect CPU capabilities (needed for compiler flags)
HAS_AVX512=$(grep -q avx512f /proc/cpuinfo 2>/dev/null && echo "yes" || echo "no")
HAS_AVX2=$(grep -q avx2 /proc/cpuinfo 2>/dev/null && echo "yes" || echo "no")
HAS_AVX=$(grep -q " avx " /proc/cpuinfo 2>/dev/null && echo "yes" || echo "no")
HAS_FMA=$(grep -q " fma " /proc/cpuinfo 2>/dev/null && echo "yes" || echo "no")
HAS_F16C=$(grep -q f16c /proc/cpuinfo 2>/dev/null && echo "yes" || echo "no")
HAS_SSE42=$(grep -q sse4_2 /proc/cpuinfo 2>/dev/null && echo "yes" || echo "no")
HAS_SSE41=$(grep -q sse4_1 /proc/cpuinfo 2>/dev/null && echo "yes" || echo "no")
HAS_SSSE3=$(grep -q ssse3 /proc/cpuinfo 2>/dev/null && echo "yes" || echo "no")
HAS_SSE3=$(grep -q " pni " /proc/cpuinfo 2>/dev/null && echo "yes" || echo "no")

# Set architecture flags based on detected CPU capabilities
# Priority: AVX512 > AVX2 > AVX > SSE4.2 > SSE4.1 > SSSE3 > SSE3 > SSE2
if [ "$HAS_AVX512" = "yes" ]; then
    INTEL_ARCH="-xCORE-AVX512"
    GCC_ARCH="-march=skylake-avx512"
    CPU_LEVEL="AVX512"
elif [ "$HAS_AVX2" = "yes" ]; then
    INTEL_ARCH="-xCORE-AVX2"
    GCC_ARCH="-march=haswell"
    CPU_LEVEL="AVX2"
elif [ "$HAS_AVX" = "yes" ]; then
    INTEL_ARCH="-xAVX"
    if [ "$HAS_FMA" = "yes" ]; then
        GCC_ARCH="-march=bdver1"  # AMD Bulldozer has AVX+FMA
    else
        GCC_ARCH="-march=sandybridge"
    fi
    CPU_LEVEL="AVX"
elif [ "$HAS_SSE42" = "yes" ]; then
    INTEL_ARCH="-xSSE4.2"
    GCC_ARCH="-march=nehalem"
    CPU_LEVEL="SSE4.2"
elif [ "$HAS_SSE41" = "yes" ]; then
    INTEL_ARCH="-xSSE4.1"
    GCC_ARCH="-march=penryn"
    CPU_LEVEL="SSE4.1"
elif [ "$HAS_SSSE3" = "yes" ]; then
    INTEL_ARCH="-xSSSE3"
    GCC_ARCH="-march=core2"
    CPU_LEVEL="SSSE3"
elif [ "$HAS_SSE3" = "yes" ]; then
    INTEL_ARCH="-xSSE3"
    GCC_ARCH="-march=prescott"
    CPU_LEVEL="SSE3"
else
    # Baseline x86-64 (SSE2 is guaranteed)
    INTEL_ARCH="-xSSE2"
    GCC_ARCH="-march=x86-64"
    CPU_LEVEL="SSE2"
fi

# Step 1: Check/build llama.cpp
if [ "$SKIP_BUILD" = false ]; then
    log_step "[1/5] Checking llama.cpp..."

    # Force rebuild: clean existing build
    if [ "$FORCE_REBUILD" = true ] && [ -d "$LLAMA_DIR/build" ]; then
        log_step "Force rebuild: removing llama.cpp/build..."
        rm -rf "$LLAMA_DIR/build"
        rm -f "$LLAMA_DIR/libggml_kernel_test.so"
    fi

    NEED_CHECKOUT=false

    if [ ! -e "$LLAMA_DIR/.git" ]; then
        log_warn "llama.cpp not found."

        # Try submodule first
        if [[ "$LLAMA_DIR" = "$ROOT_DIR/llama.cpp" || "$LLAMA_DIR" = "$ROOT_DIR/third_party/oracles/llama.cpp" ]] && [ -f "$ROOT_DIR/.gitmodules" ] && grep -q "llama.cpp" "$ROOT_DIR/.gitmodules"; then
            log_step "Initializing llama.cpp submodule..."
            cd "$ROOT_DIR"
            git submodule update --init -- third_party/oracles/llama.cpp
            NEED_CHECKOUT=true
        else
            # Clone directly (for CI environments without submodule setup)
            log_step "Cloning llama.cpp from $LLAMA_CPP_REPO..."
            cd "$ROOT_DIR"
            git clone --depth 100 "$LLAMA_CPP_REPO" "$LLAMA_DIR"
            NEED_CHECKOUT=true
        fi
    fi

    # Checkout pinned version for reproducibility
    if [ "$NEED_CHECKOUT" = true ] && [ -d "$LLAMA_DIR" ]; then
        log_step "Checking out llama.cpp commit $LLAMA_CPP_COMMIT..."
        cd "$LLAMA_DIR"

        # Fetch if needed (shallow clone may not have the commit)
        if ! git cat-file -e "$LLAMA_CPP_COMMIT" 2>/dev/null; then
            log_step "Fetching commit $LLAMA_CPP_COMMIT..."
            git fetch --depth 100 origin "$LLAMA_CPP_COMMIT"
        fi
        git checkout --detach "$LLAMA_CPP_COMMIT"

        log_step "llama.cpp at: $(git rev-parse --short HEAD)"
        cd "$ROOT_DIR"
    fi

    # Build llama.cpp if needed
    if [ ! -f "$LLAMA_DIR/build/bin/llama-cli" ] || [ "$REFERENCE_QUANTIZATION" = true ]; then
        log_step "Building llama.cpp..."
        cd "$LLAMA_DIR"

        log_step "CPU level: $CPU_LEVEL (AVX512=$HAS_AVX512 AVX2=$HAS_AVX2 AVX=$HAS_AVX FMA=$HAS_FMA F16C=$HAS_F16C)"

        # Configure and build - disable native to control features explicitly
        CMAKE_ARGS="-DGGML_CPU=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release"
        CMAKE_ARGS="$CMAKE_ARGS -DLLAMA_NATIVE=OFF -DGGML_NATIVE=OFF"

        # Set GGML feature flags based on detected CPU capabilities
        # Start with all features disabled, then enable what's available
        CMAKE_ARGS="$CMAKE_ARGS -DGGML_AVX512=OFF -DGGML_AVX2=OFF -DGGML_AVX=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF"

        if [ "$HAS_AVX512" = "yes" ]; then
            CMAKE_ARGS="$CMAKE_ARGS -DGGML_AVX512=ON -DGGML_AVX2=ON -DGGML_AVX=ON -DGGML_FMA=ON -DGGML_F16C=ON"
        elif [ "$HAS_AVX2" = "yes" ]; then
            CMAKE_ARGS="$CMAKE_ARGS -DGGML_AVX2=ON -DGGML_AVX=ON -DGGML_FMA=ON -DGGML_F16C=ON"
        elif [ "$HAS_AVX" = "yes" ]; then
            # AVX without AVX2 (Sandy Bridge / Ivy Bridge)
            CMAKE_ARGS="$CMAKE_ARGS -DGGML_AVX=ON"
            [ "$HAS_FMA" = "yes" ] && CMAKE_ARGS="$CMAKE_ARGS -DGGML_FMA=ON"
            [ "$HAS_F16C" = "yes" ] && CMAKE_ARGS="$CMAKE_ARGS -DGGML_F16C=ON"
        fi
        # For SSE-only CPUs, all flags remain OFF (using baseline SSE2/SSE3/SSE4)

        # Use Intel oneAPI compilers if available, otherwise GCC
        if command -v icpx &> /dev/null; then
            log_step "Building with Intel oneAPI (icpx/icx) arch=$INTEL_ARCH..."
            CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx"
            CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_C_FLAGS=$INTEL_ARCH -DCMAKE_CXX_FLAGS=$INTEL_ARCH"
        elif command -v icx &> /dev/null; then
            log_step "Building with Intel oneAPI (icx) arch=$INTEL_ARCH..."
            CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx"
            CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_C_FLAGS=$INTEL_ARCH -DCMAKE_CXX_FLAGS=$INTEL_ARCH"
        else
            log_step "Building with GCC arch=$GCC_ARCH..."
            CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_C_FLAGS=$GCC_ARCH -DCMAKE_CXX_FLAGS=$GCC_ARCH"
        fi

        extra=()
        if [ "$REFERENCE_QUANTIZATION" = true ]; then
            extra+=("-DCMAKE_PROJECT_INCLUDE=$SCRIPT_DIR/llamacpp_reference_quantization.cmake"
                    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON)
        fi
        cmake -B build $CMAKE_ARGS "${extra[@]}"
        cmake --build build -j$(nproc)

        cd "$ROOT_DIR"
    else
        log_step "llama.cpp already built"
    fi

else
    log_step "[1/5] Skipping llama.cpp build (--skip-build)"
fi

# Compile the checked-in helper directly. Never modify upstream source files.
if [ -f "$LLAMA_DIR/build/bin/libggml.so" ] || [ -f "$LLAMA_DIR/build/lib/libggml.so" ]; then
    GGML_LIB_DIR="$LLAMA_DIR/build/bin"
    [ -f "$GGML_LIB_DIR/libggml.so" ] || GGML_LIB_DIR="$LLAMA_DIR/build/lib"
    export LD_LIBRARY_PATH="$GGML_LIB_DIR:${LD_LIBRARY_PATH:-}"
    log_step "Refreshing ggml kernel test library..."
    CXX_FLAGS="${PARITY_HELPER_CXXFLAGS:-${GCC_ARCH:--march=native}}"
    "${PARITY_HELPER_CXX:-g++}" -shared -fPIC $CXX_FLAGS \
        -o "$LLAMA_DIR/libggml_kernel_test.so" "$PATCHES_DIR/test-kernel-parity.cpp" \
        -I "$LLAMA_DIR/ggml/include" -I "$LLAMA_DIR/ggml/src" \
        -L "$GGML_LIB_DIR" -lggml -lggml-cpu -lggml-base -lm -lpthread \
        -Wl,-rpath,"$GGML_LIB_DIR"
fi

# Step 2: Build CK parity library
log_step "[2/5] Building CK parity library..."
cd "$ROOT_DIR"

# Try to build the parity library (show errors if it fails)
if make libck_parity.so 2>&1; then
    if [ -f "$BUILD_DIR/libck_parity.so" ]; then
        log_step "Built CK parity library: $BUILD_DIR/libck_parity.so"
    else
        log_warn "libck_parity.so target ran but library not found"
    fi
else
    log_warn "libck_parity.so build failed, kernel parity tests will be skipped"
    if [ "$REQUIRE_KERNEL_PARITY" = true ]; then
        exit 1
    fi
fi

# Exit early if --skip-tests was specified (build only)
if [ "$SKIP_TESTS" = true ]; then
    log_success "Build complete (--skip-tests specified)"
    echo ""
    echo "Libraries built:"
    [ -f "$LLAMA_DIR/libggml_kernel_test.so" ] && echo "  llama.cpp: $LLAMA_DIR/libggml_kernel_test.so"
    [ -f "$BUILD_DIR/libck_parity.so" ] && echo "  CK-Engine: $BUILD_DIR/libck_parity.so"
    echo ""
    echo "Run tests with: make llamacpp-parity-full"
    exit 0
fi

# Step 3: Kernel-level tests
log_step "[3/5] Running kernel-level tests..."

# Check if test script exists
KERNEL_TEST="$SCRIPT_DIR/test_kernels_vs_llamacpp.py"

# Check if required libraries exist (for early skip)
LLAMA_LIB_EXISTS=false
CK_LIB_EXISTS=false
[ -f "$LLAMA_DIR/libggml_kernel_test.so" ] && LLAMA_LIB_EXISTS=true
[ -f "$BUILD_DIR/libck_parity.so" ] && CK_LIB_EXISTS=true

if [ "$REQUIRE_KERNEL_PARITY" = true ]; then
    # The Python loader must fail even if a library exists but cannot be loaded.
    export CK_SKIP_IF_MISSING=0
    if [ ! -f "$KERNEL_TEST" ] || [ "$LLAMA_LIB_EXISTS" = false ] || [ "$CK_LIB_EXISTS" = false ]; then
        log_error "Required llama.cpp kernel parity inputs are missing; PyTorch is not a substitute"
        exit 1
    fi
fi

if [ -f "$KERNEL_TEST" ]; then
    if [ "$LLAMA_LIB_EXISTS" = false ] || [ "$CK_LIB_EXISTS" = false ]; then
        log_warn "Missing parity libraries for kernel tests"
        [ "$LLAMA_LIB_EXISTS" = false ] && log_warn "  - Missing: llama.cpp/libggml_kernel_test.so"
        [ "$CK_LIB_EXISTS" = false ] && log_warn "  - Missing: build/libck_parity.so"
        log_warn "Falling back to PyTorch parity tests..."

        PYTORCH_TEST="$ROOT_DIR/unittest/test_pytorch_parity.py"
        if [ -f "$PYTORCH_TEST" ]; then
            export LD_LIBRARY_PATH="$BUILD_DIR:$LD_LIBRARY_PATH"
            "$PYTHON_BIN" "$PYTORCH_TEST" 2>&1 && {
                log_success "PyTorch parity tests passed"
                incr_passed
            } || {
                log_error "PyTorch parity tests failed"
                incr_failed
            }
        else
            log_warn "No fallback test available, skipping"
            incr_skipped
        fi
    else
        # Ensure dependencies are found
        export LD_LIBRARY_PATH="$LLAMA_DIR/build/bin:$BUILD_DIR:$LD_LIBRARY_PATH"

        set +e
        if [ "$QUICK_MODE" = true ]; then
            "$PYTHON_BIN" "$KERNEL_TEST" --quick
            RET=$?
        else
            "$PYTHON_BIN" "$KERNEL_TEST" --all
            RET=$?
        fi
        set -e

        if [ $RET -eq 0 ]; then
            log_success "Kernel tests passed"
            incr_passed
        else
            log_error "Kernel tests failed"
            incr_failed
        fi
    fi
else
    log_warn "Kernel test script not found: $KERNEL_TEST"
    log_warn "Run existing PyTorch parity tests instead..."

    # Fallback to existing PyTorch parity tests
    PYTORCH_TEST="$ROOT_DIR/unittest/test_pytorch_parity.py"
    if [ -f "$PYTORCH_TEST" ]; then
        export LD_LIBRARY_PATH="$BUILD_DIR:$LD_LIBRARY_PATH"
        "$PYTHON_BIN" "$PYTORCH_TEST" 2>&1 && {
            log_success "PyTorch parity tests passed"
            incr_passed
        } || {
            log_error "PyTorch parity tests failed"
            incr_failed
        }
    else
        log_warn "No kernel tests available"
        incr_skipped
    fi
fi

# Step 3b: Comprehensive GEMV kernel tests (Q4_K, Q5_0, Q8_0)
log_step "[3b/5] Running comprehensive GEMV kernel tests..."
GEMV_TEST="$ROOT_DIR/unittest/test_gemv_kernels_comprehensive.py"

# Check if required libraries exist
HAVE_LLAMA_LIB=false
HAVE_CK_LIB=false
[ -f "$LLAMA_DIR/libggml_kernel_test.so" ] && HAVE_LLAMA_LIB=true
[ -f "$BUILD_DIR/libck_parity.so" ] && HAVE_CK_LIB=true

if [ -f "$GEMV_TEST" ]; then
    if [ "$HAVE_LLAMA_LIB" = false ] || [ "$HAVE_CK_LIB" = false ]; then
        log_warn "Missing parity libraries, skipping comprehensive GEMV tests"
        [ "$HAVE_LLAMA_LIB" = false ] && log_warn "  - Missing: llama.cpp/libggml_kernel_test.so"
        [ "$HAVE_CK_LIB" = false ] && log_warn "  - Missing: build/libck_parity.so"
        incr_skipped
    else
        set +e
        if [ "$QUICK_MODE" = true ]; then
            "$PYTHON_BIN" "$GEMV_TEST" --quick
            RET=$?
        elif [ "$PERF_LARGE" = true ]; then
            "$PYTHON_BIN" "$GEMV_TEST" --large
            RET=$?
        else
            "$PYTHON_BIN" "$GEMV_TEST"
            RET=$?
        fi
        set -e

        if [ $RET -eq 0 ]; then
            log_success "Comprehensive GEMV tests passed"
            incr_passed
        else
            log_error "Comprehensive GEMV tests failed"
            incr_failed
        fi
    fi
else
    log_warn "Comprehensive GEMV test not found: $GEMV_TEST"
    incr_skipped
fi

# Step 3c: Batch quantization parity tests (quantize_batch_q8_0, quantize_batch_q8_k)
log_step "[3c/5] Running batch quantization parity tests..."
BATCH_QUANT_TEST="$ROOT_DIR/unittest/test_quantize_batch_parity.py"

if [ -f "$BATCH_QUANT_TEST" ]; then
    set +e
    "$PYTHON_BIN" "$BATCH_QUANT_TEST"
    RET=$?
    set -e

    if [ $RET -eq 0 ]; then
        log_success "Batch quantization parity tests passed"
        incr_passed
    else
        log_error "Batch quantization parity tests failed"
        incr_failed
    fi
else
    log_warn "Batch quantization parity test not found: $BATCH_QUANT_TEST"
    incr_skipped
fi

# Step 3d: Performance benchmarks (if --perf specified)
if [ "$PERF_MODE" = true ]; then
    log_step "[3d/5] Running performance benchmarks..."

    if [ -f "$KERNEL_TEST" ]; then
        set +e
        if [ "$PERF_LARGE" = true ]; then
            "$PYTHON_BIN" "$KERNEL_TEST" --perf-large
            RET=$?
        else
            "$PYTHON_BIN" "$KERNEL_TEST" --perf
            RET=$?
        fi
        set -e

        if [ $RET -eq 0 ]; then
            log_success "Performance benchmarks completed"
            incr_passed
        else
            log_error "Performance benchmarks failed"
            incr_failed
        fi
    else
        log_error "Missing performance benchmark script"
        incr_failed
    fi
fi

# Step 3e: OpenMP GEMV parity tests (serial vs parallel kernels)
log_step "[3e/5] Running OpenMP GEMV parity tests..."
GEMV_OMP_BIN="$BUILD_DIR/test_gemv_omp_parity"
GEMV_OMP_SRC="$ROOT_DIR/tests/test_gemv_omp_parity.c"

if [ -f "$GEMV_OMP_SRC" ]; then
    # Build the OMP parity test binary if needed
    if [ ! -f "$GEMV_OMP_BIN" ] || [ "$GEMV_OMP_SRC" -nt "$GEMV_OMP_BIN" ]; then
        log_step "Building OpenMP GEMV parity test..."
        CC="${CC:-gcc}"
        $CC -O3 -march=native -fopenmp -I"$ROOT_DIR/include" \
            "$GEMV_OMP_SRC" \
            -L"$BUILD_DIR" -lckernel_engine -lm \
            -Wl,-rpath,"$BUILD_DIR" \
            -o "$GEMV_OMP_BIN" 2>&1 || {
                log_warn "Failed to build OMP parity test"
                incr_skipped
            }
    fi

    if [ -f "$GEMV_OMP_BIN" ]; then
        set +e
        if [ "$QUICK_MODE" = true ]; then
            LD_LIBRARY_PATH="$BUILD_DIR:$LD_LIBRARY_PATH" "$GEMV_OMP_BIN" --quick
            RET=$?
        else
            LD_LIBRARY_PATH="$BUILD_DIR:$LD_LIBRARY_PATH" "$GEMV_OMP_BIN"
            RET=$?
        fi
        set -e

        if [ $RET -eq 0 ]; then
            log_success "OpenMP GEMV parity tests passed"
            incr_passed
        else
            log_error "OpenMP GEMV parity tests failed"
            incr_failed
        fi
    fi
else
    log_warn "OpenMP GEMV parity test source not found: $GEMV_OMP_SRC"
    incr_skipped
fi

# Step 3f: Sliding-window attention contract test
log_step "[3f/5] Running sliding-window attention contract test..."
SLIDING_TEST="$ROOT_DIR/unittest/test_attention_sliding_contract.py"

if [ -f "$SLIDING_TEST" ]; then
    set +e
    LD_LIBRARY_PATH="$BUILD_DIR:$LD_LIBRARY_PATH" "$PYTHON_BIN" "$SLIDING_TEST"
    RET=$?
    set -e

    if [ $RET -eq 0 ]; then
        log_success "Sliding-window attention contract passed"
        incr_passed
    else
        log_error "Sliding-window attention contract failed"
        incr_failed
    fi
else
    log_warn "Sliding-window test not found: $SLIDING_TEST"
    incr_skipped
fi

# Step 4: PyTorch FP32 reference tests
if [ "$KERNELS_ONLY" = false ]; then
    log_step "[4/5] Running PyTorch reference tests..."

    # Ensure engine library can be loaded
    export LD_LIBRARY_PATH="$ROOT_DIR/build:$LD_LIBRARY_PATH"

    PYTORCH_TEST="$ROOT_DIR/unittest/test_pytorch_parity.py"
    if ! "$PYTHON_BIN" -c "import torch" >/dev/null 2>&1; then
        log_warn "PyTorch not installed, skipping reference tests"
        incr_skipped
    elif [ -f "$PYTORCH_TEST" ]; then
        set +e
        if [ "$QUICK_MODE" = true ]; then
            # Quick mode: run subset
            "$PYTHON_BIN" "$PYTORCH_TEST" --quick
            RET=$?
        else
            "$PYTHON_BIN" "$PYTORCH_TEST"
            RET=$?
        fi
        set -e

        if [ $RET -eq 0 ]; then
            log_success "PyTorch reference tests passed"
            incr_passed
        else
            log_error "PyTorch reference tests failed"
            incr_failed
        fi
    else
        log_warn "PyTorch parity test not found"
        incr_skipped
    fi
else
    log_step "[4/5] Skipping PyTorch tests (--kernels)"
    incr_skipped
fi

# Step 5: Full model parity (if not quick/kernels-only)
if [ "$KERNELS_ONLY" = false ] && [ "$QUICK_MODE" = false ]; then
    log_step "[5/5] Running full model parity test..."

    MODEL_PARITY_TEST="$SCRIPT_DIR/compare_runtime_parity.py"
    LLAMA_DUMP_DIR="$ROOT_DIR/llama_dump"
    CK_DUMP_DIR="$ROOT_DIR/parity"

    if [ -f "$MODEL_PARITY_TEST" ]; then
        # Check if dump directories exist (requires running llama.cpp and CK with parity flags)
        if [ -d "$LLAMA_DUMP_DIR" ] && [ -d "$CK_DUMP_DIR" ]; then
            set +e
            "$PYTHON_BIN" "$MODEL_PARITY_TEST" \
                --llama-dump "$LLAMA_DUMP_DIR" \
                --ck-dump "$CK_DUMP_DIR" \
                --tol 1e-3 2>&1
            RET=$?
            set -e

            if [ $RET -eq 0 ]; then
                log_success "Full model parity test passed"
                incr_passed
            else
                log_error "Full model parity test failed"
                incr_failed
            fi
        else
            log_warn "Tensor dump directories not found, skipping full model parity"
            log_warn "Use scripts/test_llamacpp_xray_callback_v8.py for current callback diagnostics."
            incr_skipped
        fi
    else
        log_warn "Model parity script not found: $MODEL_PARITY_TEST"
        incr_skipped
    fi
else
    log_step "[5/5] Skipping full model test (quick/kernels mode)"
    incr_skipped
fi

# Summary
echo ""
echo "=============================================="
echo "  PARITY SMOKETEST SUMMARY"
echo "=============================================="
echo ""
echo "  Passed:  $TESTS_PASSED"
echo "  Failed:  $TESTS_FAILED"
echo "  Skipped: $TESTS_SKIPPED"
echo ""

if [ "$TESTS_FAILED" -gt 0 ]; then
    log_error "Some tests failed!"
    exit 1
else
    log_success "All executed parity tests passed ($TESTS_SKIPPED skipped; see lane scope above)"
    exit 0
fi
