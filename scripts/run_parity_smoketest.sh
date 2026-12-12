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
PATCHES_DIR="$ROOT_DIR/patches"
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
            echo "  --force-rebuild Force rebuild of llama.cpp (clean build)"
            echo "  --verbose       Verbose output"
            echo "  --help          Show this help"
            echo ""
            echo "Environment variables:"
            echo "  LLAMA_CPP_COMMIT  Pin to specific llama.cpp commit (default: repo llama.cpp gitlink)"
            echo ""
            echo "CI Usage:"
            echo "  # Fresh clone, checkout, patch, build, and test:"
            echo "  rm -rf llama.cpp && ./scripts/run_parity_smoketest.sh"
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
DEFAULT_LLAMA_CPP_COMMIT="$(git ls-tree HEAD llama.cpp 2>/dev/null | awk '{print $3}')"
if [ -z "$DEFAULT_LLAMA_CPP_COMMIT" ]; then
    DEFAULT_LLAMA_CPP_COMMIT="07fbe19f1fbcfa09abca7cccc62eaf82c1567b7e"
fi
LLAMA_CPP_COMMIT="${LLAMA_CPP_COMMIT:-$DEFAULT_LLAMA_CPP_COMMIT}"
LLAMA_CPP_REPO="https://github.com/ggerganov/llama.cpp.git"

if [ -d "$LLAMA_DIR/.git" ] || git -C "$LLAMA_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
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
    NEED_PATCHES=false

    if [ ! -d "$LLAMA_DIR" ]; then
        log_warn "llama.cpp not found."

        # Try submodule first
        if [ -f "$ROOT_DIR/.gitmodules" ] && grep -q "llama.cpp" "$ROOT_DIR/.gitmodules"; then
            log_step "Initializing llama.cpp submodule..."
            cd "$ROOT_DIR"
            git submodule update --init llama.cpp
            NEED_CHECKOUT=true
            NEED_PATCHES=true
        else
            # Clone directly (for CI environments without submodule setup)
            log_step "Cloning llama.cpp from $LLAMA_CPP_REPO..."
            cd "$ROOT_DIR"
            git clone --depth 100 "$LLAMA_CPP_REPO" llama.cpp
            NEED_CHECKOUT=true
            NEED_PATCHES=true
        fi
    elif [ ! -f "$LLAMA_DIR/build/bin/llama-cli" ]; then
        # Directory exists but not built - may need patches
        NEED_PATCHES=true
    fi

    # Checkout pinned version for reproducibility
    if [ "$NEED_CHECKOUT" = true ] && [ -d "$LLAMA_DIR" ]; then
        log_step "Checking out llama.cpp commit $LLAMA_CPP_COMMIT..."
        cd "$LLAMA_DIR"

        # Fetch if needed (shallow clone may not have the commit)
        if ! git cat-file -e "$LLAMA_CPP_COMMIT" 2>/dev/null; then
            log_step "Fetching commit $LLAMA_CPP_COMMIT..."
            git fetch --depth 100 origin "$LLAMA_CPP_COMMIT" 2>/dev/null || \
            git fetch origin 2>/dev/null || \
            log_warn "Could not fetch commit, using current HEAD"
        fi

        # Checkout the pinned commit
        git checkout "$LLAMA_CPP_COMMIT" 2>/dev/null || \
            log_warn "Could not checkout $LLAMA_CPP_COMMIT, using current HEAD"

        log_step "llama.cpp at: $(git rev-parse --short HEAD)"
        cd "$ROOT_DIR"
    fi

    # Apply patches if needed
    if [ "$NEED_PATCHES" = true ] && [ -d "$PATCHES_DIR" ] && [ -d "$LLAMA_DIR" ]; then
        cd "$LLAMA_DIR"

        # Apply tensor dump patch
        if [ -f "$PATCHES_DIR/llama.patch" ]; then
            log_step "Applying tensor dump patch..."
            git apply "$PATCHES_DIR/llama.patch" 2>/dev/null || \
                log_warn "Patch already applied or failed to apply"
        fi

        # Copy kernel parity test file
        if [ -f "$PATCHES_DIR/test-kernel-parity.cpp" ]; then
            log_step "Copying kernel parity test..."
            mkdir -p tests
            cp "$PATCHES_DIR/test-kernel-parity.cpp" tests/
        fi

        # Copy performance comparison tool
        if [ -f "$PATCHES_DIR/ck-engine-parity-bench.patch" ]; then
            log_step "Applying CK-Engine parity/perf bench patch..."
            git apply "$PATCHES_DIR/ck-engine-parity-bench.patch" 2>/dev/null || \
                log_warn "Patch already applied or failed to apply"
        fi

        cd "$ROOT_DIR"
    fi

    # Build llama.cpp if needed
    if [ ! -f "$LLAMA_DIR/build/bin/llama-cli" ]; then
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

        cmake -B build $CMAKE_ARGS
        cmake --build build -j$(nproc)

        cd "$ROOT_DIR"
    else
        log_step "llama.cpp already built"
    fi

    # Build ck-perf-compare if patch was applied and it exists
    if [ -f "$LLAMA_DIR/tests/ck-perf-compare.cpp" ] && [ ! -f "$LLAMA_DIR/build/bin/ck-perf-compare" ]; then
        log_step "Building ck-perf-compare tool..."
        cd "$LLAMA_DIR"
        cmake --build build --target ck-perf-compare -j$(nproc) 2>/dev/null || \
            log_warn "Could not build ck-perf-compare (may need manual cmake reconfig)"
        cd "$ROOT_DIR"
    fi

    # Build kernel test library
    if [ ! -f "$LLAMA_DIR/libggml_kernel_test.so" ]; then
        log_step "Building ggml kernel test library..."
        cd "$LLAMA_DIR"

        if [ -f "tests/test-kernel-parity.cpp" ]; then
            # Need LD_LIBRARY_PATH for linking
            export LD_LIBRARY_PATH="$PWD/build/bin:$LD_LIBRARY_PATH"

            # The helper includes scalar reference arithmetic; keep its compiler
            # controlled independently of the upstream ggml build.
            CXX_COMPILER="${PARITY_HELPER_CXX:-g++}"
            CXX_FLAGS="${PARITY_HELPER_CXXFLAGS:-${GCC_ARCH:--march=native}}"

            log_step "Using $CXX_COMPILER with flags: $CXX_FLAGS"
            if $CXX_COMPILER -shared -fPIC $CXX_FLAGS -o libggml_kernel_test.so \
                tests/test-kernel-parity.cpp \
                -I ggml/include -I ggml/src \
                -L build/bin -lggml -lggml-cpu -lggml-base -lm -lpthread \
                -Wl,-rpath,'$ORIGIN/build/bin' 2>&1; then
                log_step "Built ggml kernel test library"
            else
                log_warn "Could not build kernel test library"
            fi
        else
            log_warn "test-kernel-parity.cpp not found in tests/"
        fi
        cd "$ROOT_DIR"
    else
        log_step "ggml kernel test library already exists"
    fi
else
    log_step "[1/5] Skipping llama.cpp build (--skip-build)"
fi

# Keep the patched kernel parity helper in sync even when --skip-build is used.
if [ -d "$LLAMA_DIR" ] && [ -f "$PATCHES_DIR/test-kernel-parity.cpp" ]; then
    mkdir -p "$LLAMA_DIR/tests"
    parity_source_changed=false
    if [ ! -f "$LLAMA_DIR/tests/test-kernel-parity.cpp" ]; then
        parity_source_changed=true
    elif command -v cmp >/dev/null 2>&1; then
        cmp -s "$PATCHES_DIR/test-kernel-parity.cpp" "$LLAMA_DIR/tests/test-kernel-parity.cpp" || parity_source_changed=true
    elif ! "$PYTHON_BIN" - "$PATCHES_DIR/test-kernel-parity.cpp" "$LLAMA_DIR/tests/test-kernel-parity.cpp" <<'PY'
import filecmp
import sys

sys.exit(0 if filecmp.cmp(sys.argv[1], sys.argv[2], shallow=False) else 1)
PY
    then
        parity_source_changed=true
    fi
    if [ "$parity_source_changed" = true ]; then
        log_step "Syncing patched kernel parity source into llama.cpp/tests..."
        cp "$PATCHES_DIR/test-kernel-parity.cpp" "$LLAMA_DIR/tests/test-kernel-parity.cpp"
    fi

    if [ -f "$LLAMA_DIR/build/bin/libggml.so" ] || [ -f "$LLAMA_DIR/build/lib/libggml.so" ]; then
        if [ "$REQUIRE_KERNEL_PARITY" = true ] || [ ! -f "$LLAMA_DIR/libggml_kernel_test.so" ] || \
           [ "$LLAMA_DIR/tests/test-kernel-parity.cpp" -nt "$LLAMA_DIR/libggml_kernel_test.so" ] || \
           [ "$PATCHES_DIR/test-kernel-parity.cpp" -nt "$LLAMA_DIR/libggml_kernel_test.so" ]; then
            log_step "Refreshing ggml kernel test library..."
            cd "$LLAMA_DIR"

            export LD_LIBRARY_PATH="$PWD/build/bin:$PWD/build/lib:$LD_LIBRARY_PATH"

            CXX_COMPILER="${PARITY_HELPER_CXX:-g++}"
            CXX_FLAGS="${PARITY_HELPER_CXXFLAGS:-${GCC_ARCH:--march=native}}"

            GGML_LIB_DIR="build/bin"
            if [ ! -f "$GGML_LIB_DIR/libggml.so" ]; then
                GGML_LIB_DIR="build/lib"
            fi

            log_step "Using $CXX_COMPILER with flags: $CXX_FLAGS"
            if $CXX_COMPILER -shared -fPIC $CXX_FLAGS -o libggml_kernel_test.so \
                tests/test-kernel-parity.cpp \
                -I ggml/include -I ggml/src \
                -L "$GGML_LIB_DIR" -lggml -lggml-cpu -lggml-base -lm -lpthread \
                -Wl,-rpath,'$ORIGIN/build/bin' 2>&1; then
                log_step "ggml kernel test library refreshed"
            else
                log_warn "Could not refresh kernel test library"
                if [ "$REQUIRE_KERNEL_PARITY" = true ]; then
                    exit 1
                fi
            fi
            cd "$ROOT_DIR"
        fi
    else
        log_warn "llama.cpp core libs missing; cannot refresh kernel parity helper"
    fi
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

    # Try native C++ perf comparison first (most accurate)
    PERF_COMPARE="$LLAMA_DIR/build/bin/ck-perf-compare"
    MODEL_DIR="$HOME/.cache/ck-engine-v6.5/models/Qwen--Qwen2-0.5B-Instruct-GGUF"

    if [ -f "$PERF_COMPARE" ] && [ -d "$MODEL_DIR" ]; then
        GGUF_FILE=$(find "$MODEL_DIR" -name "*.gguf" -type f | head -1)
        CK_LIB="$MODEL_DIR/ck-kernel-inference.so"
        CK_WEIGHTS="$MODEL_DIR/weights.bump"

        if [ -f "$GGUF_FILE" ] && [ -f "$CK_LIB" ] && [ -f "$CK_WEIGHTS" ]; then
            log_step "Running native C++ performance comparison..."
            set +e
            N_TOKENS=50
            [ "$PERF_LARGE" = true ] && N_TOKENS=200
            "$PERF_COMPARE" -m "$GGUF_FILE" -l "$CK_LIB" -w "$CK_WEIGHTS" -n $N_TOKENS -r 3
            RET=$?
            set -e

            if [ $RET -eq 0 ]; then
                log_success "Native performance comparison completed"
                incr_passed
            else
                log_error "Native performance comparison failed"
                incr_failed
            fi
        else
            log_warn "Model files not found for native perf compare, falling back to Python"
        fi
    fi

    # Fall back to Python benchmark if native not available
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
        log_warn "Kernel test script not found, skipping performance benchmarks"
        incr_skipped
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
            log_warn "  To generate dumps:"
            log_warn "    1. Run llama.cpp with tensor dump patch: llama.cpp/build/bin/llama-cli -m model.gguf -p 'Hello' -n 1"
            log_warn "    2. Run CK with --parity flag: python scripts/ck_run_v5.py run model_dir --parity"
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
