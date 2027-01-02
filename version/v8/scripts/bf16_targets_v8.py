"""Build profiles for BF16 storage, ascending FP32 projection and scalar softmax."""
TARGETS = {f"{name}_bf16_storage_fp32": name for name in ("avx2", "arm64", "scalar")}


def target_flags(target, machine):
    common = ["USE_NATIVE=1", "USE_ONEDNN=", "USE_MKL="]
    if machine in {"aarch64", "arm64"} and target == "arm64":
        return ["-march=armv8-a"], [*common, "CK_ARM_ARCH=armv8-a", "CK_ARM_NATIVE=0"]
    if machine in {"x86_64", "amd64"}:
        if target == "avx2":
            flags = ["-mavx2", "-mfma", "-mf16c", "-mssse3"]
            return flags, [*common, "AVX_FLAGS=" + " ".join(flags)]
        if target == "scalar":
            return ["-fno-tree-vectorize"], [*common, "CK_SCALAR_KERNELS=1", "AVX_FLAGS=", "SSSE3_FLAGS="]
    raise ValueError(f"unsupported BF16 target {target} for {machine}")
