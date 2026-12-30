"""Closed set of C record pointers supported by isolated ABI replays."""

RECORD_HEADERS = {
    "const CKLayerForwardParams *": "ckernel_orchestration.h",
    "CKAudioWavInfo *": "ckernel_audio.h",
    "const CKAudioWavInfo *": "ckernel_audio.h",
    "const CKKokoroShapeLimitsV8 *": "ckernel_tts.h",
    "CKKokoroShapeV8 *": "ckernel_tts.h",
}

RECORD_HEADERS["const ck_audio_conv1d_job *"] = "audio_conv1d_checked_internal.h"

# Only isolated test harnesses can pass callbacks. Keep their exact C types.
CALLBACK_HEADERS = {
    "ck_audio_conv1d_compute_fn": "audio_conv1d_checked_internal.h",
    "ck_rwkv7_gemv_fn": "ckernel_rwkv7_decode.h",
    "ck_rwkv7_layer_norm_fn": "ckernel_rwkv7_decode.h",
}


def callback_type(name):
    import ctypes as ct

    fp = ct.POINTER(ct.c_float)
    context = ct.c_void_p
    return {
        "ck_audio_conv1d_compute_fn": ct.CFUNCTYPE(None, context, context),
        "ck_rwkv7_gemv_fn": ct.CFUNCTYPE(ct.c_int, fp, fp, fp, context),
        "ck_rwkv7_layer_norm_fn": ct.CFUNCTYPE(ct.c_int, fp, fp, fp, fp, ct.c_int, context),
    }[name]

# Aligned packed and vector arguments for the isolated cross-target harness.
RECORD_HEADERS.update({
    f"const block_{kind} *": "ckernel_quant.h" for kind in ("q4_K", "q8_K", "q4_0", "q8_0")
})
RECORD_HEADERS["__m512 *"] = "immintrin.h"
