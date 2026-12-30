"""Closed set of C record pointers supported by isolated ABI replays."""

RECORD_HEADERS = {
    "const CKLayerForwardParams *": "ckernel_orchestration.h",
    "CKAudioWavInfo *": "ckernel_audio.h",
    "const CKAudioWavInfo *": "ckernel_audio.h",
    "const CKKokoroShapeLimitsV8 *": "ckernel_tts.h",
    "CKKokoroShapeV8 *": "ckernel_tts.h",
}
