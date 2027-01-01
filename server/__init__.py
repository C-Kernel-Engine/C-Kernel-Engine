"""Experimental HTTP schema scaffold; no CKE inference is connected yet."""


def warn_legacy_http(mode):
    """Startup notice only. Keep imports of client and compiler modules silent."""
    import sys

    command, route = {
        "text": ("--server BUNDLE", "/v1/responses or /v1/chat/completions"),
        "asr": ("--asr PAIR --server", "/v1/audio/transcriptions"),
        "tts": ("--tts PACKAGE --server", "/v1/audio/speech"),
        "reader": ("--reader PACKAGE --server", "/v1/images/read for PPM readers"),
        "decision": ("--decision PACKAGE --server", "/v1/decisions"),
    }[mode]
    print("WARNING: CKE Python HTTP serving is deprecated and scheduled for decommissioning. "
          f"For compatible packages use build/ck-host-v8 {command} --port 8080 "
          f"and {route}. Check server/README.md for format and feature differences.",
          file=sys.stderr, flush=True)
