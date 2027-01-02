#include <assert.h>
#include <stdio.h>
#include "audio_bindings.h"
#include "ck_worker_audio_input_v8.h"

static int unexpected(const float *in, int n, int rate, float *out, int length, int target, int radius) {
    (void)in; (void)n; (void)rate; (void)out; (void)length; (void)target; (void)radius;
    abort();
}

static void check_companded_chunks(void) {
    /* One sample plus room for padding and a trailing ancillary chunk. */
    uint8_t wav[56] = "RIFF....WAVEfmt ";
    audio_le32(wav+16, 16);
    audio_le16(wav+22, 1);
    audio_le32(wav+24, 8000);
    audio_le32(wav+28, 8000);
    audio_le16(wav+32, 1);
    audio_le16(wav+34, 8);
    memcpy(wav+36, "data", 4);
    audio_le32(wav+40, 1);
    memcpy(wav+46, "JUNK", 4);
    for (int tag = 6; tag <= 7; ++tag) {
        CKAudioWavInfo info;
        audio_le16(wav+20, tag);
        for (size_t size = 45; size <= 54; ++size) {
            audio_le32(wav+4, size-8);
            int rc = ck_wave_parse(wav, size, &info, 1);
            if (size == 45 || size == 46 || size == 54) {
                assert(rc == 0 && info.frames == 1 && info.data_offset == 44);
            } else {
                assert(rc < 0);
            }
        }
        /* Declared length, not backing capacity, bounds the final chunk. */
        audio_le32(wav+50, 2);
        assert(ck_wave_parse(wav, sizeof wav, &info, 1) < 0);
        audio_le32(wav+4, sizeof wav-8);
        assert(!ck_wave_parse(wav, sizeof wav, &info, 1));
        audio_le32(wav+50, 0);
    }
}

int main(void) {
    CKWaveBindingsV8 codec = CK_WAVE_BINDINGS;
    const float levels[] = {-2, 2, 0.5f / 32768, -0.5f / 32768, NAN};
    uint8_t packed[10];
    assert(codec.encode(levels, packed, 4, 7));
    assert(codec.encode(levels, packed, 5, sizeof packed));
    assert(!codec.encode(levels, packed, 4, sizeof packed));
    const uint8_t expected[] = {0, 128, 255, 127, 1, 0, 255, 255};
    assert(!memcmp(packed, expected, sizeof expected));
    const uint8_t stereo[] = {0, 128};
    float channels[2], mono;
    assert(!codec.mulaw(stereo, channels, 2));
    assert(codec.mean(channels, channels+1, &mono, 0));
    assert(!codec.mean(channels, channels+1, &mono, 1) && mono == 0);
    uint8_t clip[44+256] = "RIFF....WAVEfmt ";
    audio_le32(clip+4, sizeof clip-8);
    audio_le32(clip+16, 16);
    audio_le16(clip+22, 1);
    audio_le32(clip+24, 16000);
    audio_le32(clip+28, 16000);
    audio_le16(clip+32, 1);
    audio_le16(clip+34, 8);
    memcpy(clip+36, "data", 4);
    audio_le32(clip+40, 256);
    for (unsigned i = 0; i < 256; ++i) clip[44+i] = i;
    for (int tag = 6; tag <= 7; ++tag) {
        CKAudioWavInfo info;
        audio_le16(clip+20, tag);
        assert(ck_wave_parse(clip, sizeof clip, &info, 0) != 0);
        uint8_t *wav;
        size_t size = 0;
        assert(ck_wave_input(&codec, clip, sizeof clip-1, 16000, 256, 16, unexpected, &wav, &size));
        assert(ck_wave_input(&codec, clip, sizeof clip, 16000, 255, 16, unexpected, &wav, &size));
        assert(!ck_wave_input(&codec, clip, sizeof clip, 16000, 256, 16, unexpected, &wav, &size));
        assert(size == 44+512 && !ck_wave_parse(wav, size, &info, 0));
        assert(info.frames == 256 && info.sample_rate == 16000 && info.channels == 1);
        assert(fwrite(wav+44, 1, 512, stdout) == 512);
        free(wav);
    }
    check_companded_chunks();
    return 0;
}
