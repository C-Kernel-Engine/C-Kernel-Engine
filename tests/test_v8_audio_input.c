#include <assert.h>
#include <stdio.h>
#include "ck_worker_audio_input_v8.h"

static int unexpected(const float *in, int n, int rate, float *out, int length, int target, int radius) {
    (void)in; (void)n; (void)rate; (void)out; (void)length; (void)target; (void)radius;
    abort();
}

int main(void) {
    const float levels[] = {-2, 2, 0.5f / 32768, -0.5f / 32768, NAN};
    uint8_t packed[10];
    assert(ck_media_pack_s16le(levels, 4, packed, 7));
    assert(ck_media_pack_s16le(levels, 5, packed, sizeof packed));
    assert(!ck_media_pack_s16le(levels, 4, packed, sizeof packed));
    const uint8_t expected[] = {0, 128, 255, 127, 1, 0, 255, 255};
    assert(!memcmp(packed, expected, sizeof expected));
    const uint8_t stereo[] = {0, 128};
    float mono;
    assert(ck_media_g711_mono(stereo, 1, 7, 2, &mono, 1));
    assert(ck_media_g711_mono(stereo, 2, 7, 0, &mono, 1));
    assert(!ck_media_g711_mono(stereo, 2, 7, 2, &mono, 1) && mono == 0);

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
        assert(ck_wave_input(clip, sizeof clip-1, 16000, 256, 16, unexpected, &wav, &size));
        assert(ck_wave_input(clip, sizeof clip, 16000, 255, 16, unexpected, &wav, &size));
        assert(!ck_wave_input(clip, sizeof clip, 16000, 256, 16, unexpected, &wav, &size));
        assert(size == 44+512 && !ck_wave_parse(wav, size, &info, 0));
        assert(info.frames == 256 && info.sample_rate == 16000 && info.channels == 1);
        assert(fwrite(wav+44, 1, 512, stdout) == 512);
        free(wav);
    }
    return 0;
}
