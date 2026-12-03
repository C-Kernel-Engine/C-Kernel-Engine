#ifndef CK_NATIVE_WAV_PCM16_H
#define CK_NATIVE_WAV_PCM16_H

#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>

static int write_u16(FILE *stream, uint16_t value) {
    return fputc(value & 255, stream) != EOF &&
        fputc((value >> 8) & 255, stream) != EOF;
}

static int write_u32(FILE *stream, uint32_t value) {
    return write_u16(stream, (uint16_t)value) &&
        write_u16(stream, (uint16_t)(value >> 16));
}

static int write_wav_header(FILE *stream, size_t count) {
    if (count > (UINT32_MAX - 36u) / 2u) return 0;
    const uint32_t payload = (uint32_t)(count * 2u);
    return fwrite("RIFF", 1, 4, stream) == 4 &&
        write_u32(stream, payload + 36u) &&
        fwrite("WAVEfmt ", 1, 8, stream) == 8 &&
        write_u32(stream, 16) && write_u16(stream, 1) &&
        write_u16(stream, 1) && write_u32(stream, 24000) &&
        write_u32(stream, 48000) && write_u16(stream, 2) &&
        write_u16(stream, 16) &&
        fwrite("data", 1, 4, stream) == 4 && write_u32(stream, payload);
}

static int append_pcm(FILE *stream, const float *samples, size_t count) {
    int okay = 1;
    for (size_t i = 0; okay && i < count; ++i) {
        if (!isfinite(samples[i])) { okay = 0; break; }
        float value = samples[i];
        if (value > 1.0f) value = 1.0f;
        if (value < -1.0f) value = -1.0f;
        const int32_t scaled = (int32_t)lrintf(value * 32767.0f);
        okay = write_u16(stream, (uint16_t)(int16_t)scaled);
    }
    return okay;
}

static int write_wav(const char *path, const float *samples, size_t count) {
    if (count > (UINT32_MAX - 36u) / 2u) return 0;
    /* O_EXCL also rejects a symlink or hard link to an existing bundle asset.
     * A preflight lstat in main gives an early error; this open closes the race. */
    int descriptor = open(path, O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (descriptor < 0) return 0;
    FILE *stream = fdopen(descriptor, "wb");
    if (!stream) {
        close(descriptor);
        remove(path);
        return 0;
    }
    int okay = write_wav_header(stream, count) &&
               append_pcm(stream, samples, count);
    if (fclose(stream) != 0) okay = 0;
    if (!okay) remove(path);
    return okay;
}

#endif
