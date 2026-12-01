#include "readback.h"
#include <stdio.h>
int main(int argc, char **argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: %s /frontend /bundle /lexicon /new.wav 'text'\n", argv[0]);
        return 2;
    }
    int status = readback_wav(argv[1], argv[2], argv[3], argv[4], 42, argv[5]);
    if (status < 0) perror("readback");
    return status < 0 ? 1 : status;
}
