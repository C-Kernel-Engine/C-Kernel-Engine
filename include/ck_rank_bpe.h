#ifndef CK_RANK_BPE_H
#define CK_RANK_BPE_H
#include <stddef.h>
size_t ck_rank_length(int id);
void ck_rank_load(const char *path);
int ck_rank_encode(const char *text, int *ids, int capacity);
void ck_rank_print(int id);
#endif
