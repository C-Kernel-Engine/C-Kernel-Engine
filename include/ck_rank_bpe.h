#ifndef CK_RANK_BPE_H
#define CK_RANK_BPE_H
void ck_rank_load(const char *path);
int ck_rank_encode(const char *text,int *ids,int capacity);
void ck_rank_print(int id);
#endif
