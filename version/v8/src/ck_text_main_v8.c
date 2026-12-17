/* One argument or line-oriented stdin. Run inside the trusted package directory. */
#include "tokenizer/true_bpe.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "text_data.h"

CKTrueBPE *ck_text_open(void);

#ifdef DECISION
#include <dlfcn.h>
#include <fcntl.h>
#include <linux/if_alg.h>
#include <math.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

int ck_text_prepare(CKTrueBPE *, const char *, size_t, const char *, int, int,
                    int32_t *, int32_t *, int32_t *, int32_t *);

/* Linux SHA-256 on the same file descriptor that is mapped or loaded. */
static int verified(const char *name, const char *expected, size_t size) {
    int fd = open(name, O_RDONLY), alg = -1, op = -1;
    struct stat st;
    if (fd < 0 || fstat(fd,&st) || !S_ISREG(st.st_mode) ||
        (size && st.st_size != (off_t)size)) goto fail;
    struct sockaddr_alg addr = {.salg_family=AF_ALG, .salg_type="hash", .salg_name="sha256"};
    alg = socket(AF_ALG, SOCK_SEQPACKET, 0);
    if (alg < 0 || bind(alg,(struct sockaddr *)&addr,sizeof(addr))) goto fail;
    op = accept(alg,NULL,NULL);
    if (op < 0) goto fail;
    unsigned char buf[65536], hash[32];
    ssize_t n;
    while ((n = read(fd,buf,sizeof(buf))) > 0)
        if (send(op,buf,n,MSG_MORE) != n) goto fail;
    if (n || read(op,hash,sizeof(hash)) != sizeof(hash)) goto fail;
    char hex[65];
    for (int i=0; i<32; ++i) snprintf(hex+2*i,3,"%02x",hash[i]);
    if (strcmp(expected,hex)) goto fail;
    close(alg);
    close(op);
    return fd;
fail:
    if (fd >= 0) close(fd);
    if (alg >= 0) close(alg);
    if (op >= 0) close(op);
    return -1;
}

static uint8_t *arena;
static int (*run)(uint8_t *, size_t);

static int load_model(void) {
#ifdef CK_STATIC_MODEL
    extern const char *ck_checked_bundle_build_identity(void);
    extern int ck_packed_decision_backbone(uint8_t *, size_t);
    const char *id = ck_checked_bundle_build_identity();
    if (!id || strcmp(id,identity)) return -1;
    run = ck_packed_decision_backbone;
#else
    int so = verified("generated.so",library_sha256,0);
    if (so < 0) return -1;
    char path[64];
    snprintf(path,sizeof(path),"/proc/self/fd/%d",so);
    void *lib = dlopen(path,RTLD_NOW|RTLD_LOCAL);
    close(so);
    if (!lib) return -1;
    const char *(*id)(void) = dlsym(lib,"ck_checked_bundle_build_identity");
    run = dlsym(lib,"ck_packed_decision_backbone");
    if (!id || !run || !id() || strcmp(id(),identity)) return -1;
#endif
    int fd = verified("arena.bin",arena_sha256,PLAN_arena_bytes);
    if (fd < 0) return -1;
    arena = mmap(NULL,PLAN_arena_bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE,fd,0);
    close(fd);
    return arena == MAP_FAILED ? -1 : 0;
}
#endif

static int request(CKTrueBPE *b, const char *s, size_t len, int inspect) {
    if (memchr(s,0,len)) return -1;
#ifdef DECISION
    int32_t tokens[512], positions[512], ranges[2048], answers[512];
    int n = ck_text_prepare(b,s,len,identity,PLAN_rows,PLAN_questions,tokens,positions,ranges,answers);
    if (n < 0) return -1;
    if (!inspect) {
        memcpy(arena+AT_token_rows,tokens,PLAN_rows*4);
        memcpy(arena+AT_positions,positions,PLAN_rows*4);
        memcpy(arena+AT_full_ranges,ranges,PLAN_rows*16);
        memcpy(arena+AT_answer_rows,answers,PLAN_questions*4);
        if (run(arena,PLAN_arena_bytes)) return -1;
        uint16_t *scores = (uint16_t *)(arena+AT_scores);
        float values[PLAN_questions*PLAN_labels];
        for (size_t j=0; j<PLAN_questions*PLAN_labels; ++j) {
            uint32_t bits = (uint32_t)scores[j]<<16;
            memcpy(values+j,&bits,4);
            if (!isfinite(values[j])) return -1;
        }
        printf("{\"logits\":[");
        for (size_t i=0; i<PLAN_questions; ++i) {
            printf("%s[",i ? "," : "");
            for (int j=0; j<PLAN_labels; ++j)
                printf("%s%.9g",j ? "," : "",values[i*PLAN_labels+j]);
            printf("]");
        }
        puts("]}");
        return 0;
    }
#else
    (void)inspect;
    if (len > 16777216) return -1;
    int32_t *tokens = malloc((len+2)*sizeof(int32_t));
    if (!tokens) return -1;
    tokens[0] = 1; /* Lightning plain prompt BOS */
    int n = ck_true_bpe_encode(b,s,len,tokens+1,len+1);
    if (n < 0) { free(tokens); return -1; }
    ++n;
#endif
    printf("[");
    for (int i=0; i<n; ++i) printf("%s%d",i ? "," : "",tokens[i]);
    puts("]");
#ifndef DECISION
    free(tokens);
#endif
    return 0;
}

int main(int argc, char **argv) {
    int inspect = argc > 1 && !strcmp(argv[1],"--ids");
    int first = 1+inspect;
    if (argc > first+1) return 2;
#ifdef DECISION
    if (!inspect && load_model()) {
        fprintf(stderr,"Cannot verify or load Decision package\n");
        return 1;
    }
#endif
    CKTrueBPE *b = ck_text_open();
    if (!b) return 1;
    int rc = 0;
    if (argc > first) rc = request(b,argv[first],strlen(argv[first]),inspect);
    else {
        char *line = NULL;
        size_t cap = 0;
        ssize_t n;
        while ((n=getline(&line,&cap,stdin)) >= 0) {
            if (n && line[n-1]=='\n') line[--n] = 0;
            if (request(b,line,n,inspect)) { puts("{\"error\":\"invalid input\"}"); rc = 1; }
            fflush(stdout);
        }
        free(line);
        if (ferror(stdin)) rc = 1;
    }
    ck_true_bpe_free(b);
    return rc ? 1 : 0;
}
