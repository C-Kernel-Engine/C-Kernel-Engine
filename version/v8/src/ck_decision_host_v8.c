/* Trusted, local generated decision packages. One private arena per process. */
#include "ck_http_v8.h"
#include "tokenizer/true_bpe.h"
#include <dlfcn.h>
#include <fcntl.h>
#include <json-c/json.h>
#include <math.h>
#include <openssl/evp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    unsigned char *arena;
    size_t size;
    int rows, questions, vocab, labels;
    int32_t *tokens, *positions, *ranges, *answers;
    uint16_t *scores;
    ck_decision_entry_v8 run;
    CKTrueBPE *bpe;
    const char *identity;
    void (*release)(CKTrueBPE *);
    int (*prepare)(CKTrueBPE *,const char *,size_t,const char *,int,int,
                   int32_t *,int32_t *,int32_t *,int32_t *);
} Decision;

static int integer(json_object *obj, const char *key) {
    json_object *field = json_object_object_get(obj, key);
    return json_object_is_type(field, json_type_int) ? json_object_get_int(field) : -1;
}

static int matches(json_object *manifest, const char *key, const char *expected) {
    json_object *v = json_object_object_get(manifest, key);
    return json_object_is_type(v, json_type_string) && json_object_get_string_len(v) == 64 &&
           !strcmp(json_object_get_string(v), expected);
}

static int digest(int fd, json_object *manifest, const char *key) {
    unsigned char block[65536], hash[32];
    char hex[65];
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    int ok = ctx && EVP_DigestInit_ex(ctx, EVP_sha256(), NULL);
    ssize_t n = -1;
    while (ok && (n = read(fd, block, sizeof(block))) > 0)
        ok = EVP_DigestUpdate(ctx, block, (size_t)n);
    ok = ok && n == 0 && EVP_DigestFinal_ex(ctx, hash, NULL);
    EVP_MD_CTX_free(ctx);
    if (!ok) return 0;
    for (int i = 0; i < 32; i++) snprintf(hex+2*i, 3, "%02x", hash[i]);
    return matches(manifest, key, hex);
}

static void *region(Decision *d, json_object *offsets, const char *key, size_t bytes) {
    json_object *v = json_object_object_get(offsets, key);
    if (!json_object_is_type(v, json_type_int)) return NULL;
    size_t offset = (size_t)json_object_get_int64(v);
    if (offset % 4 || offset > d->size || bytes > d->size-offset) return NULL;
    return d->arena + offset;
}

static int bind_plan(Decision *d, json_object *m) {
    d->rows = integer(m, "rows");
    d->questions = integer(m, "questions");
    d->vocab = integer(m, "vocab");
    json_object *labels = json_object_object_get(m, "labels");
    if (!json_object_is_type(labels, json_type_array)) return 0;
    d->labels = (int)json_object_array_length(labels);
    if (d->rows < 1 || d->rows > 512 || d->questions < 1 || d->questions > d->rows ||
        d->vocab < 1 || d->labels < 2 || d->labels > 1024) return 0;
    json_object *o = json_object_object_get(m, "offsets");
    if (!json_object_is_type(o, json_type_object)) return 0;
    d->tokens = region(d,o,"token_rows",4*d->rows);
    d->positions = region(d,o,"positions",4*d->rows);
    d->ranges = region(d,o,"full_ranges",16*d->rows);
    d->answers = region(d,o,"answer_rows",4*d->questions);
    d->scores = region(d,o,"scores",2*d->questions*d->labels);
    return d->tokens && d->positions && d->ranges && d->answers && d->scores;
}

static int prepare_input(Decision *d, json_object *obj) {
    if (!json_object_is_type(obj,json_type_object) || json_object_object_length(obj)!=1) return 400;
    json_object *state = json_object_object_get(obj,"state");
    if (state && d->bpe && json_object_is_type(state,json_type_string)) {
        int n = d->prepare(d->bpe,json_object_get_string(state),json_object_get_string_len(state),
                           d->identity,d->rows,d->questions,d->tokens,d->positions,d->ranges,d->answers);
        return n > 0 ? 0 : 400;
    }
    json_object *reads = json_object_object_get(obj,"reads");
    if (!json_object_is_type(reads,json_type_array) || json_object_array_length(reads)!=(size_t)d->questions) return 400;
    int end = 0;
    for (int q = 0; q < d->questions; q++) {
        json_object *read = json_object_array_get_idx(reads,q);
        if (!json_object_is_type(read,json_type_array)) return 400;
        size_t len = json_object_array_length(read);
        if (!len || len > (size_t)(d->rows-end)) return 400;
        int start = end;
        end += (int)len;
        for (int i = start; i < end; i++) {
            json_object *id = json_object_array_get_idx(read,i-start);
            if (!json_object_is_type(id,json_type_int)) return 400;
            int64_t token = json_object_get_int64(id);
            if (token < 0 || token >= d->vocab) return 400;
            d->tokens[i] = (int32_t)token;
            d->positions[i] = i-start;
            d->ranges[4*i] = start;
            for (int j=1;j<4;j++) d->ranges[4*i+j] = end;
        }
        d->answers[q] = end-1;
    }
    return end == d->rows ? 0 : 400;
}

static int score(void *opaque, json_object *obj, json_object **response) {
    Decision *d = opaque;
    if (prepare_input(d,obj)) return 400;
    if (d->run(d->arena,d->size)) return 500;
    json_object *rows = json_object_new_array();
    for (int i=0;i<d->questions;i++) {
        json_object *row = json_object_new_array();
        json_object_array_add(rows,row);
        for (int j=0;j<d->labels;j++) {
            uint32_t bits = (uint32_t)d->scores[i*d->labels+j]<<16;
            float value;
            memcpy(&value,&bits,4);
            if (!isfinite(value)) { json_object_put(rows); return 500; }
            json_object_array_add(row,json_object_new_double(value));
        }
    }
    *response = json_object_new_object();
    json_object_object_add(*response,"logits",rows);
    return 200;
}

static int line_score(Decision *d, const char *s, size_t length) {
    if (length > 65536 || memchr(s,0,length)) return 1;
    struct json_tokener *tok = json_tokener_new();
    if (!tok) return 1;
    json_tokener_set_flags(tok, JSON_TOKENER_STRICT | JSON_TOKENER_VALIDATE_UTF8);
    json_object *request = json_tokener_parse_ex(tok,s,(int)length), *response = NULL;
    int valid = json_tokener_get_error(tok)==json_tokener_success && json_tokener_get_parse_end(tok)==length;
    int status = valid ? score(d,request,&response) : 400;
    json_tokener_free(tok);
    json_object_put(request);
    puts(status==200 ? json_object_to_json_string(response) : "{\"error\":\"decision request failed\"}");
    fflush(stdout);
    json_object_put(response);
    return status!=200;
}

int ck_decision_host_v8(const char *dir, const char *request, int port) {
    Decision d = {0};
    int rc=1, file=-1, so=-1;
    void *lib=NULL, *text=NULL;
    int adapter=-1;
    json_object *m=NULL;
    char path[4096];
    if (snprintf(path,sizeof(path),"%s/decision.json",dir)>=(int)sizeof(path)) goto done;
    m=json_object_from_file(path);
    if (!json_object_is_type(m,json_type_object)) goto done;
    if (snprintf(path,sizeof(path),"%s/arena.bin",dir)>=(int)sizeof(path)) goto done;
    file=open(path,O_RDONLY);
    struct stat st;
    if (file<0 || fstat(file,&st) || st.st_size<=0 ||
        st.st_size!=json_object_get_int64(json_object_object_get(m,"arena_bytes")) ||
        !digest(file,m,"arena_sha256")) goto done;
    d.size=(size_t)st.st_size;
    d.arena=mmap(NULL,d.size,PROT_READ|PROT_WRITE,MAP_PRIVATE,file,0);
    if (d.arena==MAP_FAILED) goto done;
    if (snprintf(path,sizeof(path),"%s/generated.so",dir)>=(int)sizeof(path)) goto done;
    so=open(path,O_RDONLY);
    if (so<0 || !digest(so,m,"library_sha256")) goto done;
    const char *identity = NULL;
    lib=ck_load_decision_v8(so, &identity, &d.run);
    if (!lib || !matches(m,"identity",identity) || !bind_plan(&d,m)) goto done;
    if (json_object_object_get_ex(m,"text_sha256",NULL)) {
        if (snprintf(path,sizeof(path),"%s/text.so",dir)>=(int)sizeof(path)) goto done;
        adapter=open(path,O_RDONLY);
        if (adapter<0 || !digest(adapter,m,"text_sha256")) goto done;
        snprintf(path,sizeof(path),"/proc/self/fd/%d",adapter);
        text=dlopen(path,RTLD_NOW|RTLD_LOCAL);
        if (!text) goto done;
        CKTrueBPE *(*init)(void)=dlsym(text,"ck_text_open");
        d.release=dlsym(text,"ck_true_bpe_free");
        d.prepare=dlsym(text,"ck_text_prepare");
        d.identity=identity;
        if (!init || !d.release || !d.prepare || !(d.bpe=init())) goto done;
    }
    if (port) rc=ck_http_decision_v8(&d,score,port);
    else if (request) rc=line_score(&d,request,strlen(request));
    else {
        char *line=NULL;
        size_t cap=0;
        ssize_t n;
        rc=0;
        while ((n=getline(&line,&cap,stdin))>=0) {
            if (n && line[n-1]=='\n') n--;
            if (n==5 && !memcmp(line,"/exit",5)) break;
            if (line_score(&d,line,(size_t)n)) rc=1;
        }
        free(line);
    }
done:
    if (rc) fprintf(stderr,"Unable to load decision package or score request\n");
    if (d.bpe) d.release(d.bpe);
    if (text) dlclose(text);
    if (adapter>=0) close(adapter);
    if (lib) dlclose(lib);
    if (d.arena && d.arena!=MAP_FAILED) munmap(d.arena,d.size);
    if (file>=0) close(file);
    if (so>=0) close(so);
    json_object_put(m);
    return rc;
}
