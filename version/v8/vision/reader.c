/* Native host for trusted, compiled five-stage image reader packages.
 * All neural computation stays inside the generated entries. Single caller. */
#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <fcntl.h>
#include <json-c/json.h>
#include <math.h>
#include <ctype.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum { WIDTH=1280, ROT=64, LAYERS=12, VOCAB=129280, ROW=WIDTH*2 };
typedef struct {
    void *lib;
    uint8_t *base;
    size_t size;
    int (*run)(uint8_t *, size_t);
    json_object *buffers;
} Stage;

typedef struct {
    Stage stage[5];
    json_object *config, *pieces;
    int side, border, svg, rows, budget, window;
    uint16_t *embedding, *rotation;
    uint16_t *history[2*LAYERS], *fresh[2*LAYERS], *initial[2*LAYERS];
} Reader;

static json_object *field(json_object *obj, const char *key) {
    json_object *value = NULL;
    if (json_object_is_type(obj, json_type_object)) json_object_object_get_ex(obj,key,&value);
    return value;
}
static const char *string(json_object *obj, const char *key) {
    json_object *v = field(obj,key);
    return json_object_is_type(v,json_type_string) ? json_object_get_string(v) : "";
}
static int path(char *out, const char *root, const char *name, const char *suffix) {
    int n = snprintf(out,4096,"%s/%s%s",root,name,suffix);
    return n > 0 && n < 4096;
}
static void *map_file(const char *file, size_t bytes, int writable) {
    struct stat st;
    int fd=open(file,O_RDONLY);
    if (fd<0) return NULL;
    void *p=MAP_FAILED;
    if (!fstat(fd,&st) && S_ISREG(st.st_mode) && st.st_size >= (off_t)bytes)
        p=mmap(NULL,bytes,PROT_READ|(writable?PROT_WRITE:0),MAP_PRIVATE,fd,0);
    close(fd);
    return p==MAP_FAILED ? NULL : p;
}
static void *buffer(Stage *s, const char *name, size_t bytes) {
    json_object *b=field(s->buffers,name);
    if (!json_object_is_type(b,json_type_array) || json_object_array_length(b)!=2) return NULL;
    size_t off=json_object_get_uint64(json_object_array_get_idx(b,0));
    size_t size=json_object_get_uint64(json_object_array_get_idx(b,1));
    if (size!=bytes || off%4 || off>s->size || bytes>s->size-off) return NULL;
    return s->base+off;
}
typedef void *(*OpenLibrary)(const char *);
typedef bool (*Resolve)(void *,const char *,void **,bool);
static int load(Stage *s, const char *root, const char *name, json_object *desc,
                OpenLibrary open_library, Resolve resolve) {
    char file[4096];
    if (!path(file,root,name,".so")) return 0;
    s->lib=open_library(file);
    const char *(*identity)(void)=NULL;
    if (!s->lib || !resolve(s->lib,"ck_checked_bundle_build_identity",(void **)&identity,true) ||
        !identity() || strcmp(identity(),string(desc,"identity")) ||
        !resolve(s->lib,string(desc,"entry"),(void **)&s->run,true)) return 0;
    s->size=json_object_get_uint64(field(desc,"size"));
    s->buffers=field(desc,"buffers");
    if (!s->run || !s->size || s->size>(UINT64_C(1)<<36) ||
        !path(file,root,!strcmp(name,"step")?"prefill":name,".arena")) return 0;
    s->base=map_file(file,s->size,1);
    return s->base!=NULL;
}
void ck_reader_close(void *handle) {
    Reader *r=handle;
    if (!r) return;
    for (int i=0;i<5;i++) {
        Stage *s=r->stage+i;
        if (s->base) munmap(s->base,s->size);
        if (s->lib) dlclose(s->lib);
    }
    if (r->embedding) munmap(r->embedding,(size_t)VOCAB*ROW);
    if (r->rotation) munmap(r->rotation,(r->rows+r->budget)*ROT*4);
    json_object_put(r->config);
    json_object_put(r->pieces);
    free(r);
}
void *ck_reader_open(const char *root, OpenLibrary open_library, Resolve resolve) {
    Reader *r=calloc(1,sizeof(*r));
    if (!r) return NULL;
    char file[4096];
    if (!path(file,root,"reader",".json") || !(r->config=json_object_from_file(file))) goto fail;
    json_object *c=r->config, *prompt=field(c,"prompt");
    const char *task=string(c,"task");
    r->svg=!strcmp(task,"svg");
    r->side=json_object_get_int(field(c,"size"));
    r->border=json_object_get_int(field(c,"border"));
    r->rows=json_object_get_int(field(c,"rows"));
    r->window=json_object_get_int(field(c,"window"));
    r->budget=json_object_get_int(field(c,"budget"));
    if (json_object_get_int(field(c,"version"))!=1 || json_object_get_int(field(c,"vocab"))!=VOCAB ||
        (!r->svg && strcmp(task,"ocr") && strcmp(task,"document")) ||
        (r->side!=1024 && !(r->svg && r->side==2048)) || (r->border && (r->svg || r->border!=128)) ||
        r->budget<1 || r->budget>8192 || r->window!=(r->svg?r->budget:128) ||
        !json_object_is_type(prompt,json_type_array) || json_object_array_length(prompt)>32 ||
        r->rows!=(r->side==1024?274:1058)+(int)json_object_array_length(prompt)) goto fail;
    if (!path(file,root,"pieces",".json") || !(r->pieces=json_object_from_file(file)) ||
        !json_object_is_type(r->pieces,json_type_array) || json_object_array_length(r->pieces)!=VOCAB ||
        !path(file,root,"embedding",".bin") || !(r->embedding=map_file(file,(size_t)VOCAB*ROW,0)) ||
        !path(file,root,"rotation",".bin") || !(r->rotation=map_file(file,(r->rows+r->budget)*ROT*4,0))) goto fail;
    const char *names[]={"sam","clip","bridge","prefill","step"};
    for (int i=0;i<5;i++)
        if (!load(r->stage+i,root,names[i],field(field(c,"stages"),names[i]),open_library,resolve)) goto fail;
    for (int i=0;i<2*LAYERS;i++) {
        char prefix[32]="", key[64];
        if (i/2) snprintf(prefix,sizeof prefix,"layer_%d__",i/2);
        snprintf(key,sizeof key,"%s%s",prefix,i%2?"v":"positioned_k");
        r->initial[i]=buffer(r->stage+3,key,r->rows*ROW);
        r->fresh[i]=buffer(r->stage+4,key,ROW);
        snprintf(key,sizeof key,"%spast_%s",prefix,i%2?"value":"key");
        r->history[i]=buffer(r->stage+4,key,(r->rows+r->window)*ROW);
        if (!r->initial[i] || !r->fresh[i] || !r->history[i]) goto fail;
    }
    return r;
fail:
    ck_reader_close(r);
    return NULL;
}

/* Pillow-compatible separable bicubic resampling with a byte boundary after
 * each pass. Downsampling expands the filter support before normalization. */
static double cubic(double x) {
    x=fabs(x);
    if (x<1) return ((1.5*x-2.5)*x)*x+1;
    return x<2 ? (((x-5)*x+8)*x-4)*-.5 : 0;
}
static void resize_axis(const uint8_t *in, uint8_t *out, int source, int target,
                        int lines, int vertical) {
    double scale=(double)source/target, filter=fmax(1,scale);
    for (int i=0;i<target;i++) {
        double center=(i+.5)*scale, total=0;
        int start=fmax(0,(int)(center-2*filter+.5));
        int end=fmin(source,(int)(center+2*filter+.5));
        for (int j=start;j<end;j++) total+=cubic((j-center+.5)/filter);
        int weights[4352];
        for (int j=start;j<end;j++)
            weights[j-start]=(int)round(cubic((j-center+.5)/filter)/total*4194304);
        for (int line=0;line<lines;line++) {
            const uint8_t *src=in+3*(vertical?line:line*source);
            uint8_t *dst=out+3*(vertical?i*lines+line:line*target+i);
            int sum[3]={2097152,2097152,2097152};
            for (int j=start;j<end;j++)
                for (int k=0;k<3;k++) sum[k]+=weights[j-start]*src[3*j*(vertical?lines:1)+k];
            for (int k=0;k<3;k++) {
                int value=sum[k]>>22;
                dst[k]=value<0?0:value>255?255:value;
            }
        }
    }
}
/* P6 with 8-bit channels. Never skip whitespace inside the raster. */
static int number(const uint8_t **cursor, const uint8_t *end) {
    const uint8_t *p=*cursor;
    while (p<end && isspace(*p)) ++p;
    if (p==end || !isdigit(*p)) return -1;
    int value=0;
    while (p<end && isdigit(*p)) {
        value=value*10+(*p++-'0');
        if (value>4096) return -1;
    }
    if (p==end || !isspace(*p)) return -1;
    *cursor=p+1;
    return value;
}
static uint8_t *decode(const Reader *r, const uint8_t *data, size_t bytes, int *width, int *height) {
    if (bytes<3 || memcmp(data,"P6",2) || !isspace(data[2])) return NULL;
    const uint8_t *p=data+3, *end=data+bytes;
    int w=number(&p,end);
    int h=number(&p,end);
    if (w<1 || h<1 || number(&p,end)!=255 || (size_t)(end-p)!=(size_t)w*h*3) return NULL;
    *width=w;
    *height=h+2*r->border;
    size_t size=w*(*height)*3;
    uint8_t *base=malloc(size);
    if (!base) return NULL;
    memset(base,250,size);
    memcpy(base+w*r->border*3,p,w*h*3);
    return base;
}
static int prepare(const Reader *r, const uint8_t *data, size_t bytes, uint8_t *rgb) {
    if (!bytes || bytes>8388608) return 0;
    int w,height,side=r->side;
    uint8_t *base=decode(r,data,bytes,&w,&height), *tmp=NULL, *resized=NULL;
    if (!base) return 0;
    int ok=0;
    int tw=w>=height?side:(int)nearbyint((double)w/height*side);
    int th=w>=height?(int)nearbyint((double)height/w*side):side;
    if (tw<1 || th<1) goto done;
    tmp=malloc(tw*height*3);
    resized=malloc(tw*th*3);
    if (!tmp || !resized) goto done;
    resize_axis(base,tmp,w,tw,height,0);
    resize_axis(tmp,resized,height,th,tw,1);
    memset(rgb,127,side*side*3);
    int left=(int)nearbyint((side-tw)*.5), top=(int)nearbyint((side-th)*.5);
    for (int i=0;i<th;i++) memcpy(rgb+((top+i)*side+left)*3,resized+i*tw*3,tw*3);
    ok=1;
done:
    free(base); free(tmp); free(resized);
    return ok;
}
static int transfer(Stage *from, const char *src, Stage *to, const char *dst, size_t bytes) {
    void *a=buffer(from,src,bytes), *b=buffer(to,dst,bytes);
    if (!a || !b) return 0;
    memcpy(b,a,bytes);
    return 1;
}
static int evaluate(Stage *stage) {
    return stage->run(stage->base,stage->size)==0;
}
static int greedy(Stage *s) {
    float *logits=buffer(s,"logits",VOCAB*sizeof(float));
    if (!logits) return -1;
    int best=0;
    for (int i=0;i<VOCAB;i++) {
        if (!isfinite(logits[i])) return -1;
        if (logits[i]>logits[best]) best=i;
    }
    return best;
}
static int positions(Reader *r, Stage *s, int start, int count) {
    size_t bytes=count*ROT*2;
    void *cosine=buffer(s,"cosine",bytes), *sine=buffer(s,"sine",bytes);
    if (!cosine || !sine) return 0;
    memcpy(cosine,r->rotation+start*ROT,bytes);
    memcpy(sine,r->rotation+(r->rows+r->budget+start)*ROT,bytes);
    return 1;
}
static int infer(Reader *r, int *ids) {
    Stage *sam=r->stage,*clip=sam+1,*bridge=sam+2,*pre=sam+3,*step=sam+4;
    int grid=r->side/64, prefix=grid*(grid+1)+1, rows=r->rows, cap=rows+r->window;
    size_t features=grid*grid*1024*2;
    if (!evaluate(sam) || !transfer(sam,"sam_features",clip,"sam_features",features) ||
        !evaluate(clip) || !transfer(clip,"clip_with_class",bridge,"clip_with_class",features+2048) ||
        !transfer(sam,"sam_features",bridge,"sam",features) || !evaluate(bridge)) return 0;
    uint8_t *hidden=buffer(pre,"hidden",rows*ROW), *image=buffer(bridge,"prefix",prefix*ROW);
    int32_t *ranges=buffer(pre,"ranges",rows*16);
    if (!hidden || !image || !ranges || !positions(r,pre,0,rows)) return 0;
    memcpy(hidden,r->embedding,ROW);
    memcpy(hidden+ROW,image,prefix*ROW);
    json_object *prompt=field(r->config,"prompt");
    for (int i=prefix+1;i<rows;i++) {
        int id=json_object_get_int(json_object_array_get_idx(prompt,i-prefix-1));
        if (id<0 || id>=VOCAB) return 0;
        memcpy(hidden+i*ROW,r->embedding+id*WIDTH,ROW);
    }
    for (int i=0;i<rows;i++) {
        int32_t spans[]={0,i+1,rows,rows};
        memcpy(ranges+4*i,spans,sizeof spans);
    }
    if (!evaluate(pre)) return 0;
    for (int i=0;i<2*LAYERS;i++) {
        memcpy(r->history[i],r->initial[i],rows*ROW);
        memset(r->history[i]+rows*WIDTH,0,r->window*ROW);
    }
    ids[0]=greedy(pre);
    hidden=buffer(step,"hidden",ROW);
    ranges=buffer(step,"ranges",16);
    int32_t *indices=r->svg?NULL:buffer(step,"cache_indices",cap*4);
    if (!hidden || !ranges || (!r->svg && !indices)) return 0;
    int count=1;
    while (count<r->budget && ids[count-1]!=1) {
        int n=count-1, slot=rows+n%r->window;
        if (ids[n]<0 || !positions(r,step,rows+n,1)) return 0;
        memcpy(hidden,r->embedding+ids[n]*WIDTH,ROW);
        ranges[0]=0;
        ranges[1]=r->svg?slot:(rows+n+1<cap?rows+n+1:cap);
        ranges[2]=cap;
        ranges[3]=cap+r->svg;
        if (indices) {
            for (int i=0;i<cap;i++) indices[i]=i;
            indices[slot]=cap;
        }
        if (!evaluate(step)) return 0;
        for (int i=0;i<2*LAYERS;i++) memcpy(r->history[i]+slot*WIDTH,r->fresh[i],ROW);
        ids[count++]=greedy(step);
    }
    return ids[count-1]<0?0:count;
}

static int digit(char c) {
    if (c>='0' && c<='9') return c-'0';
    return c>='a' && c<='f'?c-'a'+10:-1;
}
/* Emit JSON, never active SVG content. Caller releases the response with free(). */
int ck_reader_image(void *handle, const uint8_t *data, size_t size, char **response) {
    Reader *r=handle;
    *response=NULL;
    uint8_t *rgb=buffer(r->stage,"rgb",r->side*r->side*3);
    if (!rgb) return 500;
    if (!prepare(r,data,size,rgb)) return 400;
    int ids[8192], count=infer(r,ids);
    if (!count) return 500;
    json_object *obj=json_object_new_object(), *tokens=json_object_new_array();
    char *text=malloc(4194304);
    int length=0, status=500;
    json_object_object_add(obj,"token_ids",tokens);
    if (!text) goto done;
    for (int i=0;i<count;i++) {
        json_object *item=json_object_array_get_idx(r->pieces,ids[i]);
        if (!json_object_is_type(item,json_type_string)) goto done;
        const char *hex=json_object_get_string(item);
        int n=json_object_get_string_len(item);
        if (n%2 || n/2>4194304-length) goto done;
        for (int j=0;j<n;j+=2) {
            int hi=digit(hex[j]), lo=digit(hex[j+1]);
            if (hi<0 || lo<0) goto done;
            text[length++]=(char)(hi*16+lo);
        }
        json_object_array_add(tokens,json_object_new_int(ids[i]));
    }
    json_object_object_add(obj,"text",json_object_new_string_len(text,length));
    json_object_object_add(obj,"token_count",json_object_new_int(count));
    json_object_object_add(obj,"task",json_object_new_string(string(r->config,"task")));
    json_object_object_add(obj,"stop",json_object_new_string(ids[count-1]==1?"eos":"budget"));
    *response=strdup(json_object_to_json_string_ext(obj,JSON_C_TO_STRING_PLAIN));
    if (*response) status=200;
done:
    free(text);
    json_object_put(obj);
    return status;
}
