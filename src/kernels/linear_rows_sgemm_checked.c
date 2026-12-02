/* Explicit LP64 CBLAS row-major projection. BLAS owns the FP32 reduction. */
#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef void (*sgemm_fn)(int, int, int, int, int, int, float, const float *,
                         int, const float *, int, float, float *, int);
static sgemm_fn sgemm;
static pthread_once_t once = PTHREAD_ONCE_INIT;

static void bind_sgemm(void)
{
    const char *path = getenv("CK_BLAS_LIBRARY");
    if (!path || !*path) return;
    void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (handle) {
        void *symbol = dlsym(handle, "cblas_sgemm");
        memcpy(&sgemm, &symbol, sizeof(sgemm));
        if (!sgemm) dlclose(handle);
    }
}

static int valid_region(const float *p, size_t count)
{
    return p && (uintptr_t)p % _Alignof(float) == 0 &&
        count <= (UINTPTR_MAX - (uintptr_t)p) / sizeof(float);
}

static int intersects(const float *a, size_t an, const float *b, size_t bn)
{
    return (uintptr_t)a < (uintptr_t)b + bn*sizeof(float) &&
           (uintptr_t)b < (uintptr_t)a + an*sizeof(float);
}

int ck_linear_rows_sgemm_checked(const float *x, size_t xn, const float *w, size_t wn,
    const float *bias, size_t bn, float *out, size_t on, float *stage, size_t sn,
    size_t m, size_t k, size_t n)
{
    if (!m || !k || !n || m > INT_MAX || n > INT_MAX || k > INT_MAX ||
        m > xn/k || n > wn/k || n > bn || m > on/n || m > sn/n ||
        !valid_region(x,xn) || !valid_region(w,wn) || !valid_region(bias,bn) ||
        !valid_region(out,on) || !valid_region(stage,sn)) return -2;
    if (intersects(out,on,stage,sn) || intersects(stage,sn,x,xn) ||
        intersects(stage,sn,w,wn) || intersects(stage,sn,bias,bn) ||
        intersects(out,on,x,xn) || intersects(out,on,w,wn) ||
        intersects(out,on,bias,bn)) return -2;
    pthread_once(&once, bind_sgemm);
    if (!sgemm) return -4;
    /* RowMajor, NoTrans, Trans. beta=0 permits uninitialized scratch. */
    sgemm(101,111,112,(int)m,(int)n,(int)k,1.0f,x,(int)k,w,(int)k,0.0f,stage,(int)n);
    for (size_t i=0; i<m; ++i)
        for (size_t j=0; j<n; ++j) {
            float v = stage[i*n+j] + bias[j];
            if (!isfinite(v)) return -1;
            stage[i*n+j] = v;
        }
    memcpy(out,stage,m*n*sizeof(float));
    return 0;
}
