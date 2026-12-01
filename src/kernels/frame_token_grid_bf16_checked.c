#include <stddef.h>
#include <stdint.h>
#include <string.h>

static int valid(const uint16_t *p, size_t elements)
{
    return p && (uintptr_t)p % sizeof(*p) == 0 &&
           elements <= (UINTPTR_MAX - (uintptr_t)p)/sizeof(*p);
}

static int overlaps(const uint16_t *a, size_t n, const uint16_t *b, size_t m)
{
    return (uintptr_t)a < (uintptr_t)b+m*sizeof(*b) &&
           (uintptr_t)b < (uintptr_t)a+n*sizeof(*a);
}

int ck_frame_token_grid_bf16_checked(const uint16_t *grid, const uint16_t *newline,
    const uint16_t *separator, uint16_t *out, size_t input_elements, size_t output_elements,
    size_t height, size_t width, size_t channels)
{
    if (!height || height > 64 || !width || width > 64 || !channels || channels > 4096 ||
        input_elements != height*width*channels ||
        output_elements != (height*(width+1)+1)*channels)
        return -2;
    if (!valid(grid,input_elements) || !valid(newline,channels) || !valid(separator,channels) ||
        !valid(out,output_elements) || overlaps(out,output_elements,grid,input_elements) ||
        overlaps(out,output_elements,newline,channels) || overlaps(out,output_elements,separator,channels))
        return -1;
    for (size_t y = 0; y < height; ++y) {
        memcpy(out+y*(width+1)*channels,grid+y*width*channels,width*channels*sizeof(*grid));
        memcpy(out+(y*(width+1)+width)*channels,newline,channels*sizeof(*newline));
    }
    memcpy(out+height*(width+1)*channels,separator,channels*sizeof(*separator));
    return 0;
}
