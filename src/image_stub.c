#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

int fm_load_image_rgba(const char* path, uint8_t** out_rgba, uint32_t* out_w, uint32_t* out_h) {
    (void)path; (void)out_rgba; (void)out_w; (void)out_h;
    return 0;
}

int fm_load_image_rgba_bytes(const uint8_t* data, size_t len, uint8_t** out_rgba, uint32_t* out_w, uint32_t* out_h) {
    (void)data; (void)len; (void)out_rgba; (void)out_w; (void)out_h;
    return 0;
}

int fm_load_image_rgba_url(const char* url, uint8_t** out_rgba, uint32_t* out_w, uint32_t* out_h) {
    (void)url; (void)out_rgba; (void)out_w; (void)out_h;
    return 0;
}

void fm_free_image(uint8_t* pixels) {
    free(pixels);
}
