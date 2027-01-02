/*
 * Strict C11 ASan/UBSan bridge test verifying NanoAttention's single C11 compilation
 * unit (`lib/mongrelkv_impl.c`) against canonical `mongrelkv.h` and conformance fixtures.
 */
#define _POSIX_C_SOURCE 200809L
#include "mongrelkv.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(cond, msg) do { \
    g_checks++; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__); \
        g_failed++; \
    } \
} while (0)

static uint8_t *read_all(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (n != (size_t)sz) { free(buf); return NULL; }
    buf[n] = 0;
    *out_len = n;
    return buf;
}

static void check_positive_fixtures(const char *dir) {
    static const char *const mkkv_files[] = {
        "positive/mkkv_v1_bf16.mkkv",
        "positive/mkkv_v1_int8_g32.mkkv",
        "positive/mkkv_v1_int4_g32.mkkv",
        "positive/mkkv_v1_fa_plus_22_int4.mkkv",
        "positive/mkkv_v2_mixed_l23q8_restq4.mkkv",
    };
    static const char *const mhsp_files[] = {
        "positive/mhsp_v1.mhsp",
        "positive/mhsp_v2_int8_g32.mhsp",
        "positive/mhsp_v2_bf16.mhsp",
    };
    static const char *const chsp_files[] = {
        "positive/chsp_v1.chsp",
        "positive/chsp_v2_int8_g32.chsp",
        "positive/chsp_v2_bf16.chsp",
    };
    char path[1024];

    for (size_t i = 0; i < sizeof(mkkv_files) / sizeof(mkkv_files[0]); ++i) {
        snprintf(path, sizeof(path), "%s/%s", dir, mkkv_files[i]);
        size_t len = 0;
        uint8_t *buf = read_all(path, &len);
        CHECK(buf != NULL, mkkv_files[i]);
        if (!buf) continue;
        mk_mkkv_page_t p;
        mk_status_t st = mk_mkkv_parse(buf, len, 0, &p);
        CHECK(st == MK_OK, "mk_mkkv_parse positive");
        if (st == MK_OK) {
            for (size_t li = 0; li < p.n_layers; ++li) {
                size_t elems = (size_t)p.n_tokens * (size_t)p.n_kv_heads * (size_t)p.layers[li].head_dim;
                float *k = (float *)malloc(elems * sizeof(float));
                float *v = (float *)malloc(elems * sizeof(float));
                CHECK(k != NULL && v != NULL, "alloc kv");
                if (k && v) {
                    CHECK(mk_mkkv_dequantize_layer(&p, li, k, v, elems) == MK_OK, "mkkv dequant");
                }
                free(k);
                free(v);
            }
            mk_mkkv_page_free(&p);
        }
        free(buf);
    }

    for (size_t i = 0; i < sizeof(mhsp_files) / sizeof(mhsp_files[0]); ++i) {
        snprintf(path, sizeof(path), "%s/%s", dir, mhsp_files[i]);
        size_t len = 0;
        uint8_t *buf = read_all(path, &len);
        CHECK(buf != NULL, mhsp_files[i]);
        if (!buf) continue;
        mk_mhsp_page_t p;
        mk_status_t st = mk_mhsp_decode(buf, len, &p);
        CHECK(st == MK_OK, "mk_mhsp_decode positive");
        if (st == MK_OK) mk_mhsp_page_free(&p);
        free(buf);
    }

    for (size_t i = 0; i < sizeof(chsp_files) / sizeof(chsp_files[0]); ++i) {
        snprintf(path, sizeof(path), "%s/%s", dir, chsp_files[i]);
        size_t len = 0;
        uint8_t *buf = read_all(path, &len);
        CHECK(buf != NULL, chsp_files[i]);
        if (!buf) continue;
        mk_chsp_page_t p;
        mk_status_t st = mk_chsp_decode(buf, len, &p);
        CHECK(st == MK_OK && p.header.rope_dim == 0, "mk_chsp_decode positive");
        if (st == MK_OK) mk_chsp_page_free(&p);
        free(buf);
    }
}

static void check_security_and_rope(const char *dir) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/security/golden_manifest.json", dir);
    size_t len = 0;
    uint8_t *mjson = read_all(path, &len);
    CHECK(mjson != NULL, "golden_manifest.json");
    if (mjson) {
        const char *good_key = "mindfall-hmac-golden-key";
        const char *bad_key = "wrong-hmac-key";
        CHECK(mk_verify_manifest_json_hmac(mjson, len, (const uint8_t *)good_key, strlen(good_key)) == MK_OK, "golden hmac ok");
        CHECK(mk_verify_manifest_json_hmac(mjson, len, (const uint8_t *)bad_key, strlen(bad_key)) != MK_OK, "golden hmac bad key");
        free(mjson);
    }

    float key_prop[8] = { 1.0f, 0.5f, -0.25f, 0.75f, 0.125f, -0.5f, 0.25f, 0.9f };
    float orig_prop[8];
    memcpy(orig_prop, key_prop, sizeof(orig_prop));
    mk_rope_params_t rp = {
        .style = MK_ROPE_PROPORTIONAL,
        .head_dim = 8,
        .rope_dim = 4,
        .rope_base = 1000000.0,
        .freq_scale = 1.0,
        .has_k_norm_after_rope = 0,
        .ext_factor = 0.0,
        .freq_factors = NULL,
    };
    CHECK(mk_rope_rebase_keys_f32(key_prop, 1, 64, &rp) == MK_OK, "rope proportional rebase ok");
    CHECK(memcmp(&key_prop[2], &orig_prop[2], 2 * sizeof(float)) == 0 &&
          memcmp(&key_prop[6], &orig_prop[6], 2 * sizeof(float)) == 0, "rope proportional unrotated lanes bit-exact");

    float key_neox[8] = { 1.0f, 0.5f, -0.25f, 0.75f, 0.125f, -0.5f, 0.25f, 0.9f };
    float orig_tail[4];
    memcpy(orig_tail, key_neox + 4, sizeof(orig_tail));
    rp.style = MK_ROPE_NEOX;
    CHECK(mk_rope_rebase_keys_f32(key_neox, 1, 64, &rp) == MK_OK, "rope neox rebase ok");
    CHECK(memcmp(key_neox + 4, orig_tail, sizeof(orig_tail)) == 0, "rope neox unrotated tail bit-exact");
    rp.has_k_norm_after_rope = 1;
    CHECK(mk_rope_rebase_keys_f32(key_neox, 1, 64, &rp) == MK_ERR_UNSUPPORTED, "rope post-norm reject");
    rp.has_k_norm_after_rope = 0;
    rp.ext_factor = 2.0;
    CHECK(mk_rope_rebase_keys_f32(key_neox, 1, 64, &rp) == MK_ERR_UNSUPPORTED, "rope yarn ext_factor reject");

    char root[128];
    snprintf(root, sizeof(root), "/tmp/nano_c_bridge_%ld", (long)getpid());
    mkdir(root, 0700);
    char okf[256], linkf[256], fifof[256];
    snprintf(okf, sizeof(okf), "%s/ok.mkkv", root);
    snprintf(linkf, sizeof(linkf), "%s/link.mkkv", root);
    snprintf(fifof, sizeof(fifof), "%s/pipe.fifo", root);
    unlink(okf); unlink(linkf); unlink(fifof);
    int fd = open(okf, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd >= 0) {
        ssize_t wr = write(fd, "MKKV", 4);
        CHECK(wr == 4, "write ok.mkkv");
        close(fd);
    }
    CHECK(symlink(okf, linkf) == 0, "symlink setup");
    CHECK(mkfifo(fifof, 0600) == 0, "mkfifo setup");

    uint8_t *out = NULL;
    size_t out_len = 0;
    CHECK(mk_read_file_confined(root, "ok.mkkv", 1024, &out, &out_len) == MK_OK && out_len == 4, "confined ok");
    mk_free(out);
    out = NULL;
    CHECK(mk_read_file_confined(root, "link.mkkv", 1024, &out, &out_len) == MK_ERR_SECURITY, "confined symlink reject");
    CHECK(mk_read_file_confined(root, "pipe.fifo", 1024, &out, &out_len) == MK_ERR_SECURITY, "confined fifo reject");
    CHECK(mk_read_file_confined(root, "../etc/passwd", 1024, &out, &out_len) == MK_ERR_SECURITY, "confined traversal reject");

    unlink(okf); unlink(linkf); unlink(fifof); rmdir(root);
}

int main(int argc, char **argv) {
    const char *dir = (argc > 1) ? argv[1] : "../mongrelkv/conformance";
    check_positive_fixtures(dir);
    check_security_and_rope(dir);
    printf("nanoattention C11 MongrelKV bridge: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
