#ifndef NANO_H
#define NANO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NanoSession NanoSession;

typedef struct NanoConfig {
    uint32_t context;
    uint32_t batch;
    const char *preset;
    int32_t use_tokenizer;
} NanoConfig;

typedef struct NanoStats {
    uint32_t prompt_tokens;
    uint32_t generated_tokens;
    uint32_t position;
    double load_ms;
    double prefill_ms;
    double decode_ms;
    uint64_t dispatches;
} NanoStats;

typedef struct NanoImageInput {
    /* Local path, file://, data:...;base64,..., or http(s):// URL (NULL when using bytes). */
    const char *source;
    /* Encoded image bytes (PNG/JPEG/WebP/HEIC/etc.), NULL when using source. */
    const uint8_t *bytes;
    size_t bytes_len;
} NanoImageInput;

/* Return 0 to continue generation, non-zero to stop early. */
typedef int (*NanoTokenCallback)(
    uint32_t token_id,
    const char *utf8_piece,
    size_t piece_len,
    void *user_data);

const char *nano_version(void);
const char *nano_last_error(void);

NanoSession *nano_open(const char *checkpoint_dir, const NanoConfig *config);
void nano_close(NanoSession *session);

const char *nano_device_name(const NanoSession *session);
const char *nano_model_type(const NanoSession *session);
int nano_has_vision(const NanoSession *session);

/* Attach a DFlash 2 speculative draft checkpoint directory (greedy decode, single-sync pipelined).
 * Passing NULL detaches any active draft model. Returns 0 on success, -1 on error. */
int nano_attach_draft(NanoSession *session, const char *draft_dir);
int nano_has_draft(const NanoSession *session);

int nano_reset(NanoSession *session);

int nano_generate_tokens(
    NanoSession *session,
    const uint32_t *prompt_tokens,
    size_t prompt_len,
    uint32_t max_tokens,
    NanoTokenCallback cb,
    void *user_data,
    NanoStats *out_stats);

int nano_generate_tokens_with_images(
    NanoSession *session,
    const uint32_t *prompt_tokens,
    size_t prompt_len,
    const NanoImageInput *images,
    size_t image_count,
    uint32_t max_image_tokens,
    uint32_t max_tokens,
    NanoTokenCallback cb,
    void *user_data,
    NanoStats *out_stats);

int nano_generate_text(
    NanoSession *session,
    const char *system_prompt,
    const char *user_prompt,
    int32_t raw_prompt,
    uint32_t max_tokens,
    NanoTokenCallback cb,
    void *user_data,
    NanoStats *out_stats);

int nano_generate_multimodal(
    NanoSession *session,
    const char *system_prompt,
    const char *user_prompt,
    const NanoImageInput *images,
    size_t image_count,
    uint32_t max_image_tokens,
    uint32_t max_tokens,
    NanoTokenCallback cb,
    void *user_data,
    NanoStats *out_stats);

/* Opt-in MongrelKV (`MKKV` v1/v2 + `MHSP` v1/v2) policy & atomic hydration API.
 * Disabled by default; call `nano_set_mongrel_kv_policy` to opt in (`NULL` disables). */
typedef struct NanoMongrelKvPolicy {
    const char *const *allowed_dirs;
    size_t allowed_dir_count;
    const char *hmac_key_file;
    const char *expected_system_prompt_sha256;
    const char *expected_base_fingerprint;
    int32_t allow_inline_pages;
} NanoMongrelKvPolicy;

typedef struct NanoMongrelKvRequest {
    /* Relative or allowed-dir path to .mkkv/.mhsp/.chsp (NULL if using page_b64). */
    const char *page_path;
    /* Optional base64-encoded inline page (requires allow_inline_pages != 0). */
    const char *page_b64;
    /* Optional inline manifest JSON (requires hmac_key_file). */
    const char *manifest_json;
    uint32_t pos_offset;
    const char *tenant_id;
    const char *expected_system_prompt_sha256;
    const char *expected_base_fingerprint;
    /* Effective system prompt text for system_prompt_sha256 binding (NULL = raw prompt). */
    const char *system_prompt;
    /* Prefix token ids [0..pos_offset) when pos_offset > 0 for MKKV pages. */
    const uint32_t *prefix_tokens;
    size_t prefix_len;
} NanoMongrelKvRequest;

typedef struct NanoMongrelKvCapabilities {
    int32_t enabled;
    int32_t supports_mongrel_kv;
    int32_t supports_hybrid;
    char format[16];
    uint32_t num_layers;
    uint32_t attn_layer_count;
    uint32_t recr_layer_count;
    uint16_t attn_layers[256];
    uint16_t recr_layers[256];
} NanoMongrelKvCapabilities;

/* Query live, dynamically derived MongrelKV capabilities for `session`.
 * Returns 0 on success, -1 on invalid arguments. */
int nano_mongrel_kv_capabilities(
    const NanoSession *session,
    NanoMongrelKvCapabilities *out_caps);

/* Configure MongrelKV policy on `session`. Passing NULL resets to disabled.
 * Returns 0 on success, -1 on error (see `nano_last_error`). */
int nano_set_mongrel_kv_policy(NanoSession *session, const NanoMongrelKvPolicy *policy);

/* Verify, stage, and atomically hydrate a MongrelKV page into `session`'s engine.
 * Marks the engine isolated from `.nkv` export and disables DFlash2 until `nano_reset`.
 * Returns 0 on success (writing hydrated position to `out_position` if non-NULL), -1 on error. */
int nano_hydrate_mongrel_kv_page(
    NanoSession *session,
    const NanoMongrelKvRequest *request,
    uint32_t *out_position);

#ifdef __cplusplus
}
#endif

#endif /* NANO_H */
