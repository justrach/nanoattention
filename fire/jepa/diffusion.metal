#include <metal_stdlib>
using namespace metal;

// Fixed [128,512] latents. Every kernel uses exactly one thread per coordinate.
// The cosine VP schedule has eight discrete steps, with x_8 pure noise.
inline uint jd_mix(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

inline float jd_uniform(uint key) {
    // 23 random bits so neither endpoint can round to zero or one.
    return (float(jd_mix(key) >> 9) + 0.5f) * 0x1p-23f;
}

inline float jd_normal(uint seed, uint index) {
    uint key = jd_mix(seed) + jd_mix(index);
    float u = jd_uniform(key ^ 0x3c6ef372u);
    float v = jd_uniform(key ^ 0xa54ff53au);
    return sqrt(-2.0f * log(u)) * cos(6.283185307179586f * v);
}

inline void jd_condition(device bfloat *concat, uint i, bfloat h, bfloat x, uint t) {
    uint col = i % 512u;
    uint offset = (i / 512u) * 1536u + col;
    float phase = float(t) * exp2(-13.287712379549449f * (float(col % 256u) / 256.0f));
    concat[offset] = h;
    concat[offset + 512u] = x;
    concat[offset + 1024u] = bfloat(col < 256u ? cos(phase) : sin(phase));
}

// One time per row, independent Gaussian noise per coordinate. The frozen
// clean latent z enters only this forward corruption and the detached target.
kernel void jd_train(device const bfloat *h [[buffer(0)]],
                     device const bfloat *z [[buffer(1)]],
                     device bfloat *concat [[buffer(2)]],
                     device bfloat *target [[buffer(3)]],
                     constant uint *p [[buffer(11)]],
                     uint i [[thread_position_in_grid]]) {
    uint key = jd_mix(p[0] ^ 0x243f6a88u) + jd_mix(i / 512u);
    uint t = 1u + (jd_mix(key) & 7u);
    float eps = jd_normal(p[0] ^ 0x85a308d3u, i);
    float clean = float(z[i]);
    float a;
    float b = sincos(float(t) * 0.19634954084936207f, a);
    float x = t == 8u ? eps : a * clean + b * eps;
    float v = t == 8u ? -clean : a * eps - b * clean;
    jd_condition(concat, i, h[i], bfloat(x), t);
    target[i] = bfloat(v);
}

// Return per-coordinate squared errors for the caller to sum. Normalize
// prediction gradients by the active count times the latent dimension.
kernel void jd_loss(device const bfloat *pred [[buffer(0)]],
                    device const bfloat *target [[buffer(1)]],
                    device bfloat *dpred [[buffer(2)]],
                    device float *loss [[buffer(3)]],
                    constant uint *p [[buffer(11)]],
                    uint i [[thread_position_in_grid]]) {
    uint valid = p[0];
    if (i / 512u >= valid) {
        dpred[i] = bfloat(0.0f);
        loss[i] = 0.0f;
        return;
    }
    float err = float(pred[i]) - float(target[i]);
    loss[i] = err * err;
    dpred[i] = bfloat((2.0f / (float(valid) * 512.0f)) * err);
}

kernel void jd_dh(device const bfloat *dconcat [[buffer(0)]],
                  device bfloat *dh [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    dh[i] = dconcat[(i / 512u) * 1536u + i % 512u];
}

// No input for z. A distinct seed namespace prevents replaying a training
// corruption at inference. Zero conditioning keeps the same noise trajectory.
kernel void jd_sample(device const bfloat *h [[buffer(0)]],
                      device bfloat *state [[buffer(1)]],
                      device bfloat *concat [[buffer(2)]],
                      constant uint *p [[buffer(11)]],
                      uint i [[thread_position_in_grid]]) {
    uint t = p[0];
    if (t == 8u) state[i] = bfloat(jd_normal(p[1] ^ 0x13198a2eu, i));
    jd_condition(concat, i, p[2] ? bfloat(0.0f) : h[i], state[i], t);
}

// Deterministic DDIM with v prediction. Recovering z_hat = a*x - b*v and
// eps_hat = b*x + a*v, then remixing at t-1, rotates by exactly -pi/16.
kernel void jd_step(device bfloat *state [[buffer(0)]],
                    device const bfloat *pred [[buffer(1)]],
                    constant uint *p [[buffer(11)]],
                    uint i [[thread_position_in_grid]]) {
    if (p[0] < 1u || p[0] > 8u) return;
    state[i] = bfloat(0.9807852804032304f * float(state[i])
                    - 0.19509032201612827f * float(pred[i]));
}
