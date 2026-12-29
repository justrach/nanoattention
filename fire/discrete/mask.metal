#include <metal_stdlib>
using namespace metal;

// Absorbing corruption on 16 independent rows of 64 slots. 0 = MASK,
// 1 = PAD and 2 = EOS. Gold and state are separate [16,64] ushort buffers.
inline uint dm_mix(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

// One of 16 timesteps per row. Conditional on t, mask every position
// (including PAD) independently at rate t/16. Sampling starts fully masked.
// Dispatch 1024 threads, p = [training step, sample-init flag].
kernel void d_corrupt(device const ushort *gold [[buffer(0)]],
                      device ushort *state [[buffer(1)]],
                      constant uint *p [[buffer(11)]],
                      uint i [[thread_position_in_grid]]) {
    if (p[1]) {
        state[i] = 0;
        return;
    }
    uint key = dm_mix(p[0] ^ 0xb7e15162u);
    uint t = 1u + (dm_mix(key + dm_mix(i / 64u)) >> 28);
    uint draw = dm_mix((key ^ 0x9e3779b9u) + dm_mix(i)) >> 28;
    state[i] = draw < t ? ushort(0) : gold[i];
}

// 1024 groups x 256. One [2176] feature vector per position:
// 1024 token indicators, 512 prompt and 512 latent features, 64 position
// indicators, 32 cosines and 32 sines of the observed mask count / 4.
// Thus a reverse row with 4t masks has time t. No access to hidden labels.
// p[0] = 0 retain both, 1 zero both, 2 zero z, 3 zero h.
// Optional training mode 4 + step (zero based). Drop all conditioning
// on 1/8 of examples, otherwise apply 50% inverted feature dropout.
// Share the dropout mask across all positions in a function.
kernel void d_features(device const ushort *state [[buffer(0)]],
                       device const bfloat *condition [[buffer(1)]],
                       device bfloat *out [[buffer(2)]],
                       constant uint *p [[buffer(11)]],
                       uint i [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    uint row = i / 64u;
    threadgroup uint counts[2];
    if (tid < 64u) {
        uint n = simd_sum(uint(state[row * 64u + tid] == 0));
        if ((tid & 31u) == 0) counts[tid / 32u] = n;
    }
    uint token = state[i];
    uint start = i * 2176u;
    for (uint j = tid; j < 1024u; j += 256u) {
        out[start + j] = bfloat(j == token ? 20.0f : 0.0f);
        bool zero = p[0] == 1u || p[0] == (j < 512u ? 3u : 2u);
        bfloat value = condition[row * 1024u + j];
        if (p[0] >= 4u) {
            uint key = dm_mix(0x6a09e667u ^ (p[0] * 16u + row));
            zero = (key & 7u) == 0u || (dm_mix((key ^ 0x85ebca6bu) + j) & 1u) == 0u;
            value = bfloat(float(value) * 2.f);
        }
        out[start + 1024u + j] = zero ? bfloat(0.0f) : value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        out[start + 2048u + tid] = bfloat(tid == i % 64u ? 12.0f : 0.0f);
        float t = 0.25f * float(counts[0] + counts[1]);
        float phase = t * exp2(-13.287712379549449f * (float(tid % 32u) / 32.0f));
        out[start + 2112u + tid] = bfloat(tid < 32u ? cos(phase) : sin(phase));
    }
}

// One Gumbel per (seed, reverse step, flat position, token ID). Open
// interval conversion avoids log(0) even at the largest random word.
inline float dm_gumbel(uint key, uint index) {
    float u = (float(dm_mix(key + dm_mix(index)) >> 9) + 0.5f) * 0x1p-23f;
    return -log(-log(u));
}

// 16 groups x 256. p = [t = 16..1, seed, temperature in thousandths,
// legal vocabulary size including MASK]. Each SIMD group owns 8 positions.
// Select one token per masked position by argmax(logit + temperature * G).
// Rank positions by the chosen token's original log probability, normalized
// over IDs [1,vocab). Ties prefer smaller IDs, then earlier positions.
// Four simultaneous writes preserve all prior reveals, including EOS and PAD.
kernel void d_reveal(device const bfloat *logits [[buffer(0)]],
                     device ushort *state [[buffer(1)]],
                     constant uint *p [[buffer(11)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint guess[64];
    threadgroup float confidence[64];
    uint lane = tid % 32u;
    uint vocab = min(p[3], 1024u);
    if (vocab < 3u || p[0] < 1u || p[0] > 16u) return;
    uint key = dm_mix(p[1] ^ 0x243f6a88u) + dm_mix(p[0] ^ 0xa54ff53au);
    float temperature = float(p[2]) * 0.001f;
    for (uint col = tid / 32u; col < 64u; col += 8u) {
        uint pos = row * 64u + col;
        if (state[pos] != 0) {
            if (!lane) guess[col] = 0;
            continue;
        }
        uint offset = pos * 1024u;
        float peak = -INFINITY;
        float best = -INFINITY;
        uint token = 1024u;
        for (uint j = lane + 1u; j < vocab; j += 32u) {
            float v = float(logits[offset + j]);
            peak = max(peak, v);
            float perturbed = p[2] ? v + temperature * dm_gumbel(key, offset + j) : v;
            if (perturbed > best) {
                best = perturbed;
                token = j;
            }
        }
        peak = simd_max(peak);
        float winning = simd_max(best);
        uint id = simd_min(best == winning ? token : 1024u);
        float subtotal = 0.0f;
        for (uint j = lane + 1u; j < vocab; j += 32u)
            subtotal += exp(float(logits[offset + j]) - peak);
        float mass = simd_sum(subtotal);
        if (!lane) {
            // The sampler expects finite logits. Guard the final gather
            // so a missing candidate leaves the position masked.
            bool valid = id < vocab && isfinite(peak) && isfinite(mass) && mass > 0.0f;
            guess[col] = valid ? id : 0u;
            if (valid) confidence[col] = (float(logits[offset + id]) - peak) - log(mass);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (tid < 64u && guess[tid]) {
        uint rank = 0;
        for (uint j = 0; j < 64u; ++j) {
            if (!guess[j]) continue;
            rank += uint(confidence[j] > confidence[tid]
                      || (confidence[j] == confidence[tid] && j < tid));
        }
        if (rank < 4u) state[row * 64u + tid] = ushort(guess[tid]);
    }
}
