#include "skainet_kernels.h"
#include "skainet_simd.h"
#include "skainet_cpu_features.h"
#include "skainet_row_threads.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

#define Q6K_BLOCK_SIZE       256
#define Q6K_BYTES_PER_BLOCK  210
#define Q6K_QL_OFFSET          0
#define Q6K_QH_OFFSET        128
#define Q6K_SCALES_OFFSET    192
#define Q6K_D_OFFSET         208

/*
 * IEEE 754 binary16 (LE byte order) -> binary32 conversion.
 * Byte-for-byte identical to the Q5_K / Q4_K converter (kept scalar to
 * preserve bit-exact FP16 parity with the Panama / scalar references).
 */
static inline float skainet_q6k_half_to_float(uint16_t hbits) {
    const uint32_t sign = (hbits >> 15) & 0x1u;
    const uint32_t exp  = (hbits >> 10) & 0x1Fu;
    const uint32_t frac =  hbits        & 0x3FFu;

    if (exp == 0u) {
        if (frac == 0u) {
            union { uint32_t u; float f; } v = { sign << 31 };
            return v.f;
        }
        float f = ((float) frac) / 1024.0f * (1.0f / 16384.0f);
        return sign ? -f : f;
    }
    if (exp == 0x1Fu) {
        union { uint32_t u; float f; } v;
        v.u = (sign << 31) | 0x7F800000u | (frac ? 0x00400000u : 0u);
        return v.f;
    }
    union { uint32_t u; float f; } v;
    v.u = (sign << 31) | ((exp - 15u + 127u) << 23) | (frac << 13);
    return v.f;
}

/*
 * Quantize one 256-float input block to symmetric int8 (Q8), d_in = maxabs/127,
 * q8[i] = round(in[i]/d_in). Mirrors q4k_matmul.c's activation quant (ggml
 * block_q8_K style) — the source of the small (~1-3%) error vs the exact float
 * kernel and what unlocks the int8 dot path. Returns d_in (0 + zeroed q8 if the
 * block is all-zero).
 */
static inline float skainet_q6k_q8_quantize_block(const float* SKAINET_RESTRICT in,
                                                  int8_t* SKAINET_RESTRICT q8) {
    float maxabs = 0.0f;
    for (int i = 0; i < Q6K_BLOCK_SIZE; ++i) {
        const float a = in[i] < 0.0f ? -in[i] : in[i];
        if (a > maxabs) maxabs = a;
    }
    if (maxabs == 0.0f) {
        for (int i = 0; i < Q6K_BLOCK_SIZE; ++i) q8[i] = 0;
        return 0.0f;
    }
    const float d_in = maxabs / 127.0f;
    const float inv = 127.0f / maxabs;
    for (int i = 0; i < Q6K_BLOCK_SIZE; ++i) {
        int v = (int) lrintf(in[i] * inv);
        if (v > 127) v = 127; else if (v < -127) v = -127;
        q8[i] = (int8_t) v;
    }
    return d_in;
}

/*
 * Unpack one 256-element Q6_K super-block into CENTERED int8 codes[256] (the
 * 6-bit code biased by -32, range [-32, 31]) in natural element order — i.e.
 * codes[i] pairs with input[i]. Same bit layout as the float dequant
 * (ScalarQ6_KMatmulKernel / ggml dequantize_row_q6_K) but without folding in
 * `d`/`scale`: those are applied per scale-group in the int dot, so the inner
 * product stays integer. Two 128-element halves, each with two 16-element scale
 * groups carrying four strided sub-codes (q1..q4) at output offsets +0/+32/+64/+96.
 */
static inline void skainet_q6k_unpack_codes(const uint8_t* SKAINET_RESTRICT block,
                                            int8_t* SKAINET_RESTRICT codes) {
    const uint8_t* ql0 = block + Q6K_QL_OFFSET;
    const uint8_t* qh0 = block + Q6K_QH_OFFSET;

    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql = ql0 + half * 64;
        const uint8_t* qh = qh0 + half * 32;
        int8_t* out = codes + half * 128;
        for (int is = 0; is < 2; ++is) {
            const int l_start = is * 16;
#ifdef SKAINET_HAVE_WASM_SIMD128
            /* The 16-element scale group is exactly one lane vector per sub-code. */
            const v128_t nib = wasm_i8x16_splat(0x0F);
            const v128_t two = wasm_i8x16_splat(0x03);
            const v128_t bias = wasm_i8x16_splat(32);
            const v128_t q_l0 = wasm_v128_load(ql + l_start);
            const v128_t q_l32 = wasm_v128_load(ql + l_start + 32);
            const v128_t q_h = wasm_v128_load(qh + l_start);
            const v128_t h0 = wasm_i8x16_shl(wasm_v128_and(q_h, two), 4);
            const v128_t h1 = wasm_i8x16_shl(wasm_v128_and(wasm_u8x16_shr(q_h, 2), two), 4);
            const v128_t h2 = wasm_i8x16_shl(wasm_v128_and(wasm_u8x16_shr(q_h, 4), two), 4);
            const v128_t h3 = wasm_i8x16_shl(wasm_u8x16_shr(q_h, 6), 4);
            wasm_v128_store(out + l_start,      wasm_i8x16_sub(wasm_v128_or(wasm_v128_and(q_l0, nib), h0), bias));
            wasm_v128_store(out + l_start + 32, wasm_i8x16_sub(wasm_v128_or(wasm_v128_and(q_l32, nib), h1), bias));
            wasm_v128_store(out + l_start + 64, wasm_i8x16_sub(wasm_v128_or(wasm_u8x16_shr(q_l0, 4), h2), bias));
            wasm_v128_store(out + l_start + 96, wasm_i8x16_sub(wasm_v128_or(wasm_u8x16_shr(q_l32, 4), h3), bias));
            continue;
#endif
            for (int l = l_start; l < l_start + 16; ++l) {
                const int q_l0  = ql[l];
                const int q_l32 = ql[l + 32];
                const int q_h   = qh[l];
                out[l +  0] = (int8_t)(((q_l0  & 0x0F) | ((q_h        & 0x03) << 4)) - 32);
                out[l + 32] = (int8_t)(((q_l32 & 0x0F) | (((q_h >> 2) & 0x03) << 4)) - 32);
                out[l + 64] = (int8_t)(((q_l0  >> 4)   | (((q_h >> 4) & 0x03) << 4)) - 32);
                out[l + 96] = (int8_t)(((q_l32 >> 4)   | (((q_h >> 6) & 0x03) << 4)) - 32);
            }
        }
    }
}

/*
 * Weighted integer dot of one Q6_K block: Σ_g sc[g] · Σ_{i∈g} q8[i]·codes[i],
 * over the 16 scale-groups (each a 16-element contiguous run in natural order).
 * Run `r` for (half,k,is) starts at half*128 + 32*k + is*16 and uses signed
 * scale sc[half*8 + is + 2*k]. On AArch64 with dotprod each 16-element dot is a
 * single vdotq_s32; in the wasm sidecar two i32x4.dot_i16x8_s over widened
 * lanes; otherwise a scalar fallback (auto-vectorizes under -O3).
 */
#if defined(SKAINET_HAVE_DOTPROD) || defined(SKAINET_DOTPROD_DISPATCH)
SKAINET_DOTPROD_TARGET
static int64_t skainet_q6k_weighted_dot_dp(const int8_t* SKAINET_RESTRICT q8,
                                           const int8_t* SKAINET_RESTRICT codes,
                                           const int8_t* SKAINET_RESTRICT sc) {
    int64_t sum = 0;
    for (int half = 0; half < 2; ++half) {
        for (int k = 0; k < 4; ++k) {
            for (int is = 0; is < 2; ++is) {
                const int start = half * 128 + 32 * k + is * 16;
                const int gs = half * 8 + is + 2 * k;
                const int32x4_t acc = vdotq_s32(vdupq_n_s32(0),
                    vld1q_s8(codes + start), vld1q_s8(q8 + start));
                sum += (int64_t) sc[gs] * vaddvq_s32(acc);
            }
        }
    }
    return sum;
}
#endif

#if !defined(SKAINET_HAVE_DOTPROD) || defined(SKAINET_DOTPROD_DISPATCH)
static int64_t skainet_q6k_weighted_dot_generic(const int8_t* SKAINET_RESTRICT q8,
                                                const int8_t* SKAINET_RESTRICT codes,
                                                const int8_t* SKAINET_RESTRICT sc) {
    int64_t sum = 0;
    for (int half = 0; half < 2; ++half) {
        for (int k = 0; k < 4; ++k) {
            for (int is = 0; is < 2; ++is) {
                const int start = half * 128 + 32 * k + is * 16;
                const int gs = half * 8 + is + 2 * k;
#ifdef SKAINET_HAVE_WASM_SIMD128
                const int32_t dot = skainet_wasm_hadd_i32(
                    skainet_wasm_dot_i8x16(wasm_v128_load(codes + start), wasm_v128_load(q8 + start)));
#else
                int32_t dot = 0;
                for (int j = 0; j < 16; ++j) dot += (int) q8[start + j] * (int) codes[start + j];
#endif
                sum += (int64_t) sc[gs] * dot;
            }
        }
    }
    return sum;
}
#endif

/*
 * One block's contribution to out[o]: the 6-bit weight is unpacked to centered
 * int8 codes and each scale-group is an int8 dot (vdotq_s32 on dotprod
 * targets) — acc term = d · d_in · Σ_g sc[g]·Σ_{i∈g} q8[i]·codes[i].
 * `codes` is the caller's per-thread 256-byte scratch (#1195). Shared by the
 * feed-order and row-major entries, so both orders (and any row partition)
 * stay bit-identical per output row.
 */
static inline float skainet_q6k_block_term(
    const uint8_t* SKAINET_RESTRICT block,
    const int8_t* SKAINET_RESTRICT q8_block,
    float di,
    int use_dp,
    int8_t* SKAINET_RESTRICT codes
) {
    const uint16_t d_bits = (uint16_t) block[Q6K_D_OFFSET]
        | ((uint16_t) block[Q6K_D_OFFSET + 1] << 8);
    const float d = skainet_q6k_half_to_float(d_bits);
    const int8_t* sc = (const int8_t*)(block + Q6K_SCALES_OFFSET);

    skainet_q6k_unpack_codes(block, codes);
#if defined(SKAINET_HAVE_DOTPROD)
    (void) use_dp;
    const int64_t wdot = skainet_q6k_weighted_dot_dp(q8_block, codes, sc);
#elif defined(SKAINET_DOTPROD_DISPATCH)
    const int64_t wdot = use_dp
        ? skainet_q6k_weighted_dot_dp(q8_block, codes, sc)
        : skainet_q6k_weighted_dot_generic(q8_block, codes, sc);
#else
    (void) use_dp;
    const int64_t wdot = skainet_q6k_weighted_dot_generic(q8_block, codes, sc);
#endif

    return d * di * (float) wdot;
}

/* Everything a row-range worker needs; read-only during the parallel section. */
typedef struct {
    const uint8_t* weight_base;   /* weight + weight_byte_offset */
    const int8_t* q8;
    const float* d_in;
    float* out_base;
    int32_t blocks_per_input_dim;
    int32_t output_dim;
    int use_dp;                   /* meaningful only under SKAINET_DOTPROD_DISPATCH */
    const int16_t* q8_sums;       /* AVX2 lane: sum of q8 per scale group, else NULL */
} skainet_q6k_ctx;

/*
 * Feed-order rows [o_start, o_end): block OUTER, row INNER — see q4k_matmul.c
 * for the cache rationale. This range's rows are one contiguous run per block;
 * out[o] accumulates across blocks in unchanged order under any partition.
 */
static void skainet_q6k_rows_feed(void* vctx, int32_t o_start, int32_t o_end) {
    const skainet_q6k_ctx* c = (const skainet_q6k_ctx*) vctx;
    int8_t codes[Q6K_BLOCK_SIZE];
    for (int32_t o = o_start; o < o_end; ++o) c->out_base[o] = 0.0f;
    for (int32_t block_idx = 0; block_idx < c->blocks_per_input_dim; ++block_idx) {
        const int8_t* q8_block = c->q8 + (size_t) block_idx * Q6K_BLOCK_SIZE;
        const float di = c->d_in[block_idx];
        const uint8_t* block = c->weight_base
            + ((size_t) block_idx * c->output_dim + o_start) * Q6K_BYTES_PER_BLOCK;
        for (int32_t o = o_start; o < o_end; ++o, block += Q6K_BYTES_PER_BLOCK) {
            c->out_base[o] += skainet_q6k_block_term(block, q8_block, di, c->use_dp, codes);
        }
    }
}

/*
 * Row-major rows [o_start, o_end) (#1189): canonical GGUF file order —
 * (o * blocks_per_row + b) * 210 — an mmap'd tensor is fed as-is, no relayout
 * copy; each row's blocks are contiguous on disk. Per-row accumulation order
 * matches the feed-order worker's.
 */
static void skainet_q6k_rows_rm(void* vctx, int32_t o_start, int32_t o_end) {
    const skainet_q6k_ctx* c = (const skainet_q6k_ctx*) vctx;
    int8_t codes[Q6K_BLOCK_SIZE];
    const uint8_t* block = c->weight_base
        + (size_t) o_start * c->blocks_per_input_dim * Q6K_BYTES_PER_BLOCK;
    for (int32_t o = o_start; o < o_end; ++o) {
        float acc = 0.0f;
        for (int32_t block_idx = 0; block_idx < c->blocks_per_input_dim;
             ++block_idx, block += Q6K_BYTES_PER_BLOCK) {
            acc += skainet_q6k_block_term(block, c->q8 + (size_t) block_idx * Q6K_BLOCK_SIZE,
                                          c->d_in[block_idx], c->use_dp, codes);
        }
        c->out_base[o] = acc;
    }
}

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__wasm__)
#define SKAINET_Q6K_AVX2 1
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
#  define SKAINET_AVX2_TARGET __attribute__((target("avx2")))
#else
#  define SKAINET_AVX2_TARGET
#endif

#define Q6K_SCALE_GROUPS     16
#define Q6K_SCALE_GROUP_SIZE 16

/* 32 codes (two scale groups) times activations times scales, as eight int32. */
SKAINET_AVX2_TARGET
static inline __m256i skainet_q6k_dot32_avx2(__m256i codes, const int8_t* q8, __m128i scales, __m128i pick) {
    const __m256i p = _mm256_maddubs_epi16(codes, _mm256_loadu_si256((const __m256i*) q8));
    return _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, pick)), p);
}

/*
 * x86-64 lane, compiled per function for AVX2 and selected once per call
 * (see q4k_matmul.c). acc + one block's term.
 *
 * The codes stay unsigned (0..63) so that maddubs applies: pair sums reach
 * 2*63*127 = 16002, inside int16. The bias of 32 comes off through the
 * activation sums per scale group, which do not depend on the weight:
 * Σ sc·q8·(code-32) = Σ sc·q8·code - 32·Σ sc·sum(q8). Everything is exact in
 * int32 (a block stays under 2^28), so the sum equals the portable lane's, and the
 * float part repeats its operations without FMA, so the result does too.
 */
SKAINET_AVX2_TARGET
static inline __m128 skainet_q6k_block_add_avx2(
    __m128 acc,
    const uint8_t* block,
    const int8_t* q8,
    const int16_t* q8_sums,
    float di
) {
    /* See q4k_matmul.c. */
    for (int i = 0; i < Q6K_BYTES_PER_BLOCK; i += 64) _mm_prefetch((const char*) block + 2048 + i, _MM_HINT_T0);

    const __m128i scales = _mm_loadu_si128((const __m128i*) (block + Q6K_SCALES_OFFSET));
    const __m256i nibble = _mm256_set1_epi8(0x0F);
    const __m256i high2 = _mm256_set1_epi8(0x30);
    const __m128i next = _mm_set1_epi8(2);
    /* Scale 0 for the low 16 codes of a vector, scale 1 for the high 16. */
    __m128i pick = _mm_set_epi8(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    __m256i dot = _mm256_setzero_si256();
    for (int half = 0; half < 2; ++half, q8 += 128) {
        const __m256i l0 = _mm256_loadu_si256((const __m256i*) (block + Q6K_QL_OFFSET + half * 64));
        const __m256i l1 = _mm256_loadu_si256((const __m256i*) (block + Q6K_QL_OFFSET + half * 64 + 32));
        const __m256i h = _mm256_loadu_si256((const __m256i*) (block + Q6K_QH_OFFSET + half * 32));
        /* The 2 high bits of each code, moved to bits 4 and 5. */
        const __m256i c0 = _mm256_or_si256(_mm256_and_si256(l0, nibble),
                                           _mm256_and_si256(_mm256_slli_epi16(h, 4), high2));
        const __m256i c1 = _mm256_or_si256(_mm256_and_si256(l1, nibble),
                                           _mm256_and_si256(_mm256_slli_epi16(h, 2), high2));
        const __m256i c2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), nibble),
                                           _mm256_and_si256(h, high2));
        const __m256i c3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), nibble),
                                           _mm256_and_si256(_mm256_srli_epi16(h, 2), high2));
        const __m256i d0 = skainet_q6k_dot32_avx2(c0, q8, scales, pick);
        pick = _mm_add_epi8(pick, next);
        const __m256i d1 = skainet_q6k_dot32_avx2(c1, q8 + 32, scales, pick);
        pick = _mm_add_epi8(pick, next);
        const __m256i d2 = skainet_q6k_dot32_avx2(c2, q8 + 64, scales, pick);
        pick = _mm_add_epi8(pick, next);
        const __m256i d3 = skainet_q6k_dot32_avx2(c3, q8 + 96, scales, pick);
        pick = _mm_add_epi8(pick, next);
        dot = _mm256_add_epi32(dot, _mm256_add_epi32(_mm256_add_epi32(d0, d1), _mm256_add_epi32(d2, d3)));
    }
    const __m256i bias = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scales),
                                           _mm256_loadu_si256((const __m256i*) q8_sums));
    dot = _mm256_sub_epi32(dot, _mm256_slli_epi32(bias, 5));
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(dot), _mm256_extracti128_si256(dot, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));

    const float d = skainet_q6k_half_to_float((uint16_t) (block[Q6K_D_OFFSET] | (block[Q6K_D_OFFSET + 1] << 8)));
    return _mm_add_ss(acc, _mm_mul_ss(_mm_mul_ss(_mm_set_ss(d), _mm_set_ss(di)), _mm_cvtepi32_ps(s)));
}

/* AVX2 counterparts of the two row workers above; same traversal. */
SKAINET_AVX2_TARGET
static void skainet_q6k_rows_feed_avx2(void* vctx, int32_t o_start, int32_t o_end) {
    const skainet_q6k_ctx* c = (const skainet_q6k_ctx*) vctx;
    for (int32_t o = o_start; o < o_end; ++o) c->out_base[o] = 0.0f;
    for (int32_t b = 0; b < c->blocks_per_input_dim; ++b) {
        const uint8_t* block = c->weight_base
            + ((size_t) b * c->output_dim + o_start) * Q6K_BYTES_PER_BLOCK;
        for (int32_t o = o_start; o < o_end; ++o, block += Q6K_BYTES_PER_BLOCK) {
            _mm_store_ss(c->out_base + o, skainet_q6k_block_add_avx2(
                _mm_load_ss(c->out_base + o), block, c->q8 + (size_t) b * Q6K_BLOCK_SIZE,
                c->q8_sums + (size_t) b * Q6K_SCALE_GROUPS, c->d_in[b]));
        }
    }
}

SKAINET_AVX2_TARGET
static void skainet_q6k_rows_rm_avx2(void* vctx, int32_t o_start, int32_t o_end) {
    const skainet_q6k_ctx* c = (const skainet_q6k_ctx*) vctx;
    const uint8_t* block = c->weight_base
        + (size_t) o_start * c->blocks_per_input_dim * Q6K_BYTES_PER_BLOCK;
    for (int32_t o = o_start; o < o_end; ++o) {
        __m128 acc = _mm_setzero_ps();
        for (int32_t b = 0; b < c->blocks_per_input_dim; ++b, block += Q6K_BYTES_PER_BLOCK) {
            acc = skainet_q6k_block_add_avx2(
                acc, block, c->q8 + (size_t) b * Q6K_BLOCK_SIZE,
                c->q8_sums + (size_t) b * Q6K_SCALE_GROUPS, c->d_in[b]);
        }
        _mm_store_ss(c->out_base + o, acc);
    }
}
#endif /* x86-64 */

/*
 * Shared entry: quantize the input row to Q8 once (read-only afterwards, shared
 * by all threads), then run the worker over the output rows, threaded per
 * skainet_row_threads.h (#1195).
 */
static void skainet_q6k_matmul_run(
    const float* SKAINET_RESTRICT input,
    int32_t input_offset,
    const uint8_t* SKAINET_RESTRICT weight,
    int32_t weight_byte_offset,
    int32_t input_dim,
    int32_t output_dim,
    float* SKAINET_RESTRICT output,
    int32_t output_offset,
    skainet_row_range_fn worker
) {
    if (output_dim <= 0 || input_dim <= 0) return;

    const int32_t blocks_per_input_dim = input_dim / Q6K_BLOCK_SIZE;
    const float* in_base = input + input_offset;

    int8_t* q8 = (int8_t*) malloc((size_t) input_dim * sizeof(int8_t));
    float* d_in = (float*) malloc((size_t) blocks_per_input_dim * sizeof(float));
    if (q8 == NULL || d_in == NULL) { free(q8); free(d_in); return; }
    for (int32_t b = 0; b < blocks_per_input_dim; ++b) {
        d_in[b] = skainet_q6k_q8_quantize_block(in_base + (size_t) b * Q6K_BLOCK_SIZE,
                                                q8 + (size_t) b * Q6K_BLOCK_SIZE);
    }

    skainet_q6k_ctx ctx;
    ctx.weight_base = weight + weight_byte_offset;
    ctx.q8 = q8;
    ctx.d_in = d_in;
    ctx.out_base = output + output_offset;
    ctx.blocks_per_input_dim = blocks_per_input_dim;
    ctx.output_dim = output_dim;
#ifdef SKAINET_DOTPROD_DISPATCH
    /* One probe per matmul call; cached in skainet_cpu_has_dotprod. */
    ctx.use_dp = skainet_cpu_has_dotprod();
#else
    ctx.use_dp = 0;
#endif
    ctx.q8_sums = NULL;

#ifdef SKAINET_Q6K_AVX2
    /* If the sums cannot be allocated, the portable worker still gives the result. */
    int16_t* q8_sums = NULL;
    if (skainet_cpu_has_avx2_fma()) {
        const size_t groups = (size_t) blocks_per_input_dim * Q6K_SCALE_GROUPS;
        q8_sums = (int16_t*) malloc(groups * sizeof(int16_t));
        if (q8_sums != NULL) {
            for (size_t g = 0; g < groups; ++g) {
                int sum = 0;
                for (int i = 0; i < Q6K_SCALE_GROUP_SIZE; ++i) sum += q8[g * Q6K_SCALE_GROUP_SIZE + i];
                q8_sums[g] = (int16_t) sum;   /* at most 16 * 127 */
            }
            ctx.q8_sums = q8_sums;
            worker = worker == skainet_q6k_rows_rm ? skainet_q6k_rows_rm_avx2
                                                   : skainet_q6k_rows_feed_avx2;
        }
    }
#endif

    skainet_run_rows(worker, &ctx, output_dim);

#ifdef SKAINET_Q6K_AVX2
    free(q8_sums);
#endif
    free(q8);
    free(d_in);
}

/*
 * Native Q6_K matrix-vector multiply matching the
 * sk.ainet.backend.api.kernel.Q6KMatmulKernel SPI contract. A single
 * input row times an `outputDim x inputDim` Q6_K-packed weight tensor
 * laid out (blockIdx * outputDim + o) * 210 bytes. Threads over output
 * rows when outputDim >= 512 (#1195).
 */
SKAINET_API void skainet_q6k_matmul(
    const float* SKAINET_RESTRICT input,
    int32_t input_offset,
    const uint8_t* SKAINET_RESTRICT weight,
    int32_t weight_byte_offset,
    int32_t input_dim,
    int32_t output_dim,
    float* SKAINET_RESTRICT output,
    int32_t output_offset
) {
    skainet_q6k_matmul_run(input, input_offset, weight, weight_byte_offset,
                           input_dim, output_dim, output, output_offset,
                           skainet_q6k_rows_feed);
}

/*
 * Row-major variant (#1189): the weight stays in canonical GGUF file order —
 * (o * blocks_per_row + b) * 210 — see skainet_q6k_rows_rm. Bit-identical to
 * the feed-order kernel; threads over output rows when outputDim >= 512.
 */
SKAINET_API void skainet_q6k_matmul_rm(
    const float* SKAINET_RESTRICT input,
    int32_t input_offset,
    const uint8_t* SKAINET_RESTRICT weight,
    int32_t weight_byte_offset,
    int32_t input_dim,
    int32_t output_dim,
    float* SKAINET_RESTRICT output,
    int32_t output_offset
) {
    skainet_q6k_matmul_run(input, input_offset, weight, weight_byte_offset,
                           input_dim, output_dim, output, output_offset,
                           skainet_q6k_rows_rm);
}
