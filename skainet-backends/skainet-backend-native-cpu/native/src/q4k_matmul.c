#include "skainet_kernels.h"
#include "skainet_simd.h"
#include "skainet_cpu_features.h"
#include "skainet_row_threads.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define Q4K_BLOCK_SIZE       256
#define Q4K_SUB_BLOCK_SIZE    32
#define Q4K_SUB_BLOCKS         8
#define Q4K_BYTES_PER_BLOCK  144

/*
 * IEEE 754 binary16 (LE byte order) -> binary32 conversion.
 * Mirrors PanamaVectorQ4KMatmulKernel.halfToFloat byte-for-byte.
 */
static inline float skainet_half_to_float(uint16_t hbits) {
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

#if !defined(SKAINET_HAVE_DOTPROD)
/*
 * ggml's get_scale_min_k4 unmix for the 12-byte packed sub-scale region
 * (bytes 4..15 of a Q4_K block). Same logic as the Kotlin reference.
 */
static inline void skainet_q4k_decode_scales(
    const uint8_t* scales,
    int* scale_idx,
    int* min_idx
) {
    for (int sb = 0; sb < 4; ++sb) {
        scale_idx[sb] = scales[sb]     & 0x3F;
        min_idx[sb]   = scales[sb + 4] & 0x3F;
    }
    for (int sb = 4; sb < 8; ++sb) {
        const int low4_s  = scales[sb + 4] & 0x0F;
        const int high2_s = (scales[sb - 4] >> 6) & 0x03;
        scale_idx[sb] = low4_s | (high2_s << 4);

        const int low4_m  = (scales[sb + 4] >> 4) & 0x0F;
        const int high2_m = (scales[sb] >> 6) & 0x03;
        min_idx[sb] = low4_m | (high2_m << 4);
    }
}
#endif

/*
 * Quantize one 256-float input block to symmetric int8 (Q8) with a single
 * per-block scale d_in = maxabs/127, q8[i] = round(in[i]/d_in). Returns d_in
 * (0 if the block is all-zero, with q8 zeroed). Mirrors ggml's block_q8_K
 * activation quantization — the source of the (small, well-understood) error
 * vs the exact float kernel, and what unlocks the int8 dot-product fast path.
 */
static inline float skainet_q8_quantize_block(const float* SKAINET_RESTRICT in, int8_t* SKAINET_RESTRICT q8) {
    float maxabs = 0.0f;
    for (int i = 0; i < Q4K_BLOCK_SIZE; ++i) {
        const float a = fabsf(in[i]);
        if (a > maxabs) maxabs = a;
    }
    if (maxabs == 0.0f) {
        for (int i = 0; i < Q4K_BLOCK_SIZE; ++i) q8[i] = 0;
        return 0.0f;
    }
    const float d_in = maxabs / 127.0f;
    const float inv = 127.0f / maxabs;
    for (int i = 0; i < Q4K_BLOCK_SIZE; ++i) {
        int v = (int) lrintf(in[i] * inv);
        if (v > 127) v = 127; else if (v < -127) v = -127;
        q8[i] = (int8_t) v;
    }
    return d_in;
}

/*
 * The two integer sums of one block on the dotprod lane. The scales and mins are unpacked four at a
 * time and the eight sub-block dots are folded pairwise, so nothing goes through a general register
 * per sub-block. The sums are exact and stay under 2^26. The float part is left to
 * skainet_q4k_block_term: written once there, the compiler fuses it the same way for every lane, and
 * the bits stay the same. A function of its own because Apple builds compile it for dotprod and
 * choose at run time (SKAINET_DOTPROD_DISPATCH in skainet_simd.h).
 */
#if defined(SKAINET_HAVE_DOTPROD) || defined(SKAINET_DOTPROD_DISPATCH)
SKAINET_DOTPROD_TARGET
static inline void skainet_q4k_block_dot_dp(
    const uint8_t* SKAINET_RESTRICT block,
    const int8_t* SKAINET_RESTRICT q8,
    const int16_t* SKAINET_RESTRICT q8_sums,
    int64_t* SKAINET_RESTRICT block_scale_dot,
    int64_t* SKAINET_RESTRICT block_min_sum
) {
    /* 12 packed bytes -> eight 6-bit scales and eight 6-bit mins. */
    uint32_t u[3];
    memcpy(u, block + 4, 12);
    const uint64_t scales_lo = u[0] & 0x3F3F3F3Fu;
    const uint64_t scales_hi = (u[2] & 0x0F0F0F0Fu) | ((u[0] >> 2) & 0x30303030u);
    const uint64_t mins_lo = u[1] & 0x3F3F3F3Fu;
    const uint64_t mins_hi = ((u[2] >> 4) & 0x0F0F0F0Fu) | ((u[1] >> 2) & 0x30303030u);
    const uint16x8_t scales = vmovl_u8(vcreate_u8(scales_lo | (scales_hi << 32)));
    const int16x8_t mins = vreinterpretq_s16_u16(vmovl_u8(vcreate_u8(mins_lo | (mins_hi << 32))));

    const uint8x16_t low4 = vdupq_n_u8(0x0F);
    int32x4_t pair[4];   /* group g: partial dots of sub-blocks 2g (lanes 0, 1) and 2g + 1 (2, 3) */
    for (int g = 0; g < 4; ++g) {
        const uint8x16_t p0 = vld1q_u8(block + 16 + 32 * g);
        const uint8x16_t p1 = vld1q_u8(block + 32 + 32 * g);
        const int8_t* a = q8 + 2 * Q4K_SUB_BLOCK_SIZE * g;
        int32x4_t lo = vdupq_n_s32(0), hi = vdupq_n_s32(0);
        lo = vdotq_s32(lo, vreinterpretq_s8_u8(vandq_u8(p0, low4)), vld1q_s8(a));
        lo = vdotq_s32(lo, vreinterpretq_s8_u8(vandq_u8(p1, low4)), vld1q_s8(a + 16));
        hi = vdotq_s32(hi, vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), vld1q_s8(a + 32));
        hi = vdotq_s32(hi, vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), vld1q_s8(a + 48));
        pair[g] = vpaddq_s32(lo, hi);
    }
    int32x4_t dot = vmulq_s32(vpaddq_s32(pair[0], pair[1]),
                              vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scales))));
    dot = vmlaq_s32(dot, vpaddq_s32(pair[2], pair[3]),
                    vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(scales))));

    const int16x8_t sums = vld1q_s16(q8_sums);
    int32x4_t min_sum = vmull_s16(vget_low_s16(mins), vget_low_s16(sums));
    min_sum = vmlal_s16(min_sum, vget_high_s16(mins), vget_high_s16(sums));

    *block_scale_dot = vaddvq_s32(dot);
    *block_min_sum = vaddvq_s32(min_sum);
}
#endif

#if !defined(SKAINET_HAVE_DOTPROD) || defined(SKAINET_DOTPROD_DISPATCH)
static void skainet_q4k_block_dot_generic(
    const uint8_t* SKAINET_RESTRICT qs,
    const int8_t* SKAINET_RESTRICT q8_block,
    const int* SKAINET_RESTRICT scale_idx,
    const int* SKAINET_RESTRICT min_idx,
    int64_t* SKAINET_RESTRICT block_scale_dot,
    int64_t* SKAINET_RESTRICT block_min_sum
) {
    for (int group_j = 0; group_j < 4; ++group_j) {
        const uint8_t* qs_group = qs + group_j * Q4K_SUB_BLOCK_SIZE;
        const int sb_lo = 2 * group_j;
        const int sb_hi = sb_lo + 1;
        const int8_t* q8_lo = q8_block + sb_lo * Q4K_SUB_BLOCK_SIZE;
        const int8_t* q8_hi = q8_block + sb_hi * Q4K_SUB_BLOCK_SIZE;

        int32_t dot_lo = 0, sum_lo = 0, dot_hi = 0, sum_hi = 0;
#ifdef SKAINET_HAVE_WASM_SIMD128
        /* SIMD128 body (SKEEP-007 §T1): the dotprod structure on i16 pair dots —
         * nibbles stay unsigned u8 codes, the int8 activation widens alongside. */
        v128_t acc_dot_lo = wasm_i32x4_splat(0), acc_dot_hi = wasm_i32x4_splat(0);
        v128_t acc_sum_lo = wasm_i32x4_splat(0), acc_sum_hi = wasm_i32x4_splat(0);
        for (int off = 0; off < Q4K_SUB_BLOCK_SIZE; off += 16) {
            const v128_t packed = wasm_v128_load(qs_group + off);
            const v128_t code_lo = wasm_v128_and(packed, wasm_i8x16_splat(0x0F));
            const v128_t code_hi = wasm_u8x16_shr(packed, 4);
            const v128_t a_lo = wasm_v128_load(q8_lo + off);
            const v128_t a_hi = wasm_v128_load(q8_hi + off);
            acc_dot_lo = wasm_i32x4_add(acc_dot_lo, skainet_wasm_dot_u8x16_i8x16(code_lo, a_lo));
            acc_dot_hi = wasm_i32x4_add(acc_dot_hi, skainet_wasm_dot_u8x16_i8x16(code_hi, a_hi));
            acc_sum_lo = wasm_i32x4_add(acc_sum_lo, skainet_wasm_sum_i8x16(a_lo));
            acc_sum_hi = wasm_i32x4_add(acc_sum_hi, skainet_wasm_sum_i8x16(a_hi));
        }
        dot_lo = skainet_wasm_hadd_i32(acc_dot_lo);
        dot_hi = skainet_wasm_hadd_i32(acc_dot_hi);
        sum_lo = skainet_wasm_hadd_i32(acc_sum_lo);
        sum_hi = skainet_wasm_hadd_i32(acc_sum_hi);
#else
        for (int i = 0; i < Q4K_SUB_BLOCK_SIZE; ++i) {
            const uint8_t pb = qs_group[i];
            const int code_lo = (int)(pb & 0x0F);
            const int code_hi = (int)(pb >> 4);
            const int a_lo = (int) q8_lo[i];
            const int a_hi = (int) q8_hi[i];
            dot_lo += a_lo * code_lo;
            sum_lo += a_lo;
            dot_hi += a_hi * code_hi;
            sum_hi += a_hi;
        }
#endif

        *block_scale_dot += (int64_t) scale_idx[sb_lo] * dot_lo
                          + (int64_t) scale_idx[sb_hi] * dot_hi;
        *block_min_sum   += (int64_t) min_idx[sb_lo] * sum_lo
                          + (int64_t) min_idx[sb_hi] * sum_hi;
    }
}
#endif

/*
 * Under -ffast-math the compiler fuses the caller's addition with this term if it inlines the
 * function, which changes last bits. GCC has always inlined it and Clang never did for AArch64, so
 * this keeps the results each of them gave before the dotprod lane became small enough to inline.
 */
#if defined(__clang__) && defined(__aarch64__)
#  define SKAINET_Q4K_TERM_INLINE static __attribute__((noinline))
#else
#  define SKAINET_Q4K_TERM_INLINE static inline
#endif

/*
 * One block's contribution to out[o]:
 *   d_in[b] * ( d * Σ_s scaleIdx[s]*intDot[s] - dMin * Σ_s minIdx[s]*intSum[s] )
 * where intDot[s] = Σ q8[i]*code[i] and intSum[s] = Σ q8[i] over the sub-block.
 * The dotprod lane takes intSum from q8_sums (it does not depend on the row); the
 * portable lane adds it up here and q8_sums is NULL.
 * On AArch64 with dotprod (asimddp) the inner dot uses vdotq_s32 (16 int8 MACs
 * per instruction); in the wasm sidecar i32x4.dot_i16x8_s over widened lanes;
 * otherwise a scalar integer fallback (auto-vectorized).
 * Shared by the feed-order and row-major entries — identical math, so the two
 * orders (and any row partition, #1195) stay bit-identical per output row.
 */
SKAINET_Q4K_TERM_INLINE float skainet_q4k_block_term(
    const uint8_t* SKAINET_RESTRICT block,
    const int8_t* SKAINET_RESTRICT q8_block,
    const int16_t* SKAINET_RESTRICT q8_sums,
    float di,
    int use_dp
) {
    const uint16_t d_bits     = (uint16_t) block[0] | ((uint16_t) block[1] << 8);
    const uint16_t d_min_bits = (uint16_t) block[2] | ((uint16_t) block[3] << 8);
    const float d     = skainet_half_to_float(d_bits);
    const float d_min = skainet_half_to_float(d_min_bits);

    int64_t block_scale_dot = 0;
    int64_t block_min_sum = 0;

#if defined(SKAINET_HAVE_DOTPROD)
    (void) use_dp;
    skainet_q4k_block_dot_dp(block, q8_block, q8_sums, &block_scale_dot, &block_min_sum);
#else
#if defined(SKAINET_DOTPROD_DISPATCH)
    if (use_dp) {
        skainet_q4k_block_dot_dp(block, q8_block, q8_sums, &block_scale_dot, &block_min_sum);
    } else
#else
    (void) use_dp;
    (void) q8_sums;
#endif
    {
        int scale_idx[Q4K_SUB_BLOCKS];
        int min_idx[Q4K_SUB_BLOCKS];
        skainet_q4k_decode_scales(block + 4, scale_idx, min_idx);
        skainet_q4k_block_dot_generic(block + 16, q8_block, scale_idx, min_idx,
                                      &block_scale_dot, &block_min_sum);
    }
#endif

    return di * (d * (float) block_scale_dot - d_min * (float) block_min_sum);
}

/* Sub-block sums of block b; NULL stays NULL on the portable lane. */
static inline const int16_t* skainet_q4k_sums_at(const int16_t* q8_sums, int32_t b) {
    return q8_sums == NULL ? NULL : q8_sums + (size_t) b * Q4K_SUB_BLOCKS;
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
    const int16_t* q8_sums;       /* AVX2 and dotprod lanes: sum of q8 per sub-block, else NULL */
} skainet_q4k_ctx;

/*
 * Feed-order rows [o_start, o_end). Loop order: block OUTER, output row INNER.
 * The weight is packed block-major — (blockIdx * output_dim + o) * 144 — so for
 * a fixed block this range's rows are one contiguous 144·(o_end−o_start) byte
 * run: reads stay sequential (prefetch- and cache-line-friendly; the o-outer
 * order would stride output_dim*144 per step, a cold miss per read on an
 * in-order A55). out[o] accumulates across blocks in unchanged order, so the
 * result is numerically identical to the o-outer form and to any partition.
 */
static void skainet_q4k_rows_feed(void* vctx, int32_t o_start, int32_t o_end) {
    const skainet_q4k_ctx* c = (const skainet_q4k_ctx*) vctx;
    for (int32_t o = o_start; o < o_end; ++o) c->out_base[o] = 0.0f;
    for (int32_t block_idx = 0; block_idx < c->blocks_per_input_dim; ++block_idx) {
        const int8_t* q8_block = c->q8 + (size_t) block_idx * Q4K_BLOCK_SIZE;
        const int16_t* sums = skainet_q4k_sums_at(c->q8_sums, block_idx);
        const float di = c->d_in[block_idx];
        const uint8_t* block = c->weight_base
            + ((size_t) block_idx * c->output_dim + o_start) * Q4K_BYTES_PER_BLOCK;
        for (int32_t o = o_start; o < o_end; ++o, block += Q4K_BYTES_PER_BLOCK) {
            c->out_base[o] += skainet_q4k_block_term(block, q8_block, sums, di, c->use_dp);
        }
    }
}

/*
 * Row-major rows [o_start, o_end) (#1189): canonical GGUF file order —
 * (o * blocks_per_row + b) * 144 — so an mmap'd tensor is fed as-is, no
 * relayout copy. o OUTER: each row's blocks are contiguous on disk, reads stay
 * strictly sequential; the Q8 activation (input_dim bytes) stays hot across
 * rows. Per-row accumulation order matches the feed-order worker's.
 */
static void skainet_q4k_rows_rm(void* vctx, int32_t o_start, int32_t o_end) {
    const skainet_q4k_ctx* c = (const skainet_q4k_ctx*) vctx;
    const uint8_t* block = c->weight_base
        + (size_t) o_start * c->blocks_per_input_dim * Q4K_BYTES_PER_BLOCK;
    for (int32_t o = o_start; o < o_end; ++o) {
        float acc = 0.0f;
        for (int32_t block_idx = 0; block_idx < c->blocks_per_input_dim;
             ++block_idx, block += Q4K_BYTES_PER_BLOCK) {
            acc += skainet_q4k_block_term(block, c->q8 + (size_t) block_idx * Q4K_BLOCK_SIZE,
                                          skainet_q4k_sums_at(c->q8_sums, block_idx),
                                          c->d_in[block_idx], c->use_dp);
        }
        c->out_base[o] = acc;
    }
}

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__wasm__)
#define SKAINET_Q4K_AVX2 1
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
#  define SKAINET_AVX2_TARGET __attribute__((target("avx2")))
#else
#  define SKAINET_AVX2_TARGET
#endif

/*
 * x86-64 lane, compiled per function for AVX2 and selected once per call
 * through skainet_cpu_has_avx2_fma, as in fp32_matmul_wt.c.
 *
 * acc + one block's term. The integer part is exact, so both sums equal those
 * of the portable lane: maddubs multiplies the unsigned 4-bit codes with the
 * int8 activations (pair sums up to 2*15*127 = 3810, far from saturating
 * int16), madd applies the 6-bit sub-block scale and widens to int32 (a whole
 * block stays under 2^26). The mins need only the activation sums, which do
 * not depend on the weight: the entry computes them once per call.
 *
 * The float part does the portable lane's operations in its order. The target
 * leaves FMA out on purpose: under -ffast-math the compiler would fuse them.
 * So the result has the bits of the portable x86-64 build, in both orders. It
 * matters because the next layer rounds its input to int8: a difference in the
 * last bit can cross a rounding boundary and change the generated text.
 */
SKAINET_AVX2_TARGET
static inline __m128 skainet_q4k_block_add_avx2(
    __m128 acc,
    const uint8_t* block,
    const int8_t* q8,
    const int16_t* q8_sums,
    float di
) {
    /* The block 2 KB ahead. Weights come from memory once per token, and this gave about 15 % more
     * over a mapped model file (i7-9750H). A prefetch past the end of the weight does nothing. */
    for (int i = 0; i < Q4K_BYTES_PER_BLOCK; i += 64) _mm_prefetch((const char*) block + 2048 + i, _MM_HINT_T0);

    /* 12 packed bytes -> eight 6-bit scales (bytes 0..7), eight mins (8..15). */
    uint32_t u[4];
    memcpy(u, block + 4, 12);
    u[3] = ((u[2] >> 4) & 0x0F0F0F0Fu) | (((u[1] >> 6) & 0x03030303u) << 4);
    const uint32_t mins_lo = u[1] & 0x3F3F3F3Fu;
    u[1] = (u[2] & 0x0F0F0F0Fu) | (((u[0] >> 6) & 0x03030303u) << 4);
    u[2] = mins_lo;
    u[0] &= 0x3F3F3F3Fu;
    const __m256i scales_mins = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*) u));
    const __m128i scales128 = _mm256_castsi256_si128(scales_mins);
    const __m256i scales = _mm256_broadcastsi128_si256(scales128);
    const __m128i min_sum = _mm_madd_epi16(_mm256_extracti128_si256(scales_mins, 1),
                                           _mm_loadu_si128((const __m128i*) q8_sums));

    const __m256i nibble = _mm256_set1_epi8(0x0F);
    const __m256i next = _mm256_set1_epi16(0x0202);
    __m256i pick = _mm256_set1_epi16(0x0100);   /* byte pair of sub-block 0's scale */
    __m256i dot = _mm256_setzero_si256();
    const uint8_t* qs = block + 16;
    for (int g = 0; g < 4; ++g, qs += 32, q8 += 64) {
        const __m256i packed = _mm256_loadu_si256((const __m256i*) qs);
        const __m256i lo = _mm256_and_si256(packed, nibble);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), nibble);
        const __m256i s_lo = _mm256_shuffle_epi8(scales, pick);
        pick = _mm256_add_epi8(pick, next);
        const __m256i s_hi = _mm256_shuffle_epi8(scales, pick);
        pick = _mm256_add_epi8(pick, next);
        const __m256i p_lo = _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i*) q8));
        const __m256i p_hi = _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i*) (q8 + 32)));
        dot = _mm256_add_epi32(dot, _mm256_add_epi32(_mm256_madd_epi16(s_lo, p_lo),
                                                     _mm256_madd_epi16(s_hi, p_hi)));
    }
    /* [dot, min, dot, min] as int32, then as float. */
    const __m128i dot4 = _mm_add_epi32(_mm256_castsi256_si128(dot), _mm256_extracti128_si256(dot, 1));
    __m128i sums = _mm_hadd_epi32(dot4, min_sum);
    sums = _mm_hadd_epi32(sums, sums);
    const __m128 fsums = _mm_cvtepi32_ps(_mm_shuffle_epi32(sums, _MM_SHUFFLE(3, 1, 2, 0)));

    const float d     = skainet_half_to_float((uint16_t) (block[0] | (block[1] << 8)));
    const float d_min = skainet_half_to_float((uint16_t) (block[2] | (block[3] << 8)));
    const __m128 term = _mm_sub_ss(_mm_mul_ss(_mm_set_ss(d), fsums),
                                   _mm_mul_ss(_mm_set_ss(d_min), _mm_movehl_ps(fsums, fsums)));
    return _mm_add_ss(acc, _mm_mul_ss(_mm_set_ss(di), term));
}

/* AVX2 counterparts of the two row workers above; same traversal. */
SKAINET_AVX2_TARGET
static void skainet_q4k_rows_feed_avx2(void* vctx, int32_t o_start, int32_t o_end) {
    const skainet_q4k_ctx* c = (const skainet_q4k_ctx*) vctx;
    for (int32_t o = o_start; o < o_end; ++o) c->out_base[o] = 0.0f;
    for (int32_t b = 0; b < c->blocks_per_input_dim; ++b) {
        const uint8_t* block = c->weight_base
            + ((size_t) b * c->output_dim + o_start) * Q4K_BYTES_PER_BLOCK;
        for (int32_t o = o_start; o < o_end; ++o, block += Q4K_BYTES_PER_BLOCK) {
            _mm_store_ss(c->out_base + o, skainet_q4k_block_add_avx2(
                _mm_load_ss(c->out_base + o), block, c->q8 + (size_t) b * Q4K_BLOCK_SIZE,
                c->q8_sums + (size_t) b * Q4K_SUB_BLOCKS, c->d_in[b]));
        }
    }
}

SKAINET_AVX2_TARGET
static void skainet_q4k_rows_rm_avx2(void* vctx, int32_t o_start, int32_t o_end) {
    const skainet_q4k_ctx* c = (const skainet_q4k_ctx*) vctx;
    const uint8_t* block = c->weight_base
        + (size_t) o_start * c->blocks_per_input_dim * Q4K_BYTES_PER_BLOCK;
    for (int32_t o = o_start; o < o_end; ++o) {
        __m128 acc = _mm_setzero_ps();
        for (int32_t b = 0; b < c->blocks_per_input_dim; ++b, block += Q4K_BYTES_PER_BLOCK) {
            acc = skainet_q4k_block_add_avx2(
                acc, block, c->q8 + (size_t) b * Q4K_BLOCK_SIZE,
                c->q8_sums + (size_t) b * Q4K_SUB_BLOCKS, c->d_in[b]);
        }
        _mm_store_ss(c->out_base + o, acc);
    }
}
#endif /* x86-64 */

/*
 * Shared entry: quantize the input row to Q8 once (reused across all rows and
 * all threads — read-only after this point), then run the worker over the
 * output rows, threaded per skainet_row_threads.h (#1195: ≥512 rows → up to 4
 * pthreads; below that, or on MSVC, the calling thread does all rows).
 */
static void skainet_q4k_matmul_run(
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

    const int32_t blocks_per_input_dim = input_dim / Q4K_BLOCK_SIZE;
    const float* in_base = input + input_offset;

    int8_t* q8 = (int8_t*) malloc((size_t) input_dim * sizeof(int8_t));
    float* d_in = (float*) malloc((size_t) blocks_per_input_dim * sizeof(float));
    if (q8 == NULL || d_in == NULL) { free(q8); free(d_in); return; }
    for (int32_t b = 0; b < blocks_per_input_dim; ++b) {
        d_in[b] = skainet_q8_quantize_block(in_base + (size_t) b * Q4K_BLOCK_SIZE,
                                            q8 + (size_t) b * Q4K_BLOCK_SIZE);
    }

    skainet_q4k_ctx ctx;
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

    int want_sums = 0;
#if defined(SKAINET_HAVE_DOTPROD)
    want_sums = 1;
#elif defined(SKAINET_DOTPROD_DISPATCH)
    want_sums = ctx.use_dp;
#elif defined(SKAINET_Q4K_AVX2)
    want_sums = skainet_cpu_has_avx2_fma();
#endif
    int16_t* q8_sums = NULL;
    if (want_sums) {
        const size_t sub_blocks = (size_t) blocks_per_input_dim * Q4K_SUB_BLOCKS;
        q8_sums = (int16_t*) malloc(sub_blocks * sizeof(int16_t));
        if (q8_sums != NULL) {
            for (size_t s = 0; s < sub_blocks; ++s) {
                int sum = 0;
                for (int i = 0; i < Q4K_SUB_BLOCK_SIZE; ++i) sum += q8[s * Q4K_SUB_BLOCK_SIZE + i];
                q8_sums[s] = (int16_t) sum;   /* at most 32 * 127 */
            }
            ctx.q8_sums = q8_sums;
#ifdef SKAINET_Q4K_AVX2
            worker = worker == skainet_q4k_rows_rm ? skainet_q4k_rows_rm_avx2
                                                   : skainet_q4k_rows_feed_avx2;
#endif
        } else {
            /* Without the sums the portable lane still gives the result, except in a
             * build that has only the dotprod lane. */
#if defined(SKAINET_HAVE_DOTPROD)
            free(q8); free(d_in);
            return;
#else
            ctx.use_dp = 0;
#endif
        }
    }

    skainet_run_rows(worker, &ctx, output_dim);

    free(q8_sums);
    free(q8);
    free(d_in);
}

/*
 * Native Q4_K matrix-vector multiply matching the
 * sk.ainet.backend.api.kernel.Q4KMatmulKernel SPI contract. Single input row
 * times an `outputDim x inputDim` Q4_K-packed weight laid out
 * (blockIdx * outputDim + o) * 144 bytes. Threads over output rows when
 * outputDim >= 512 (#1195); parity-checked against Panama.
 */
SKAINET_API void skainet_q4k_matmul(
    const float* SKAINET_RESTRICT input,
    int32_t input_offset,
    const uint8_t* SKAINET_RESTRICT weight,
    int32_t weight_byte_offset,
    int32_t input_dim,
    int32_t output_dim,
    float* SKAINET_RESTRICT output,
    int32_t output_offset
) {
    skainet_q4k_matmul_run(input, input_offset, weight, weight_byte_offset,
                           input_dim, output_dim, output, output_offset,
                           skainet_q4k_rows_feed);
}

/*
 * Row-major variant (#1189): the weight stays in canonical GGUF file order —
 * (o * blocks_per_row + b) * 144 — see skainet_q4k_rows_rm. Bit-identical to
 * the feed-order kernel; threads over output rows when outputDim >= 512.
 */
SKAINET_API void skainet_q4k_matmul_rm(
    const float* SKAINET_RESTRICT input,
    int32_t input_offset,
    const uint8_t* SKAINET_RESTRICT weight,
    int32_t weight_byte_offset,
    int32_t input_dim,
    int32_t output_dim,
    float* SKAINET_RESTRICT output,
    int32_t output_offset
) {
    skainet_q4k_matmul_run(input, input_offset, weight, weight_byte_offset,
                           input_dim, output_dim, output, output_offset,
                           skainet_q4k_rows_rm);
}
