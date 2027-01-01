/* SPDX-License-Identifier: Apache-2.0
 * Adapted in part from Warp (warp-tts),
 * Copyright 2026 Chuanqi Sun (https://github.com/chuanqisun/warp-tts).
 * Modified by Kanti AI for plain C99 and Kanti Tiny v1.0.1 compatibility.
 *
 * Build kt.c with -DKT_WASM_FAST=2 -msimd128 -ffp-contract=off.
 * Optional -mrelaxed-simd uses only the integer dot product. The second
 * operand is biased into 0..15, so even two -128 inputs give at most
 * 3840 in magnitude. Correct the bias with the exact row sum.
 */
#if KT_F != 8 || NFFT != 1024 || NB != 513 || WIN != 768 || HOP != 192 || KT_NPH != 171 || KT_NC % 4
#error "Check batch, ring, FFT and phase dimensions for this model"
#endif

#define KT_NB_PAD 516
#define KT_NPH_PAD 172

typedef struct {
    const kt_lin *src;
#ifdef __wasm_relaxed_simd__
    uint8_t *w7_panel;
#endif
    int16_t *w16_panel;
    int w_bias;
    float *sc;
    float *bi;
    int in, st, out, opad;
} kt_wlin;

typedef struct {
    const kt_pass *src;
    float w_raw[7][DMAX] __attribute__((aligned(16)));
    float ts[DMAX]       __attribute__((aligned(16)));
    float g[DMAX]        __attribute__((aligned(16)));
    float bi[DMAX]       __attribute__((aligned(16)));
    float re[DMAX]       __attribute__((aligned(16)));
    int k, d, u;
} kt_wpass;

#include <wasm_simd128.h>
#ifdef __wasm_relaxed_simd__
static uint8_t  kw_w7_pool[560000]  __attribute__((aligned(16)));
static int16_t  kw_w16_pool[4096]   __attribute__((aligned(16)));
static int kw_w7_used = 0;
#else
static int16_t  kw_w16_pool[560000] __attribute__((aligned(16)));
#endif
static int kw_w16_used = 0;

static float kw_sc_pool[8192] __attribute__((aligned(16)));
static int kw_sc_used = 0;

static kt_wlin kw_lins[16];
static int kw_nlin = 0;
static kt_wpass kw_passes[16];
static int kw_npass = 0;

static float kw_bscale[KT_NC]     __attribute__((aligned(16)));
static float kw_meanH[KT_NB_PAD]  __attribute__((aligned(16)));
static float kw_meanN[KT_NB_PAD]  __attribute__((aligned(16)));
static float kw_pha[KT_NB_PAD]    __attribute__((aligned(16)));
static float kw_phb[KT_NB_PAD]    __attribute__((aligned(16)));
static float kw_hop[HOP]          __attribute__((aligned(16)));
static float kw_gelu_pair[2 * (GELU_N + 2)] __attribute__((aligned(16)));
static uint16_t kw_rv[NFFT]       __attribute__((aligned(16)));
static float kw_tw[(4 + 16 + 64 + 256) * 6]      __attribute__((aligned(16)));

/* Model descriptors are compiled in. Fail initialization on incompatible
   dimensions instead of crossing a pool or returning an invalid layer. */
#define KW_CHECK(ok) do { if (!(ok)) __builtin_trap(); } while (0)
#define KW_COUNT(a) (int)(sizeof(a) / sizeof((a)[0]))

static void kw_reg_lin(const kt_lin *l) {
    const int st = P16(l->in), opad = (l->out + 3) & ~3;
    KW_CHECK(st > 0 && st <= EMAX && kw_nlin < KW_COUNT(kw_lins));
    KW_CHECK(kw_sc_used + 2 * opad <= KW_COUNT(kw_sc_pool));
    kt_wlin *dst = &kw_lins[kw_nlin++];
    dst->src = l;
    dst->in = l->in; dst->st = st; dst->out = l->out; dst->opad = opad;
    dst->sc = kw_sc_pool + kw_sc_used; kw_sc_used += opad;
    dst->bi = kw_sc_pool + kw_sc_used; kw_sc_used += opad;
    KW_CHECK(l->bits == 3 || l->bits == 4 || l->bits == 8);
    dst->w_bias = l->bits == 3 ? 4 : l->bits == 4 ? 8 : 0;
#ifdef __wasm_relaxed_simd__
    if (dst->w_bias) {
        KW_CHECK(kw_w7_used + opad * st <= KW_COUNT(kw_w7_pool));
        dst->w7_panel = kw_w7_pool + kw_w7_used;
        kw_w7_used += opad * st;
    } else
#endif
    {
        KW_CHECK(kw_w16_used + opad * st <= KW_COUNT(kw_w16_pool));
        dst->w16_panel = kw_w16_pool + kw_w16_used;
        kw_w16_used += opad * st;
    }

    /* Unpack a whole number of blocks at a time directly into panels.
       Static pools start at zero. Padded output rows are never returned. */
    int8_t tmp[8 * EMAX];
    const int blk = l->bits == 3 ? 128 : 32;
    int group = 1;
    while ((group * st) & (blk - 1)) group *= 2;
    const int blocks = group * st / blk;
    const int stride = blocks * (l->bits == 3 ? 48 : 16);
    KW_CHECK(group <= 8 && l->w <= KT_RAM);
    KW_CHECK((l->bits == 8 ? l->out * st : ((l->out + group - 1) / group) * stride)
             <= (int)sizeof kt_ram - (int)l->w);
    const uint8_t *w = kt_ram + l->w;
    for (int o = 0; o < l->out; o++) {
        const int8_t *row;
        if (l->bits == 8) row = (const int8_t *)w + o * st;
        else {
            if (o % group == 0) {
                if (l->bits == 3) planes(w, tmp, blocks);
                else nibbles(w, tmp, blocks);
                w += stride;
            }
            row = tmp + (o % group) * st;
        }
        dst->sc[o] = l->s == 0xFFFF ? l->ss : scale(l->s, o) * l->ss;
        dst->bi[o] = l->bs != 0.0f ? (float)(int8_t)kt_ram[l->b + o] * l->bs : 0.0f;
        const int base = (o & ~3) * st;
#ifdef __wasm_relaxed_simd__
        if (dst->w_bias) {
            for (int k = 0; k < st; k += 16) {
                uint8_t *p = dst->w7_panel + base + 4 * k + (o % 4) * 16;
                for (int i = 0; i < 16; i++) p[i] = (uint8_t)(row[k + i] + dst->w_bias);
            }
            continue;
        }
#endif
        for (int k = 0; k < st; k += 8) {
            int16_t *p = dst->w16_panel + base + 4 * k + (o % 4) * 8;
            for (int i = 0; i < 8; i++) p[i] = row[k + i];
        }
    }
}

static void kw_reg_passes(const kt_stack *S, int D) {
    for (int pi = 0; pi < S->n; pi++) {
        const kt_pass *p = S->p + pi;
        KW_CHECK(kw_npass < KW_COUNT(kw_passes) && D <= DMAX && D % 4 == 0);
        KW_CHECK(p->k > 0 && p->k <= 7 && p->t + (4 + p->k) * D <= KT_RAM);
        kt_wpass *op = &kw_passes[kw_npass++];
        op->src = p;
        op->k = p->k; op->d = p->d; op->u = p->u;
        const uint8_t *q = kt_ram + p->t;
        const int8_t *g = (const int8_t *)q + D, *bi = g + D, *re = bi + D, *w = re + D;
        for (int i = 0; i < D; i++) {
            op->ts[i] = scale(p->t, i) * p->dss;
            op->g[i]  = (float)g[i] * p->gs;
            op->bi[i] = (float)bi[i] * p->bs;
            op->re[i] = (float)re[i] * p->rs;
            for (int n = 0; n < p->k; n++) op->w_raw[n][i] = (float)w[i * p->k + n];
        }
    }
}

static inline const kt_wlin *kw_find_lin(const kt_lin *l) {
    for (int i = 0; i < kw_nlin; i++)
        if (kw_lins[i].src == l) return &kw_lins[i];
    __builtin_trap();
}

static inline const kt_wpass *kw_find_pass(const kt_pass *p) {
    for (int i = 0; i < kw_npass; i++)
        if (kw_passes[i].src == p) return &kw_passes[i];
    __builtin_trap();
}

static void kt_wasm_init(void) {
    kw_nlin = 0; kw_npass = 0; kw_sc_used = 0;
    kw_w16_used = 0;
#ifdef __wasm_relaxed_simd__
    kw_w7_used = 0;
#endif
    /* Search the most frequently used layers first. */
    kw_reg_lin(&kt_d_up[0]); kw_reg_lin(&kt_d_dn[0]);
    kw_reg_lin(&kt_BH); kw_reg_lin(&kt_BN); kw_reg_lin(&kt_BP);
    kw_reg_lin(&kt_out); kw_reg_lin(&kt_cin);
    kw_reg_lin(&kt_a_up[0]); kw_reg_lin(&kt_a_dn[0]);
    kw_reg_lin(&kt_fin); kw_reg_lin(&kt_pit);
    kw_reg_lin(&kt_enc_up[0]); kw_reg_lin(&kt_enc_up[1]);
    kw_reg_lin(&kt_enc_dn[0]); kw_reg_lin(&kt_enc_dn[1]);
    kw_reg_lin(&kt_dur);

    kw_reg_passes(&kt_d, KT_DD);
    kw_reg_passes(&kt_a, KT_DA);
    kw_reg_passes(&kt_enc, KT_DP);

    const uint8_t *ks = kt_ram + KT_BSCALE;
    for (int k = 0; k < KT_NC; k++) kw_bscale[k] = f_exp((float)(ks[k] ^ 128) * -0.0288811325f);
    const int8_t *mt = (const int8_t *)kt_ram + KT_MEANS;
    memset(kw_meanH, 0, sizeof kw_meanH); memset(kw_meanN, 0, sizeof kw_meanN);
    memset(kw_pha, 0, sizeof kw_pha);     memset(kw_phb, 0, sizeof kw_phb);
    for (int b = 0; b < NB; b++) {
        kw_meanH[b] = (float)mt[b] * kt_mHs;
        kw_meanN[b] = (float)mt[NB + b] * kt_mNs;
        kw_pha[b]   = (float)mt[2 * NB + b] * kt_pas;
        kw_phb[b]   = (float)mt[3 * NB + b] * kt_pbs;
    }
    for (int i = 0; i < HOP; i++) kw_hop[i] = (float)i * (1.0f / HOP);
    for (int i = 0; i < GELU_N; i++) {
        kw_gelu_pair[2 * i] = g_gelu[i];
        kw_gelu_pair[2 * i + 1] = g_gelu[i + 1] - g_gelu[i];
    }
    kw_gelu_pair[2 * GELU_N] = g_gelu[GELU_N];
    kw_gelu_pair[2 * GELU_N + 1] = 0.0f;
    kw_gelu_pair[2 * (GELU_N + 1)] = g_gelu[GELU_N];
    kw_gelu_pair[2 * (GELU_N + 1) + 1] = 0.0f;

    for (int i = 0; i < NFFT; i++) {
        int j = 0, v = i;
        for (int d = 0; d < 5; d++) { j = (j << 2) | (v & 3); v >>= 2; }
        kw_rv[i] = (uint16_t)j;
    }
    float *tp = kw_tw;
    for (int len = 16; len <= NFFT; len <<= 2) {
        const int q = len >> 2, st = NFFT / len;
        for (int k = 0; k < q; k += 4) {
            for (int l = 0; l < 4; l++) tp[l]      =  g_sin[(k + l) * st + 256];
            for (int l = 0; l < 4; l++) tp[4 + l]  = -g_sin[(k + l) * st];
            for (int l = 0; l < 4; l++) tp[8 + l]  =  g_sin[2 * (k + l) * st + 256];
            for (int l = 0; l < 4; l++) tp[12 + l] = -g_sin[2 * (k + l) * st];
            for (int l = 0; l < 4; l++) tp[16 + l] =  g_sin[3 * (k + l) * st + 256];
            for (int l = 0; l < 4; l++) tp[20 + l] = -g_sin[3 * (k + l) * st];
            tp += 24;
        }
    }
}


static int16_t kw_xq16[KW * EMAX] __attribute__((aligned(16)));
static int8_t  kw_xq8[KW * EMAX]  __attribute__((aligned(16)));
static float   kw_sx[KW]          __attribute__((aligned(16)));
static int32_t kw_sumx[KW]        __attribute__((aligned(16)));
static v128_t  kw_f4r[NFFT]       __attribute__((aligned(16)));
static v128_t  kw_f4i[NFFT]       __attribute__((aligned(16)));
static float   kw_aH_data[KW * KT_NB_PAD]  __attribute__((aligned(16)));
static float   kw_aN_data[KW * KT_NB_PAD]  __attribute__((aligned(16)));
static float   kw_ph[KW][KT_NB_PAD]  __attribute__((aligned(16)));
static float   kw_rp_data[KW * KT_NPH_PAD] __attribute__((aligned(16)));
static float   kw_Y[2 * KW][KT_NB_PAD] __attribute__((aligned(16)));

static inline int32_t kw_hsum_i32x4(v128_t v) {
    v128_t t = wasm_i32x4_add(v, wasm_i32x4_shuffle(v, v, 2, 3, 0, 1));
    t = wasm_i32x4_add(t, wasm_i32x4_shuffle(t, t, 1, 0, 3, 2));
    return wasm_i32x4_extract_lane(t, 0);
}

static inline v128_t kw_hsum4_i32x4(v128_t a0, v128_t a1, v128_t a2, v128_t a3) {
    v128_t t0 = wasm_i32x4_shuffle(a0, a1, 0, 4, 1, 5);
    v128_t t1 = wasm_i32x4_shuffle(a0, a1, 2, 6, 3, 7);
    v128_t t2 = wasm_i32x4_shuffle(a2, a3, 0, 4, 1, 5);
    v128_t t3 = wasm_i32x4_shuffle(a2, a3, 2, 6, 3, 7);
    v128_t s01 = wasm_i32x4_add(t0, t1);
    v128_t s23 = wasm_i32x4_add(t2, t3);
    return wasm_i32x4_add(wasm_i32x4_shuffle(s01, s23, 0, 1, 4, 5),
                          wasm_i32x4_shuffle(s01, s23, 2, 3, 6, 7));
}

static inline void kw_transpose4x4(v128_t r0, v128_t r1, v128_t r2, v128_t r3,
                                   v128_t *c0, v128_t *c1, v128_t *c2, v128_t *c3) {
    v128_t t0 = wasm_i32x4_shuffle(r0, r1, 0, 4, 1, 5);
    v128_t t1 = wasm_i32x4_shuffle(r0, r1, 2, 6, 3, 7);
    v128_t t2 = wasm_i32x4_shuffle(r2, r3, 0, 4, 1, 5);
    v128_t t3 = wasm_i32x4_shuffle(r2, r3, 2, 6, 3, 7);
    *c0 = wasm_i32x4_shuffle(t0, t2, 0, 1, 4, 5);
    *c1 = wasm_i32x4_shuffle(t0, t2, 2, 3, 6, 7);
    *c2 = wasm_i32x4_shuffle(t1, t3, 0, 1, 4, 5);
    *c3 = wasm_i32x4_shuffle(t1, t3, 2, 3, 6, 7);
}

static inline v128_t kw_exp4(v128_t x) {
    const v128_t log2e = wasm_f32x4_splat(1.44269504f);
    const v128_t magic = wasm_f32x4_splat(12582912.0f);
    const v128_t ln2   = wasm_f32x4_splat(0.693147182f);
    const v128_t moff  = wasm_i32x4_splat(0x4B400000);
    v128_t kf = wasm_f32x4_mul(x, log2e);
    v128_t ki = wasm_i32x4_sub(wasm_f32x4_add(kf, magic), moff);
    v128_t r  = wasm_f32x4_mul(wasm_f32x4_sub(kf, wasm_f32x4_convert_i32x4(ki)), ln2);
    v128_t p  = wasm_f32x4_add(wasm_f32x4_splat(0.0416666679f), wasm_f32x4_mul(r, wasm_f32x4_splat(0.00833333377f)));
    p = wasm_f32x4_add(wasm_f32x4_splat(0.166666672f), wasm_f32x4_mul(r, p));
    p = wasm_f32x4_add(wasm_f32x4_splat(0.5f), wasm_f32x4_mul(r, p));
    p = wasm_f32x4_add(wasm_f32x4_splat(1.0f), wasm_f32x4_mul(r, p));
    p = wasm_f32x4_add(wasm_f32x4_splat(1.0f), wasm_f32x4_mul(r, p));
    return wasm_f32x4_mul(p, wasm_i32x4_shl(wasm_i32x4_add(ki, wasm_i32x4_splat(127)), 23));
}

static inline v128_t kw_gelu4(v128_t u) {
    const v128_t v6  = wasm_f32x4_splat(6.0f);
    const v128_t vm6 = wasm_f32x4_splat(-6.0f);
    const v128_t v64 = wasm_f32x4_splat(64.0f);
    v128_t ge6 = wasm_f32x4_ge(u, v6);
    v128_t le6 = wasm_f32x4_le(u, vm6);
    v128_t uc  = wasm_f32x4_pmin(wasm_f32x4_pmax(u, vm6), v6);
    v128_t t   = wasm_f32x4_mul(wasm_f32x4_add(uc, v6), v64);
    v128_t idx = wasm_i32x4_trunc_sat_f32x4(t);
    v128_t frac = wasm_f32x4_sub(t, wasm_f32x4_convert_i32x4(idx));
    int i0 = wasm_i32x4_extract_lane(idx, 0);
    int i1 = wasm_i32x4_extract_lane(idx, 1);
    int i2 = wasm_i32x4_extract_lane(idx, 2);
    int i3 = wasm_i32x4_extract_lane(idx, 3);
    v128_t p01 = wasm_v128_load64_lane(kw_gelu_pair + (i1 << 1), wasm_v128_load64_zero(kw_gelu_pair + (i0 << 1)), 1);
    v128_t p23 = wasm_v128_load64_lane(kw_gelu_pair + (i3 << 1), wasm_v128_load64_zero(kw_gelu_pair + (i2 << 1)), 1);
    v128_t a = wasm_i32x4_shuffle(p01, p23, 0, 2, 4, 6);
    v128_t d = wasm_i32x4_shuffle(p01, p23, 1, 3, 5, 7);
    v128_t res = wasm_v128_andnot(wasm_f32x4_add(a, wasm_f32x4_mul(frac, d)), le6);
    return wasm_v128_bitselect(u, res, ge6);
}

static inline v128_t kw_s32_4(v128_t p) {
    v128_t idx  = wasm_u32x4_shr(p, 22);
    v128_t frac = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_v128_and(p, wasm_i32x4_splat(0x3FFFFF))), wasm_f32x4_splat(2.38418579e-7f));
    int i0 = wasm_i32x4_extract_lane(idx, 0);
    int i1 = wasm_i32x4_extract_lane(idx, 1);
    int i2 = wasm_i32x4_extract_lane(idx, 2);
    int i3 = wasm_i32x4_extract_lane(idx, 3);
    v128_t p01 = wasm_v128_load64_lane(g_sin + i1, wasm_v128_load64_zero(g_sin + i0), 1);
    v128_t p23 = wasm_v128_load64_lane(g_sin + i3, wasm_v128_load64_zero(g_sin + i2), 1);
    v128_t a0 = wasm_i32x4_shuffle(p01, p23, 0, 2, 4, 6);
    v128_t a1 = wasm_i32x4_shuffle(p01, p23, 1, 3, 5, 7);
    return wasm_f32x4_add(a0, wasm_f32x4_mul(wasm_f32x4_sub(a1, a0), frac));
}

static inline void kw_sincos4(v128_t x, v128_t *s, v128_t *c) {
    v128_t p = wasm_i32x4_sub(wasm_f32x4_add(wasm_f32x4_mul(x, wasm_f32x4_splat(10430.3784f)), wasm_f32x4_splat(12582912.0f)), wasm_i32x4_splat(0x4B400000));
    v128_t sh = wasm_i32x4_shl(p, 16);
    *s = kw_s32_4(sh);
    *c = kw_s32_4(wasm_i32x4_add(sh, wasm_i32x4_splat(0x40000000)));
}

static inline v128_t kw_recip4(v128_t x) {
    const v128_t c0 = wasm_i32x4_splat(0x7EF311C7);
    const v128_t v2 = wasm_f32x4_splat(2.0f);
    v128_t y = wasm_i32x4_sub(c0, x);
    y = wasm_f32x4_mul(y, wasm_f32x4_sub(v2, wasm_f32x4_mul(x, y)));
    y = wasm_f32x4_mul(y, wasm_f32x4_sub(v2, wasm_f32x4_mul(x, y)));
    y = wasm_f32x4_mul(y, wasm_f32x4_sub(v2, wasm_f32x4_mul(x, y)));
    return y;
}

static void kw_quant(const float *X, const float *known_max, int J, int n, int xs, int want_i8) {
    const int st = P16(n);
    const v128_t magic = wasm_f32x4_splat(12582912.0f);
    const v128_t moff  = wasm_i32x4_splat(0x4B400000);
    for (int j = 0; j < J; j++) {
        const float *x = X + j * xs;
        float m;
        if (known_max) {
            m = known_max[j];
            if (m < 1e-20f) m = 1e-20f;
        } else {
            v128_t vmax = wasm_f32x4_splat(1e-20f);
            int i = 0;
            for (; i + 4 <= n; i += 4) vmax = wasm_f32x4_pmax(vmax, wasm_f32x4_abs(wasm_v128_load(x + i)));
            vmax = wasm_f32x4_pmax(vmax, wasm_i32x4_shuffle(vmax, vmax, 2, 3, 0, 1));
            vmax = wasm_f32x4_pmax(vmax, wasm_i32x4_shuffle(vmax, vmax, 1, 0, 3, 2));
            m = wasm_f32x4_extract_lane(vmax, 0);
            for (; i < n; i++) { float a = f_abs(x[i]); if (a > m) m = a; }
        }
        const float inv = 127.0f * f_recip(m);
        const v128_t vinv = wasm_f32x4_splat(inv);
        kw_sx[j] = m * (1.0f / 127.0f);
        if (want_i8) {
            int8_t *q8 = kw_xq8 + j * st;
            v128_t vsum = wasm_i32x4_splat(0);
            int i = 0;
            for (; i + 16 <= n; i += 16) {
                v128_t i0 = wasm_i32x4_sub(wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(x + i),      vinv), magic), moff);
                v128_t i1 = wasm_i32x4_sub(wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(x + i + 4),  vinv), magic), moff);
                v128_t i2 = wasm_i32x4_sub(wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(x + i + 8),  vinv), magic), moff);
                v128_t i3 = wasm_i32x4_sub(wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(x + i + 12), vinv), magic), moff);
                vsum = wasm_i32x4_add(vsum, wasm_i32x4_add(wasm_i32x4_add(i0, i1), wasm_i32x4_add(i2, i3)));
                wasm_v128_store(q8 + i, wasm_i8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(i0, i1), wasm_i16x8_narrow_i32x4(i2, i3)));
            }
            int32_t s = kw_hsum_i32x4(vsum);
            for (; i < n; i++) { union { float f; int32_t i; } v; v.f = x[i] * inv + 12582912.0f; int8_t qi = (int8_t)v.i; q8[i] = qi; s += qi; }
            for (; i < st; i++) q8[i] = 0;
            kw_sumx[j] = s;
        } else {
            int16_t *q16 = kw_xq16 + j * st;
            int i = 0;
            for (; i + 8 <= n; i += 8) {
                v128_t i0 = wasm_i32x4_sub(wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(x + i),     vinv), magic), moff);
                v128_t i1 = wasm_i32x4_sub(wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(x + i + 4), vinv), magic), moff);
                wasm_v128_store(q16 + i, wasm_i16x8_narrow_i32x4(i0, i1));
            }
            for (; i < n; i++) { union { float f; int32_t i; } v; v.f = x[i] * inv + 12582912.0f; q16[i] = (int8_t)v.i; }
            for (; i < st; i++) q16[i] = 0;
        }
    }
}

static void kw_lin_exec(const kt_wlin *restrict l, const float *restrict X, const float *restrict known_max,
                        int J, int xs, float *restrict Y, int ys, int fuse_gelu, float *restrict out_max) {
    KW_CHECK(J <= KW && xs >= l->in && ys >= l->out);
    const int st = l->st, opad = l->opad;
#ifdef __wasm_relaxed_simd__
    const int use_rel = (l->w_bias != 0);
#else
    const int use_rel = 0;
#endif
    kw_quant(X, known_max, J, l->in, xs, use_rel);
    int j = 0;
#ifdef __wasm_relaxed_simd__
    if (use_rel) {
        const int wb = l->w_bias;
        for (; j + 2 <= J; j += 2) {
            const int8_t *restrict x0 = kw_xq8 + j * st, *restrict x1 = x0 + st;
            const v128_t vsx0 = wasm_f32x4_splat(kw_sx[j]), vsx1 = wasm_f32x4_splat(kw_sx[j + 1]);
            const v128_t vbx0 = wasm_i32x4_splat(wb * kw_sumx[j]), vbx1 = wasm_i32x4_splat(wb * kw_sumx[j + 1]);
            float *y0 = Y + j * ys, *y1 = y0 + ys;
            v128_t vm0 = wasm_f32x4_splat(1e-20f), vm1 = wasm_f32x4_splat(1e-20f);
            const uint8_t *restrict wp = l->w7_panel;
            for (int o = 0; o < opad; o += 4) {
                v128_t a00 = wasm_i32x4_splat(0), a01 = wasm_i32x4_splat(0);
                v128_t a10 = wasm_i32x4_splat(0), a11 = wasm_i32x4_splat(0);
                v128_t a20 = wasm_i32x4_splat(0), a21 = wasm_i32x4_splat(0);
                v128_t a30 = wasm_i32x4_splat(0), a31 = wasm_i32x4_splat(0);
                int k = 0;
                #pragma clang loop unroll(disable)
                for (; k + 32 <= st; k += 32, wp += 128) {
                    v128_t vx0 = wasm_v128_load(x0 + k), vx1 = wasm_v128_load(x1 + k), vw;
                    vw = wasm_v128_load(wp + 0);  a00 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a00); a01 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a01);
                    vw = wasm_v128_load(wp + 16); a10 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a10); a11 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a11);
                    vw = wasm_v128_load(wp + 32); a20 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a20); a21 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a21);
                    vw = wasm_v128_load(wp + 48); a30 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a30); a31 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a31);
                    vx0 = wasm_v128_load(x0 + k + 16); vx1 = wasm_v128_load(x1 + k + 16);
                    vw = wasm_v128_load(wp + 64);  a00 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a00); a01 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a01);
                    vw = wasm_v128_load(wp + 80);  a10 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a10); a11 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a11);
                    vw = wasm_v128_load(wp + 96);  a20 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a20); a21 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a21);
                    vw = wasm_v128_load(wp + 112); a30 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a30); a31 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a31);
                }
                if (k < st) {
                    v128_t vx0 = wasm_v128_load(x0 + k), vx1 = wasm_v128_load(x1 + k), vw;
                    vw = wasm_v128_load(wp + 0);  a00 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a00); a01 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a01);
                    vw = wasm_v128_load(wp + 16); a10 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a10); a11 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a11);
                    vw = wasm_v128_load(wp + 32); a20 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a20); a21 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a21);
                    vw = wasm_v128_load(wp + 48); a30 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, vw, a30); a31 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx1, vw, a31);
                    wp += 64;
                }
                v128_t sc = wasm_v128_load(l->sc + o), bi = wasm_v128_load(l->bi + o);
                v128_t f0 = wasm_f32x4_convert_i32x4(wasm_i32x4_sub(kw_hsum4_i32x4(a00, a10, a20, a30), vbx0));
                v128_t f1 = wasm_f32x4_convert_i32x4(wasm_i32x4_sub(kw_hsum4_i32x4(a01, a11, a21, a31), vbx1));
                v128_t r0 = wasm_f32x4_add(wasm_f32x4_mul(f0, wasm_f32x4_mul(vsx0, sc)), bi);
                v128_t r1 = wasm_f32x4_add(wasm_f32x4_mul(f1, wasm_f32x4_mul(vsx1, sc)), bi);
                if (fuse_gelu) {
                    r0 = kw_gelu4(r0); r1 = kw_gelu4(r1);
                    vm0 = wasm_f32x4_pmax(vm0, wasm_f32x4_abs(r0));
                    vm1 = wasm_f32x4_pmax(vm1, wasm_f32x4_abs(r1));
                }
                if (o + 4 <= l->out) {
                    wasm_v128_store(y0 + o, r0); wasm_v128_store(y1 + o, r1);
                } else {
                    float t0[4], t1[4];
                    wasm_v128_store(t0, r0); wasm_v128_store(t1, r1);
                    for (int u = 0; o + u < l->out; u++) { y0[o + u] = t0[u]; y1[o + u] = t1[u]; }
                }
            }
            if (fuse_gelu) {
                vm0 = wasm_f32x4_pmax(vm0, wasm_i32x4_shuffle(vm0, vm0, 2, 3, 0, 1));
                vm0 = wasm_f32x4_pmax(vm0, wasm_i32x4_shuffle(vm0, vm0, 1, 0, 3, 2));
                out_max[j] = wasm_f32x4_extract_lane(vm0, 0);
                vm1 = wasm_f32x4_pmax(vm1, wasm_i32x4_shuffle(vm1, vm1, 2, 3, 0, 1));
                vm1 = wasm_f32x4_pmax(vm1, wasm_i32x4_shuffle(vm1, vm1, 1, 0, 3, 2));
                out_max[j + 1] = wasm_f32x4_extract_lane(vm1, 0);
            }
        }
        for (; j < J; j++) {
            const int8_t *x0 = (kw_xq8 + j * st);
            const v128_t vsx0 = wasm_f32x4_splat(kw_sx[j]);
            const v128_t vbx0 = wasm_i32x4_splat(wb * kw_sumx[j]);
            float *restrict y0 = Y + j * ys;
            v128_t vm0 = wasm_f32x4_splat(1e-20f);
            const uint8_t *wp = l->w7_panel;
            const int nv = st >> 4;
            for (int o = 0; o < opad; o += 4) {
                v128_t a0 = wasm_i32x4_splat(0), a1 = wasm_i32x4_splat(0);
                v128_t a2 = wasm_i32x4_splat(0), a3 = wasm_i32x4_splat(0);
                for (int k = 0; k < nv; k++, wp += 64) {
                    v128_t vx0 = wasm_v128_load(x0 + (k) * 16);
                    a0 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, wasm_v128_load(wp + (0) * 16), a0);
                    a1 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, wasm_v128_load(wp + (1) * 16), a1);
                    a2 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, wasm_v128_load(wp + (2) * 16), a2);
                    a3 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(vx0, wasm_v128_load(wp + (3) * 16), a3);
                }
                v128_t sc = wasm_v128_load(l->sc + o), bi = wasm_v128_load(l->bi + o);
                v128_t f0 = wasm_f32x4_convert_i32x4(wasm_i32x4_sub(kw_hsum4_i32x4(a0, a1, a2, a3), vbx0));
                v128_t r0 = wasm_f32x4_add(wasm_f32x4_mul(f0, wasm_f32x4_mul(vsx0, sc)), bi);
                if (fuse_gelu) { r0 = kw_gelu4(r0); vm0 = wasm_f32x4_pmax(vm0, wasm_f32x4_abs(r0)); }
                if (o + 4 <= l->out) wasm_v128_store(y0 + o, r0);
                else { float t0[4]; wasm_v128_store(t0, r0); for (int u = 0; o + u < l->out; u++) y0[o + u] = t0[u]; }
            }
            if (fuse_gelu) {
                vm0 = wasm_f32x4_pmax(vm0, wasm_i32x4_shuffle(vm0, vm0, 2, 3, 0, 1));
                vm0 = wasm_f32x4_pmax(vm0, wasm_i32x4_shuffle(vm0, vm0, 1, 0, 3, 2));
                out_max[j] = wasm_f32x4_extract_lane(vm0, 0);
            }
        }
        return;
    }
#endif
    for (; j + 2 <= J; j += 2) {
        const int16_t *x0 = (kw_xq16 + j * st);
        const int16_t *x1 = (kw_xq16 + (j + 1) * st);
        const v128_t vsx0 = wasm_f32x4_splat(kw_sx[j]), vsx1 = wasm_f32x4_splat(kw_sx[j + 1]);
        float *y0 = Y + j * ys, *y1 = y0 + ys;
        v128_t vm0 = wasm_f32x4_splat(1e-20f), vm1 = wasm_f32x4_splat(1e-20f);
        const int16_t *wp = l->w16_panel;
        const int nv = st >> 3;
        for (int o = 0; o < opad; o += 4) {
            v128_t a00 = wasm_i32x4_splat(0), a01 = wasm_i32x4_splat(0);
            v128_t a10 = wasm_i32x4_splat(0), a11 = wasm_i32x4_splat(0);
            v128_t a20 = wasm_i32x4_splat(0), a21 = wasm_i32x4_splat(0);
            v128_t a30 = wasm_i32x4_splat(0), a31 = wasm_i32x4_splat(0);
            #pragma clang loop unroll(disable)
            for (int k = 0; k < nv; k += 2, wp += 64) {
                v128_t vx0 = wasm_v128_load(x0 + (k) * 8), vx1 = wasm_v128_load(x1 + (k) * 8), vw;
                vw = wasm_v128_load(wp + (0) * 8); a00 = wasm_i32x4_add(a00, wasm_i32x4_dot_i16x8(vw, vx0)); a01 = wasm_i32x4_add(a01, wasm_i32x4_dot_i16x8(vw, vx1));
                vw = wasm_v128_load(wp + (1) * 8); a10 = wasm_i32x4_add(a10, wasm_i32x4_dot_i16x8(vw, vx0)); a11 = wasm_i32x4_add(a11, wasm_i32x4_dot_i16x8(vw, vx1));
                vw = wasm_v128_load(wp + (2) * 8); a20 = wasm_i32x4_add(a20, wasm_i32x4_dot_i16x8(vw, vx0)); a21 = wasm_i32x4_add(a21, wasm_i32x4_dot_i16x8(vw, vx1));
                vw = wasm_v128_load(wp + (3) * 8); a30 = wasm_i32x4_add(a30, wasm_i32x4_dot_i16x8(vw, vx0)); a31 = wasm_i32x4_add(a31, wasm_i32x4_dot_i16x8(vw, vx1));
                vx0 = wasm_v128_load(x0 + (k + 1) * 8); vx1 = wasm_v128_load(x1 + (k + 1) * 8);
                vw = wasm_v128_load(wp + (4) * 8); a00 = wasm_i32x4_add(a00, wasm_i32x4_dot_i16x8(vw, vx0)); a01 = wasm_i32x4_add(a01, wasm_i32x4_dot_i16x8(vw, vx1));
                vw = wasm_v128_load(wp + (5) * 8); a10 = wasm_i32x4_add(a10, wasm_i32x4_dot_i16x8(vw, vx0)); a11 = wasm_i32x4_add(a11, wasm_i32x4_dot_i16x8(vw, vx1));
                vw = wasm_v128_load(wp + (6) * 8); a20 = wasm_i32x4_add(a20, wasm_i32x4_dot_i16x8(vw, vx0)); a21 = wasm_i32x4_add(a21, wasm_i32x4_dot_i16x8(vw, vx1));
                vw = wasm_v128_load(wp + (7) * 8); a30 = wasm_i32x4_add(a30, wasm_i32x4_dot_i16x8(vw, vx0)); a31 = wasm_i32x4_add(a31, wasm_i32x4_dot_i16x8(vw, vx1));
            }
            v128_t sc = wasm_v128_load(l->sc + o), bi = wasm_v128_load(l->bi + o);
            v128_t f0 = wasm_f32x4_convert_i32x4(kw_hsum4_i32x4(a00, a10, a20, a30));
            v128_t f1 = wasm_f32x4_convert_i32x4(kw_hsum4_i32x4(a01, a11, a21, a31));
            v128_t r0 = wasm_f32x4_add(wasm_f32x4_mul(f0, wasm_f32x4_mul(vsx0, sc)), bi);
            v128_t r1 = wasm_f32x4_add(wasm_f32x4_mul(f1, wasm_f32x4_mul(vsx1, sc)), bi);
            if (fuse_gelu) {
                r0 = kw_gelu4(r0); r1 = kw_gelu4(r1);
                vm0 = wasm_f32x4_pmax(vm0, wasm_f32x4_abs(r0));
                vm1 = wasm_f32x4_pmax(vm1, wasm_f32x4_abs(r1));
            }
            if (o + 4 <= l->out) {
                wasm_v128_store(y0 + o, r0); wasm_v128_store(y1 + o, r1);
            } else {
                float t0[4], t1[4];
                wasm_v128_store(t0, r0); wasm_v128_store(t1, r1);
                for (int u = 0; o + u < l->out; u++) { y0[o + u] = t0[u]; y1[o + u] = t1[u]; }
            }
        }
        if (fuse_gelu) {
            vm0 = wasm_f32x4_pmax(vm0, wasm_i32x4_shuffle(vm0, vm0, 2, 3, 0, 1));
            vm0 = wasm_f32x4_pmax(vm0, wasm_i32x4_shuffle(vm0, vm0, 1, 0, 3, 2));
            out_max[j] = wasm_f32x4_extract_lane(vm0, 0);
            vm1 = wasm_f32x4_pmax(vm1, wasm_i32x4_shuffle(vm1, vm1, 2, 3, 0, 1));
            vm1 = wasm_f32x4_pmax(vm1, wasm_i32x4_shuffle(vm1, vm1, 1, 0, 3, 2));
            out_max[j + 1] = wasm_f32x4_extract_lane(vm1, 0);
        }
    }
    for (; j < J; j++) {
        const int16_t *x0 = (kw_xq16 + j * st);
        const v128_t vsx0 = wasm_f32x4_splat(kw_sx[j]);
        float *restrict y0 = Y + j * ys;
        v128_t vm0 = wasm_f32x4_splat(1e-20f);
        const int16_t *wp = l->w16_panel;
        const int nv = st >> 3;
        for (int o = 0; o < opad; o += 4) {
            v128_t a0 = wasm_i32x4_splat(0), a1 = wasm_i32x4_splat(0);
            v128_t a2 = wasm_i32x4_splat(0), a3 = wasm_i32x4_splat(0);
            for (int k = 0; k < nv; k++, wp += 32) {
                v128_t vx0 = wasm_v128_load(x0 + (k) * 8);
                a0 = wasm_i32x4_add(a0, wasm_i32x4_dot_i16x8(wasm_v128_load(wp + (0) * 8), vx0));
                a1 = wasm_i32x4_add(a1, wasm_i32x4_dot_i16x8(wasm_v128_load(wp + (1) * 8), vx0));
                a2 = wasm_i32x4_add(a2, wasm_i32x4_dot_i16x8(wasm_v128_load(wp + (2) * 8), vx0));
                a3 = wasm_i32x4_add(a3, wasm_i32x4_dot_i16x8(wasm_v128_load(wp + (3) * 8), vx0));
            }
            v128_t sc = wasm_v128_load(l->sc + o), bi = wasm_v128_load(l->bi + o);
            v128_t f0 = wasm_f32x4_convert_i32x4(kw_hsum4_i32x4(a0, a1, a2, a3));
            v128_t r0 = wasm_f32x4_add(wasm_f32x4_mul(f0, wasm_f32x4_mul(vsx0, sc)), bi);
            if (fuse_gelu) { r0 = kw_gelu4(r0); vm0 = wasm_f32x4_pmax(vm0, wasm_f32x4_abs(r0)); }
            if (o + 4 <= l->out) wasm_v128_store(y0 + o, r0);
            else { float t0[4]; wasm_v128_store(t0, r0); for (int u = 0; o + u < l->out; u++) y0[o + u] = t0[u]; }
        }
        if (fuse_gelu) {
            vm0 = wasm_f32x4_pmax(vm0, wasm_i32x4_shuffle(vm0, vm0, 2, 3, 0, 1));
            vm0 = wasm_f32x4_pmax(vm0, wasm_i32x4_shuffle(vm0, vm0, 1, 0, 3, 2));
            out_max[j] = wasm_f32x4_extract_lane(vm0, 0);
        }
    }
}

static void lin_fast(kt_wk *K, const kt_lin *l, const float *X, int J, int xs, float *Y, int ys) {
    (void)K;
    kw_lin_exec(kw_find_lin(l), X, NULL, J, xs, Y, ys, 0, NULL);
}

static void run_pass_fast(const kt_stack *S, const kt_pass *p, const float *x, float *y, int J, int D) {
    const kt_wpass *op = kw_find_pass(p);
    const int k = op->k, c = k / 2, dD = op->d * D;
    const float rD = f_recip((float)D);
    float tmax[KW] __attribute__((aligned(16)));
    float hmax[KW] __attribute__((aligned(16)));
    for (int j = 0; j < J; j++) {
        float *t = g_t + j * D;
        const float *r = x + (j - c * op->d) * D;
        for (int i = 0; i < D; i += 4) {
            v128_t v = wasm_f32x4_mul(wasm_v128_load(op->w_raw[0] + i), wasm_v128_load(r + i));
            for (int n = 1; n < k; n++)
                v = wasm_f32x4_add(v, wasm_f32x4_mul(wasm_v128_load(op->w_raw[n] + i), wasm_v128_load(r + n * dD + i)));
            wasm_v128_store(t + i, wasm_f32x4_mul(v, wasm_v128_load(op->ts + i)));
        }
        float mu = 0.0f, vv = 0.0f;
        for (int i = 0; i < D; i++) mu += t[i];
        mu *= rD;
        for (int i = 0; i < D; i++) { const float d = t[i] - mu; t[i] = d; vv += d * d; }
        const v128_t inv = wasm_f32x4_splat(f_rsqrt(vv * rD + 1e-6f));
        v128_t vm = wasm_f32x4_splat(1e-20f);
        for (int i = 0; i < D; i += 4) {
            v128_t u = wasm_f32x4_mul(wasm_v128_load(t + i), inv);
            u = wasm_f32x4_add(wasm_f32x4_mul(u, wasm_v128_load(op->g + i)), wasm_v128_load(op->bi + i));
            vm = wasm_f32x4_pmax(vm, wasm_f32x4_abs(u));
            wasm_v128_store(t + i, u);
        }
        vm = wasm_f32x4_pmax(vm, wasm_i32x4_shuffle(vm, vm, 2, 3, 0, 1));
        vm = wasm_f32x4_pmax(vm, wasm_i32x4_shuffle(vm, vm, 1, 0, 3, 2));
        tmax[j] = wasm_f32x4_extract_lane(vm, 0);
    }
    const kt_wlin *up = kw_find_lin(S->up + p->u);
    const kt_wlin *dn = kw_find_lin(S->dn + p->u);
    kw_lin_exec(up, g_t, tmax, J, D, g_h, up->out, 1, hmax);
    kw_lin_exec(dn, g_h, hmax, J, up->out, g_t, D, 0, NULL);
    for (int j = 0; j < J; j++) {
        const float *xj = x + j * D, *tj = g_t + j * D;
        float *yj = y + j * D;
        for (int i = 0; i < D; i += 4)
            wasm_v128_store(yj + i, wasm_f32x4_add(wasm_v128_load(xj + i), wasm_f32x4_mul(wasm_v128_load(tj + i), wasm_v128_load(op->re + i))));
    }
}

static void kw_fftn_simd(float *re, float *im) {
    for (int i = 0; i < NFFT; i++) {
        const int j = kw_rv[i];
        if (j > i) {
            float t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (float *pr = re, *pi = im; pr < re + NFFT; pr += 4, pi += 4) {
        const float a0r = pr[0], a0i = pi[0], b1r = pr[1], b1i = pi[1], b2r = pr[2], b2i = pi[2], b3r = pr[3], b3i = pi[3];
        const float t0r = a0r + b2r, t0i = a0i + b2i, t1r = a0r - b2r, t1i = a0i - b2i;
        const float t2r = b1r + b3r, t2i = b1i + b3i, t3r = b1r - b3r, t3i = b1i - b3i;
        pr[0] = t0r + t2r; pi[0] = t0i + t2i; pr[2] = t0r - t2r; pi[2] = t0i - t2i;
        pr[1] = t1r + t3i; pi[1] = t1i - t3r; pr[3] = t1r - t3i; pi[3] = t1i + t3r;
    }
    const float *tp_stage = kw_tw;
    for (int len = 16; len <= NFFT; len <<= 2) {
        const int q = len >> 2;
        for (int base = 0; base < NFFT; base += len) {
            const float *tp = tp_stage;
            float *br = re + base, *bi = im + base;
            for (int k = 0; k < q; k += 4, tp += 24) {
                v128_t w1r = wasm_v128_load(tp),      w1i = wasm_v128_load(tp + 4);
                v128_t w2r = wasm_v128_load(tp + 8),  w2i = wasm_v128_load(tp + 12);
                v128_t w3r = wasm_v128_load(tp + 16), w3i = wasm_v128_load(tp + 20);
                v128_t a0r = wasm_v128_load(br + k),         a0i = wasm_v128_load(bi + k);
                v128_t x1r = wasm_v128_load(br + k + q),     x1i = wasm_v128_load(bi + k + q);
                v128_t x2r = wasm_v128_load(br + k + 2 * q), x2i = wasm_v128_load(bi + k + 2 * q);
                v128_t x3r = wasm_v128_load(br + k + 3 * q), x3i = wasm_v128_load(bi + k + 3 * q);
                v128_t b1r = wasm_f32x4_sub(wasm_f32x4_mul(x1r, w1r), wasm_f32x4_mul(x1i, w1i));
                v128_t b1i = wasm_f32x4_add(wasm_f32x4_mul(x1r, w1i), wasm_f32x4_mul(x1i, w1r));
                v128_t b2r = wasm_f32x4_sub(wasm_f32x4_mul(x2r, w2r), wasm_f32x4_mul(x2i, w2i));
                v128_t b2i = wasm_f32x4_add(wasm_f32x4_mul(x2r, w2i), wasm_f32x4_mul(x2i, w2r));
                v128_t b3r = wasm_f32x4_sub(wasm_f32x4_mul(x3r, w3r), wasm_f32x4_mul(x3i, w3i));
                v128_t b3i = wasm_f32x4_add(wasm_f32x4_mul(x3r, w3i), wasm_f32x4_mul(x3i, w3r));
                v128_t t0r = wasm_f32x4_add(a0r, b2r), t0i = wasm_f32x4_add(a0i, b2i);
                v128_t t1r = wasm_f32x4_sub(a0r, b2r), t1i = wasm_f32x4_sub(a0i, b2i);
                v128_t t2r = wasm_f32x4_add(b1r, b3r), t2i = wasm_f32x4_add(b1i, b3i);
                v128_t t3r = wasm_f32x4_sub(b1r, b3r), t3i = wasm_f32x4_sub(b1i, b3i);
                wasm_v128_store(br + k,         wasm_f32x4_add(t0r, t2r));
                wasm_v128_store(bi + k,         wasm_f32x4_add(t0i, t2i));
                wasm_v128_store(br + k + 2 * q, wasm_f32x4_sub(t0r, t2r));
                wasm_v128_store(bi + k + 2 * q, wasm_f32x4_sub(t0i, t2i));
                wasm_v128_store(br + k + q,     wasm_f32x4_add(t1r, t3i));
                wasm_v128_store(bi + k + q,     wasm_f32x4_sub(t1i, t3r));
                wasm_v128_store(br + k + 3 * q, wasm_f32x4_sub(t1r, t3i));
                wasm_v128_store(bi + k + 3 * q, wasm_f32x4_add(t1i, t3r));
            }
        }
        tp_stage += (q / 4) * 24;
    }
}

static void kw_fft4_simd(v128_t *re, v128_t *im) {
    for (int i = 0; i < NFFT; i++) {
        const int j = kw_rv[i];
        if (j > i) {
            v128_t t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (int i = 0; i < NFFT; i += 4) {
        v128_t a0r = re[i], a0i = im[i], b1r = re[i + 1], b1i = im[i + 1];
        v128_t b2r = re[i + 2], b2i = im[i + 2], b3r = re[i + 3], b3i = im[i + 3];
        v128_t t0r = wasm_f32x4_add(a0r, b2r), t0i = wasm_f32x4_add(a0i, b2i);
        v128_t t1r = wasm_f32x4_sub(a0r, b2r), t1i = wasm_f32x4_sub(a0i, b2i);
        v128_t t2r = wasm_f32x4_add(b1r, b3r), t2i = wasm_f32x4_add(b1i, b3i);
        v128_t t3r = wasm_f32x4_sub(b1r, b3r), t3i = wasm_f32x4_sub(b1i, b3i);
        re[i]     = wasm_f32x4_add(t0r, t2r); im[i]     = wasm_f32x4_add(t0i, t2i);
        re[i + 2] = wasm_f32x4_sub(t0r, t2r); im[i + 2] = wasm_f32x4_sub(t0i, t2i);
        re[i + 1] = wasm_f32x4_add(t1r, t3i); im[i + 1] = wasm_f32x4_sub(t1i, t3r);
        re[i + 3] = wasm_f32x4_sub(t1r, t3i); im[i + 3] = wasm_f32x4_add(t1i, t3r);
    }
    for (int len = 16; len <= NFFT; len <<= 2) {
        const int q = len >> 2, st = NFFT / len;
        for (int k = 0; k < q; k++) {
            v128_t w1r = wasm_f32x4_splat(g_sin[k * st + 256]),     w1i = wasm_f32x4_splat(-g_sin[k * st]);
            v128_t w2r = wasm_f32x4_splat(g_sin[2 * k * st + 256]), w2i = wasm_f32x4_splat(-g_sin[2 * k * st]);
            v128_t w3r = wasm_f32x4_splat(g_sin[3 * k * st + 256]), w3i = wasm_f32x4_splat(-g_sin[3 * k * st]);
            for (int base = k; base < NFFT; base += len) {
                v128_t a0r = re[base], a0i = im[base], x1r = re[base + q], x1i = im[base + q];
                v128_t x2r = re[base + 2 * q], x2i = im[base + 2 * q], x3r = re[base + 3 * q], x3i = im[base + 3 * q];
                v128_t b1r = wasm_f32x4_sub(wasm_f32x4_mul(x1r, w1r), wasm_f32x4_mul(x1i, w1i));
                v128_t b1i = wasm_f32x4_add(wasm_f32x4_mul(x1r, w1i), wasm_f32x4_mul(x1i, w1r));
                v128_t b2r = wasm_f32x4_sub(wasm_f32x4_mul(x2r, w2r), wasm_f32x4_mul(x2i, w2i));
                v128_t b2i = wasm_f32x4_add(wasm_f32x4_mul(x2r, w2i), wasm_f32x4_mul(x2i, w2r));
                v128_t b3r = wasm_f32x4_sub(wasm_f32x4_mul(x3r, w3r), wasm_f32x4_mul(x3i, w3i));
                v128_t b3i = wasm_f32x4_add(wasm_f32x4_mul(x3r, w3i), wasm_f32x4_mul(x3i, w3r));
                v128_t t0r = wasm_f32x4_add(a0r, b2r), t0i = wasm_f32x4_add(a0i, b2i);
                v128_t t1r = wasm_f32x4_sub(a0r, b2r), t1i = wasm_f32x4_sub(a0i, b2i);
                v128_t t2r = wasm_f32x4_add(b1r, b3r), t2i = wasm_f32x4_add(b1i, b3i);
                v128_t t3r = wasm_f32x4_sub(b1r, b3r), t3i = wasm_f32x4_sub(b1i, b3i);
                re[base]         = wasm_f32x4_add(t0r, t2r); im[base]         = wasm_f32x4_add(t0i, t2i);
                re[base + 2 * q] = wasm_f32x4_sub(t0r, t2r); im[base + 2 * q] = wasm_f32x4_sub(t0i, t2i);
                re[base + q]     = wasm_f32x4_add(t1r, t3i); im[base + q]     = wasm_f32x4_sub(t1i, t3r);
                re[base + 3 * q] = wasm_f32x4_sub(t1r, t3i); im[base + 3 * q] = wasm_f32x4_add(t1i, t3r);
            }
        }
    }
}

static void kw_source_hop(int i0, int i1, int s0, int s1) {
    const float f0 = hz[i0 & 255], f1 = hz[i1 & 255];
    const int u0 = vu[i0 & 255], u1 = vu[i1 & 255];
    const float df = f1 - f0;
    int wi = (s0 + HOP / 2) % HOP;
    uint32_t ph = Q.ph, rs = Q.rs;

    if (!(u0 | u1)) {
        for (int s = s0; s < s1; s++) {
            float f = f0 + df * kw_hop[wi];
            if (++wi == HOP) wi = 0;
            if (f < 40.0f) f = 40.0f;
            ph += (uint32_t)f_round(f * 2796.20264f) << 6;
            r_sh[s & 4095] = 0;
            rs = rs * 1664525u + 1013904223u;
            r_sn[s & 4095] = (int16_t)((int32_t)rs >> 16);
        }
        Q.ph = ph; Q.rs = rs;
        return;
    }

    int K = Q.K;
    float flo_s = f0 < f1 ? f0 : f1; if (flo_s < 40.0f) flo_s = 40.0f;
    float fhi_s = f0 > f1 ? f0 : f1; if (fhi_s < 40.0f) fhi_s = 40.0f;
    int K_lo = K; while (K_lo < 120 && flo_s * (float)(K_lo + 1) <= 11000.0f) K_lo++; while (K_lo > 1 && flo_s * (float)K_lo > 11000.0f) K_lo--;
    int K_hi = K; while (K_hi < 120 && fhi_s * (float)(K_hi + 1) <= 11000.0f) K_hi++; while (K_hi > 1 && fhi_s * (float)K_hi > 11000.0f) K_hi--;

    int s = s0;
    if (K_lo == K_hi) {
        if (K_lo != Q.K) { Q.K = (int16_t)K_lo; Q.rK = f_rsqrt((float)K_lo) * SRC; }
        const uint32_t Ku = (uint32_t)K_lo;
        const v128_t vK = wasm_i32x4_splat((int32_t)Ku), vK1 = wasm_i32x4_splat((int32_t)(Ku + 1));
        const v128_t vKpair = wasm_f32x4_splat((float)(K_lo * (K_lo + 1) / 2));
        const v128_t vrK = wasm_f32x4_splat(Q.rK);
        const v128_t vf0 = wasm_f32x4_splat(f0), vdf = wasm_f32x4_splat(df), v40 = wasm_f32x4_splat(40.0f);
        const v128_t vphc = wasm_f32x4_splat(2796.20264f), vu0 = wasm_f32x4_splat((float)u0), vdu = wasm_f32x4_splat((float)(u1 - u0));
        const v128_t veps = wasm_f32x4_splat(1e-3f), vlin = wasm_f32x4_splat(1.46291804e-9f), vhalf = wasm_f32x4_splat(0.5f);
        const v128_t vmagic = wasm_f32x4_splat(12582912.0f), vmoff = wasm_i32x4_splat(0x4B400000), vzero = wasm_i32x4_splat(0);
        while (s + 4 <= s1 && wi + 4 <= HOP) {
            v128_t vw = wasm_v128_load(kw_hop + wi);
            wi += 4; if (wi == HOP) wi = 0;
            v128_t vf = wasm_f32x4_pmax(v40, wasm_f32x4_add(vf0, wasm_f32x4_mul(vdf, vw)));
            v128_t dph = wasm_i32x4_shl(wasm_i32x4_sub(wasm_f32x4_add(wasm_f32x4_mul(vf, vphc), vmagic), vmoff), 6);
            v128_t psum = wasm_i32x4_add(dph, wasm_i32x4_shuffle(vzero, dph, 0, 4, 5, 6));
            psum = wasm_i32x4_add(psum, wasm_i32x4_shuffle(vzero, psum, 0, 1, 4, 5));
            v128_t vph = wasm_i32x4_add(wasm_i32x4_splat((int32_t)ph), psum);
            ph = (uint32_t)wasm_i32x4_extract_lane(vph, 3);
            v128_t vh = wasm_u32x4_shr(vph, 1);
            v128_t vd = kw_s32_4(vh);
            v128_t va_main = wasm_f32x4_mul(wasm_f32x4_mul(kw_s32_4(wasm_i32x4_mul(vh, vK)), kw_s32_4(wasm_i32x4_mul(vh, vK1))), kw_recip4(vd));
            v128_t va_small = wasm_f32x4_mul(wasm_f32x4_mul(wasm_f32x4_convert_i32x4(vph), vlin), vKpair);
            v128_t va = wasm_v128_bitselect(va_main, va_small, wasm_f32x4_gt(vd, veps));
            v128_t gain = wasm_f32x4_mul(vrK, wasm_f32x4_add(vu0, wasm_f32x4_mul(vdu, vw)));
            v128_t outi = wasm_i32x4_sub(wasm_f32x4_add(wasm_f32x4_mul(wasm_f32x4_mul(va, gain), vhalf), vmagic), vmoff);
            const int idx = s & 4095;
            if (idx + 4 <= 4096) {
                wasm_v128_store64_lane(r_sh + idx, wasm_i16x8_narrow_i32x4(outi, outi), 0);
                uint32_t r0 = rs * 1664525u + 1013904223u;
                uint32_t r1 = r0 * 1664525u + 1013904223u;
                uint32_t r2 = r1 * 1664525u + 1013904223u;
                uint32_t r3 = r2 * 1664525u + 1013904223u;
                rs = r3;
                uint64_t sn4 = ((uint64_t)(uint16_t)(r0 >> 16))
                             | ((uint64_t)(uint16_t)(r1 >> 16) << 16)
                             | ((uint64_t)(uint16_t)(r2 >> 16) << 32)
                             | ((uint64_t)(uint16_t)(r3 >> 16) << 48);
                memcpy(r_sn + idx, &sn4, 8);
            } else {
                r_sh[(s + 0) & 4095] = (int16_t)wasm_i32x4_extract_lane(outi, 0);
                r_sh[(s + 1) & 4095] = (int16_t)wasm_i32x4_extract_lane(outi, 1);
                r_sh[(s + 2) & 4095] = (int16_t)wasm_i32x4_extract_lane(outi, 2);
                r_sh[(s + 3) & 4095] = (int16_t)wasm_i32x4_extract_lane(outi, 3);
                rs = rs * 1664525u + 1013904223u; r_sn[(s + 0) & 4095] = (int16_t)((int32_t)rs >> 16);
                rs = rs * 1664525u + 1013904223u; r_sn[(s + 1) & 4095] = (int16_t)((int32_t)rs >> 16);
                rs = rs * 1664525u + 1013904223u; r_sn[(s + 2) & 4095] = (int16_t)((int32_t)rs >> 16);
                rs = rs * 1664525u + 1013904223u; r_sn[(s + 3) & 4095] = (int16_t)((int32_t)rs >> 16);
            }
            s += 4;
        }
    }
    Q.ph = ph; Q.rs = rs;
    for (; s < s1; s++) {
        const float w = kw_hop[wi]; if (++wi == HOP) wi = 0;
        float f = f0 + df * w; if (f < 40.0f) f = 40.0f;
        Q.ph += (uint32_t)f_round(f * 2796.20264f) << 6;
        int Kc = Q.K;
        while (Kc < 120 && f * (float)(Kc + 1) <= 11000.0f) Kc++;
        while (Kc > 1 && f * (float)Kc > 11000.0f) Kc--;
        if (Kc != Q.K) { Q.K = (int16_t)Kc; Q.rK = f_rsqrt((float)Kc) * SRC; }
        const uint32_t h = Q.ph >> 1; const float d = s32(h);
        float a = d > 1e-3f ? s32(h * (uint32_t)Kc) * s32(h * (uint32_t)(Kc + 1)) * f_recip(d)
                            : (float)(int32_t)Q.ph * 1.46291804e-9f * (float)(Kc * (Kc + 1) / 2);
        a *= Q.rK * ((float)u0 + (float)(u1 - u0) * w);
        r_sh[s & 4095] = (int16_t)f_round(a * 0.5f);
        Q.rs = Q.rs * 1664525u + 1013904223u;
        r_sn[s & 4095] = (int16_t)((int32_t)Q.rs >> 16);
    }
}

static int kw_check_voiced(const int16_t *r, int j) {
    int t = j * HOP - WIN / 2;
    if (t >= 0 && t + WIN <= Q.n) {
        int u = t & 4095;
        if (u + WIN <= 4096) {
            v128_t acc = wasm_i32x4_splat(0);
            for (int i = 0; i < WIN; i += 8) acc = wasm_v128_or(acc, wasm_v128_load(r + u + i));
            return wasm_v128_any_true(acc);
        }
    }
    int any = 0;
    for (int i = 0; i < WIN; i++, t++) {
        int u = t;
        if (u < 0) u = -u;
        if (u >= Q.n) u = 2 * (Q.n - 1) - u;
        if (u < 0) u = 0;
        any |= r[u & 4095];
    }
    return any != 0;
}

static void kw_fill_win(const int16_t *r, int j, float g, float *dst) {
    int t = j * HOP - WIN / 2;
    if (t >= 0 && t + WIN <= Q.n && (t & 4095) + WIN <= 4096) {
        const int16_t *src = r + (t & 4095);
        const v128_t vg = wasm_f32x4_splat(g);
        for (int i = 0; i < WIN; i += 8) {
            v128_t v16 = wasm_v128_load(src + i);
            v128_t f0 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(v16));
            v128_t f1 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(v16));
            wasm_v128_store(dst + i,     wasm_f32x4_mul(wasm_f32x4_mul(f0, vg), wasm_v128_load(g_win + i)));
            wasm_v128_store(dst + i + 4, wasm_f32x4_mul(wasm_f32x4_mul(f1, vg), wasm_v128_load(g_win + i + 4)));
        }
        return;
    }
    for (int i = 0; i < WIN; i++, t++) {
        int u = t;
        if (u < 0) u = -u;
        if (u >= Q.n) u = 2 * (Q.n - 1) - u;
        if (u < 0) u = 0;
        dst[i] = (float)r[u & 4095] * g * g_win[i];
    }
}

static void kw_fill_full(const int16_t *r, int j, float g, float *dst) {
    memset(dst, 0, ((NFFT - WIN) / 2) * sizeof(float));
    memset(dst + (NFFT + WIN) / 2, 0, ((NFFT - WIN) / 2) * sizeof(float));
    kw_fill_win(r, j, g, dst + (NFFT - WIN) / 2);
}

static void kw_emit(int j) {
    int16_t pcm[HOP] __attribute__((aligned(16)));
    const int s0 = j * HOP - WIN / 2;
    /* Interior fast path: preserves exact Q.rest silence tail at end of sentence! */
    if (j >= 4 && j <= Q.T && s0 >= 0 && s0 + HOP <= Q.n - Q.rest) {
        const v128_t vr = wasm_f32x4_splat(1.0f / 1.5f);
        const v128_t vg = wasm_f32x4_splat(KT_GAIN * 32768.0f);
        const v128_t magic = wasm_f32x4_splat(12582912.0f);
        const v128_t moff  = wasm_i32x4_splat(0x4B400000);
        for (int i = 0; i < HOP; i += 8) {
            v128_t v0 = wasm_f32x4_mul(wasm_f32x4_mul(wasm_v128_load(g_ola + i),     vr), vg);
            v128_t v1 = wasm_f32x4_mul(wasm_f32x4_mul(wasm_v128_load(g_ola + i + 4), vr), vg);
            v128_t i0 = wasm_i32x4_sub(wasm_f32x4_add(v0, magic), moff);
            v128_t i1 = wasm_i32x4_sub(wasm_f32x4_add(v1, magic), moff);
            wasm_v128_store(pcm + i, wasm_i16x8_narrow_i32x4(i0, i1));
        }
        Q.out(pcm, HOP, Q.user);
        Q.done += HOP;
        memmove(g_ola, g_ola + HOP, (WIN - HOP) * sizeof(float));
        memset(g_ola + WIN - HOP, 0, HOP * sizeof(float));
        return;
    }
    emit(j);
}

static void kw_join2_single(const float *Ar, const float *Ai, const float *Br, const float *Bi) {
    for (int k = 0; k < NFFT; k++) {
        const int m = k < NB ? k : NFFT - k;
        float ai = 0.0f, bi = 0.0f;
        if (Ai && m && m < NB - 1) {
            ai = k < NB ? Ai[m] : -Ai[m];
            bi = k < NB ? Bi[m] : -Bi[m];
        }
        g_fr[k] = Ar[m] - bi;
        g_fi[k] = ai + Br[m];
    }
    kw_fftn_simd(g_fi, g_fr);
}

static void kw_split2_buf(const float *restrict fr, const float *restrict fi,
                          float *restrict Ar, float *restrict Ai,
                          float *restrict Br, float *restrict Bi) {
    if (Ar) { Ar[0] = fr[0]; Br[0] = fi[0]; }
    Ai[0] = 0.0f; Bi[0] = 0.0f;
    const v128_t half = wasm_f32x4_splat(0.5f), mhalf = wasm_f32x4_splat(-0.5f);
    for (int k = 1; k + 4 <= NB; k += 4) {
        const int m = NFFT - k - 3;
        v128_t zr = wasm_v128_load(fr + k), zi = wasm_v128_load(fi + k);
        v128_t vr = wasm_v128_load(fr + m), vi = wasm_v128_load(fi + m);
        v128_t cr = wasm_i32x4_shuffle(vr, vr, 3, 2, 1, 0);
        v128_t ci = wasm_f32x4_neg(wasm_i32x4_shuffle(vi, vi, 3, 2, 1, 0));
        if (Ar) {
            wasm_v128_store(Ar + k, wasm_f32x4_mul(half, wasm_f32x4_add(zr, cr)));
            wasm_v128_store(Br + k, wasm_f32x4_mul(half, wasm_f32x4_sub(zi, ci)));
        }
        wasm_v128_store(Ai + k, wasm_f32x4_mul(half,  wasm_f32x4_add(zi, ci)));
        wasm_v128_store(Bi + k, wasm_f32x4_mul(mhalf, wasm_f32x4_sub(zr, cr)));
    }
    if (Ar) { Ar[NB - 1] = fr[NB - 1]; Br[NB - 1] = fi[NB - 1]; }
    Ai[NB - 1] = 0.0f; Bi[NB - 1] = 0.0f;
}

static void synth_job_fast(int j0, int n, int is_last, const float *C) {

    int need = (j0 + n - 1) * HOP + WIN / 2;
    if (need > Q.n || is_last) need = Q.n;
    while (Q.src < need) {
        int i0 = Q.src < HOP / 2 ? 0 : (Q.src - HOP / 2) / HOP;
        int i1 = i0 + 1 < Q.T ? i0 + 1 : Q.T - 1;
        int e  = (i0 + 1) * HOP + HOP / 2;
        if (Q.src < HOP / 2) { i1 = 0; e = HOP / 2; }
        if (e > need) e = need;
        kw_source_hop(i0, i1, Q.src, e);
        Q.src = e;
    }

    int vflag[KW];
    float x[KW * KT_NC] __attribute__((aligned(16)));
    const v128_t vbss = wasm_f32x4_splat(kt_bss);
    for (int r = 0; r < n; r++) {
        vflag[r] = kw_check_voiced(r_sh, j0 + r);
        for (int k = 0; k < KT_NC; k += 4)
            wasm_v128_store(x + r * KT_NC + k, wasm_f32x4_mul(wasm_f32x4_mul(wasm_v128_load(C + r * KT_NC + k), wasm_v128_load(kw_bscale + k)), vbss));
    }

    kw_lin_exec(kw_find_lin(&kt_BN), x + KT_RH, NULL, n, KT_NC, kw_aN_data, KT_NB_PAD, 0, NULL);
    const v128_t v6 = wasm_f32x4_splat(6.0f), vm12 = wasm_f32x4_splat(-12.0f);
    for (int r = 0; r < n; r++)
        for (int b = 0; b < NB; b += 4)
            wasm_v128_store((kw_aN_data + (r) * KT_NB_PAD) + b, wasm_f32x4_pmin(v6, wasm_f32x4_add(wasm_v128_load((kw_aN_data + (r) * KT_NB_PAD) + b), wasm_v128_load(kw_meanN + b))));

    const int npairs = (n + 1) >> 1;
    int vpairs[4], nvp = 0, vmap[KW], nvframes = 0;
    float xv[KW * KT_NC] __attribute__((aligned(16)));
    for (int p = 0; p < npairs; p++) {
        const int r0 = 2 * p, two = (r0 + 1 < n);
        if (vflag[r0] | (two ? vflag[r0 + 1] : 0)) {
            vpairs[nvp++] = p;
            vmap[r0] = nvframes;
            memcpy(xv + nvframes * KT_NC, x + r0 * KT_NC, KT_NC * sizeof(float));
            nvframes++;
            if (two) {
                vmap[r0 + 1] = nvframes;
                memcpy(xv + nvframes * KT_NC, x + (r0 + 1) * KT_NC, KT_NC * sizeof(float));
                nvframes++;
            }
        }
    }

    if (nvp > 0) {
        if (nvp == 4 && nvframes == 8) {
            kw_lin_exec(kw_find_lin(&kt_BH), x, NULL, 8, KT_NC, kw_aH_data, KT_NB_PAD, 0, NULL);
            kw_lin_exec(kw_find_lin(&kt_BP), x + KT_RH + KT_RN, NULL, 8, KT_NC, kw_rp_data, KT_NPH_PAD, 0, NULL);
            for (int r = 0; r < 8; r++)
                for (int b = 0; b < NB; b += 4)
                    wasm_v128_store((kw_aH_data + (r) * KT_NB_PAD) + b, wasm_f32x4_pmax(vm12, wasm_f32x4_pmin(v6, wasm_f32x4_add(wasm_v128_load((kw_aH_data + (r) * KT_NB_PAD) + b), wasm_v128_load(kw_meanH + b)))));
        } else {
            static float tmpH_data[KW * KT_NB_PAD] __attribute__((aligned(16)));
            static float tmpP_data[KW * KT_NPH_PAD] __attribute__((aligned(16)));
            kw_lin_exec(kw_find_lin(&kt_BH), xv, NULL, nvframes, KT_NC, tmpH_data, KT_NB_PAD, 0, NULL);
            kw_lin_exec(kw_find_lin(&kt_BP), xv + KT_RH + KT_RN, NULL, nvframes, KT_NC, tmpP_data, KT_NPH_PAD, 0, NULL);
            for (int r = 0; r < nvframes; r++)
                for (int b = 0; b < NB; b += 4)
                    wasm_v128_store((tmpH_data + (r) * KT_NB_PAD) + b, wasm_f32x4_pmax(vm12, wasm_f32x4_pmin(v6, wasm_f32x4_add(wasm_v128_load((tmpH_data + (r) * KT_NB_PAD) + b), wasm_v128_load(kw_meanH + b)))));
            for (int pi = 0; pi < nvp; pi++) {
                const int p = vpairs[pi], r0 = 2 * p, two = (r0 + 1 < n);
                memcpy((kw_aH_data + (r0) * KT_NB_PAD), (tmpH_data + (vmap[r0]) * KT_NB_PAD), NB * sizeof(float));
                memcpy((kw_rp_data + (r0) * KT_NPH_PAD), (tmpP_data + (vmap[r0]) * KT_NPH_PAD), KT_NPH * sizeof(float));
                if (two) {
                    memcpy((kw_aH_data + (r0 + 1) * KT_NB_PAD), (tmpH_data + (vmap[r0 + 1]) * KT_NB_PAD), NB * sizeof(float));
                    memcpy((kw_rp_data + (r0 + 1) * KT_NPH_PAD), (tmpP_data + (vmap[r0 + 1]) * KT_NPH_PAD), KT_NPH * sizeof(float));
                } else {
                    memset((kw_aH_data + (r0 + 1) * KT_NB_PAD), 0, NB * sizeof(float));
                }
            }
        }

        if (nvp == 4) {
            kw_f4r[0] = wasm_f32x4_make(kw_aH_data[0], (kw_aH_data + (2) * KT_NB_PAD)[0], (kw_aH_data + (4) * KT_NB_PAD)[0], (kw_aH_data + (6) * KT_NB_PAD)[0]);
            kw_f4i[0] = wasm_f32x4_make((kw_aH_data + (1) * KT_NB_PAD)[0], (kw_aH_data + (3) * KT_NB_PAD)[0], (kw_aH_data + (5) * KT_NB_PAD)[0], (kw_aH_data + (7) * KT_NB_PAD)[0]);
            for (int k = 1; k + 4 <= NB; k += 4) {
                v128_t c0, c1, c2, c3;
                kw_transpose4x4(wasm_v128_load(kw_aH_data + k), wasm_v128_load((kw_aH_data + (2) * KT_NB_PAD) + k), wasm_v128_load((kw_aH_data + (4) * KT_NB_PAD) + k), wasm_v128_load((kw_aH_data + (6) * KT_NB_PAD) + k), &c0, &c1, &c2, &c3);
                kw_f4r[k] = kw_f4r[NFFT - k] = c0; kw_f4r[k + 1] = kw_f4r[NFFT - k - 1] = c1;
                kw_f4r[k + 2] = kw_f4r[NFFT - k - 2] = c2; kw_f4r[k + 3] = kw_f4r[NFFT - k - 3] = c3;
                kw_transpose4x4(wasm_v128_load((kw_aH_data + (1) * KT_NB_PAD) + k), wasm_v128_load((kw_aH_data + (3) * KT_NB_PAD) + k), wasm_v128_load((kw_aH_data + (5) * KT_NB_PAD) + k), wasm_v128_load((kw_aH_data + (7) * KT_NB_PAD) + k), &c0, &c1, &c2, &c3);
                kw_f4i[k] = kw_f4i[NFFT - k] = c0; kw_f4i[k + 1] = kw_f4i[NFFT - k - 1] = c1;
                kw_f4i[k + 2] = kw_f4i[NFFT - k - 2] = c2; kw_f4i[k + 3] = kw_f4i[NFFT - k - 3] = c3;
            }
            kw_f4r[512] = wasm_f32x4_make(kw_aH_data[512], (kw_aH_data + (2) * KT_NB_PAD)[512], (kw_aH_data + (4) * KT_NB_PAD)[512], (kw_aH_data + (6) * KT_NB_PAD)[512]);
            kw_f4i[512] = wasm_f32x4_make((kw_aH_data + (1) * KT_NB_PAD)[512], (kw_aH_data + (3) * KT_NB_PAD)[512], (kw_aH_data + (5) * KT_NB_PAD)[512], (kw_aH_data + (7) * KT_NB_PAD)[512]);
            kw_fft4_simd(kw_f4i, kw_f4r);
            const v128_t w1 = wasm_f32x4_splat(1.0f / NFFT), w2 = wasm_f32x4_splat(2.0f / NFFT);
            kw_f4r[0] = wasm_f32x4_mul(kw_f4r[0], w1); kw_f4i[0] = wasm_f32x4_mul(kw_f4i[0], w1);
            for (int i = 1; i < NFFT / 2; i++) { kw_f4r[i] = wasm_f32x4_mul(kw_f4r[i], w2); kw_f4i[i] = wasm_f32x4_mul(kw_f4i[i], w2); }
            kw_f4r[NFFT / 2] = wasm_f32x4_mul(kw_f4r[NFFT / 2], w1); kw_f4i[NFFT / 2] = wasm_f32x4_mul(kw_f4i[NFFT / 2], w1);
            memset(kw_f4r + NFFT / 2 + 1, 0, (NFFT / 2 - 1) * sizeof(v128_t));
            memset(kw_f4i + NFFT / 2 + 1, 0, (NFFT / 2 - 1) * sizeof(v128_t));
            kw_fft4_simd(kw_f4r, kw_f4i);
            const v128_t half = wasm_f32x4_splat(0.5f), mhalf = wasm_f32x4_splat(-0.5f);
            for (int r = 0; r < 8; r++) kw_ph[r][0] = 0.0f;
            for (int k = 1; k + 4 <= NB; k += 4) {
                v128_t a0 = wasm_f32x4_mul(half, wasm_f32x4_sub(kw_f4i[k], kw_f4i[NFFT - k]));
                v128_t a1 = wasm_f32x4_mul(half, wasm_f32x4_sub(kw_f4i[k + 1], kw_f4i[NFFT - k - 1]));
                v128_t a2 = wasm_f32x4_mul(half, wasm_f32x4_sub(kw_f4i[k + 2], kw_f4i[NFFT - k - 2]));
                v128_t a3 = wasm_f32x4_mul(half, wasm_f32x4_sub(kw_f4i[k + 3], kw_f4i[NFFT - k - 3]));
                v128_t b0 = wasm_f32x4_mul(mhalf, wasm_f32x4_sub(kw_f4r[k], kw_f4r[NFFT - k]));
                v128_t b1 = wasm_f32x4_mul(mhalf, wasm_f32x4_sub(kw_f4r[k + 1], kw_f4r[NFFT - k - 1]));
                v128_t b2 = wasm_f32x4_mul(mhalf, wasm_f32x4_sub(kw_f4r[k + 2], kw_f4r[NFFT - k - 2]));
                v128_t b3 = wasm_f32x4_mul(mhalf, wasm_f32x4_sub(kw_f4r[k + 3], kw_f4r[NFFT - k - 3]));
                v128_t c0, c1, c2, c3;
                kw_transpose4x4(a0, a1, a2, a3, &c0, &c1, &c2, &c3);
                wasm_v128_store(kw_ph[0] + k, c0); wasm_v128_store(kw_ph[2] + k, c1); wasm_v128_store(kw_ph[4] + k, c2); wasm_v128_store(kw_ph[6] + k, c3);
                kw_transpose4x4(b0, b1, b2, b3, &c0, &c1, &c2, &c3);
                wasm_v128_store(kw_ph[1] + k, c0); wasm_v128_store(kw_ph[3] + k, c1); wasm_v128_store(kw_ph[5] + k, c2); wasm_v128_store(kw_ph[7] + k, c3);
            }
            for (int r = 0; r < 8; r++) kw_ph[r][512] = 0.0f;
        } else {
            for (int pi = 0; pi < nvp; pi++) {
                const int p = vpairs[pi], r0 = 2 * p;
                kw_join2_single((kw_aH_data + (r0) * KT_NB_PAD), NULL, (kw_aH_data + (r0 + 1) * KT_NB_PAD), NULL);
                g_fr[0] *= 1.0f / NFFT; g_fi[0] *= 1.0f / NFFT;
                for (int i = 1; i < NFFT / 2; i++) { g_fr[i] *= 2.0f / NFFT; g_fi[i] *= 2.0f / NFFT; }
                g_fr[NFFT / 2] *= 1.0f / NFFT; g_fi[NFFT / 2] *= 1.0f / NFFT;
                memset(g_fr + NFFT / 2 + 1, 0, (NFFT / 2 - 1) * sizeof(float));
                memset(g_fi + NFFT / 2 + 1, 0, (NFFT / 2 - 1) * sizeof(float));
                kw_fftn_simd(g_fr, g_fi);
                kw_split2_buf(g_fr, g_fi, NULL, kw_ph[r0], NULL, kw_ph[r0 + 1]);
            }
        }
        for (int pi = 0; pi < nvp; pi++) {
            const int p = vpairs[pi], r0 = 2 * p, nr = (r0 + 1 < n) ? 2 : 1;
            for (int r = r0; r < r0 + nr; r++) {
                int b = 0;
                for (; b + 4 <= KT_NPH; b += 4)
                    wasm_v128_store(kw_ph[r] + b, wasm_f32x4_add(wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(kw_ph[r] + b), wasm_v128_load(kw_pha + b)), wasm_v128_load(kw_phb + b)), wasm_v128_load((kw_rp_data + (r) * KT_NPH_PAD) + b)));
                for (; b < KT_NPH; b++) kw_ph[r][b] = kw_ph[r][b] * kw_pha[b] + kw_phb[b] + (kw_rp_data + (r) * KT_NPH_PAD)[b];
                for (; b < ((KT_NPH + 3) & ~3); b++) kw_ph[r][b] = kw_ph[r][b] * kw_pha[b] + kw_phb[b];
                for (; b < NB; b += 4)
                    wasm_v128_store(kw_ph[r] + b, wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(kw_ph[r] + b), wasm_v128_load(kw_pha + b)), wasm_v128_load(kw_phb + b)));
            }
        }
    }

    int r = 0;
    static float tmp_fr[4][NFFT] __attribute__((aligned(16)));
    static float tmp_fi[4][NFFT] __attribute__((aligned(16)));
    static float S4[4][4][KT_NB_PAD] __attribute__((aligned(16)));
    for (; r + 4 <= n; r += 4) {
        const int pad = (NFFT - WIN) / 2;
        const int any_v4 = vflag[r] | vflag[r + 1] | vflag[r + 2] | vflag[r + 3];
        memset(kw_f4i, 0, pad * sizeof(v128_t));
        memset(kw_f4i + pad + WIN, 0, pad * sizeof(v128_t));
        for (int l = 0; l < 4; l++) kw_fill_win(r_sn, j0 + r + l, 1.0f / (32768.0f * 256.0f), tmp_fi[l]);
        for (int i = 0; i < WIN; i += 4)
            kw_transpose4x4(wasm_v128_load(tmp_fi[0] + i), wasm_v128_load(tmp_fi[1] + i), wasm_v128_load(tmp_fi[2] + i), wasm_v128_load(tmp_fi[3] + i),
                            &kw_f4i[pad + i], &kw_f4i[pad + i + 1], &kw_f4i[pad + i + 2], &kw_f4i[pad + i + 3]);
        if (any_v4) {
            memset(kw_f4r, 0, pad * sizeof(v128_t));
            memset(kw_f4r + pad + WIN, 0, pad * sizeof(v128_t));
            for (int l = 0; l < 4; l++) {
                if (vflag[r + l]) kw_fill_win(r_sh, j0 + r + l, 2.0f / (SRC * 256.0f), tmp_fr[l]);
                else memset(tmp_fr[l], 0, WIN * sizeof(float));
            }
            for (int i = 0; i < WIN; i += 4)
                kw_transpose4x4(wasm_v128_load(tmp_fr[0] + i), wasm_v128_load(tmp_fr[1] + i), wasm_v128_load(tmp_fr[2] + i), wasm_v128_load(tmp_fr[3] + i),
                                &kw_f4r[pad + i], &kw_f4r[pad + i + 1], &kw_f4r[pad + i + 2], &kw_f4r[pad + i + 3]);
        } else {
            memset(kw_f4r, 0, NFFT * sizeof(v128_t));
        }
        kw_fft4_simd(kw_f4r, kw_f4i);
        const v128_t half = wasm_f32x4_splat(0.5f), mhalf = wasm_f32x4_splat(-0.5f);
        float dc_r[4], dc_i[4], ny_r[4], ny_i[4];
        wasm_v128_store(dc_r, kw_f4r[0]); wasm_v128_store(dc_i, kw_f4i[0]);
        wasm_v128_store(ny_r, kw_f4r[512]); wasm_v128_store(ny_i, kw_f4i[512]);
        for (int l = 0; l < 4; l++) {
            S4[l][0][0] = dc_r[l]; S4[l][1][0] = 0.0f;
            S4[l][2][0] = dc_i[l]; S4[l][3][0] = 0.0f;
            S4[l][0][512] = ny_r[l]; S4[l][1][512] = 0.0f;
            S4[l][2][512] = ny_i[l]; S4[l][3][512] = 0.0f;
        }
        for (int k = 1; k + 4 <= NB; k += 4) {
            v128_t c0, c1, c2, c3;
            if (any_v4) {
                kw_transpose4x4(wasm_f32x4_mul(half, wasm_f32x4_add(kw_f4r[k], kw_f4r[NFFT - k])),
                                wasm_f32x4_mul(half, wasm_f32x4_add(kw_f4r[k + 1], kw_f4r[NFFT - k - 1])),
                                wasm_f32x4_mul(half, wasm_f32x4_add(kw_f4r[k + 2], kw_f4r[NFFT - k - 2])),
                                wasm_f32x4_mul(half, wasm_f32x4_add(kw_f4r[k + 3], kw_f4r[NFFT - k - 3])), &c0, &c1, &c2, &c3);
                wasm_v128_store(S4[0][0] + k, c0); wasm_v128_store(S4[1][0] + k, c1); wasm_v128_store(S4[2][0] + k, c2); wasm_v128_store(S4[3][0] + k, c3);
                kw_transpose4x4(wasm_f32x4_mul(half, wasm_f32x4_sub(kw_f4i[k], kw_f4i[NFFT - k])),
                                wasm_f32x4_mul(half, wasm_f32x4_sub(kw_f4i[k + 1], kw_f4i[NFFT - k - 1])),
                                wasm_f32x4_mul(half, wasm_f32x4_sub(kw_f4i[k + 2], kw_f4i[NFFT - k - 2])),
                                wasm_f32x4_mul(half, wasm_f32x4_sub(kw_f4i[k + 3], kw_f4i[NFFT - k - 3])), &c0, &c1, &c2, &c3);
                wasm_v128_store(S4[0][1] + k, c0); wasm_v128_store(S4[1][1] + k, c1); wasm_v128_store(S4[2][1] + k, c2); wasm_v128_store(S4[3][1] + k, c3);
            }
            kw_transpose4x4(wasm_f32x4_mul(half, wasm_f32x4_add(kw_f4i[k], kw_f4i[NFFT - k])),
                            wasm_f32x4_mul(half, wasm_f32x4_add(kw_f4i[k + 1], kw_f4i[NFFT - k - 1])),
                            wasm_f32x4_mul(half, wasm_f32x4_add(kw_f4i[k + 2], kw_f4i[NFFT - k - 2])),
                            wasm_f32x4_mul(half, wasm_f32x4_add(kw_f4i[k + 3], kw_f4i[NFFT - k - 3])), &c0, &c1, &c2, &c3);
            wasm_v128_store(S4[0][2] + k, c0); wasm_v128_store(S4[1][2] + k, c1); wasm_v128_store(S4[2][2] + k, c2); wasm_v128_store(S4[3][2] + k, c3);
            kw_transpose4x4(wasm_f32x4_mul(mhalf, wasm_f32x4_sub(kw_f4r[k], kw_f4r[NFFT - k])),
                            wasm_f32x4_mul(mhalf, wasm_f32x4_sub(kw_f4r[k + 1], kw_f4r[NFFT - k - 1])),
                            wasm_f32x4_mul(mhalf, wasm_f32x4_sub(kw_f4r[k + 2], kw_f4r[NFFT - k - 2])),
                            wasm_f32x4_mul(mhalf, wasm_f32x4_sub(kw_f4r[k + 3], kw_f4r[NFFT - k - 3])), &c0, &c1, &c2, &c3);
            wasm_v128_store(S4[0][3] + k, c0); wasm_v128_store(S4[1][3] + k, c1); wasm_v128_store(S4[2][3] + k, c2); wasm_v128_store(S4[3][3] + k, c3);
        }
        for (int l = 0; l < 4; l++) {
            const int fi = r + l;
            float *yr = kw_Y[2 * fi], *yi = kw_Y[2 * fi + 1];
            if (!vflag[fi]) {
                for (int b = 0; b < NB; b += 4) {
                    v128_t mn = kw_exp4(wasm_v128_load((kw_aN_data + (fi) * KT_NB_PAD) + b));
                    wasm_v128_store(yr + b, wasm_f32x4_mul(mn, wasm_v128_load(S4[l][2] + b)));
                    wasm_v128_store(yi + b, wasm_f32x4_mul(mn, wasm_v128_load(S4[l][3] + b)));
                }
            } else {
                for (int b = 0; b < NB; b += 4) {
                    v128_t mn = kw_exp4(wasm_v128_load((kw_aN_data + (fi) * KT_NB_PAD) + b));
                    v128_t mh = kw_exp4(wasm_v128_load((kw_aH_data + (fi) * KT_NB_PAD) + b));
                    v128_t vs, vc; kw_sincos4(wasm_v128_load(kw_ph[fi] + b), &vs, &vc);
                    vs = wasm_f32x4_mul(vs, mh); vc = wasm_f32x4_mul(vc, mh);
                    v128_t s0 = wasm_v128_load(S4[l][0] + b), s1 = wasm_v128_load(S4[l][1] + b);
                    wasm_v128_store(yr + b, wasm_f32x4_add(wasm_f32x4_mul(mn, wasm_v128_load(S4[l][2] + b)), wasm_f32x4_sub(wasm_f32x4_mul(vc, s0), wasm_f32x4_mul(vs, s1))));
                    wasm_v128_store(yi + b, wasm_f32x4_add(wasm_f32x4_mul(mn, wasm_v128_load(S4[l][3] + b)), wasm_f32x4_add(wasm_f32x4_mul(vc, s1), wasm_f32x4_mul(vs, s0))));
                }
            }
        }
    }
    for (; r < n; r++) {
        if (vflag[r]) kw_fill_full(r_sh, j0 + r, 2.0f / (SRC * 256.0f), g_fr);
        else memset(g_fr, 0, NFFT * sizeof(float));
        kw_fill_full(r_sn, j0 + r, 1.0f / (32768.0f * 256.0f), g_fi);
        kw_fftn_simd(g_fr, g_fi);
        kw_split2_buf(g_fr, g_fi, S4[0][0], S4[0][1], S4[0][2], S4[0][3]);
        float *yr = kw_Y[2 * r], *yi = kw_Y[2 * r + 1];
        if (!vflag[r]) {
            for (int b = 0; b < NB; b += 4) {
                v128_t mn = kw_exp4(wasm_v128_load((kw_aN_data + (r) * KT_NB_PAD) + b));
                wasm_v128_store(yr + b, wasm_f32x4_mul(mn, wasm_v128_load(S4[0][2] + b)));
                wasm_v128_store(yi + b, wasm_f32x4_mul(mn, wasm_v128_load(S4[0][3] + b)));
            }
        } else {
            for (int b = 0; b < NB; b += 4) {
                v128_t mn = kw_exp4(wasm_v128_load((kw_aN_data + (r) * KT_NB_PAD) + b));
                v128_t mh = kw_exp4(wasm_v128_load((kw_aH_data + (r) * KT_NB_PAD) + b));
                v128_t vs, vc; kw_sincos4(wasm_v128_load(kw_ph[r] + b), &vs, &vc);
                vs = wasm_f32x4_mul(vs, mh); vc = wasm_f32x4_mul(vc, mh);
                v128_t s0 = wasm_v128_load(S4[0][0] + b), s1 = wasm_v128_load(S4[0][1] + b);
                wasm_v128_store(yr + b, wasm_f32x4_add(wasm_f32x4_mul(mn, wasm_v128_load(S4[0][2] + b)), wasm_f32x4_sub(wasm_f32x4_mul(vc, s0), wasm_f32x4_mul(vs, s1))));
                wasm_v128_store(yi + b, wasm_f32x4_add(wasm_f32x4_mul(mn, wasm_v128_load(S4[0][3] + b)), wasm_f32x4_add(wasm_f32x4_mul(vc, s1), wasm_f32x4_mul(vs, s0))));
            }
        }
    }

    const v128_t vinvN = wasm_f32x4_splat(1.0f / NFFT);
    if (n == 8) {
        kw_f4r[0] = wasm_f32x4_make(kw_Y[0][0], kw_Y[4][0], kw_Y[8][0], kw_Y[12][0]);
        kw_f4i[0] = wasm_f32x4_make(kw_Y[2][0], kw_Y[6][0], kw_Y[10][0], kw_Y[14][0]);
        for (int k = 1; k + 4 <= NB; k += 4) {
            v128_t ar0, ar1, ar2, ar3, ai0, ai1, ai2, ai3, br0, br1, br2, br3, bi0, bi1, bi2, bi3;
            kw_transpose4x4(wasm_v128_load(kw_Y[0] + k), wasm_v128_load(kw_Y[4] + k), wasm_v128_load(kw_Y[8] + k), wasm_v128_load(kw_Y[12] + k), &ar0, &ar1, &ar2, &ar3);
            kw_transpose4x4(wasm_v128_load(kw_Y[1] + k), wasm_v128_load(kw_Y[5] + k), wasm_v128_load(kw_Y[9] + k), wasm_v128_load(kw_Y[13] + k), &ai0, &ai1, &ai2, &ai3);
            kw_transpose4x4(wasm_v128_load(kw_Y[2] + k), wasm_v128_load(kw_Y[6] + k), wasm_v128_load(kw_Y[10] + k), wasm_v128_load(kw_Y[14] + k), &br0, &br1, &br2, &br3);
            kw_transpose4x4(wasm_v128_load(kw_Y[3] + k), wasm_v128_load(kw_Y[7] + k), wasm_v128_load(kw_Y[11] + k), wasm_v128_load(kw_Y[15] + k), &bi0, &bi1, &bi2, &bi3);
            kw_f4r[k]     = wasm_f32x4_sub(ar0, bi0); kw_f4r[NFFT - k]     = wasm_f32x4_add(ar0, bi0);
            kw_f4i[k]     = wasm_f32x4_add(ai0, br0); kw_f4i[NFFT - k]     = wasm_f32x4_sub(br0, ai0);
            kw_f4r[k + 1] = wasm_f32x4_sub(ar1, bi1); kw_f4r[NFFT - k - 1] = wasm_f32x4_add(ar1, bi1);
            kw_f4i[k + 1] = wasm_f32x4_add(ai1, br1); kw_f4i[NFFT - k - 1] = wasm_f32x4_sub(br1, ai1);
            kw_f4r[k + 2] = wasm_f32x4_sub(ar2, bi2); kw_f4r[NFFT - k - 2] = wasm_f32x4_add(ar2, bi2);
            kw_f4i[k + 2] = wasm_f32x4_add(ai2, br2); kw_f4i[NFFT - k - 2] = wasm_f32x4_sub(br2, ai2);
            kw_f4r[k + 3] = wasm_f32x4_sub(ar3, bi3); kw_f4r[NFFT - k - 3] = wasm_f32x4_add(ar3, bi3);
            kw_f4i[k + 3] = wasm_f32x4_add(ai3, br3); kw_f4i[NFFT - k - 3] = wasm_f32x4_sub(br3, ai3);
        }
        kw_f4r[512] = wasm_f32x4_make(kw_Y[0][512], kw_Y[4][512], kw_Y[8][512], kw_Y[12][512]);
        kw_f4i[512] = wasm_f32x4_make(kw_Y[2][512], kw_Y[6][512], kw_Y[10][512], kw_Y[14][512]);
        kw_fft4_simd(kw_f4i, kw_f4r);
        const int off = (NFFT - WIN) / 2;
        for (int i = 0; i < WIN; i += 4) {
            v128_t c0, c1, c2, c3;
            kw_transpose4x4(kw_f4r[off + i], kw_f4r[off + i + 1], kw_f4r[off + i + 2], kw_f4r[off + i + 3], &c0, &c1, &c2, &c3);
            wasm_v128_store(tmp_fr[0] + i, c0); wasm_v128_store(tmp_fr[1] + i, c1); wasm_v128_store(tmp_fr[2] + i, c2); wasm_v128_store(tmp_fr[3] + i, c3);
            kw_transpose4x4(kw_f4i[off + i], kw_f4i[off + i + 1], kw_f4i[off + i + 2], kw_f4i[off + i + 3], &c0, &c1, &c2, &c3);
            wasm_v128_store(tmp_fi[0] + i, c0); wasm_v128_store(tmp_fi[1] + i, c1); wasm_v128_store(tmp_fi[2] + i, c2); wasm_v128_store(tmp_fi[3] + i, c3);
        }
        for (int p = 0; p < 4; p++) {
            for (int i = 0; i < WIN; i += 4)
                wasm_v128_store(g_ola + i, wasm_f32x4_add(wasm_v128_load(g_ola + i), wasm_f32x4_mul(wasm_f32x4_mul(wasm_v128_load(tmp_fr[p] + i), wasm_v128_load(g_win + i)), vinvN)));
            kw_emit(j0 + 2 * p);
            for (int i = 0; i < WIN; i += 4)
                wasm_v128_store(g_ola + i, wasm_f32x4_add(wasm_v128_load(g_ola + i), wasm_f32x4_mul(wasm_f32x4_mul(wasm_v128_load(tmp_fi[p] + i), wasm_v128_load(g_win + i)), vinvN)));
            kw_emit(j0 + 2 * p + 1);
        }
    } else {
        for (int p = 0; p < npairs; p++) {
            const int r0 = 2 * p, two = (r0 + 1 < n);
            if (!two) { memset(kw_Y[2 * (r0 + 1)], 0, NB * sizeof(float)); memset(kw_Y[2 * (r0 + 1) + 1], 0, NB * sizeof(float)); }
            kw_join2_single(kw_Y[2 * r0], kw_Y[2 * r0 + 1], kw_Y[2 * (r0 + 1)], kw_Y[2 * (r0 + 1) + 1]);
            for (int sub = 0; sub < 1 + two; sub++) {
                const float *y = (sub ? g_fi : g_fr) + (NFFT - WIN) / 2;
                for (int i = 0; i < WIN; i += 4)
                    wasm_v128_store(g_ola + i, wasm_f32x4_add(wasm_v128_load(g_ola + i), wasm_f32x4_mul(wasm_f32x4_mul(wasm_v128_load(y + i), wasm_v128_load(g_win + i)), vinvN)));
                kw_emit(j0 + r0 + sub);
            }
        }
    }
    if (is_last) { kw_emit(j0 + n); kw_emit(j0 + n + 1); }
}
