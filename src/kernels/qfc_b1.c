// qfc_b1.c — B1：軟體優化（只用 RV64IMC 原有指令），演算法與 runtime/kernels/gemm_b1.h 相同
//
//   1. zero-point 移出內層迴圈：Σ (a − zp)·w = Σ a·w − zp·Σ w（Σ w 每個輸出通道算一次）
//   2. 2 列輸入 × 4 個輸出通道 = 8 個累加器；每個 k 讀 6 個 byte 做 8 個 MAC
#include "qfc.h"
#include "requant.h"

#define OUT(m, n, acc)                                                               \
    out[(m) * N + (n)] = requantize((int32_t)(acc) + bias_eff[n], p->quant_mult[n], p->shift[n], \
                                    p->out_zp, p->act_min, p->act_max)


// bias_eff[n] = bias[n] − in_zp · Σ_k w[n][k]（每次呼叫先算好；實際模型可在載入時算一次）
static int32_t bias_eff[1024];  // N ≤ 1024

static void fold_zero_point(const qfc_params_t *p, const int8_t *w, const int32_t *bias) {
    for (int n = 0; n < p->N; n++) {
        int32_t s = 0;
        for (int k = 0; k < p->K; k++) s += w[n * p->K + k];
        bias_eff[n] = bias[n] - p->in_zp * s;
    }
}

void qfc_b1(const qfc_params_t *p, const int8_t *in, const int8_t *w,
            const int32_t *bias, int8_t *out) {
    const int M = p->M, K = p->K, N = p->N;
    fold_zero_point(p, w, bias);
    int m = 0;
    for (; m + 1 < M; m += 2) {
        const int8_t *a0 = in + m * K, *a1 = a0 + K;
        int n = 0;
        for (; n + 3 < N; n += 4) {
            const int8_t *w0 = w + n * K, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;
            int32_t c00 = 0, c01 = 0, c02 = 0, c03 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0;
            for (int k = 0; k < K; k++) {
                int32_t x0 = a0[k], x1 = a1[k];
                int32_t y0 = w0[k], y1 = w1[k], y2 = w2[k], y3 = w3[k];
                c00 += x0 * y0; c01 += x0 * y1; c02 += x0 * y2; c03 += x0 * y3;
                c10 += x1 * y0; c11 += x1 * y1; c12 += x1 * y2; c13 += x1 * y3;
            }
            OUT(m, n, c00); OUT(m, n + 1, c01); OUT(m, n + 2, c02); OUT(m, n + 3, c03);
            OUT(m + 1, n, c10); OUT(m + 1, n + 1, c11); OUT(m + 1, n + 2, c12); OUT(m + 1, n + 3, c13);
        }
        for (; n < N; n++) {
            const int8_t *wr = w + n * K;
            int32_t c0 = 0, c1 = 0;
            for (int k = 0; k < K; k++) { c0 += a0[k] * wr[k]; c1 += a1[k] * wr[k]; }
            OUT(m, n, c0); OUT(m + 1, n, c1);
        }
    }
    for (; m < M; m++) {
        const int8_t *a0 = in + m * K;
        for (int n = 0; n < N; n++) {
            const int8_t *wr = w + n * K;
            int32_t c0 = 0;
            for (int k = 0; k < K; k++) c0 += a0[k] * wr[k];
            OUT(m, n, c0);
        }
    }
}
