// qfc_x2.c — X2：X1（qmac8 內積）+ 自訂指令 rqd 做 requant
//
// 內積與 qfc_x1.c 相同；每個輸出的 requant（requant.h 的 requantize，兩次四捨五入）
// 換成一條 rqd，參數 (M, shift, zp) 每個輸出通道先打包好。
// 不符合條件（K 不是 8 的倍數、未對齊、輸出範圍不是完整的 [-128, 127]，例如 relu 測試）時改走 qfc_x1。
#include <stdint.h>
#include "qfc.h"
#include "requant.h"
#include "xqmac.h"
#include "xrqnt.h"

void qfc_x1(const qfc_params_t *p, const int8_t *in, const int8_t *w,
            const int32_t *bias, int8_t *out);

#define LD(ptr) (*(const uint64_t *)(ptr))
#define OUT(m, n, acc) out[(m) * N + (n)] = (int8_t)rqd((int32_t)(acc) + bias_eff[n], rq[n])


// bias_eff[n] = bias[n] − in_zp · Σ_k w[n][k]（每次呼叫先算好；實際模型可在載入時算一次）
static int32_t bias_eff[1024];  // N ≤ 1024
static uint64_t rq[1024];       // 每個輸出通道打包好的 requant 參數

static void fold_zero_point(const qfc_params_t *p, const int8_t *w, const int32_t *bias) {
    for (int n = 0; n < p->N; n++) {
        int32_t s = 0;
        for (int k = 0; k < p->K; k++) s += w[n * p->K + k];
        bias_eff[n] = bias[n] - p->in_zp * s;
        rq[n] = rq_pack(p->quant_mult[n], p->shift[n], p->out_zp);
    }
}

void qfc_x2(const qfc_params_t *p, const int8_t *in, const int8_t *w,
            const int32_t *bias, int8_t *out) {
    const int M = p->M, K = p->K, N = p->N;
    if ((K & 7) || ((uintptr_t)in & 7) || ((uintptr_t)w & 7) || p->act_min != -128 ||
        p->act_max != 127) {
        qfc_x1(p, in, w, bias, out);
        return;
    }
    fold_zero_point(p, w, bias);
    int m = 0;
    for (; m + 1 < M; m += 2) {
        const int8_t *a0 = in + m * K, *a1 = a0 + K;
        int n = 0;
        for (; n + 3 < N; n += 4) {
            const int8_t *w0 = w + n * K, *w1 = w0 + K, *w2 = w1 + K, *w3 = w2 + K;
            int64_t c00 = 0, c01 = 0, c02 = 0, c03 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0;
            for (int k = 0; k < K; k += 8) {
                uint64_t x0 = LD(a0 + k), x1 = LD(a1 + k);
                uint64_t y0 = LD(w0 + k), y1 = LD(w1 + k), y2 = LD(w2 + k), y3 = LD(w3 + k);
                c00 = qmac8(c00, x0, y0); c01 = qmac8(c01, x0, y1);
                c02 = qmac8(c02, x0, y2); c03 = qmac8(c03, x0, y3);
                c10 = qmac8(c10, x1, y0); c11 = qmac8(c11, x1, y1);
                c12 = qmac8(c12, x1, y2); c13 = qmac8(c13, x1, y3);
            }
            OUT(m, n, c00); OUT(m, n + 1, c01); OUT(m, n + 2, c02); OUT(m, n + 3, c03);
            OUT(m + 1, n, c10); OUT(m + 1, n + 1, c11); OUT(m + 1, n + 2, c12); OUT(m + 1, n + 3, c13);
        }
        for (; n < N; n++) {
            const int8_t *wr = w + n * K;
            int64_t c0 = 0, c1 = 0;
            for (int k = 0; k < K; k += 8) {
                uint64_t y = LD(wr + k);
                c0 = qmac8(c0, LD(a0 + k), y);
                c1 = qmac8(c1, LD(a1 + k), y);
            }
            OUT(m, n, c0); OUT(m + 1, n, c1);
        }
    }
    for (; m < M; m++) {
        const int8_t *a0 = in + m * K;
        for (int n = 0; n < N; n++) {
            const int8_t *wr = w + n * K;
            int64_t c0 = 0;
            for (int k = 0; k < K; k += 8) c0 = qmac8(c0, LD(a0 + k), LD(wr + k));
            OUT(m, n, c0);
        }
    }
}
