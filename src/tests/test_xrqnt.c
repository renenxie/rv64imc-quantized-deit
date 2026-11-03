// test_xrqnt.c — 自訂指令 rqd / rqs / rqdm / rqsm（requant）的驗證測試
//
// 參考模型照抄 LiteRT Micro 的整數程式碼：
//   兩次四捨五入：fixedpoint.h 的 SaturatingRoundingDoublingHighMul + RoundingDivideByPOT
//   一次四捨五入：reference_integer_ops::FullyConnected（per-channel）的 (acc·M + round) >> (31 − shift)
// 1. directed：acc = 0 / ±1 / INT32_MIN / INT32_MAX、M = INT32_MIN（飽和）、剛好 .5 的捨入（正負）、
//              左移（shift > 0）、右移 31、zp 為 ±128 邊界、輸出飽和
// 2. random：20000 組（acc、M ∈ [2^30, 2^31)、shift、zp 隨機），四條指令都比對
// 需要 Spike 開啟 _xrqnt；沒開時第一條自訂指令就會觸發 illegal instruction（make test-xrqnt 也會檢查）。
#include <stdint.h>
#include "xrqnt.h"

int printf(const char *fmt, ...);

static int32_t srdhm(int32_t a, int32_t b) {
    int overflow = a == b && a == INT32_MIN;
    int64_t ab = (int64_t)a * (int64_t)b;
    int32_t nudge = ab >= 0 ? (1 << 30) : (1 - (1 << 30));
    int32_t high = (int32_t)((ab + nudge) / (1ll << 31));
    return overflow ? INT32_MAX : high;
}
static int32_t rdbpot(int32_t x, int e) {
    int32_t mask = (int32_t)((1ll << e) - 1);
    int32_t rem = x & mask;
    int32_t thr = (mask >> 1) + (x < 0 ? 1 : 0);
    return (x >> e) + (rem > thr ? 1 : 0);
}
static int32_t ref_double(int32_t x, int32_t m, int shift) {
    int l = shift > 0 ? shift : 0, r = shift > 0 ? 0 : -shift;
    return rdbpot(srdhm((int32_t)((uint32_t)x << l), m), r);
}
static int32_t ref_single(int32_t x, int32_t m, int shift) {
    int t = 31 - shift;
    int64_t round = (int64_t)1 << (t - 1);
    return (int32_t)(((int64_t)x * m + round) >> t);
}
static int32_t clamp8(int32_t v) { return v < -128 ? -128 : v > 127 ? 127 : v; }

static int errors;
static void check(const char *what, int64_t got, int64_t expect, int32_t x, int32_t m, int s, int zp) {
    if (got != expect) {
        if (errors < 10)
            printf("  FAIL %s x=%d m=%d shift=%d zp=%d: got %ld expect %ld\n", what, x, m, s, zp,
                   (long)got, (long)expect);
        errors++;
    }
}
static void check_all(int32_t x, int32_t m, int s, int zp, int single_ok) {
    uint64_t p = rq_pack(m, s, zp);
    check("rqd", rqd(x, p), clamp8(ref_double(x, m, s) + zp), x, m, s, zp);
    check("rqdm", rqdm(x, p), ref_double(x, m, s), x, m, s, zp);
    if (single_ok) {  // 一次四捨五入的位移量 31 − shift 要在 1..62（shift ≤ 30）
        check("rqs", rqs(x, p), clamp8(ref_single(x, m, s) + zp), x, m, s, zp);
        check("rqsm", rqsm(x, p), ref_single(x, m, s), x, m, s, zp);
    }
}

static uint64_t rng = 0x243F6A8885A308D3ull;
static uint64_t next(void) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return rng;
}

int main(void) {
    // ---------- directed ----------
    const int32_t accs[] = {0, 1, -1, 2, -2, 3, -3, 127, -128, 1 << 20, -(1 << 20),
                            INT32_MAX, INT32_MIN, INT32_MIN + 1, 123456789, -987654321};
    const int32_t ms[] = {1 << 30, 1518500250, INT32_MAX, INT32_MIN, 1, 0x50000000};
    const int shifts[] = {-31, -20, -10, -8, -1, 0, 1, 4, 10};
    const int zps[] = {0, -128, 127, 5, -7};
    for (unsigned a = 0; a < sizeof accs / sizeof accs[0]; a++)
        for (unsigned b = 0; b < sizeof ms / sizeof ms[0]; b++)
            for (unsigned c = 0; c < sizeof shifts / sizeof shifts[0]; c++)
                for (unsigned d = 0; d < sizeof zps / sizeof zps[0]; d++)
                    check_all(accs[a], ms[b], shifts[c], zps[d], 1);
    // 剛好落在 .5 的捨入：M = 2^30（= 0.5），shift = -1 → x / 4，看 ±2、±6 這種剛好一半的情況
    for (int32_t x = -12; x <= 12; x++) check_all(x, 1 << 30, -1, 0, 1);
    int directed_errors = errors;
    printf("directed: %s (%d errors)\n", directed_errors ? "FAIL" : "PASS", directed_errors);

    // ---------- random ----------
    const int kRandom = 20000;
    for (int t = 0; t < kRandom; t++) {
        uint64_t r = next();
        int32_t x = (int32_t)next() >> (r & 15);           // 各種大小的累加值
        int32_t m = (int32_t)((1u << 30) | ((uint32_t)next() & 0x3FFFFFFF));  // [2^30, 2^31)
        int s = (int)((r >> 8) % 40) - 31;                   // -31..8
        int zp = (int)(int8_t)(r >> 16);
        check_all(x, m, s, zp, 1);
    }
    printf("random: %d cases x 4 instructions: %s\n", kRandom, errors > directed_errors ? "FAIL" : "PASS");

    printf("RESULT test=xrqnt status=%s errors=%d\n", errors ? "FAIL" : "PASS", errors);
    return errors ? 1 : 0;
}
