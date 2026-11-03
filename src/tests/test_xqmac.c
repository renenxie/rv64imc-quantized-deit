// test_xqmac.c — 自訂指令 qmac8 / qmac4 / qdot8 的驗證測試
//
// 1. directed：邊界值（-128×-128、-128×127、0、混合正負、高位元組不影響 qmac4、累加器為負/很大）
// 2. random：以 xorshift 產生 10000 組隨機運算元，與 C 參考模型逐一比對
// 3. 長累加：模擬 K=768 的內積（qmac8 ×96），與參考比對
//
// 需要 Spike 開啟 _xqmac；沒開時第一條自訂指令就會觸發 illegal instruction（見 make test-xqmac-trap）。
#include <stdint.h>
#include "perf.h"
#include "xqmac.h"

int printf(const char *fmt, ...);

static int64_t ref_dot(uint64_t a, uint64_t b, int n) {
    int64_t s = 0;
    for (int i = 0; i < n; i++)
        s += (int64_t)(int8_t)(a >> (8 * i)) * (int64_t)(int8_t)(b >> (8 * i));
    return s;
}

static int errors;
static void check(const char *what, int64_t got, int64_t expect) {
    if (got != expect) {
        if (errors < 10)
            printf("  FAIL %s: got %ld expect %ld\n", what, (long)got, (long)expect);
        errors++;
    }
}

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint64_t next(void) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return rng;
}

int main(void) {
    // ---------- directed ----------
    const uint64_t all_m128 = 0x8080808080808080ull;  // 8 × (-128)
    const uint64_t all_p127 = 0x7F7F7F7F7F7F7F7Full;  // 8 × 127
    const uint64_t all_m1   = 0xFFFFFFFFFFFFFFFFull;  // 8 × (-1)
    const uint64_t mixed    = 0x01FF02FE03FD7F80ull;  // 1,-1,2,-2,3,-3,127,-128（高→低）

    check("qmac8 -128*-128", qmac8(0, all_m128, all_m128), 8 * 16384);
    check("qmac8 -128*127", qmac8(0, all_m128, all_p127), 8 * -16256);
    check("qmac8 -1*-1", qmac8(0, all_m1, all_m1), 8);
    check("qmac8 zero", qmac8(0, 0, all_m128), 0);
    check("qmac8 mixed", qmac8(0, mixed, mixed), ref_dot(mixed, mixed, 8));
    check("qmac8 acc neg", qmac8(-1000000, all_p127, all_p127), -1000000 + 8 * 16129);
    check("qmac8 acc big", qmac8(0x123456789ABCll, all_m128, all_m128), 0x123456789ABCll + 8 * 16384);
    check("qmac8 acc wrap", qmac8(INT64_MAX, all_m1, all_m1), (int64_t)((uint64_t)INT64_MAX + 8));
    // qmac4 只看低 4 個 byte：高 4 byte 改成任意值結果不變
    check("qmac4 -128*-128", qmac4(0, all_m128, all_m128), 4 * 16384);
    check("qmac4 ignores hi", qmac4(5, 0xDEADBEEF80808080ull, 0x1234567880808080ull), 5 + 4 * 16384);
    check("qmac4 mixed", qmac4(0, mixed, mixed), ref_dot(mixed, mixed, 4));
    // qdot8 不累加
    check("qdot8 -128*-128", qdot8(all_m128, all_m128), 8 * 16384);
    check("qdot8 mixed", qdot8(mixed, all_m1), ref_dot(mixed, all_m1, 8));
    // 單一 lane：只有第 i 個 byte 非零，確認 byte 位置對應正確
    for (int i = 0; i < 8; i++) {
        uint64_t a = (uint64_t)0x80 << (8 * i), b = (uint64_t)(uint8_t)(i + 1) << (8 * i);
        check("qmac8 lane", qmac8(0, a, b), -128 * (i + 1));
        check("qmac4 lane", qmac4(0, a, b), i < 4 ? -128 * (i + 1) : 0);
    }
    int directed_errors = errors;
    printf("directed: %s (%d errors)\n", directed_errors ? "FAIL" : "PASS", directed_errors);

    // ---------- random ----------
    const int kRandom = 10000;
    for (int t = 0; t < kRandom; t++) {
        uint64_t a = next(), b = next();
        int64_t acc = (int64_t)next() >> (t & 31);
        check("rand qmac8", qmac8(acc, a, b), acc + ref_dot(a, b, 8));
        check("rand qmac4", qmac4(acc, a, b), acc + ref_dot(a, b, 4));
        check("rand qdot8", qdot8(a, b), ref_dot(a, b, 8));
    }
    printf("random: %d cases x 3 instructions: %s\n", kRandom, errors > directed_errors ? "FAIL" : "PASS");

    // ---------- 長內積（K = 768，DeiT 最大內積長度）：全部 -128 是最壞情況 ----------
    static int8_t x[768], w[768];
    for (int i = 0; i < 768; i++) { x[i] = (int8_t)next(); w[i] = (int8_t)next(); }
    x[0] = w[0] = -128;
    int64_t ref = 0;
    for (int i = 0; i < 768; i++) ref += (int64_t)x[i] * w[i];
    uint64_t t0 = rdinstret();
    int64_t acc = 0;
    for (int i = 0; i < 768; i += 8)
        acc = qmac8(acc, *(const uint64_t *)&x[i], *(const uint64_t *)&w[i]);
    uint64_t t1 = rdinstret();
    check("dot768", acc, ref);
    int64_t worst = 0;
    for (int i = 0; i < 768; i += 8) worst = qmac8(worst, all_m128, all_m128);
    check("dot768 worst", worst, 768 * 16384);
    printf("dot768: got %ld ref %ld, %lu insts for 768 MACs\n", (long)acc, (long)ref,
           (unsigned long)(t1 - t0));

    printf("RESULT test=xqmac status=%s errors=%d\n", errors ? "FAIL" : "PASS", errors);
    return errors ? 1 : 0;
}
