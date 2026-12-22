// test_qmac8_rtl.c — 期末 P4：CV-Wally RTL 上 qmac8 的驗證測試
//
// RTL 版只實作 qmac8（qmac4 / qdot8 是期中在 Spike 上做的設計比較，沒有做進硬體），所以這裡只測 qmac8。
//   1. directed：邊界值、每個 byte 位置、累加器溢位繞回
//   2. random：10000 組隨機運算元，與 C 參考模型逐一比對
//   3. pipeline hazard：用固定暫存器的組合語言序列，逐一測試 qmac8 的第三個運算元（rd）
//      在各種相依情況下是否拿到正確的值（轉送、load / mul / CSR 造成的 stall、分支 flush 等）
//   4. 長內積：K = 768（DeiT 最大內積長度），含最壞情況（全部 -128）
// 在 Spike 上（_xqmac）也能跑，兩邊結果應該完全相同。
#include <stdint.h>
#include "perf.h"
#include "xqmac.h"

int printf(const char *fmt, ...);

// qmac8 rd, rs1, rs2：在組合語言字串中使用（暫存器用名稱）
#define QMAC8(rd, rs1, rs2) ".insn r 0x0b, 0, 0, " #rd ", " #rs1 ", " #rs2 "\n"

static int64_t ref_dot(uint64_t a, uint64_t b) {
    int64_t s = 0;
    for (int i = 0; i < 8; i++)
        s += (int64_t)(int8_t)(a >> (8 * i)) * (int64_t)(int8_t)(b >> (8 * i));
    return s;
}

static int errors;
static void check(const char *what, int64_t got, int64_t expect) {
    if (got != expect) {
        if (errors < 20)
            printf("  FAIL %s: got %ld expect %ld\n", what, (long)got, (long)expect);
        errors++;
    }
}

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint64_t next(void) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return rng;
}

// ---------------- pipeline hazard 測試 ----------------
// 每個函式回傳 qmac8 序列的結果；noinline 讓每個序列獨立、容易對照反組譯

// H1：連續 4 條 qmac8 累加同一個 rd（每次都從 Memory 階段轉送 rd）
__attribute__((noinline)) static int64_t h_chain(int64_t acc, uint64_t a, uint64_t b) {
    int64_t r;
    __asm__ volatile("mv t0, %1\n" QMAC8(t0, %2, %3) QMAC8(t0, %2, %3) QMAC8(t0, %2, %3) QMAC8(t0, %2, %3)
                     "mv %0, t0\n" : "=r"(r) : "r"(acc), "r"(a), "r"(b) : "t0");
    return r;
}
// H2：rd 的產生者在兩條指令前（從 Writeback 階段轉送）
__attribute__((noinline)) static int64_t h_wb(int64_t acc, uint64_t a, uint64_t b) {
    int64_t r;
    __asm__ volatile("mv t0, %1\n" "nop\n" QMAC8(t0, %2, %3) "mv %0, t0\n"
                     : "=r"(r) : "r"(acc), "r"(a), "r"(b) : "t0");
    return r;
}
// H3：rd 由前一條 load 產生（load-use，必須 stall 一個 cycle）
__attribute__((noinline)) static int64_t h_load(const int64_t *p, uint64_t a, uint64_t b) {
    int64_t r;
    __asm__ volatile("ld t0, 0(%1)\n" QMAC8(t0, %2, %3) "mv %0, t0\n"
                     : "=r"(r) : "r"(p), "r"(a), "r"(b) : "t0", "memory");
    return r;
}
// H4：rd 由前一條 mul 產生（乘法器兩個 cycle，必須 stall）
__attribute__((noinline)) static int64_t h_mul(int64_t x, int64_t y, uint64_t a, uint64_t b) {
    int64_t r;
    __asm__ volatile("mul t0, %1, %2\n" QMAC8(t0, %3, %4) "mv %0, t0\n"
                     : "=r"(r) : "r"(x), "r"(y), "r"(a), "r"(b) : "t0");
    return r;
}
// H5：rd 由前一條 CSR 讀取產生（csrr 的結果在 Writeback 才有，必須 stall）
__attribute__((noinline)) static int64_t h_csr(int64_t acc, uint64_t a, uint64_t b) {
    int64_t r;
    __asm__ volatile("csrw mscratch, %1\n" "csrr t0, mscratch\n" QMAC8(t0, %2, %3) "mv %0, t0\n"
                     : "=r"(r) : "r"(acc), "r"(a), "r"(b) : "t0");
    return r;
}
// H6：qmac8 的結果立刻被下一條 add 使用（qmac8 結果從 Memory 階段轉送給 ALU）
__attribute__((noinline)) static int64_t h_use(int64_t acc, uint64_t a, uint64_t b) {
    int64_t r;
    __asm__ volatile("mv t0, %1\n" QMAC8(t0, %2, %3) "add %0, t0, t0\n"
                     : "=r"(r) : "r"(acc), "r"(a), "r"(b) : "t0");
    return r;
}
// H7：rd == rs1（同一個暫存器同時是累加器與輸入）
__attribute__((noinline)) static int64_t h_rd_rs1(uint64_t a, uint64_t b) {
    int64_t r;
    __asm__ volatile("mv t0, %1\n" QMAC8(t0, t0, %2) "mv %0, t0\n" : "=r"(r) : "r"(a), "r"(b) : "t0");
    return r;
}
// H8：rd == rs1 == rs2
__attribute__((noinline)) static int64_t h_all_same(uint64_t a) {
    int64_t r;
    __asm__ volatile("mv t0, %1\n" QMAC8(t0, t0, t0) "mv %0, t0\n" : "=r"(r) : "r"(a) : "t0");
    return r;
}
// H9：rd = x0（結果必須被丟掉，x0 仍為 0）
__attribute__((noinline)) static int64_t h_x0(uint64_t a, uint64_t b) {
    int64_t r;
    __asm__ volatile(QMAC8(zero, %1, %2) "add %0, zero, zero\n" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
// H10：前一條 qmac8 的結果當作下一條 qmac8 的 rs1（運算元 A 的轉送）
__attribute__((noinline)) static int64_t h_chain_rs1(int64_t acc, uint64_t a, uint64_t b) {
    int64_t r;
    __asm__ volatile("mv t0, %1\n" "li t1, 0\n" QMAC8(t0, %2, %3) QMAC8(t1, t0, %3) "mv %0, t1\n"
                     : "=r"(r) : "r"(acc), "r"(a), "r"(b) : "t0", "t1");
    return r;
}
// H11：分支跳過的 qmac8 不可以寫回（被 flush 的指令）
__attribute__((noinline)) static int64_t h_flush(int64_t acc, uint64_t a, uint64_t b) {
    int64_t r;
    __asm__ volatile("mv t0, %1\n" "beq zero, zero, 1f\n" QMAC8(t0, %2, %3) QMAC8(t0, %2, %3)
                     "1:\n" "mv %0, t0\n" : "=r"(r) : "r"(acc), "r"(a), "r"(b) : "t0");
    return r;
}
// H12：qmac8 的結果立刻被 store 寫到記憶體
__attribute__((noinline)) static int64_t h_store(int64_t acc, uint64_t a, uint64_t b) {
    volatile int64_t m = 0;
    __asm__ volatile("mv t0, %1\n" QMAC8(t0, %2, %3) "sd t0, 0(%0)\n"
                     : : "r"(&m), "r"(acc), "r"(a), "r"(b) : "t0", "memory");
    return m;
}

static void hazard_tests(uint64_t a, uint64_t b, int64_t acc) {
    const int64_t d = ref_dot(a, b);
    static int64_t mem;
    mem = acc;
    check("H1 chain x4", h_chain(acc, a, b), acc + 4 * d);
    check("H2 forward from W", h_wb(acc, a, b), acc + d);
    check("H3 load-use rd", h_load(&mem, a, b), acc + d);
    check("H4 mul -> rd", h_mul(acc, 3, a, b), acc * 3 + d);
    check("H5 csrr -> rd", h_csr(acc, a, b), acc + d);
    check("H6 qmac8 -> add", h_use(acc, a, b), 2 * (acc + d));
    check("H7 rd == rs1", h_rd_rs1(a, b), (int64_t)a + ref_dot(a, b));
    check("H8 rd == rs1 == rs2", h_all_same(a), (int64_t)a + ref_dot(a, a));
    check("H9 rd = x0", h_x0(a, b), 0);
    check("H10 qmac8 -> rs1", h_chain_rs1(acc, a, b), ref_dot((uint64_t)(acc + d), b));
    check("H11 flushed qmac8", h_flush(acc, a, b), acc);
    check("H12 qmac8 -> sd", h_store(acc, a, b), acc + d);
}

int main(void) {
    // ---------- directed ----------
    const uint64_t all_m128 = 0x8080808080808080ull;  // 8 × (-128)
    const uint64_t all_p127 = 0x7F7F7F7F7F7F7F7Full;  // 8 × 127
    const uint64_t all_m1   = 0xFFFFFFFFFFFFFFFFull;  // 8 × (-1)
    const uint64_t mixed    = 0x01FF02FE03FD7F80ull;  // 1,-1,2,-2,3,-3,127,-128（高→低）

    check("-128*-128", qmac8(0, all_m128, all_m128), 8 * 16384);
    check("-128*127", qmac8(0, all_m128, all_p127), 8 * -16256);
    check("-1*-1", qmac8(0, all_m1, all_m1), 8);
    check("zero", qmac8(0, 0, all_m128), 0);
    check("mixed", qmac8(0, mixed, mixed), ref_dot(mixed, mixed));
    check("acc neg", qmac8(-1000000, all_p127, all_p127), -1000000 + 8 * 16129);
    check("acc big", qmac8(0x123456789ABCll, all_m128, all_m128), 0x123456789ABCll + 8 * 16384);
    check("acc wrap", qmac8(INT64_MAX, all_m1, all_m1), (int64_t)((uint64_t)INT64_MAX + 8));
    for (int i = 0; i < 8; i++) {  // 單一 lane：確認 byte 位置對應正確
        uint64_t a = (uint64_t)0x80 << (8 * i), b = (uint64_t)(uint8_t)(i + 1) << (8 * i);
        check("lane", qmac8(0, a, b), -128 * (i + 1));
    }
    int e0 = errors;
    printf("directed: %s (%d errors)\n", e0 ? "FAIL" : "PASS", e0);

    // ---------- pipeline hazards ----------
    hazard_tests(mixed, all_p127, 12345);
    hazard_tests(all_m128, all_m128, -7);
    for (int t = 0; t < 200; t++) hazard_tests(next(), next(), (int64_t)next() >> (t & 31));
    int e1 = errors;
    printf("hazards: 12 sequences x 202 operand sets: %s (%d errors)\n", e1 > e0 ? "FAIL" : "PASS", e1 - e0);

    // ---------- random ----------
    const int kRandom = 10000;
    for (int t = 0; t < kRandom; t++) {
        uint64_t a = next(), b = next();
        int64_t acc = (int64_t)next() >> (t & 31);
        check("random", qmac8(acc, a, b), acc + ref_dot(a, b));
    }
    int e2 = errors;
    printf("random: %d cases: %s (%d errors)\n", kRandom, e2 > e1 ? "FAIL" : "PASS", e2 - e1);

    // ---------- 長內積（K = 768） ----------
    static int8_t x[768] __attribute__((aligned(8))), w[768] __attribute__((aligned(8)));
    for (int i = 0; i < 768; i++) { x[i] = (int8_t)next(); w[i] = (int8_t)next(); }
    x[0] = w[0] = -128;
    int64_t ref = 0;
    for (int i = 0; i < 768; i++) ref += (int64_t)x[i] * w[i];
    uint64_t c0 = rdcycle(), t0 = rdinstret();
    int64_t acc = 0;
    for (int i = 0; i < 768; i += 8)
        acc = qmac8(acc, *(const uint64_t *)&x[i], *(const uint64_t *)&w[i]);
    uint64_t t1 = rdinstret(), c1 = rdcycle();
    check("dot768", acc, ref);
    int64_t worst = 0;
    for (int i = 0; i < 768; i += 8) worst = qmac8(worst, all_m128, all_m128);
    check("dot768 worst", worst, 768 * 16384);
    printf("dot768: got %ld ref %ld, %lu insts / %lu cycles for 768 MACs\n", (long)acc, (long)ref,
           (unsigned long)(t1 - t0), (unsigned long)(c1 - c0));

    printf("RESULT test=qmac8_rtl status=%s errors=%d\n", errors ? "FAIL" : "PASS", errors);
    return errors ? 1 : 0;
}
