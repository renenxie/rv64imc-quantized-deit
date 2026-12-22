// test_xrqnt_rtl.c — 期末 P5：CV-Wally RTL 上 rqd / rqs / rqdm / rqsm 的驗證測試
//
// RTL 的做法：requant 借用 MDU 的乘法器（E、M 兩級），後處理（捨入、位移、zp、飽和）在 M 階段。
// 所以除了數值正確，還要確認它和 mul / div 共用乘法器、和一般 MDU 指令一樣的 stall 都正確。
//   1. directed：期中 test_xrqnt 的所有組合，再加上 shift 全範圍（rqd -31..31、rqs -31..30）的掃描
//   2. random：20000 組（acc、M 全範圍隨機，shift、zp 隨機），四條指令都比對
//   3. pipeline hazard：固定暫存器的組合語言序列（結果立刻被使用、運算元來自 load / mul / qmac8、
//      rqd 與 mul / div 交錯、被分支 flush、rd = x0 等）
//   4. 時間量測：連續獨立的 rqd、相依的 rqd → sb（FC 輸出的實際寫法）
// 在 Spike 上（_xqmac_xrqnt）也能跑，兩邊結果應該完全相同。
#include <stdint.h>
#include "perf.h"
#include "xqmac.h"
#include "xrqnt.h"

int printf(const char *fmt, ...);

// 組合語言字串中使用（暫存器用名稱）
#define RQD(rd, rs1, rs2)  ".insn r 0x0b, 1, 0, " #rd ", " #rs1 ", " #rs2 "\n"
#define RQS(rd, rs1, rs2)  ".insn r 0x0b, 1, 1, " #rd ", " #rs1 ", " #rs2 "\n"
#define QMAC8(rd, rs1, rs2) ".insn r 0x0b, 0, 0, " #rd ", " #rs1 ", " #rs2 "\n"

// ---------------- 參考模型（與期中 test_xrqnt.c 相同，照 LiteRT Micro） ----------------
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
// v + zp 用 32 位元繞回（和 Spike 的 int32_t 加法一樣），再飽和
static int32_t addzp_clamp8(int32_t v, int zp) {
    int32_t s = (int32_t)((uint32_t)v + (uint32_t)zp);
    return s < -128 ? -128 : s > 127 ? 127 : s;
}
static int32_t ref_rqd(int32_t x, int32_t m, int s, int zp) { return addzp_clamp8(ref_double(x, m, s), zp); }
static int32_t ref_rqs(int32_t x, int32_t m, int s, int zp) { return addzp_clamp8(ref_single(x, m, s), zp); }

static int errors;
static void check(const char *what, int64_t got, int64_t expect) {
    if (got != expect) {
        if (errors < 20) printf("  FAIL %s: got %ld expect %ld\n", what, (long)got, (long)expect);
        errors++;
    }
}
static void check_all(int32_t x, int32_t m, int s, int zp) {
    uint64_t p = rq_pack(m, s, zp);
    if (errors < 20 && (rqd(x, p) != ref_rqd(x, m, s, zp) || rqdm(x, p) != ref_double(x, m, s) ||
                        (s <= 30 && (rqs(x, p) != ref_rqs(x, m, s, zp) || rqsm(x, p) != ref_single(x, m, s)))))
        printf("  case x=%d m=%d shift=%d zp=%d\n", x, m, s, zp);
    check("rqd", rqd(x, p), ref_rqd(x, m, s, zp));
    check("rqdm", rqdm(x, p), ref_double(x, m, s));
    if (s <= 30) {  // 一次四捨五入的位移量 31 − shift 要在 1..62
        check("rqs", rqs(x, p), ref_rqs(x, m, s, zp));
        check("rqsm", rqsm(x, p), ref_single(x, m, s));
    }
}

static uint64_t rng = 0x243F6A8885A308D3ull;
static uint64_t next(void) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return rng;
}

// ---------------- pipeline hazard 測試 ----------------
// H1：rqd 的結果立刻被 add 使用（MDU 結果在 Writeback 才有，必須 stall 一個 cycle）
__attribute__((noinline)) static int64_t h_use(int64_t x, uint64_t p) {
    int64_t r;
    __asm__ volatile(RQD(t0, %1, %2) "add %0, t0, t0\n" : "=r"(r) : "r"(x), "r"(p) : "t0");
    return r;
}
// H2：rqd 的結果在兩條指令後才使用（從 Writeback 轉送，不必 stall）
__attribute__((noinline)) static int64_t h_use2(int64_t x, uint64_t p) {
    int64_t r;
    __asm__ volatile(RQD(t0, %1, %2) "nop\n" "add %0, t0, t0\n" : "=r"(r) : "r"(x), "r"(p) : "t0");
    return r;
}
// H3：rs1（累加值）由前一條 add 產生（從 Memory 轉送到乘法器的運算元）
__attribute__((noinline)) static int64_t h_alu_rs1(int64_t x, uint64_t p) {
    int64_t r;
    __asm__ volatile("addi t0, %1, 1\n" RQD(%0, t0, %2) : "=r"(r) : "r"(x), "r"(p) : "t0");
    return r;
}
// H4：rs2（參數）由前一條 load 產生（load-use stall 後才進乘法器）
__attribute__((noinline)) static int64_t h_load_rs2(int64_t x, const uint64_t *pp) {
    int64_t r;
    __asm__ volatile("ld t0, 0(%2)\n" RQS(%0, %1, t0) : "=r"(r) : "r"(x), "r"(pp) : "t0", "memory");
    return r;
}
// H5：rs1 由前一條 mul 產生
__attribute__((noinline)) static int64_t h_mul_rs1(int64_t a, int64_t b, uint64_t p) {
    int64_t r;
    __asm__ volatile("mul t0, %1, %2\n" RQD(%0, t0, %3) : "=r"(r) : "r"(a), "r"(b), "r"(p) : "t0");
    return r;
}
// H6：rs1 由前一條 qmac8 產生（X1 → X2：FC 的累加值直接 requant）
__attribute__((noinline)) static int64_t h_qmac_rs1(int64_t acc, uint64_t a, uint64_t b, uint64_t p) {
    int64_t r;
    __asm__ volatile("mv t0, %1\n" QMAC8(t0, %2, %3) RQD(%0, t0, %4)
                     : "=r"(r) : "r"(acc), "r"(a), "r"(b), "r"(p) : "t0");
    return r;
}
// H7：rqd → rqd → rqs 鏈（前一條的結果當下一條的 rs1）
__attribute__((noinline)) static int64_t h_chain(int64_t x, uint64_t p) {
    int64_t r;
    __asm__ volatile(RQD(t0, %1, %2) RQD(t0, t0, %2) RQS(%0, t0, %2) : "=r"(r) : "r"(x), "r"(p) : "t0");
    return r;
}
// H8：mul 與 rqd 背對背交錯（兩者共用乘法器的 pipeline 暫存器）
__attribute__((noinline)) static void h_mul_mix(int64_t a, int64_t b, int64_t x, uint64_t p, int64_t out[4]) {
    __asm__ volatile("mul t0, %1, %2\n" RQD(t1, %3, %4) "mulh t2, %1, %2\n" RQS(t3, %3, %4)
                     "sd t0, 0(%0)\n" "sd t1, 8(%0)\n" "sd t2, 16(%0)\n" "sd t3, 24(%0)\n"
                     : : "r"(out), "r"(a), "r"(b), "r"(x), "r"(p) : "t0", "t1", "t2", "t3", "memory");
}
// H9：div 正在執行時遇到 rqd（div busy 期間要 stall，rqd 不可以弄壞除法的運算元）
__attribute__((noinline)) static void h_div(int64_t a, int64_t b, int64_t x, uint64_t p, int64_t out[2]) {
    __asm__ volatile("div t0, %1, %2\n" RQD(t1, %3, %4) "sd t0, 0(%0)\n" "sd t1, 8(%0)\n"
                     : : "r"(out), "r"(a), "r"(b), "r"(x), "r"(p) : "t0", "t1", "memory");
}
// H10：rqd 的結果立刻被 sb 寫出（FC 輸出的寫法）
__attribute__((noinline)) static int64_t h_store(int64_t x, uint64_t p) {
    volatile int8_t m = 0;
    __asm__ volatile(RQD(t0, %1, %2) "sb t0, 0(%0)\n" : : "r"(&m), "r"(x), "r"(p) : "t0", "memory");
    return m;
}
// H11：被分支跳過的 rqd 不可以寫回
__attribute__((noinline)) static int64_t h_flush(int64_t x, uint64_t p) {
    int64_t r;
    __asm__ volatile("li t0, 99\n" "beq zero, zero, 1f\n" RQD(t0, %1, %2) RQD(t0, %1, %2) "1:\n" "mv %0, t0\n"
                     : "=r"(r) : "r"(x), "r"(p) : "t0");
    return r;
}
// H12：rd = x0（結果丟掉）；rd == rs1 == rs2
__attribute__((noinline)) static int64_t h_x0(int64_t x, uint64_t p) {
    int64_t r;
    __asm__ volatile(RQD(zero, %1, %2) "add %0, zero, zero\n" : "=r"(r) : "r"(x), "r"(p));
    return r;
}
__attribute__((noinline)) static int64_t h_same(uint64_t p) {
    int64_t r;
    __asm__ volatile("mv t0, %1\n" RQS(t0, t0, t0) "mv %0, t0\n" : "=r"(r) : "r"(p) : "t0");
    return r;
}

static int8_t timing_out[64];
__attribute__((noinline, aligned(64))) static void timing_t1(uint64_t *c, uint64_t *n) {
    uint64_t p = rq_pack(1518500250, -8, 3);
    uint64_t c0 = rdcycle(), i0 = rdinstret();
    __asm__ volatile(".rept 16\n" RQD(t0, %0, %1) RQD(t1, %0, %1) RQD(t2, %0, %1) RQD(t3, %0, %1) ".endr\n"
                     : : "r"(123456), "r"(p) : "t0", "t1", "t2", "t3");
    uint64_t i1 = rdinstret(), c1 = rdcycle();
    *c = c1 - c0; *n = i1 - i0;
}
__attribute__((noinline, aligned(64))) static void timing_t2(uint64_t *c, uint64_t *n) {
    uint64_t p = rq_pack(1518500250, -8, 3);
    uint64_t c0 = rdcycle(), i0 = rdinstret();
    __asm__ volatile(".rept 64\n" RQD(t0, %1, %2) "sb t0, 0(%0)\n" ".endr\n"
                     : : "r"(timing_out), "r"(123456), "r"(p) : "t0", "memory");
    uint64_t i1 = rdinstret(), c1 = rdcycle();
    *c = c1 - c0; *n = i1 - i0;
}

static int64_t ref_dot(uint64_t a, uint64_t b) {
    int64_t s = 0;
    for (int i = 0; i < 8; i++) s += (int64_t)(int8_t)(a >> (8 * i)) * (int64_t)(int8_t)(b >> (8 * i));
    return s;
}

static void hazard_tests(int32_t x, int32_t m, int s, int zp, uint64_t a, uint64_t b) {
    uint64_t p = rq_pack(m, s, zp);
    int32_t d = ref_rqd(x, m, s, zp);
    static uint64_t mem;
    int64_t out[4];
    mem = p;
    check("H1 rqd -> add", h_use(x, p), 2 * d);
    check("H2 rqd -> nop -> add", h_use2(x, p), 2 * d);
    check("H3 addi -> rs1", h_alu_rs1(x, p), ref_rqd((int32_t)((uint32_t)x + 1), m, s, zp));
    check("H4 ld -> rs2", h_load_rs2(x, &mem), ref_rqs(x, m, s, zp));
    check("H5 mul -> rs1", h_mul_rs1(x, 3, p), ref_rqd((int32_t)((uint32_t)x * 3u), m, s, zp));
    int64_t q = (int64_t)x + ref_dot(a, b);
    check("H6 qmac8 -> rs1", h_qmac_rs1(x, a, b, p), ref_rqd((int32_t)q, m, s, zp));
    check("H7 chain", h_chain(x, p), ref_rqs(ref_rqd(d, m, s, zp), m, s, zp));
    h_mul_mix((int64_t)a, (int64_t)b, x, p, out);
    check("H8 mul", out[0], (int64_t)(a * b));
    check("H8 rqd", out[1], d);
    check("H8 mulh", out[2], (int64_t)(((__int128)(int64_t)a * (__int128)(int64_t)b) >> 64));
    check("H8 rqs", out[3], ref_rqs(x, m, s, zp));
    int64_t dv = (int64_t)(b | 1);
    h_div((int64_t)a, dv, x, p, out);
    check("H9 div", out[0], (int64_t)a / dv);
    check("H9 rqd", out[1], d);
    check("H10 rqd -> sb", h_store(x, p), d);
    check("H11 flushed rqd", h_flush(x, p), 99);
    check("H12 rd = x0", h_x0(x, p), 0);
    check("H12 rd == rs1 == rs2", h_same(p), ref_rqs((int32_t)p, (int32_t)p, (int8_t)(p >> 32), (int8_t)(p >> 40)));
}

int main(void) {
    // ---------- directed ----------
    const int32_t accs[] = {0, 1, -1, 2, -2, 3, -3, 127, -128, 1 << 20, -(1 << 20),
                            INT32_MAX, INT32_MIN, INT32_MIN + 1, 123456789, -987654321};
    const int32_t ms[] = {1 << 30, 1518500250, INT32_MAX, INT32_MIN, 1, 0x50000000, 0, -1, -1518500250};
    const int shifts[] = {-31, -20, -10, -8, -1, 0, 1, 4, 10, 30, 31};
    const int zps[] = {0, -128, 127, 5, -7};
    for (unsigned a = 0; a < sizeof accs / sizeof accs[0]; a++)
        for (unsigned b = 0; b < sizeof ms / sizeof ms[0]; b++)
            for (unsigned c = 0; c < sizeof shifts / sizeof shifts[0]; c++)
                for (unsigned d = 0; d < sizeof zps / sizeof zps[0]; d++) check_all(accs[a], ms[b], shifts[c], zps[d]);
    for (int32_t x = -12; x <= 12; x++) check_all(x, 1 << 30, -1, 0);  // 剛好 .5 的捨入
    for (int s = -31; s <= 31; s++)                                       // 每一個 shift 值（位移器每一級）
        for (int t = 0; t < 8; t++) check_all((int32_t)next(), (int32_t)next(), s, (int)(int8_t)next());
    int e0 = errors;
    printf("directed: %s (%d errors)\n", e0 ? "FAIL" : "PASS", e0);

    // ---------- pipeline hazards ----------
    hazard_tests(123456, 1518500250, -8, 3, 0x01FF02FE03FD7F80ull, 0x7F7F7F7F7F7F7F7Full);
    hazard_tests(INT32_MIN, INT32_MIN, 0, -128, 0x8080808080808080ull, 0x8080808080808080ull);
    for (int t = 0; t < 200; t++) {
        uint64_t r = next();
        hazard_tests((int32_t)next() >> (r & 15), (int32_t)next(), (int)((r >> 8) % 62) - 31, (int)(int8_t)(r >> 16),
                     next(), next());
    }
    int e1 = errors;
    printf("hazards: 12 sequences x 202 operand sets: %s (%d errors)\n", e1 > e0 ? "FAIL" : "PASS", e1 - e0);

    // ---------- random ----------
    const int kRandom = 20000;
    for (int t = 0; t < kRandom; t++) {
        uint64_t r = next();
        int32_t x = (int32_t)next() >> (r & 15);
        int32_t m = (r & 0x1000000) ? (int32_t)next() : (int32_t)((1u << 30) | ((uint32_t)next() & 0x3FFFFFFF));
        int s = (int)((r >> 8) % 63) - 31;                    // -31..31
        int zp = (int)(int8_t)(r >> 16);
        check_all(x, m, s, zp);
    }
    int e2 = errors;
    printf("random: %d cases x 4 instructions: %s (%d errors)\n", kRandom, e2 > e1 ? "FAIL" : "PASS", e2 - e1);

    // ---------- 時間量測 ----------
    // T1：64 條獨立的 rqd（每條結果都不馬上用），T2：64 組 rqd → sb（FC 輸出的寫法，每組 stall 一個 cycle）
    // 各跑兩次，取第二次（第一次包含 I$ miss）
    uint64_t c[4] = {0}, n[4] = {0};
    for (int it = 0; it < 2; it++) {
        timing_t1(c, n);
        timing_t2(c + 2, n + 2);
    }
    check("T2 value", timing_out[0], ref_rqd(123456, 1518500250, -8, 3));
    printf("timing: 64 independent rqd: %lu insts / %lu cycles; 64 x (rqd -> sb): %lu insts / %lu cycles\n",
           (unsigned long)n[0], (unsigned long)c[0], (unsigned long)n[2], (unsigned long)c[2]);

    printf("RESULT test=xrqnt_rtl status=%s errors=%d\n", errors ? "FAIL" : "PASS", errors);
    return errors ? 1 : 0;
}
