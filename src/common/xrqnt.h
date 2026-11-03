// xrqnt.h — 自訂指令 Xrqnt（requant，X2）的 C 介面（inline asm）
//
// 指令定義見 spike/customext/xrqnt.cc；編碼為 custom-0（opcode 0x0B）R-type、funct3 = 1：
//   rqd  rd,rs1,rs2  funct7=0  兩次四捨五入 + zp + 飽和到 int8
//   rqs  rd,rs1,rs2  funct7=1  一次四捨五入 + zp + 飽和到 int8
//   rqdm rd,rs1,rs2  funct7=2  兩次四捨五入，回傳 int32（不加 zp、不飽和）
//   rqsm rd,rs1,rs2  funct7=3  一次四捨五入，回傳 int32（不加 zp、不飽和）
// rs1 = int32 累加值；rs2 = rq_pack(M, shift, zp)
// 執行時 Spike 要加 _xrqnt：spike --extlib=libcustomext.so --isa=rv64imc_zicsr_zicntr_xrqnt
#ifndef XRQNT_H
#define XRQNT_H

#include <stdint.h>

// 參數打包：bits[31:0] = M、bits[39:32] = shift（int8）、bits[47:40] = zp（int8）
static inline uint64_t rq_pack(int32_t m, int shift, int zp) {
    return (uint64_t)(uint32_t)m | ((uint64_t)(uint8_t)(int8_t)shift << 32) |
           ((uint64_t)(uint8_t)(int8_t)zp << 40);
}

#define XRQNT_DEFINE(name, funct7)                                                   \
    static inline int64_t name(int64_t acc, uint64_t p) {                            \
        int64_t r;                                                                   \
        __asm__(".insn r 0x0b, 1, " #funct7 ", %0, %1, %2" : "=r"(r) : "r"(acc), "r"(p)); \
        return r;                                                                    \
    }
XRQNT_DEFINE(rqd, 0)
XRQNT_DEFINE(rqs, 1)
XRQNT_DEFINE(rqdm, 2)
XRQNT_DEFINE(rqsm, 3)
#undef XRQNT_DEFINE

#endif
