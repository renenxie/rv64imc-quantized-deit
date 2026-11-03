// xqmac.h — 自訂指令 Xqmac 的 C 介面（inline asm）
//
// 指令定義見 spike/customext/xqmac.cc；編碼為 custom-0（opcode 0x0B）R-type：
//   qmac8 rd,rs1,rs2  funct7=0  rd += Σ_{i=0..7} sext8(rs1[i])·sext8(rs2[i])
//   qmac4 rd,rs1,rs2  funct7=1  rd += Σ_{i=0..3} sext8(rs1[i])·sext8(rs2[i])
//   qdot8 rd,rs1,rs2  funct7=2  rd  = Σ_{i=0..7} sext8(rs1[i])·sext8(rs2[i])
//
// 組譯器不認得這些助記符，所以用 .insn 直接寫編碼；GCC 仍然會替我們分配暫存器。
// 執行時 Spike 要加 _xqmac：spike --isa=rv64imc_zicsr_zicntr_xqmac --extlib=libcustomext.so
#ifndef XQMAC_H
#define XQMAC_H

#include <stdint.h>

static inline int64_t qmac8(int64_t acc, uint64_t a, uint64_t b) {
    __asm__ volatile(".insn r 0x0b, 0, 0, %0, %1, %2" : "+r"(acc) : "r"(a), "r"(b));
    return acc;
}

static inline int64_t qmac4(int64_t acc, uint64_t a, uint64_t b) {
    __asm__ volatile(".insn r 0x0b, 0, 1, %0, %1, %2" : "+r"(acc) : "r"(a), "r"(b));
    return acc;
}

static inline int64_t qdot8(uint64_t a, uint64_t b) {
    int64_t r;
    __asm__ volatile(".insn r 0x0b, 0, 2, %0, %1, %2" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

#endif
