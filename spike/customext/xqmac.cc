// [期中project 新增] xqmac.cc — 自訂指令擴充 Xqmac：packed INT8 乘加
//
// 啟用方式：spike --isa=rv64imc_zicsr_zicntr_xqmac <程式.elf>
// （沒有加 _xqmac 時，這些編碼仍然是非法指令，B0 / B1 不受影響）
//
// 編碼：custom-0 opcode（0001011），R-type
//
//   31      25 24  20 19  15 14 12 11   7 6      0
//  | funct7   |  rs2 |  rs1 |funct3|  rd  | 0001011 |
//
//   指令          funct7    funct3   語意（i 為 byte 位置，0 = 最低位元組；sext8 = 視為有號 8 位元）
//   qmac8  rd,rs1,rs2  0000000  000   rd ← rd + Σ_{i=0..7} sext8(rs1[i]) × sext8(rs2[i])
//   qmac4  rd,rs1,rs2  0000001  000   rd ← rd + Σ_{i=0..3} sext8(rs1[i]) × sext8(rs2[i])   （只用低 32 位元）
//   qdot8  rd,rs1,rs2  0000010  000   rd ← Σ_{i=0..7} sext8(rs1[i]) × sext8(rs2[i])        （不累加）
//
// qmac8 是主要設計；qmac4、qdot8 用於設計比較（design-space exploration）：
//   qmac4：資料寬度減半（對應 32 位元處理器或較小的乘法器陣列）
//   qdot8：不讀 rd（暫存器檔只需兩個讀取埠），但累加要另外用一條 add
//
// 累加在 XLEN（64 位元）內以 2 的補數進行；DeiT 的內積長度 ≤ 768，
// |Σ| ≤ 128·128·768 ≈ 1.26×10^7，不會溢位。
#include <cstdint>

#include "decode_macros.h"
#include "disasm.h"
#include "extension.h"
#include "insn_macros.h"
#include "processor.h"

namespace {

constexpr uint32_t kOpcodeCustom0 = 0x0b;
constexpr uint32_t kMaskR = 0xfe00707f;  // funct7 + funct3 + opcode
constexpr uint32_t Match(uint32_t funct7, uint32_t funct3) {
  return (funct7 << 25) | (funct3 << 12) | kOpcodeCustom0;
}

// 兩個暫存器的前 n 個 byte 兩兩相乘再相加（有號 8 位元）
inline int64_t DotBytes(uint64_t a, uint64_t b, int n) {
  int64_t s = 0;
  for (int i = 0; i < n; ++i) {
    const int8_t x = static_cast<int8_t>(a >> (8 * i));
    const int8_t y = static_cast<int8_t>(b >> (8 * i));
    s += static_cast<int64_t>(x) * static_cast<int64_t>(y);
  }
  return s;
}

// 寫回 rd；logged 版本另外記錄給 --log-commits 使用
template <bool kLogged>
inline void WriteRd(processor_t* p, insn_t insn, reg_t value) {
  if (kLogged) p->get_state()->log_reg_write[insn.rd() << 4] = {value, 0};
  p->get_state()->XPR.write(insn.rd(), value);
}

template <bool kLogged, int kBytes, bool kAccumulate>
reg_t ExecQmac(processor_t* p, insn_t insn, reg_t pc) {
  const reg_t a = p->get_state()->XPR[insn.rs1()];
  const reg_t b = p->get_state()->XPR[insn.rs2()];
  const reg_t acc = kAccumulate ? p->get_state()->XPR[insn.rd()] : 0;
  WriteRd<kLogged>(p, insn, acc + static_cast<reg_t>(DotBytes(a, b, kBytes)));
  return pc + 4;
}

template <int kBytes, bool kAccumulate>
insn_desc_t Desc(uint32_t match) {
  // 這組指令只定義在 RV64（rv32 / rve 版本也指向同一個實作，語意相同）
  auto f = ExecQmac<false, kBytes, kAccumulate>;
  auto g = ExecQmac<true, kBytes, kAccumulate>;
  return {match, kMaskR, f, f, f, f, g, g, g, g};
}

struct : public arg_t {
  std::string to_string(insn_t insn) const override { return xpr_name[insn.rd()]; }
} xrd;
struct : public arg_t {
  std::string to_string(insn_t insn) const override { return xpr_name[insn.rs1()]; }
} xrs1;
struct : public arg_t {
  std::string to_string(insn_t insn) const override { return xpr_name[insn.rs2()]; }
} xrs2;

class xqmac_t : public extension_t {
 public:
  const char* name() const override { return "qmac"; }

  std::vector<insn_desc_t> get_instructions(const processor_t&) override {
    return {Desc<8, true>(Match(0x00, 0)),    // qmac8
            Desc<4, true>(Match(0x01, 0)),    // qmac4
            Desc<8, false>(Match(0x02, 0))};  // qdot8
  }

  std::vector<disasm_insn_t*> get_disasms(const processor_t*) override {
    return {new disasm_insn_t("qmac8", Match(0x00, 0), kMaskR, {&xrd, &xrs1, &xrs2}),
            new disasm_insn_t("qmac4", Match(0x01, 0), kMaskR, {&xrd, &xrs1, &xrs2}),
            new disasm_insn_t("qdot8", Match(0x02, 0), kMaskR, {&xrd, &xrs1, &xrs2})};
  }
};

}  // namespace

REGISTER_EXTENSION(qmac, []() {
  static xqmac_t ext;
  return &ext;
})
