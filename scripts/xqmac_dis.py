#!/usr/bin/env python3
"""把 objdump 反組譯中的自訂指令（`.insn 4, 0x...`，custom-0 opcode 0x0B：Xqmac、Xrqnt）換成助記符。

    riscv-none-elf-objdump -d -C build/deit_x1.elf | python3 ../scripts/xqmac_dis.py > build/deit_x1.dis

GNU objdump 不認得 Xqmac，會印成 `.insn 4, 0x01b40f0b`；換成 `qmac8 t5,s0,s11` 後，
hot_loops.py、workload_analysis.py 就能把它們分類、計數。編碼定義見 spike/customext/xqmac.cc。
"""
import re
import sys

XPR = ["zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5",
       "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6"]
FUNCT7 = {0: "qmac8", 1: "qmac4", 2: "qdot8"}            # funct3 = 0：Xqmac（X1）
FUNCT7_RQ = {0: "rqd", 1: "rqs", 2: "rqdm", 3: "rqsm"}   # funct3 = 1：Xrqnt（X2）


def decode(word):
    if word & 0x7F != 0x0B:
        return None
    table = {0: FUNCT7, 1: FUNCT7_RQ}.get((word >> 12) & 7)
    if table is None:
        return None
    name = table.get(word >> 25)
    if name is None:
        return None
    rd, rs1, rs2 = (word >> 7) & 31, (word >> 15) & 31, (word >> 20) & 31
    return f"{name}\t{XPR[rd]},{XPR[rs1]},{XPR[rs2]}"


pat = re.compile(r"\.insn\s+4,\s*0x([0-9a-f]+)")
for line in sys.stdin:
    m = pat.search(line)
    if m:
        d = decode(int(m.group(1), 16))
        if d:
            line = line[:m.start()] + d + line[m.end():]
    sys.stdout.write(line)
