# 最熱的程式片段（Spike PC 直方圖）

整個程式執行 1,041,065,000 條指令；推論（Invoke）996,356,423 條。比例以推論為分母。

## 1. `{anon}::FcB1Eval`
- 每段 35 條指令 × 執行 8,128,512 次 = 284,497,920 條（28.55%）

```
80022346:  ld s0,0(t6)
8002234a:  ld t2,0(s1)
8002234e:  ld s11,0(a3)
80022352:  ld s9,0(a2)
80022356:  ld s5,0(a5)
8002235a:  ld s4,0(a4)
8002235e:  qmac8 t5,s0,s11
80022362:  qmac8 t4,s0,s9
80022366:  qmac8 t3,s0,s5
8002236a:  qmac8 t1,s0,s4
8002236e:  addi t6,t6,16
80022370:  ld s0,-8(t6)
80022374:  qmac8 a7,t2,s11
80022378:  qmac8 a6,t2,s9
8002237c:  ld s11,8(a3)
80022380:  ld s9,8(a2)
80022384:  qmac8 a0,t2,s5
80022388:  qmac8 a1,t2,s4
8002238c:  ld s5,8(a5)
80022390:  ld t2,8(s1)
80022394:  ld s4,8(a4)
80022398:  addi s1,s1,16
8002239a:  addi a3,a3,16
8002239c:  addi a2,a2,16
8002239e:  addi a5,a5,16
800223a0:  addi a4,a4,16
800223a2:  qmac8 t5,s0,s11
800223a6:  qmac8 t4,s0,s9
800223aa:  qmac8 t3,s0,s5
800223ae:  qmac8 t1,s0,s4
800223b2:  qmac8 a7,t2,s11
800223b6:  qmac8 a6,t2,s9
800223ba:  qmac8 a0,t2,s5
800223be:  qmac8 a1,t2,s4
800223c2:  bne t6,s8,80022346
```

## 2. `tflite::micro::{anon}::MulB1Eval`
- 每段 20 條指令 × 執行 4,233,924 次 = 84,678,480 條（8.50%）

```
80020bb0:  sb a4,0(t1)
80020bb4:  addi t1,t1,1
80020bb6:  add s0,s0,s4
80020bb8:  add t0,t0,s6
80020bba:  beq a5,t1,80020c20
80020bbe:  lb a2,0(t0)
80020bc2:  lb a4,0(s0)
80020bc6:  lui a0,0x40000
80020bca:  subw a2,a2,s3
80020bce:  subw a4,a4,s2
80020bd2:  mulw a4,a4,a2
80020bd6:  lui a2,0x80000
80020bda:  sllw a4,a4,a3
80020bde:  sub t5,a4,a2
80020be2:  sub a2,a7,a4
80020be6:  mul a4,a4,a7
80020bea:  seqz t5,t5
80020bee:  seqz a2,a2
80020bf2:  and a2,t5,a2
80020bf6:  bgez a4,80020c00
```

## 3. `tflite::micro::TfLiteStatus tflite::micro::{anon}::AddSubEval<tflite::micro::OpDataAdd, false>`
- 每段 22 條指令 × 執行 1,896,125 次 = 41,714,750 條（4.19%）

```
80020dc4:  sb a5,0(a0)
80020dc8:  addi a0,a0,1
80020dca:  add a3,a3,s1
80020dcc:  add a2,a2,t2
80020dce:  beq a1,a0,80020e34
80020dd2:  lb a4,0(a2) # ffffffff80000000
80020dd6:  lb a5,0(a3)
80020dda:  slli a4,a4,0x2
80020ddc:  slli a5,a5,0x2
80020dde:  add a4,a4,s0
80020de0:  add a5,a5,s0
80020de2:  lw a4,1596(a4)
80020de6:  lw a5,572(a5)
80020dea:  addw a5,a5,a4
80020dec:  sub a4,a5,t0
80020df0:  sub s6,a6,a5
80020df4:  mul a5,a5,a6
80020df8:  seqz s6,s6
80020dfc:  seqz a4,a4
80020e00:  and a4,a4,s6
80020e04:  lui s6,0x40000
80020e08:  bgez a5,80020e12
```

## 4. `tflite::micro::{anon}::MulB1Eval`
- 每段 8 條指令 × 執行 4,233,924 次 = 33,871,392 條（3.40%）

```
80020b8a:  sext.w t5,t5
80020b8c:  addw a2,a0,t2
80020b90:  slt a2,a2,t5
80020b94:  sraw a4,a4,a1
80020b98:  addw a4,a4,a2
80020b9a:  addw a4,a4,s5
80020b9e:  mv a2,a4
80020ba0:  bge a4,t4,80020ba6
```

## 5. `tflite::micro::{anon}::MulB1Eval`
- 每段 8 條指令 × 執行 4,233,924 次 = 33,871,392 條（3.40%）

```
80020c00:  add a0,a0,a4
80020c02:  srai a4,a0,0x3f
80020c06:  and a4,a4,t6
80020c0a:  add a4,a4,a0
80020c0c:  srai a4,a4,0x1f
80020c0e:  and t5,a4,a6
80020c12:  srliw a0,a4,0x1f
80020c16:  beqz a2,80020b8a
```

## 6. `{anon}::BmmB1Eval`
- 每段 35 條指令 × 執行 691,488 次 = 24,202,080 條（2.43%）

```
8001d18a:  ld t2,0(t0)
8001d18e:  ld a1,0(s1)
8001d190:  ld s11,0(a3)
8001d194:  ld s8,0(a2)
8001d198:  ld s3,0(a5)
8001d19c:  ld s0,0(a4)
8001d19e:  qmac8 t6,t2,s11
8001d1a2:  qmac8 t5,t2,s8
8001d1a6:  qmac8 t4,t2,s3
8001d1aa:  qmac8 t3,t2,s0
8001d1ae:  addi t0,t0,16
8001d1b0:  ld t2,-8(t0)
8001d1b4:  qmac8 t1,a1,s11
8001d1b8:  qmac8 a7,a1,s8
8001d1bc:  ld s11,8(a3)
8001d1c0:  ld s8,8(a2)
8001d1c4:  qmac8 a6,a1,s3
8001d1c8:  qmac8 a0,a1,s0
8001d1cc:  ld s3,8(a5)
8001d1d0:  ld a1,8(s1)
8001d1d2:  ld s0,8(a4)
8001d1d4:  addi s1,s1,16
8001d1d6:  addi a3,a3,16
8001d1d8:  addi a2,a2,16
8001d1da:  addi a5,a5,16
8001d1dc:  addi a4,a4,16
8001d1de:  qmac8 t6,t2,s11
8001d1e2:  qmac8 t5,t2,s8
8001d1e6:  qmac8 t4,t2,s3
8001d1ea:  qmac8 t3,t2,s0
8001d1ee:  qmac8 t1,a1,s11
8001d1f2:  qmac8 a7,a1,s8
8001d1f6:  qmac8 a6,a1,s3
8001d1fa:  qmac8 a0,a1,s0
8001d1fe:  bne t0,s6,8001d18a
```
