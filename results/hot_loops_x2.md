# 最熱的程式片段（Spike PC 直方圖）

整個程式執行 700,375,000 條指令；推論（Invoke）655,046,648 條。比例以推論為分母。

## 1. `{anon}::FcB1Eval`
- 每段 35 條指令 × 執行 8,128,512 次 = 284,497,920 條（43.43%）

```
80025562:  ld s0,0(t6)
80025566:  ld t2,0(s4)
8002556a:  ld s11,0(a3)
8002556e:  ld s10,0(a2)
80025572:  ld s9,0(a4)
80025576:  ld s6,0(a5)
8002557a:  qmac8 t5,s0,s11
8002557e:  qmac8 t4,s0,s10
80025582:  qmac8 t3,s0,s9
80025586:  qmac8 t1,s0,s6
8002558a:  addi t6,t6,16
8002558c:  ld s0,-8(t6)
80025590:  qmac8 a7,t2,s11
80025594:  qmac8 a6,t2,s10
80025598:  ld s11,8(a3)
8002559c:  ld s10,8(a2)
800255a0:  qmac8 a0,t2,s9
800255a4:  qmac8 a1,t2,s6
800255a8:  ld s9,8(a4)
800255ac:  ld t2,8(s4)
800255b0:  ld s6,8(a5)
800255b4:  addi s4,s4,16
800255b6:  addi a3,a3,16
800255b8:  addi a2,a2,16
800255ba:  addi a4,a4,16
800255bc:  addi a5,a5,16
800255be:  qmac8 t5,s0,s11
800255c2:  qmac8 t4,s0,s10
800255c6:  qmac8 t3,s0,s9
800255ca:  qmac8 t1,s0,s6
800255ce:  qmac8 a7,t2,s11
800255d2:  qmac8 a6,t2,s10
800255d6:  qmac8 a0,t2,s9
800255da:  qmac8 a1,t2,s6
800255de:  bne t6,s8,80025562
```

## 2. `tflite::micro::{anon}::MulB1Eval`
- 每段 11 條指令 × 執行 4,233,924 次 = 46,573,164 條（7.11%）

```
80023596:  lb a2,0(a0)
8002359a:  lb a5,0(a1)
8002359e:  addi a3,a3,1
800235a0:  subw a2,a2,t5
800235a4:  subw a5,a5,t6
800235a8:  mulw a5,a5,a2
800235ac:  rqd a5,a5,a4
800235b0:  sb a5,-1(a3)
800235b4:  add a0,a0,t2
800235b6:  add a1,a1,s0
800235b8:  bne a3,a6,80023596
```

## 3. `tflite::micro::TfLiteStatus tflite::micro::{anon}::AddSubEval<tflite::micro::OpDataAdd, false>`
- 每段 15 條指令 × 執行 1,896,125 次 = 28,441,875 條（4.34%）

```
8002382c:  lb s7,0(a2)
80023830:  lb a5,0(a3)
80023834:  addi a4,a4,1
80023836:  slli s7,s7,0x2
80023838:  slli a5,a5,0x2
8002383a:  add s7,s7,t6
8002383c:  add a5,a5,t0
8002383e:  lw s7,0(s7)
80023842:  lw a5,0(a5)
80023844:  add a2,a2,t2
80023846:  add a3,a3,s0
80023848:  addw a5,a5,s7
8002384c:  rqd a5,a5,a1
80023850:  sb a5,-1(a4)
80023854:  bne a0,a4,8002382c
```

## 4. `{anon}::FcB1Eval`
- 每段 48 條指令 × 執行 508,032 次 = 24,385,536 條（3.72%）

```
80025656:  lw a5,0(t0)
8002565a:  ld a4,0(s1)
8002565c:  addi t0,t0,16
8002565e:  addw a5,a5,t5
80025662:  rqs a5,a5,a4
80025666:  sb a5,0(s3)
8002566a:  lw a5,-12(t0)
8002566e:  ld a4,8(s1)
80025670:  addi s3,s3,4
80025672:  addw a5,a5,t4
80025676:  rqs a5,a5,a4
8002567a:  sb a5,-3(s3)
8002567e:  lw a5,-8(t0)
80025682:  ld a4,16(s1)
80025684:  addi s2,s2,4
80025686:  addw a5,a5,t3
8002568a:  rqs a5,a5,a4
8002568e:  sb a5,-2(s3)
80025692:  lw a5,-4(t0)
80025696:  ld a4,24(s1)
80025698:  add s7,s7,s5
8002569a:  addw a5,a5,t1
8002569e:  rqs a5,a5,a4
800256a2:  sb a5,-1(s3)
800256a6:  lw a5,-16(t0)
800256aa:  ld a4,0(s1)
800256ac:  add s6,s6,s5
800256ae:  addw a5,a5,a7
800256b2:  rqs a5,a5,a4
800256b6:  sb a5,-4(s2)
800256ba:  lw a5,-12(t0)
800256be:  ld a4,8(s1)
800256c0:  addi s1,s1,32
800256c4:  addw a5,a5,a6
800256c8:  rqs a5,a5,a4
800256cc:  sb a5,-3(s2)
800256d0:  lw a5,-8(t0)
800256d4:  ld a4,-16(s1)
800256d8:  addw a5,a5,a0
800256da:  rqs a5,a5,a4
800256de:  sb a5,-2(s2)
800256e2:  lw a5,-4(t0)
800256e6:  ld a4,-8(s1)
800256ea:  addw a5,a5,a1
800256ec:  rqs a5,a5,a4
800256f0:  sb a5,-1(s2)
800256f4:  ld a5,56(sp)
800256f6:  bne a5,t0,80025534
```

## 5. `void x1::GemmInt8Aligned<{anon}::BmmB1Eval`
- 每段 35 條指令 × 執行 691,488 次 = 24,202,080 條（3.69%）

```
8001b28e:  ld s0,0(t6)
8001b292:  ld t2,0(s1)
8001b296:  ld s11,0(a3)
8001b29a:  ld s10,0(a2)
8001b29e:  ld s8,0(a5)
8001b2a2:  ld s2,0(a4)
8001b2a6:  qmac8 t5,s0,s11
8001b2aa:  qmac8 t4,s0,s10
8001b2ae:  qmac8 t3,s0,s8
8001b2b2:  qmac8 t1,s0,s2
8001b2b6:  addi t6,t6,16
8001b2b8:  ld s0,-8(t6)
8001b2bc:  qmac8 a7,t2,s11
8001b2c0:  qmac8 a6,t2,s10
8001b2c4:  ld s11,8(a3)
8001b2c8:  ld s10,8(a2)
8001b2cc:  qmac8 a0,t2,s8
8001b2d0:  qmac8 a1,t2,s2
8001b2d4:  ld s8,8(a5)
8001b2d8:  ld t2,8(s1)
8001b2dc:  ld s2,8(a4)
8001b2e0:  addi s1,s1,16
8001b2e2:  addi a3,a3,16
8001b2e4:  addi a2,a2,16
8001b2e6:  addi a5,a5,16
8001b2e8:  addi a4,a4,16
8001b2ea:  qmac8 t5,s0,s11
8001b2ee:  qmac8 t4,s0,s10
8001b2f2:  qmac8 t3,s0,s8
8001b2f6:  qmac8 t1,s0,s2
8001b2fa:  qmac8 a7,t2,s11
8001b2fe:  qmac8 a6,t2,s10
8001b302:  qmac8 a0,t2,s8
8001b306:  qmac8 a1,t2,s2
8001b30a:  bne t6,s5,8001b28e
```

## 6. `void x1::GemmInt8Aligned<{anon}::BmmB1Eval`
- 每段 35 條指令 × 執行 677,376 次 = 23,708,160 條（3.62%）

```
8001abda:  ld s0,0(t6)
8001abde:  ld t2,0(s1)
8001abe2:  ld s11,0(a3)
8001abe6:  ld s10,0(a2)
8001abea:  ld s8,0(a5)
8001abee:  ld s2,0(a4)
8001abf2:  qmac8 t5,s0,s11
8001abf6:  qmac8 t4,s0,s10
8001abfa:  qmac8 t3,s0,s8
8001abfe:  qmac8 t1,s0,s2
8001ac02:  addi t6,t6,16
8001ac04:  ld s0,-8(t6)
8001ac08:  qmac8 a7,t2,s11
8001ac0c:  qmac8 a6,t2,s10
8001ac10:  ld s11,8(a3)
8001ac14:  ld s10,8(a2)
8001ac18:  qmac8 a0,t2,s8
8001ac1c:  qmac8 a1,t2,s2
8001ac20:  ld s8,8(a5)
8001ac24:  ld t2,8(s1)
8001ac28:  ld s2,8(a4)
8001ac2c:  addi s1,s1,16
8001ac2e:  addi a3,a3,16
8001ac30:  addi a2,a2,16
8001ac32:  addi a5,a5,16
8001ac34:  addi a4,a4,16
8001ac36:  qmac8 t5,s0,s11
8001ac3a:  qmac8 t4,s0,s10
8001ac3e:  qmac8 t3,s0,s8
8001ac42:  qmac8 t1,s0,s2
8001ac46:  qmac8 a7,t2,s11
8001ac4a:  qmac8 a6,t2,s10
8001ac4e:  qmac8 a0,t2,s8
8001ac52:  qmac8 a1,t2,s2
8001ac56:  bne t6,s5,8001abda
```
