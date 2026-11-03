// gemm_x1.cc — X1：GEMM 走回 B1 版本（沒用到自訂指令）的次數，main.cc 在推論後印出
extern "C" {
unsigned long g_x1_fallback_calls = 0;
}
