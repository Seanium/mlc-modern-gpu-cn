# Modern GPU Programming for MLSys（中文双版本）

基于 MLC.AI 2026 开源前沿教材 [Modern GPU Programming for MLSys](https://mlc.ai/modern-gpu-programming-for-mlsys/)（[mlc-ai/modern-gpu-programming-for-mlsys](https://github.com/mlc-ai/modern-gpu-programming-for-mlsys)）构建的中文双版本学习站。全站逐章覆盖全部 15 章正文与 4 篇完整附录（含 TIRx 语言参考与编译器 Lowering 内部架构），面向 NVIDIA Blackwell、TIRx、2-CTA Cluster SOTA GEMM 与 FlashAttention-4。

## 在线阅读

- 交互精学版：https://seanium.github.io/mlc-modern-gpu-cn/guide/
- 完整译文版：https://seanium.github.io/mlc-modern-gpu-cn/

## 章节目录（20 节 / 双版本共 40 页）

- **Part I · 理解现代 GPU**：GPU 硬件组织、性能优化与 Roofline、数据布局与 Swizzling、Ampere→Hopper→Blackwell 布局演进、TMA 异步搬运、Tensor Cores 与 UMMA、Blackwell TMEM、mbarrier 异步屏障、CLC 动态持久调度
- **Part II · TIRx 编程模型**：TIRx Python DSL 入门、TIRx Layout API 与编译期布局变换
- **Part III · GEMM 与 FlashAttention-4**：GEMM 基础分块与 TMEM 累加、TMA 多级异步流水、持久调度/Warp 专业化/2-CTA Cluster、FlashAttention-4 双 MMA 与在线 Softmax
- **附录 A–D**：GPU 基准测试与 Nsight 剖析、Warp 专业化异步排障、TIRx CUDA 语言参考手册、TIRx 编译器 Lowering 管线内部架构

## 本地构建

```bash
npm install
npm run build
```

静态输出目录为 `docs/`，可直接通过 GitHub Pages 部署。
