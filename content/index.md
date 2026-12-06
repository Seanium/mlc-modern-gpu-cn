机器学习系统驱动着当今众多人工智能工作负载。随着模型规模不断扩大、部署场景日趋复杂，端到端性能越来越依赖于少数几个关键的 GPU Kernel。注意力机制（Attention）、大语言模型（LLM）的预填充（Prefill）与解码（Decode）、低精度块缩放通用矩阵乘法（Low-precision Block-scaled GEMM）、融合混合专家层（Fused MoE Layers）以及其他大型融合算子，直接决定着训练与推理服务的运行速度。

要让这些 Kernel 跑得足够快，仅仅掌握一份“优化技巧清单”是远远不够的。新一代 GPU 架构引入了更为丰富的存储空间、全新的数据搬运机制以及日益专用化的执行单元。要高效地驾驭这些硬件特性，既需要清晰理解硬件究竟如何执行程序，也需要具备将一个基础 Kernel 逐步演进为高性能实现的实战认知。本书旨在同时培养这两方面的能力。

全书沿着“硬件机制 → 编程模型 → 完整 Kernel 实现”的脉络展开：首先介绍 GPU 的硬件组织结构与执行模型，随后阐述贯穿全书的编程模型，最后循序渐进地构建出达到业界前沿水准（SOTA）的高性能 Kernel。本书以 NVIDIA Blackwell 为主要目标架构，并以通用矩阵乘法（General Matrix-Matrix Multiplication，GEMM）和 FlashAttention 作为贯穿全书的核心案例。在此过程中，本书系统提炼出 GPU 优化背后的三大核心思想：**数据布局（Data Layout）**、**异步数据搬运（Asynchronous Data Movement）**与**异步协同（Asynchronous Coordination）**。

本书内容源自卡内基梅隆大学（Carnegie Mellon University）的 [机器学习系统（Machine Learning Systems）](https://mlsyscourse.org/) 系列课程。书中所有代码示例均采用 **TIRx** Python DSL 编写，使读者能够在真实可运行的 Kernel 中研读、执行并验证各项优化思想。TIRx 将硬件层面的设计决策保持为显式表达，使开发者在编写可运行代码的同时，能够直接对控制流、内存访问模式与同步机制进行精确推理。

本书为开源项目，欢迎通过 [GitHub 仓库](https://github.com/mlc-ai/modern-gpu-programming-for-mlsys) 提交贡献、勘误与示例。

## 本书的组织结构

- **第一部分：理解 GPU（Part I, Understanding the GPU）。** 本部分介绍 GPU 的整体硬件组织、编写高性能 Kernel 的通用优化方法，以及数据布局、异步内存操作与异步协同等核心概念，为全书后续章节建立坚实的硬件直觉。
- **第二部分：TIRx 概览（Part II, TIRx Overview）。** 本部分介绍 TIRx 编程模型的核心组成要素，作为贯穿全书代码示例的基础。
- **第三部分：GEMM：从分块到 SOTA（Part III, GEMM: Tiled to SOTA）。** 一份完整的分块矩阵乘法优化实战指南，依次通过 TMA 流水线化、持久化调度（Persistent Scheduling）、Warp 专业化（Warp Specialization）与 2-CTA Cluster 协同，将基础分块 GEMM 逐步打磨至 SOTA 性能。
- **第四部分：FlashAttention-4（Part IV, Flash Attention 4）。** 基于第三部分的技术构建完整的注意力机制 Kernel，涵盖由 Softmax 衔接的双 MMA（Two-MMA）计算流水、在线 Softmax（Online-Softmax）重缩放、因果掩码（Causal Masking）以及分组查询注意力（GQA）。
- **附录（Appendices）。** 提供 TIRx 语言参考手册、可复现的 GPU 基准测试与性能剖析工作流、编译器内部架构实现，以及异步 Kernel 调试排障指南。

## 全书章节导航

### 第一部分：理解现代 GPU（Part I）

1. [第 1 章：GPU 硬件组织与层级执行模型](./background/)
2. [第 2 章：GPU 性能优化原则、算术强度与 Roofline 模型](./performance/)
3. [第 3 章：数据布局代数（Data Layout）与共享内存 Swizzling](./data-layout/)
4. [第 4 章：跨代 GPU 布局演进（Ampere → Hopper → Blackwell）](./layout-generations/)
5. [第 5 章：TMA（Tensor Memory Accelerator）异步多维张量搬运](./tma/)
6. [第 6 章：Tensor Cores——从 MMA/WGMMA 到 Blackwell tcgen05 UMMA](./tensor-cores/)
7. [第 7 章：TMEM（Tensor Memory）——Blackwell 专属累加器存储空间](./tmem/)
8. [第 8 章：异步屏障（mbarrier）与生产者-消费者流水线同步](./async-barriers/)
9. [第 9 章：CLC（Cluster Launch Control）——Blackwell 硬件动态调度](./clc/)

### 第二部分：TIRx 编程模型概览（Part II）

10. [第 10 章：TIRx Python DSL 编程模型与显式硬件原语](./intro-tirx/)
11. [第 11 章：TIRx Layout API 与编译期布局变换代数](./tirx-layout-api/)

### 第三部分：GEMM：从分块到 SOTA（Part III）

12. [第 12 章：GEMM 实战 I——从基础分块到 Blackwell UMMA 累加](./gemm-basics/)
13. [第 13 章：GEMM 实战 II——TMA 异步加载与多阶段环形流水线](./gemm-async/)
14. [第 14 章：GEMM 实战 III——持久调度、Warp 专业化与 2-CTA Cluster](./gemm-advanced/)

### 第四部分：FlashAttention-4（Part IV）

15. [第 15 章：FlashAttention-4——Blackwell 双 MMA 与在线 Softmax](./flash-attention/)

### 附录与参考手册（Appendices）

- [附录 A：可复现 GPU Kernel 基准测试与 Nsight 剖析工作流](./appendix-benchmarking/)
- [附录 B：Warp 专业化异步 Kernel 调试与死锁排障指南](./appendix-debugging/)
- [附录 C：TIRx CUDA 语言参考手册](./appendix-tirx-reference/)
- [附录 D：TIRx 编译器架构与 Lowering 管线内部实现](./appendix-compiler-internals/)
