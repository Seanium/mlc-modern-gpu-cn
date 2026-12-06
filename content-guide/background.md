编写能够逼近硬件峰值的现代 GPU Kernel，本质上是在回答三个紧密耦合的系统问题：**线程按何种粒度协作（Execution Hierarchy & Scope）**、**数据在各级片上/片外存储间如何驻留与搬运（Memory Hierarchy）**，以及**如何让不同硬件引擎并行重叠以消除停顿（Async Data Pipeline）**。本精学版在完整覆盖第 1 章全部核心概念的基础上，补充了 Blackwell SM 数据通路、TMEM 寻址与寄存器压力量化推导、2-CTA Cluster 带宽节流证明，以及 **Ampere → Hopper → Blackwell** 跨代微架构规格对比。

<div class="callout" markdown="1">

**本章核心脉络（三大硬件支柱）**

1. **执行层级与操作作用域（Scope）**：Thread → Warp (32) → Warpgroup (128) → CTA → Cluster → Grid。在 Blackwell 上，不同硬件指令拥有各自天然的发射作用域（如单线程发射 TMA / `tcgen05.mma`、单 Warp 读取 32-lane TMEM 窗口、双 CTA 协同执行 `cta_group::2` MMA）。
2. **多级存储与 TMEM 解耦**：GMEM（HBM）→ SMEM（每 SM 最高 228 KB）→ TMEM（Blackwell 新增，每 SM 256 KB，128 lanes × 512 cols）→ Register File（每 SM 256 KB）；跨 SM 的 CTA 可通过 Cluster 内的 **DSMEM** 直接读取对端 SMEM，无需往返 GMEM。
3. **异构引擎异步流水**：CUDA Core（标量/控制流/Epilogue）、Tensor Core（`tcgen05` 稠密矩阵乘累加）与 TMA 引擎（硬件 DMA 搬运）各自独立运转，通过 `mbarrier` 完成信号与期望字节计数实现 Load / Compute / Epilogue 三级重叠。

</div>

## Blackwell SM 内部架构与硬件数据通路

在一个 NVIDIA Blackwell GPU 中，芯片由大量同构的**流式多处理器（Streaming Multiprocessor, SM）**与设备级高带宽全局内存（HBM / GMEM）构成。观察单个 Blackwell SM 内部，核心硬件单元按**计算引擎—片上存储—数据搬运引擎**三层排布，形成了清晰的前向加载与尾声回写双通路：

```text
+===========================================================================+  +-------+
|                    Streaming Multiprocessor (Blackwell SM)                |  | SM... |
|                                                                           |  |  × N  |
|  [计算层]                                                                  |  |       |
|  +---------------------------+               +-------------------------+  |  |       |
|  |   Tensor Core (tcgen05)   |               |        CUDA Core        |  |  |       |
|  |   第 5 代异步矩阵计算引擎    |               |  通用 SIMT FP/INT ALU   |  |  |       |
|  +---------------------------+               +-------------------------+  |  |       |
|        ^                |                                 ^               |  |       |
|  读 A/B |                | 写 FP32 累加器                   | 标量/转换/控制流 |  |       |
|  Tile  |                v                                 v               |  |       |
|  [片上存储层]                                                              |  |       |
|  +---------------------------+  +--------------------+  +--------------+  |  |       |
|  |   Shared Memory (SMEM)    |  | Tensor Memory      |  | Register File|  |  |       |
|  |   最高 228 KB / SM        |  | (TMEM) 256 KB / SM |->| (RF) 256 KB  |  |  |       |
|  |   Tile 暂存 / Epilogue 缓冲|  | 128 lanes×512 cols |  | 每线程 ≤255 个|  |  |       |
|  +---------------------------+  +--------------------+  +--------------+  |  |       |
|        ^           |             tcgen05.ld (4 warps)         |           |  |       |
|   Load |     Store |                                          | STSM/STS  |  |       |
|        |           v                                          v (写回暂存) |  |       |
|  [硬件搬运层]      +<------------------------------------------+           |  |       |
|  +---------------------------+                                            |  |       |
|  |        TMA Engine         | <-- 单线程发射 cp.async.bulk.tensor         |  |       |
|  |  硬件地址生成 + 自动 Swizzle|                                            |  |       |
|  +---------------------------+                                            |  |       |
+------------|-----------|--------------------------------------------------+  +-------+
             ^           v
+-------------------------------------------------------------------------------------+
|                      Global Memory (GMEM / HBM3e, 设备级共享)                         |
+-------------------------------------------------------------------------------------+
```

*Blackwell SM 内部单元与数据流向总览（可对照 [原版交互演示：Blackwell SM Architecture ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/sm_architecture.html)）。*

一条标准 Blackwell GEMM 的完整数据通路跨越上述全部硬件层：
- **加载路径（Load Path）**：$\text{GMEM} \xrightarrow{\text{TMA Load}} \text{SMEM} \xrightarrow{\text{tcgen05.mma}} \text{TMEM}$
- **尾声回写路径（Epilogue Store Path）**：$\text{TMEM} \xrightarrow{\text{tcgen05.ld}} \text{Register File} \xrightarrow{\text{CUDA Core 类型转换 + STS}} \text{SMEM} \xrightarrow{\text{TMA Store}} \text{GMEM}$

这一硬件拓扑的核心工程意义在于**解耦（Decoupling）**：TMA 引擎接管了原本消耗大量 CUDA Core 周期的多维张量地址计算与边界检查；TMEM 接管了原本撑爆寄存器文件的巨型 MMA 累加器；CUDA Core 与寄存器文件则被释放出来，专职处理控制流、屏障协调与 Epilogue 融合算子。

## 六级执行层级与操作作用域（Operation Scope）

GPU 通过六级嵌套的线程组织模型将数以万计的并发线程映射到物理硬件资源上（可对照 [原版交互演示：Blackwell Thread Hierarchy ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/thread_hierarchy.html)）：

| 执行层级 | 规模 | 物理硬件映射 | 核心资源与协作能力 |
| :--- | :--- | :--- | :--- |
| **Thread（线程）** | 1 线程 | 单个 SIMT Lane | 拥有独立 PC、私有寄存器与 Warp 内 `lane_id`（0–31） |
| **Warp（线程束）** | 32 线程 | SM Sub-core Warp Scheduler | SIMT 同步发射同一指令；通过执行掩码（Active Mask）支持分支发散；覆盖 1 个 32-lane TMEM 窗口 |
| **Warpgroup（线程束组）** | 4 个连续 Warp（128 线程） | 同一 CTA 内连续 4 个 Warp | Hopper 的 `wgmma` 发射单元；Blackwell 上 4 个 Warp 刚好并排覆盖 TMEM 全部 128 lanes |
| **CTA（Thread Block）** | 若干 Warp（上限 1024 线程） | 单个 SM（单 SM 可常驻多 CTA） | 硬件调度的基本单位；独占一块私有 SMEM 与 TMEM 分配，同 SM 多 CTA 共享物理 SMEM 池 |
| **Cluster（簇）** | 一组协同 CTA（典型 2/4/8 个） | 跨多个 SM（同一 GPC 内） | 支持跨 SM 屏障同步、**DSMEM**（直接读写对端 CTA 的 SMEM）、TMA Multicast 与 2-CTA 协同 MMA |
| **Grid（网格）** | 全部 Cluster / CTA | 整颗 GPU 的全部 SM | 完整 Kernel 启动范围；各 Cluster / CTA 通过 GMEM 共享持久化张量 |

### 关键概念：操作作用域（Operation Scope）

在早期 CUDA 编程中，大多数指令都是“每线程各自执行”或“Warp 协同执行”。但在 Blackwell 上，**不同硬件操作拥有完全不同的发射作用域与执行作用域**——分析或编写一个 Blackwell Kernel 时，必须同时明确**操作作用域（Scope）**、**数据布局（Data Layout）**与**派发机制（Dispatch Mechanism）**：

| Blackwell 关键操作 | PTX / 硬件原语 | 发射作用域（Issue Scope） | 执行 / 数据作用域（Data Scope） | 完成同步方式 |
| :--- | :--- | :--- | :--- | :--- |
| **TMA 异步张量搬运** | `cp.async.bulk.tensor` | **单线程（1 Thread）**（通常为 elect 线程） | 整块多维 Tile（GMEM ↔ SMEM / Cluster 多播） | `mbarrier` 期望字节计数（Expected Bytes） |
| **单 CTA Tensor Core MMA** | `tcgen05.mma`（`cta_group::1`） | **单线程（1 Thread）** | 整块 SMEM $A, B$ Tile → 本 CTA 128-lane TMEM | 单线程 `tcgen05.commit` 通知 `mbarrier` |
| **2-CTA 协同 MMA** | `tcgen05.mma`（`cta_group::2`） | **Cluster 内指定单线程** | 跨两个 CTA 的 SMEM 操作数 → 双 CTA 各自 TMEM | `tcgen05.commit`（支持多播通知双 CTA 屏障） |
| **TMEM 累加器读回** | `tcgen05.ld` | **Warp 级（32 线程）** | 每个 Warp 读取固定 32-lane 窗口；Warpgroup 4 个 Warp 拼出全部 128 lanes | `tcgen05.wait::ld`（同步完成至目标寄存器） |
| **标量控制 / 地址 / Epilogue** | 常规 FP/INT 指令 | **Thread / Warp（SIMT）** | 各线程私有寄存器片段 | 流水线记分板（Scoreboard）/ `bar.sync` |

<div class="callout" markdown="1">

**为什么单线程发射（Single-Thread Issue）如此重要？**

在 Hopper 上，发射一条 `wgmma.mma_async` 需要整个 128 线程的 Warpgroup 步调一致地协同执行；而在 Blackwell 上，TMA 拷贝和 `tcgen05.mma` 都进化为**单线程异步发射**（仅由一个当选线程 `elect_one_sync()` 发射指令）。这一变化不仅省去了多 Warp 发射同一条矩阵指令的指令带宽和同步开销，还让 **Warp 专业化（Warp Specialization）** 变得更加轻量化——仅需 1 个 Warp（甚至其中 1 个活跃线程）即可持续向 TMA 或 Tensor Core 喂送指令，将其余大量寄存器让渡给 Epilogue Warpgroup。

</div>

## 存储空间层级与 TMEM 寻址数学

GPU 的存储体系是一组在**容量、带宽、延迟与访问作用域**之间层层递进的物理空间：

| 存储空间 | 物理位置与容量（B200 参考） | 所有权与访问作用域 | 管理方式 | 在 GEMM 中的核心角色 |
| :--- | :--- | :--- | :--- | :--- |
| **Global Memory (GMEM)** | 片外 HBM3e（180–192 GB，~8 TB/s） | 设备级，全 SM 共享 | 运行时显式分配 | 存放输入输出矩阵 $A, B, C$ 与权重张量 |
| **Shared Memory (SMEM)** | SM 片上 SRAM（最高 228 KB/SM） | 单 CTA 私有（同 SM 多 CTA 切分） | 显式声明 + Swizzle 布局 | 多阶段环形缓冲，暂存 TMA 加载的 $A/B$ Tile 及回写 Tile |
| **Distributed SMEM (DSMEM)** | 同 Cluster 内对端 SM 的片上 SMEM | Cluster 内跨 SM 互相访问 | Cluster 映射地址 + 异步屏障 | 避免 GMEM 往返；支撑 2-CTA MMA 读取对端 $B$ 分片 |
| **Tensor Memory (TMEM)** | SM 片上专用 SRAM（**256 KB/SM**） | 单 CTA 私有（128 lanes × 512 cols） | 显式 `alloc`/`dealloc` 与 `ld`/`st` | Blackwell 专属，存放 `tcgen05` MMA 累加器，解除 RF 压力 |
| **Register File (RF)** | SM 片上极速 SRAM（256 KB/SM，65,536 × 32b） | 单线程私有（每线程上限 255 个） | 编译器分配 + `setmaxnreg` 调整 | 存放循环标量、描述符、Epilogue 类型转换与临时片段 |

### 量化推导 1：TMEM 的二维几何与 256 KB 容量结构

Blackwell 的 TMEM 在逻辑上组织为一个 **128 行（lanes）× 512 列（columns）** 的二维片上存储阵列，每个单元格为 **32 bit（4 字节）**。由此可直接算出单 SM 的 TMEM 总物理容量：

$$\text{Capacity}_{\text{TMEM}} = 128\text{ lanes} \times 512\text{ cols} \times 4\text{ B/cell} = 262{,}144\text{ B} = 256\text{ KB/SM}$$

在读取完整 128-lane 累加器时，硬件将 128 条 TMEM lane 固定划分为 **4 个互不重叠的 32-lane 窗口**，刚好由一个 Warpgroup 的 4 个 Warp 并行覆盖：

```text
TMEM (128 lanes × 512 cols × 32-bit = 256 KB)
+-----------------------------------+-----------------------------------+
|  Col 0 .. 255 (128 KB: Buffer 0)  |  Col 256 .. 511 (128 KB: Buffer 1)|
+-----------------------------------+-----------------------------------+
| Warp 0 → Lanes   0 ..  31 (32行)  |  支持双缓冲累加器（Ping-Pong）：     |
| Warp 1 → Lanes  32 ..  63 (32行)  |  Tensor Core 写入 Buffer 1 的同时， |
| Warp 2 → Lanes  64 ..  95 (32行)  |  Epilogue Warpgroup 从 Buffer 0   |
| Warp 3 → Lanes  96 .. 127 (32行)  |  通过 tcgen05.ld 读回至寄存器！     |
+-----------------------------------+-----------------------------------+
```

### 量化推导 2：为何 Hopper 寄存器承载不了大累加器，而 Blackwell TMEM 可以？

考虑一个尺寸为 $128 \times 256$、精度为 FP32（每元素占 1 个 32-bit 单元）的 GEMM 输出累加器 Tile，其总元素数为 $128 \times 256 = 32{,}768$ 个 FP32（共 $128\text{ KB}$）：

- **在 Hopper（累加器驻留寄存器文件）上**：一个 128 线程的 Warpgroup 共同持有该累加器，则平均每个线程仅累加器一项就需要：
  $$R_{\text{acc/thread}} = \frac{128 \times 256}{128} = 256\text{ 个 32-bit 寄存器/线程}$$
  然而 NVIDIA GPU 架构规定单线程物理寄存器上限为 **255 个**！这意味着单 Warpgroup 在 Hopper 上**根本无法**将 $128 \times 256$ 的 FP32 累加器全部装入寄存器（必须拆分为两个 Warpgroup 协同或缩小 Tile 至 $128 \times 128$，即便 $128 \times 128$ 也需消耗 128 个寄存器/线程，严重挤压地址计算与 Epilogue 的寄存器空间）。
- **在 Blackwell（累加器驻留 TMEM）上**：同样的 $128 \times 256$ FP32 累加器直接写入 TMEM 的 $256$ 列（$128 \times 256 \times 4\text{ B} = 128\text{ KB}$），仅占用 TMEM 容量的 **50%**，且在主循环（Mainloop）期间**几乎不占用任何通用寄存器**。主循环结束后，Epilogue Warpgroup 可以分批次（例如每次读取 $32$ 或 $64$ 列）通过 `tcgen05.ld` 将结果流式搬进寄存器做类型转换与写回，同时将寄存器占用严格控制在极低水位。

## Cluster、DSMEM 与 2-CTA 协同 MMA 的带宽节流推导

Cluster 允许跨 SM 的多个 CTA 建立高速互连，形成**分布式共享内存（DSMEM）**。重要的是：**DSMEM 并不将多个 CTA 的 SMEM 合并为一个池子**，每个 CTA 仍独立拥有并管理自己的物理 SMEM，但允许同 Cluster 内的其他 CTA 越过 GMEM 直接通过片上 Cluster 互连读取其 SMEM 内容（可对照 [原版交互演示：A 2-CTA Cluster ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/cta_cluster.html)）。

```text
+======================== 2-CTA Cluster (cta_group::2) =========================+
|                                                                               |
|  +-----------------------------+             +-----------------------------+  |
|  |        CTA 0 · SM-0         |             |        CTA 1 · SM-1         |  |
|  |  Asmem: A[0:128,   k:k+BK]  |             |  Asmem: A[128:256, k:k+BK]  |  |
|  |  Bsmem: B[0:128,   k:k+BK] <=== DSMEM ===>   Bsmem: B[128:256, k:k+BK]  |  |
|  |                             | 跨 SM 直读   |                             |  |
|  |  TMEM:  C[0:128,   0:256]   | (零 GMEM 往返)|  TMEM:  C[128:256, 0:256]   |  |
|  +-----------------------------+             +-----------------------------+  |
|                                                                               |
|        协同输出 Tile：256 × 256（单 CTA 仅需搬运一半 A 与一半 B）                |
+===============================================================================+
```

### 数学证明：2-CTA 协同 MMA 如何将 Tile 算术强度直接翻倍

假设输入矩阵 $A, B$ 为 FP16/BF16（每元素 $2\text{ B}$），比较“单个 CTA 计算 $128 \times 128$ 输出 Tile”与“2-CTA Cluster 协同计算 $256 \times 256$ 输出 Tile”在每个 $K$ 步（步长 $B_K$）中的片外带宽效率与单 CTA SMEM 占用：

1. **单 CTA 模式（输出 $128 \times 128$）**：
   - 单 CTA 需加载 $A$（$128 \times B_K$）与 $B$（$128 \times B_K$），单步 SMEM 占用：
     $$M_{\text{SMEM, 1-CTA}} = (128 + 128) \cdot B_K \cdot 2\text{ B} = 512 B_K\text{ B}$$
   - 单步计算量：$2 \times 128 \times 128 \times B_K = 32{,}768 B_K\text{ FLOPs}$。
   - Tile 级 GMEM 算术强度（Arithmetic Intensity）：
     $$\text{AI}_{\text{1-CTA}} = \frac{32{,}768 B_K}{512 B_K} = 64\text{ FLOP/B}$$

2. **2-CTA 协同模式（`cta_group::2`，Cluster 联合输出 $256 \times 256$）**：
   - CTA 0 加载 $A$ 的前 128 行与 $B$ 的前 128 行（转置后对应输出前 128 列）；CTA 1 加载 $A$ 的后 128 行与 $B$ 的后 128 行。
   - **每个 CTA 自身的 SMEM 占用完全不变**：
     $$M_{\text{SMEM/CTA, 2-CTA}} = (128 + 128) \cdot B_K \cdot 2\text{ B} = 512 B_K\text{ B}$$
   - 借助 DSMEM 跨 SM 互读 $B$，整个 Cluster 以总计 $2 \times 512 B_K = 1{,}024 B_K\text{ B}$ 的 GMEM 读取量，完成了 $2 \times 256 \times 256 \times B_K = 131{,}072 B_K\text{ FLOPs}$ 的矩阵乘累加：
     $$\text{AI}_{\text{2-CTA}} = \frac{131{,}072 B_K}{1{,}024 B_K} = 128\text{ FLOP/B}$$

**结论**：在不增加单个 CTA 的 SMEM 暂存容量、也不增加单 CTA 搬运字节数的前提下，2-CTA 协同 MMA 将每个 CTA 的输出面积扩大至 $128 \times 256$（整体 $256 \times 256$），**将每字节 GMEM 流量换取的计算量直接翻倍（$64 \to 128\text{ FLOP/B}$）**，且每个 CTA 省去了 50% 的 $B$ 矩阵重复读取。

### Cluster 两种 GEMM 协作机制对比

| 协作机制 | 硬件通路 | 核心解决的问题 | 典型用法 |
| :--- | :--- | :--- | :--- |
| **2-CTA 协同 MMA（`cta_group::2`）** | 双 SM 间 DSMEM 互读 + 第 5 代 Tensor Core 协同执行 | 单 CTA SMEM 容量受限，无法独自装下 $256 \times 256$ 所需全部 $A/B$ 操作数 | 两颗相邻 SM 各自加载一半 $A$ 和一半 $B$，通过 DSMEM 拼出大尺寸 MMA |
| **TMA 组播（TMA Multicast）** | GMEM/L2 → TMA 引擎一次读取多路投递至 Cluster 内多个 SMEM | 多个 CTA 需要读取完全相同的 $A$ 或 $B$ Tile，各自加载会导致冗余 GMEM/L2 流量 | 在 $M \times N$ 网格的 Cluster（如 $2\times 2$ 或 $4\times 2$）中，将同一块 $A$ 行播给同行 CTA，同一块 $B$ 列播给同列 CTA |

## 跨代架构演进：Ampere → Hopper → Blackwell 规格全景对比

理解现代 GPU 编程的关键在于看清硬件演进的连续逻辑。下表汇总了近三代数据中心旗舰架构（SXM 形态：A100 SXM4、H100 SXM5、B200 SXM）的核心微架构与编程模型差异：

| 架构维度 | Ampere（A100, `sm_80`） | Hopper（H100, `sm_90a`） | Blackwell（B200, `sm_100a`） |
| :--- | :--- | :--- | :--- |
| **SM 数量（旗舰 SKU）** | 108 SMs | 132 SMs | 148 SMs（双 Die 统一封装） |
| **全局内存（HBM）** | 80 GB HBM2e（~2.0 TB/s） | 80 GB HBM3（~3.35 TB/s） | 180–192 GB HBM3e（~8.0 TB/s） |
| **单 SM 共享内存（SMEM）** | 最高 164 KB / SM | 最高 228 KB / SM | 最高 228 KB / SM |
| **单 SM 寄存器文件（RF）** | 256 KB（65,536 × 32b） | 256 KB（支持 `setmaxnreg` 动态配额） | 256 KB（支持 `setmaxnreg` 动态配额） |
| **单 SM 张量内存（TMEM）** | 无（0 KB） | 无（0 KB） | **256 KB / SM**（128 lanes × 512 cols） |
| **Cluster 与 DSMEM** | 不支持 | 支持（跨 SM 同步 + DSMEM） | 支持，并新增 **2-CTA 协同 MMA** |
| **异步数据搬运引擎** | `cp.async`（每线程参与地址计算） | **TMA 第 1 代**（单线程发射 + Multicast） | **TMA**（单线程发射 + Multicast + 2-CTA 协同加载） |
| **Tensor Core 代际与指令** | 第 3 代：`mma.sync` | 第 4 代：`wgmma.mma_async` | 第 5 代：**`tcgen05.mma`**（UMMA） |
| **MMA 发射作用域** | Warp 级（32 线程同步） | Warpgroup 级（128 线程异步） | **单线程异步发射**（`cta_group::1` / `cta_group::2`） |
| **MMA 累加器存储位置** | 寄存器文件（RF） | 寄存器文件（RF） | **张量内存（TMEM）** |
| **稠密 Tensor 峰值算力** | BF16/FP16: 312 TFLOP/s | BF16/FP16: 989 TFLOP/s<br>FP8: 1,979 TFLOP/s | BF16/FP16: ~2.25 PFLOP/s<br>FP8: ~4.5 PFLOP/s；FP4: ~9 PFLOP/s |

从跨代演进中可以提炼出两条清晰的硬件主线：
1. **Ampere → Hopper（集体异步化）**：引入 TMA 将数据搬运从 CUDA Core 卸载为专用硬件引擎；引入 Warpgroup 异步 MMA（`wgmma`）与 Cluster/DSMEM，使计算与搬运得以深度重叠。
2. **Hopper → Blackwell（单线程发射 + 累加器迁出 RF）**：将 MMA 发射粒度进一步收缩至**单线程**（`tcgen05`），把庞大累加器彻底迁入专属的 **256 KB TMEM**，并借助 `cta_group::2` 将跨 SM 的 DSMEM 能力直接融入 Tensor Core 指令本身。

## 三阶段 GEMM 异步流水线与片上 SRAM 预算

在单个 GEMM Tile 的生命周期中，数据依次流经 **Load（TMA 加载）**、**Compute（`tcgen05` MMA 计算）** 与 **Epilogue（TMEM 读回、转换与回写）** 三个阶段（可对照 [原版交互演示：Blackwell GEMM Data Pipeline ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/pipeline_arch.html)）。

### 串行执行 vs 多引擎异步重叠时序

若以朴素方式串行执行，每个阶段都必须等待上一阶段彻底结束，TMA 引擎、Tensor Core 与 Epilogue 单元轮流闲置：

```text
[朴素串行执行] — 硬件利用率极低
时间 → | Load(0) | Wait | MMA(0) | Wait | Epi(0) | Load(1) | Wait | MMA(1) | ...

[异步三阶段流水线] — 多硬件引擎同时饱和运转
TMA 引擎    : | Load(0) | Load(1) | Load(2) | Load(3) | Load(4) | ...
Tensor Core :           | MMA(0)  | MMA(1)  | MMA(2)  | MMA(3)  | ...
Epilogue WG :                     | Epi(0)  | Epi(1)  | Epi(2)  | ...
                        ^ 稳态重叠窗口：Load(k+1) ∥ MMA(k) ∥ Epi(k-1)
```

设三个阶段单步耗时分别为 $T_{\text{load}}$、$T_{\text{mma}}$ 与 $T_{\text{epi}}$，则在串行与稳态异步流水线下的每 Tile 周期对比为：

$$T_{\text{serial}} = T_{\text{load}} + T_{\text{mma}} + T_{\text{epi}} \qquad \Longrightarrow \qquad T_{\text{pipe}} \approx \max\!\bigl(T_{\text{load}},\; T_{\text{mma}},\; T_{\text{epi}}\bigr)$$

### 阶段间安全交接的硬件契约（mbarrier 与 Phase）

要让这三个异步阶段无竞态地并发执行，必须依赖后续第 8 章将深入剖析的**异步屏障与相位模型（mbarrier & Phase Model）**：
1. **Load → Compute 交接**：TMA 发起线程在发射拷贝前，向该流水线槽位对应的 `full_mbar[s]` 登记**预期到达字节数（Expected Bytes）**；TMA 硬件在数据写入 SMEM 完毕后自动递减字节计数并翻转相位，Tensor Core 线程等待 `full_mbar[s]` 就绪后即可发射 `tcgen05.mma`。
2. **Compute → Load 回收**：MMA 发射线程调用 `tcgen05.commit` 绑定 `empty_mbar[s]`；当 Tensor Core 读取完槽位 `s` 的 SMEM 操作数后，硬件自动触发 `empty_mbar[s]`，通知 TMA 线程该 SMEM 缓冲槽可安全复写第 $k + S$ 步的新数据。
3. **Compute → Epilogue 交接**：整个 $K$ 维归约完成并由 `tcgen05.commit` 信号通知 `tmem_full_mbar` 后，Epilogue Warpgroup 的 4 个 Warp 各自通过 `tcgen05.ld` 读出 32-lane 窗口至寄存器，执行 dtype 转换（如 FP32 → BF16/FP16）并经 SMEM 由 TMA Store 写回 GMEM，随后释放 TMEM 槽位供下一个输出 Tile 使用。

### 交互实验：Blackwell TMA + TMEM 多阶段流水线与片上 SRAM 预算

拖动下方滑块，实时测算不同 Tile 尺寸（$B_M \times B_N \times B_K$）、流水线级数（Stages）与 1-CTA / 2-CTA 模式下的单 SM SMEM 占用（上限 228 KB）、TMEM 占用（上限 256 KB）与 Tile 算术强度：

<div data-widget="blackwell-pipeline"></div>

## 深度推导与自测思考题

{% details 思考题 1：TMEM 容量预算与双缓冲累加器极限计算 %}

**问题**：在 Blackwell B200 上，单 SM 拥有 256 KB TMEM（128 lanes × 512 cols × 32-bit）。假设一个持久 GEMM Kernel 使用 FP32 累加器，采用 2-CTA 模式联合计算 $256 \times 256$ 输出 Tile（每个 CTA 负责 $128 \times 256$）。
1. 单个输出 Tile 占用每个 CTA 多少列、多少 KB 的 TMEM？
2. 该配置下最多可以在 TMEM 中同时维持多少个累加器缓冲槽（Accumulator Pipeline Stages）？
3. 如果将输出 Tile 保持为每 CTA 负责 $128 \times 256$ 且采用 FP16 累加器（而非 FP32），TMEM 占用会如何变化？

**解答**：
1. 每个 CTA 负责 $128 \times 256$ 个 FP32 元素，对应 TMEM 的 128 条 lane，每条 lane 需存放 256 个 32-bit 单元，即占用 **256 列**，容量为：
   $$128 \times 256 \times 4\text{ B} = 131{,}072\text{ B} = 128\text{ KB}$$
2. 由于单 SM 的 TMEM 总列数为 $512$ 列（256 KB），因此最多可同时容纳：
   $$\frac{512\text{ cols}}{256\text{ cols/stage}} = 2\text{ 个累加器缓冲槽（双缓冲）}$$
   这正是 SOTA Blackwell GEMM 能够实现 **Mainloop 与 Epilogue 完全重叠**的硬件物理基础：当 Epilogue 正在从列 `[0..255]` 读回并写回前一个输出 Tile 时，Tensor Core 可以直接向列 `[256..511]` 累加下一个输出 Tile，无需等待 Epilogue 完成！
3. 若累加器为 FP16（16 bit），同一 32-bit TMEM 单元格可打包存放 2 个 FP16 元素，因此 $128 \times 256$ Tile 仅需 $128$ 列（$64\text{ KB}$），理论上可支持多达 4 级累加器缓冲；但在绝大多数大模型训练与推理 GEMM 中，为保证长 $K$ 维归约精度，累加器通常保持 FP32。

{% enddetails %}

{% details 思考题 2：为什么单 SM 常驻多 CTA 时 SMEM 与 TMEM 都会成为占用率约束？ %}

**问题**：假设 B200 上单个 SM 拥有 228 KB SMEM 与 256 KB TMEM。若一个非持久（Non-persistent）GEMM Kernel 每个 CTA 需要 120 KB SMEM 与 128 KB TMEM，那么单个 SM 最多能同时常驻多少个 CTA？如果将每个 CTA 的 SMEM 压减到 110 KB，同时将 TMEM 保持在 128 KB，常驻 CTA 数会变为多少？

**解答**：
单个 SM 上能同时常驻的 CTA 数量必须**同时满足所有片上稀缺资源的上限约束**（SMEM、TMEM、寄存器文件与最大线程/Warp 数）：
$$N_{\text{CTA/SM}} = \min\!\left(\left\lfloor\frac{228\text{ KB}}{\text{SMEM}_{\text{CTA}}}\right\rfloor,\;\left\lfloor\frac{256\text{ KB}}{\text{TMEM}_{\text{CTA}}}\right\rfloor,\;\left\lfloor\frac{256\text{ KB}}{\text{RF}_{\text{CTA}}}\right\rfloor,\; N_{\text{thread\_limit}}\right)$$
- **情况 1（SMEM = 120 KB, TMEM = 128 KB）**：
  - SMEM 约束：$\lfloor 228 / 120 \rfloor = 1$
  - TMEM 约束：$\lfloor 256 / 128 \rfloor = 2$
  - 取最小值后，单 SM 最多常驻 **1 个 CTA**（受 SMEM 限制）。
- **情况 2（SMEM = 110 KB, TMEM = 128 KB）**：
  - SMEM 约束：$\lfloor 228 / 110 \rfloor = 2$
  - TMEM 约束：$\lfloor 256 / 128 \rfloor = 2$
  - 只要寄存器总量不超过 256 KB，单 SM 最多可常驻 **2 个 CTA**。

**工程启示**：在现代 Blackwell SOTA GEMM 中，通常会反其道而行之——采用 **1 CTA/SM 的持久调度（Persistent Kernel）**，把单 SM 的全部 228 KB SMEM 用于更深的多级 TMA 环形缓冲（如 4–6 stages），把全部 256 KB TMEM 用于双缓冲累加器，依靠 SM 内部的多引擎流水线重叠而非跨 CTA 上下文切换来隐藏延迟。

{% enddetails %}

{% details 思考题 3：多阶段 TMA 流水线级数 $S$ 的 SMEM 预算与延迟隐藏权衡 %}

**问题**：在 B200 上执行 2-CTA 协同 BF16 GEMM，Cluster 输出 Tile 为 $256 \times 256$，$B_K = 64$。忽略少量 `mbarrier` 与 Epilogue 暂存开销，每个 CTA 为一个流水线阶段（Stage）需要分配多少 KB 的 SMEM？若保留 32 KB SMEM 给 Epilogue TMA Store 暂存，主循环（Mainloop）最多可以开多少个流水线阶段？

**解答**：
1. 在 2-CTA 协同模式下，每个 CTA 只需暂存 $128 \times 64$ 的 $A$ Tile 与 $128 \times 64$ 的 $B$ Tile（BF16 为 2 字节/元素）：
   $$\text{SMEM}_{\text{per\_stage}} = (128 \times 64 + 128 \times 64) \times 2\text{ B} = 32{,}768\text{ B} = 32\text{ KB/stage}$$
2. 扣除 32 KB 的 Epilogue 暂存区与少量对齐/屏障元数据（约 1–2 KB），主循环可用 SMEM 约为 $228 - 32 - 2 = 194\text{ KB}$：
   $$S_{\max} = \left\lfloor \frac{194\text{ KB}}{32\text{ KB/stage}} \right\rfloor = 6\text{ stages}$$
3. **权衡分析**：流水线级数 $S$ 越大，允许在途（in-flight）的异步 TMA 请求越多，越能彻底覆盖数百周期的 HBM 访问延迟；但如果 $S$ 设得过大导致挤占 Epilogue SMEM 缓冲（迫使 Epilogue 改用非合并标量写回或缩小 TMA Store 分块），反而会拖慢整体吞吐。实际工程中通常在 $S \in [4, 6]$ 之间结合 Nsight Compute 停顿剖析选定最优点。

{% enddetails %}
