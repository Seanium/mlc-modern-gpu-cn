<div class="callout" markdown="1">

**本章概览（Overview）**

- GPU Kernel 的执行首先由其线程层级塑造：Thread、Warp、Warpgroup、CTA、Cluster 与 Grid 各自对应不同尺度的协作粒度。Blackwell 上的许多关键操作都拥有各自天然的作用域（Scope）：TMA 拷贝由单个线程发起，完整的 TMEM 累加器由四个 Warp 分别在独立的 32-lane 窗口上读回，而 2-CTA 协同 MMA 则横跨两个 CTA。
- 数据并不存放在单一位置。GMEM、SMEM、TMEM 与寄存器文件（Register File）在容量、延迟与访问作用域上各有权衡；Cluster 还引入了 DSMEM，使一个 CTA 能够直接访问同 Cluster 内另一 CTA 的共享内存。高性能 Kernel 的核心任务之一，就是在这几个存储空间之间高效地搬运数据。
- 计算与数据搬运由不同的硬件引擎承担。CUDA Core 负责地址计算、控制流与标量逻辑；Tensor Core 执行核心的矩阵计算；TMA 则以异步方式完成数据搬运。本章最后通过一条 GEMM 数据流水线，展示如何借助重叠执行（Overlap）让多个硬件引擎同时保持繁忙。

</div>

要编写高性能 GPU Kernel，我们首先需要理解线程如何组织、数据存放在何处，以及不同的硬件引擎如何协同工作。本章正围绕这三个问题展开：我们首先介绍 GPU 的线程层级，随后剖析用于存储和搬运数据的各级存储空间，最后引入负责计算与数据搬运的硬件引擎。文末的 GEMM 流水线将这些概念串联在一起，展示计算如何与数据搬运相互重叠。

我们从 Blackwell SM 架构出发。下图展示了本章涉及的主要硬件单元。

```text
+---------------------------------------------------------------+  +---------+
|                Streaming Multiprocessor (SM)                  |  |  SM ... |
|                                                               |  |   × N   |
|  +-----------------------+          +----------------------+  |  |         |
|  | Tensor Core (tcgen05) |          |      CUDA Core       |  |  |         |
|  |     第 5 代 MMA       |          |     FP/INT 单元      |  |  |         |
|  +-----------------------+          +----------------------+  |  |         |
|        ^            |                                         |  |         |
|  读 A/B|            |写累加器                                  |  |         |
|        |            v                                         |  |         |
|  +-----------------------+  +-----------------------+  +----+ |  |         |
|  |  Shared Memory (SMEM) |  | Tensor Memory (TMEM)  |  | RF | |  |         |
|  |     228 KB / SM       |  |  128 lanes × 512 cols |->|    | |  |         |
|  +-----------------------+  +-----------------------+  +----+ |  |         |
|        ^            |         (tcgen05.ld 读回寄存器)         |  |         |
|        | Load       | Store                                   |  |         |
|        |            v                                         |  |         |
|  +-----------------------+                                    |  |         |
|  |      TMA Engine       |  <-- cp.async.bulk.tensor          |  |         |
|  |     硬件数据搬运引擎    |                                    |  |         |
|  +-----------------------+                                    |  |         |
+----------|----------|-----------------------------------------+  +---------+
           ^          v
+----------------------------------------------------------------------------+
|                        Global Memory (GMEM / HBM)                          |
+----------------------------------------------------------------------------+
```

*Blackwell SM 核心硬件架构与数据通路示意（加载通路：GMEM → TMA → SMEM → Tensor Core → TMEM → Register File；回写通路：Register File → SMEM → TMA → GMEM）。可在 [原版在线交互演示：Blackwell SM Architecture ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/sm_architecture.html) 中点击各组件检查 Blackwell SM 内部的 Warp、Warpgroup、共享内存、Tensor Memory、Tensor Core 与 TMA 引擎。*

## 执行层级

GPU 并不会将成千上万个线程当作一个扁平的集合来管理，而是将它们组织为若干层级，每一层级都对应不同的协作粒度。下图展示了 Blackwell 上的线程层级结构。

```text
Grid（网格：整个 Kernel 启动的全部 Cluster / CTA）
 └── Cluster（簇：跨多个 SM 协作的一组 CTA，支持 DSMEM 与跨 CTA 同步）
      └── CTA / Thread Block（协作线程数组：硬件调度的基本单位，驻留单个 SM）
           └── Warpgroup（线程束组：4 个连续 Warp = 128 个线程）
                └── Warp（线程束：32 个以 SIMT 方式同步发射指令的线程）
                     └── Thread（线程：标量执行单元，拥有独立 PC、寄存器与 lane ID）
```

*Blackwell 线程执行层级示意。可在 [原版在线交互演示：Blackwell Thread Hierarchy ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/thread_hierarchy.html) 中逐级点击浏览 Thread、Warp、Warpgroup、CTA、Cluster 与 Grid 各层级。*

- **Thread（线程）**：标量执行单元。每个线程都拥有自己的程序计数器（PC）和私有寄存器，并通过其所属 Warp 内的 lane ID 加以标识。
- **Warp（线程束）**：以 SIMT（*Single Instruction, Multiple Threads*，单指令多线程）方式执行的 32 个线程。一个 Warp 中的各个 lane 共同发射同一条指令，但每个 lane 各自维护独立的寄存器并可单独被掩码屏蔽（masked off），正是这一机制让同一 Warp 内的不同 lane 能够走入不同的控制流分支。
- **Warpgroup（线程束组）**：4 个连续的 Warp，即 128 个线程。Hopper 引入 Warpgroup 作为发射线程束组级 MMA（`wgmma`）的单位。在 Blackwell 上，它的 4 个 Warp 还可以刚好覆盖 Tensor Memory 的四个 32-lane 窗口。
- **CTA**（*Cooperative Thread Array*，协作线程数组，CUDA 中也称为 Thread Block / 线程块）：硬件调度的基本单位。一个 CTA 运行在单个 SM 上，并在该 SM 内拥有一份私有的共享内存分配。多个 CTA 可以同时驻留在同一个 SM 上，此时它们将共同划分该 SM 的共享内存容量。
- **Cluster（簇）**：一组相互协作的 CTA，它们可以分布在不同的 SM 上。同一 Cluster 内的 CTA 之间可以相互同步，并能够直接读写彼此的共享内存——这一能力被称为**分布式共享内存（Distributed Shared Memory, DSMEM）**。

Blackwell 上的关键操作并非全部由同一组线程发射。单个线程即可发起一次 TMA 拷贝，随后由硬件引擎执行搬运；每个 Warp 为自己对应的 32-lane 窗口发射 Warp 级的 TMEM 加载；一个指定线程提交（commit）一次 `tcgen05` MMA；而 2-CTA 协同 MMA 则横跨两个 CTA。

我们将参与某项操作的线程集合称为该操作的**作用域（Scope）**。分析一个 Kernel 时，必须将操作的作用域与其数据布局（Data Layout）及派发机制（Dispatch Mechanism）结合起来综合考量。

## 存储空间

线程层级告诉我们计算是如何组织的，接下来我们需要明确数据存放在哪里。GPU 提供了多个存储空间，它们在容量、延迟和访问作用域上各有权衡。一个高效的 Kernel 必须在这些存储空间之间高效地搬运数据。

| 存储空间 | 所有权（Ownership） | 角色（Role） | 备注（Notes） |
| :--- | :--- | :--- | :--- |
| **全局内存（Global, GMEM）** | 设备级（Device-wide） | 持久化张量存储 | 大容量 HBM，由全部 SM 共享 |
| **共享内存（Shared, SMEM）** | 单 CTA 私有（单个 SM 内） | Tile 暂存（Staging） | 低延迟片上暂存器；B200 上每 SM 最高 228 KB |
| **张量内存（Tensor Memory, TMEM）** | 单 CTA 私有 | MMA 累加器存储 | Blackwell 新增；供 `tcgen05` 使用 |
| **寄存器文件（Register File, RF）** | 单线程私有 | 标量与每线程 Tile 片段 | 访问极快；存放 Epilogue 与临时变量 |

**张量内存（Tensor Memory, TMEM）** 是 Blackwell 引入的一种片上存储空间。在早期架构中，MMA 累加器通常存放在寄存器中。随着 MMA Tile 尺寸不断增大，这些累加器消耗了寄存器文件的很大一部分容量。Blackwell 的 `tcgen05` 改为将累加器直接写入 TMEM，从而显著降低了寄存器压力。

TMEM 可以被视为供 CTA 使用的二维片上暂存区（Scratchpad）。它包含 128 行（对应 128 条 TMEM lane）以及最多 512 列，每列宽 32 bit。在逻辑上，这块空间归属于 CTA；在物理上，它位于 SM 片上。

程序必须显式管理 TMEM。Kernel 需要主动对其进行分配（allocate）与释放（free），并且 Epilogue 阶段必须显式将 MMA 累加器从 TMEM 读回寄存器。为了读取完整的 128-lane 累加器，一个 Warpgroup 中的四个 Warp 各自加载属于自己的 32-lane TMEM 窗口。

### 跨 Cluster 的分布式共享内存

一个 Cluster 可以包含运行在不同 SM 上的多个 CTA。每个 CTA 依然拥有自己的共享内存，但**分布式共享内存（Distributed Shared Memory, DSMEM）** 允许同一 Cluster 内的其他 CTA 直接访问这份数据。

这一能力避免了经由 GMEM 的不必要往返。一个 CTA 可以直接访问另一个 CTA 的 SMEM，而无需数据所有者先将数据写回 GMEM 再由对端 CTA 重新加载。当异步操作搬运这类数据时，硬件会在传输完成后更新一个完成屏障（Completion Barrier）；消费者在使用结果之前等待该屏障即可。

下图展示了 2-CTA Cluster 中的 DSMEM 访问路径。每个 CTA 都保留自己的 SMEM，但同时能够读取另一 CTA 的 SMEM。

```text
+========================= CLUSTER (2 CTAs 跨 SM · DSMEM) =========================+
|                                                                                  |
|  +------------------------------+              +------------------------------+  |
|  |         CTA 0 · SM-0         |              |         CTA 1 · SM-1         |  |
|  |                              |              |                              |  |
|  |  Asmem (own): A 行 0..127    |              |  Asmem (own): A 行 128..255  |  |
|  |                              |  跨 CTA 读取  |                              |  |
|  |  Bsmem:       B 行 0..127   <===============>  Bsmem:       B 行 128..255  |  |
|  |                              |    (DSMEM)   |                              |  |
|  |  输出分片:    C 行 0..127    |              |  输出分片:    C 行 128..255  |  |
|  +------------------------------+              +------------------------------+  |
|                                                                                  |
|           Cluster 协同输出：256 × 256 Tile（单 CTA 独立输出 128 × 128 的两倍）      |
+==================================================================================+
```

*2-CTA Cluster 通过 DSMEM 共享分布式共享内存示意。可在 [原版在线交互演示：A 2-CTA Cluster ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/cta_cluster.html) 中点击各组件查看两个 CTA 如何通过 DSMEM 访问彼此的共享内存。*

在上面展示的 2-CTA GEMM 中，每个 CTA 各自存放属于自己的 A 和 B 分片，并通过 DSMEM 读取对端 CTA 的 B 分片。这里的“共享”并不会将两份 SMEM 分配合并成一份，而仅仅意味着同一 Cluster 内的 CTA 能够跨 SM 直接访问彼此的数据。

这两个 CTA 可以组成一个 CTA 对（CTA pair），在 `cta_group::2` 模式下执行协同 MMA，从而生成更大尺寸的输出 Tile。

## 计算单元：CUDA Core 与 Tensor Core

线程层级决定了计算的组织方式，存储空间决定了数据的存放位置，而算术运算本身则由 SM 内部的计算单元执行。一个 SM 内部主要包含两类计算单元：CUDA Core 和 Tensor Core。

- **CUDA Core** 是通用的 SIMT ALU（算术逻辑单元）。它们执行标量与向量指令，负责索引算术、逐元素数学运算（elementwise math）、归约（reduction）以及控制流。
- **Tensor Core** 是专用固定功能单元，以 *Tile* 为粒度执行稠密矩阵乘累加运算，单条指令即可完成 $D = AB + C$。

Tensor Core 提供的算术吞吐量远高于 CUDA Core，按 FLOP/s 衡量往往高出一个数量级甚至更多。GEMM、卷积与注意力机制（Attention）等稠密线性代数负载，只有充分利用 Tensor Core 才能逼近硬件峰值性能。与此同时，高性能 Kernel 还必须及时准备好输入数据，避免 Tensor Core 因等待数据或依赖关系而空闲。

不同代际的 GPU 不仅改变了 Tensor Core 的吞吐量，还改变了编程接口和累加器的存放位置。Hopper 引入了异步线程束组 MMA（`wgmma.mma_async`）；Blackwell 的第五代 Tensor Core（`tcgen05`）则将累加器存放在 Tensor Memory 而非寄存器中。后续章节将详细探讨这些演进差异。

Cluster 支持两种对 GEMM 至关重要的协作模式。**2-CTA 协同 MMA** 允许两个 CTA 各自提供部分 SMEM 操作数，共同完成更大尺寸的 Tensor Core MMA Tile；**TMA 组播（TMA Multicast）** 允许一次 GMEM 加载将同一个 Tile 投递给多个 CTA，避免每个 CTA 各自重复读取相同数据而产生冗余的全局内存流量。这两种机制都建立在前文介绍的 Cluster 与 DSMEM 基础之上。

## GEMM 数据流水线

前几节分别介绍了线程层级、存储空间、数据搬运机制与计算单元。现在我们通过一条 GEMM 流水线将它们串联起来，观察这些硬件结构如何协同运转。下图展示了三阶段 GEMM Tile 流水线中涉及的主要硬件单元。

```text
Stage 1: Load（加载）         Stage 2: Compute（计算）          Stage 3: Epilogue（尾声回写）
+---------------------+      +-------------------------+      +-----------------------------+
| GMEM                |      | SMEM (A, B Tiles)       |      | TMEM (FP32 累加器)          |
|   | cp.async.bulk   |      |   | tcgen05.mma         |      |   | tcgen05.ld (4 warps)    |
|   v .tensor (TMA)   | ---> |   v (单线程异步发射)     | ---> |   v                         |
| SMEM                |      | TMEM (累加器 Tile)       |      | RF (类型转换 / 逐元素融合)   |
|   [mbarrier 期望字节]|      |   [mbarrier 完成信号]    |      |   | STSM/STS → SMEM         |
+---------------------+      +-------------------------+      |   v cp.async.bulk.tensor    |
                                                              | GMEM (TMA Store 写回)       |
                                                              +-----------------------------+
```

*Blackwell 三阶段 GEMM 数据流水线示意。可在 [原版在线交互演示：Blackwell GEMM Data Pipeline ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/pipeline_arch.html) 中点击各个阶段查看从加载、MMA 到 Epilogue 的完整数据路径。*

单个 GEMM Tile 通常流经以下三个阶段：

1. **Load（加载）**：TMA 拷贝将 A 或 B 操作数 Tile 从 GMEM 搬运至 SMEM。单个线程发起拷贝并记录预期到达的字节数（expected bytes）。随着数据抵达 SMEM，TMA 引擎自动更新到达进度计数；只有当所有预期字节全部到达后，完成屏障（completion barrier）才进入完成状态。
2. **Compute（计算）**：`tcgen05` MMA 从 SMEM 读取操作数 Tile，并将乘积累加到 TMEM Tile 中。由一个指定线程提交该 MMA；当计算完成时，硬件向对应的屏障发出完成信号。
3. **Epilogue（尾声）**：一个 Warpgroup 将 TMEM 累加器读回寄存器，将结果转换为目标输出数据类型（dtype），再写回 GMEM。这一步通常会经由 SMEM 进行暂存，并可使用 TMA Store 完成最终回写。

这三个阶段之间存在数据依赖，但并不需要完全串行执行。朴素的 Kernel 会依次执行“加载 → 等待 → 计算 → 等待 → 存储”，导致各个硬件引擎轮流陷入空闲。

高性能 Kernel 会将这些阶段组织成**流水线（Pipeline）**。当 Tensor Core 正在计算第 `k` 个 Tile 时，TMA 引擎可以同步搬运第 `k+1` 个 Tile，而 Epilogue 则可以同时处理第 `k-1` 个 Tile 的输出。屏障与相位模型（Barrier & Phase Model）负责协调这些异步阶段之间的安全交接。本书后续的 GEMM 优化都将构建在这一机制之上。
