<div class="callout" markdown="1">

**精学导航：从三代 Tensor Core 演进到 Blackwell `tcgen05.mma`**

- **发射模型跃迁**：从 Ampere 32 线程同步（`mma.sync`）$\to$ Hopper 128 线程协同异步（`wgmma.mma_async`）$\to$ Blackwell **单线程异步 UMMA（`tcgen05.mma`）**，彻底解耦指令发射与数据并行计算。
- **累加器空间解耦**：Blackwell 引入独立的片上 **TMEM（Tensor Memory，`sm_100a` 每 CTA $128\text{ Lane} \times 512\text{ Col} \times 32\text{-bit} = 256\text{ KB}$）**，解除长生命周期 FP32 累加器对通用寄存器文件（RF）的压迫；Epilogue 阶段再以 `tcgen05.ld` + `tcgen05.wait::ld` 读回寄存器。
- **跨 CTA 协同计算**：`cta_group::1` 仅作用于当前 CTA，而 `cta_group::2` 让同一个 Cluster 内一对相邻 CTA（even/odd CTA pair）共享 SMEM 操作数并联合更新双份 TMEM，在大幅提升算术强度的同时削减 50% 的 B 矩阵访存与存储压力。
- **块缩放原生通路**：针对 MXFP8 / NVFP4 块缩放 MMA，缩放因子 `SFA`/`SFB` 经 `SMEM -> tcgen05.cp -> TMEM` 进入片上存储，并在**跨 CTA 级**（SFA 沿 $M$ 切分、SFB 组播复制）与**CTA 内级**（`warpx4` 复制至全部 4 个 32-lane 分区）完成两级排布。

</div>

在第 4 章追踪了三代 GPU 的操作数布局、第 5 章剖析了 TMA 如何将全局内存中的 $A$、$B$ 分块零寄存器搬入 SMEM 之后，本章聚焦整个 GEMM 主循环的算力核心——**Blackwell 第五代 Tensor Core 指令 `tcgen05.mma`**。我们将从跨代微架构对比出发，完整拆解单线程异步发射机制、描述符与内存定序协议、2-CTA 协同计算原理、四种 TMEM 累加器映射推导以及块缩放 MMA 的两级缩放因子通路。

---

## 1. 三代 Tensor Core 架构演进：MMA vs WGMMA vs Blackwell UMMA（`tcgen05`）

要理解 Blackwell 为什么要同时引入**单线程发射（Single-Thread Issue）**、**专用片上存储（TMEM）**与**2-CTA 协同（`cta_group::2`）**三项变革，必须先看清 Ampere 与 Hopper 在扩大矩阵分块（Tile）时遭遇的硬件瓶颈。

| 架构维度 | Ampere (`sm_80`) `mma.sync` | Hopper (`sm_90a`) `wgmma.mma_async` | Blackwell (`sm_100a`) `tcgen05.mma` (UMMA) |
| --- | --- | --- | --- |
| **指令发射粒度** | 1 个 Warp（32 线程同步协同） | 1 个 Warpgroup（128 线程协同异步） | **单线程（1 Elected Thread）异步发射** |
| **执行同步性** | 同步阻塞（指令完成后返回） | 异步发射（需 `commit_group` / `wait_group`） | 异步发射（通过 `tcgen05.commit` 绑定 `mbarrier`） |
| **操作数 $A / B$ 来源** | $A$: RF，$B$: RF（需经 `ldmatrix` 搬入） | $A$: RF 或 SMEM，$B$: SMEM（矩阵描述符） | $A$: SMEM 或 TMEM，$B$: SMEM（矩阵描述符） |
| **累加器 $C / D$ 驻留** | 寄存器文件（RF Fragments） | 寄存器文件（RF Fragments） | **独立片上 TMEM（256 KB / SM）** |
| **跨 CTA 硬件协同** | 不支持 | 不支持（仅支持 TMA Multicast） | **原生支持 `cta_group::2`（Even/Odd CTA Pair）** |
| **典型单指令最大规模** | $16 \times 8 \times 16$（FP16） | $64 \times 256 \times 16$（FP16） | $256 \times 256 \times 16$（2-CTA FP16/BF16） |
| **块缩放低精度支持** | 软件模拟反量化 | FP8 逐张量/逐块软件缩放 | **硬件原生块缩放 MXFP8 / NVFP4（SFA/SFB 驻留 TMEM）** |

### 定量推导：为何 Hopper 的寄存器累加器会撞上硬件天花板？

假设我们要在主循环中维持一个 $128 \times 256$ 的 FP32 累加器分块以获得高算术强度：

$$\text{Accumulator Size} = 128 \times 256 \times 4\text{ B} = 131{,}072\text{ B} = 128\text{ KB}$$

- **在 Hopper (`wgmma`) 上**：累加器必须由 1 个 Warpgroup（128 个线程）的通用寄存器共同承载。仅累加器本身平均每个线程就需要：

$$\frac{128\text{ KB}}{128\text{ threads} \times 4\text{ B/reg}} = 256\text{ registers/thread}$$

这已经直接越过了 CUDA 架构 **255 寄存器/线程** 的硬上限！即使降到 $64 \times 256$，单累加器也要吃掉 128 个寄存器/线程，导致 Epilogue 缓冲、循环控制变量和 Warp 专业化（Warp Specialization）空间极度紧张，甚至引发致命的寄存器溢出（Local Memory Spill）。
- **在 Blackwell (`tcgen05.mma` + TMEM) 上**：每个 SM 拥有与通用寄存器文件（256 KB）物理分离的 **256 KB 专用 TMEM**（$128\text{ Lane} \times 512\text{ Col} \times 4\text{ B}$）。上述 $128 \times 256$ FP32 累加器只占 TMEM 的一半（256 列），还能轻松实现**双缓冲累加（Double-Buffered Accumulator）**，而主循环中发射 MMA 的线程几乎不消耗寄存器（仅需少量寄存器保存描述符、TMEM 基址和循环计数），彻底释放了 RF 预算。

### 单线程 UMMA 发射与异步解耦微架构

在 `mma.sync` 和 `wgmma.mma_async` 时代，一个 Warp 的 32 个线程或一个 Warpgroup 的 128 个线程必须步调一致地同时执行 MMA 指令，导致整个 Warp/Warpgroup 被死死绑定在 Tensor Core 发射通路上。

Blackwell 的 `tcgen05.mma` 采用 **UMMA（Unified / Single-Thread MMA）** 语义：整个 CTA（甚至整个 2-CTA Pair）只需选举出 **1 个线程（Elected Thread）** 向 Tensor Core 发射队列写入指令；硬件接收到该指令后，自动启动整个分块级的异步矩阵乘累加。

```text
  [Producer Warp (1 thread)]     [MMA Warp (1 elected thread)]      [Epilogue Warps (4 warps)]
             |                                |                                  |
    tma.cp_async_bulk                tcgen05.mma (async)                         |
   (GMEM -> SMEM A, B)               tcgen05.mma (async)                         |
             |                       tcgen05.commit(mbar)  ----\                 |
             v                                |                 \                |
   [mbarrier: SMEM ready] -----> (wait SMEM)  v                  v               |
                                 [Hardware 5th-Gen Tensor Core]  [mbarrier: TMEM ready]
                                  Reads SMEM A, B (or 2-CTA)                     |
                                  Updates TMEM C/D in background                 v
                                                                      mbarrier.try_wait
                                                                 tcgen05.fence::after_thread_sync
                                                                      tcgen05.ld (TMEM -> RF)
                                                                      tcgen05.wait::ld
                                                                      convert & store -> GMEM
```

这种单线程发射机制带来了三大架构红利：
1. **指令带宽与发射槽释放**：其余线程无需重复译码与发射相同的 MMA 指令副本；
2. **极致的 Warp 专业化**：整个 CTA 仅需拿出极少数线程（甚至 1 个专门的 MMA Warp 里的 1 个线程）驱动全部算力，其余 Warp 可专注于 TMA 预取或 Epilogue 后处理，并通过 `setmaxnreg` 将空闲寄存器动态让渡给 Epilogue Warp；
3. **天然契合 2-CTA 跨 SM 协同**：由于指令本身不再绑定“当前 Warp 的线程寄存器”，硬件可以无缝让一个 CTA 中的单个线程统管两个 CTA 的 SMEM 与 TMEM 资源。

---

## 2. 交互演示解剖：沿 K 维步进的 TMEM 累加过程

结合原版教材提供的交互式演示，我们可以直观观察单个 `tcgen05.mma` 沿 K 维步进时的数据切片与 TMEM 累加语义：

<div style="overflow-x:auto;">
<iframe src="https://mlc.ai/modern-gpu-programming-for-mlsys/demo/tcgen05_intro.html?v=block-units-20260715" title="tcgen05 与 Tensor Memory 交互演示" loading="lazy" style="width:100%; min-width:1100px; height:640px; border:1px solid var(--border, #d0d0d0); border-radius:6px;"></iframe>
</div>

*保持默认的 `M=128` 与 `N=16`，沿 K 维逐步点击 **K iteration**，观察部分积如何在 TMEM 中持续累加；也可切换 A/B 转置或调整 N，观察底部描述符与 PTX 指令字段的变化。（若需独立全屏查看，可打开[原版交互演示 ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/tcgen05_intro.html?v=block-units-20260715)。）*

在默认视图中，每个最小网格单元代表一个 `16 × 16` 的元素子块：
- 输出分块 $C$ 逻辑形状为 `128 × 16`，因此呈现为 `8 × 1` 个网格单元；
- 每次 **K iteration**，Tensor Core 从 SMEM 读取一个 `128 × 16` 的 $A$ 切片（`8 × 1` 个块）和一个 `16 × 16` 的 $B$ 切片（单个块），计算出 `128 × 16` 的部分积。

**首轮覆盖与后续累加的硬件意义**：

- **第 1 次 K 迭代（`accum=0` / `enable-input-d = false`）**：硬件**跳过** TMEM 读路径，直接覆盖写入当前乘积：

```text
C[0:128, 0:16] =
    A[0:128, k:k+16] × B[k:k+16, 0:16]
```

<div class="callout" markdown="1">

**工程细节：为何首轮必须用 `accum=0` 而非先对 TMEM 清零？**
1. **避免未初始化数值污染**：刚分配的 TMEM 可能残留上一轮 Kernel 或前一个 Tile 的旧数据甚至 `NaN`/`Inf`（`0 + NaN = NaN`）。
2. **零额外清零开销**：用 `accum=0` 替代显式 `tcgen05.st` 清零，既省去了 TMEM 写指令，也省去了第一轮 MMA 对 TMEM 的读端口消耗。

</div>

- **后续 K 迭代（`accum=1` / `enable-input-d = true`）**：读取 TMEM 中已有的累加值并加上新的部分积：

```text
C[0:128, 0:16] +=
    A[0:128, k:k+16] × B[k:k+16, 0:16]
```

所有 K 迭代始终原地更新同一块 `128 × 16` 的 TMEM 区域，直到最后一个 K 分块完成，该区域才持有完整的输出分块 $C$。

---

## 3. `tcgen05.mma` 指令语法、描述符体系与异步定序协议

当 $A$、$B$ 均位于 SMEM 且未启用块缩放时，`tcgen05.mma` 的标准 PTX 语法如下：

```text
tcgen05.mma.cta_group.kind
    [d-tmem], a-desc, b-desc, idesc,
    {disable-output-lane}, enable-input-d {, scale-input-d};
```

### 操作数与修饰符深度解析

| 字段 | 作用与底层编码含义 |
| --- | --- |
| `cta_group` | 取值 `cta_group::1` 或 `cta_group::2`，决定使用当前 CTA 还是整个 CTA pair 的 SMEM/TMEM 资源；**不改变单线程发射语义** |
| `kind` | 选择 $A$ 和 $B$ 的数据类型族（如 `.kind::f16` 表示 16-bit 浮点族，涵盖了 `f16` 与 `bf16`；此外还有 `.kind::f8f6f4`、`.kind::tf32`、`.kind::i8` 等） |
| `d-tmem` | 32-bit TMEM 起始地址，编码了目标累加器在 TMEM 中的起始 Lane（高 16 位）与起始 Col（低 16 位） |
| `a-desc`, `b-desc` | 64-bit SMEM 矩阵描述符（Matrix Descriptor），编码了 SMEM 基址（16B 对齐）、Leading/Stride Dimension Byte Offset 与 Swizzle 模式（128B / 64B / 32B / None） |
| `idesc` | 32-bit 指令描述符（Instruction Descriptor），编码逻辑形状 $M, N, K$、$A/B$ 具体精度（`f16` 还是 `bf16`）、$C/D$ 累加精度（`f16` 还是 `f32`）、操作数主序（K-major / MN-major）及转置标志 |
| `disable-output-lane` | 位掩码，用于屏蔽不需要更新的 TMEM lane；默认示例启用全部 lane |
| `enable-input-d` | 布尔谓词，对应交互图中的 `accum`：`false` 执行 $D = A \times B$，`true` 执行 $D = A \times B + D$ |
| `scale-input-d` | 可选参数，用于在累加前对既有 $D$ 做缩放；本章示例未使用 |

注意 `.kind` 与 `idesc` 的**两级分工**：例如交互图默认采用 `cta_group::1.kind::f16`，而后续高性能 Kernel 常搭配 `.kind::f16` 并在 `idesc` 中指定 `f32` 累加器。也就是说，`.kind::f16` 仅锁定硬件算术单元进入 16-bit 浮点输入族，而 $A/B$ 具体是 `f16` 还是 `bf16`、$C/D$ 具体是 `f16` 还是 `f32`，完全由 `idesc` 比特位控制。

### 跨存储空间的双布局耦合

对于 $A, B \in \text{SMEM}$ 路径，必须同时保证两套不同存储空间的布局严丝合缝：
1. **SMEM 布局**（由 TMA 写入、`a-desc`/`b-desc` 描述）：决定 Tensor Core 如何按第 3 章的命名轴与 XOR Swizzle 规则无冲突读取 $A$ 和 $B$。
2. **TMEM 布局**（由硬件依指令形状、数据类型、主序与 `cta_group` 决定）：决定累加器 $C/D$ 每个坐标 $(m, n)$ 写入哪个 CTA 的哪一条 `TLane` 与哪一列 `TCol`。

### 完整异步提交、同步与内存定序协议

发射 `tcgen05.mma` 仅是将任务推入硬件异步队列，不代表 TMEM 已经更新完毕。生产者线程（Elected Thread）与消费者 Warp（Epilogue）之间必须严格遵循以下**四步定序协议**：

1. **批量发射与提交追踪**：同一个发射线程连续发射一条或多条 `tcgen05.mma`，然后执行：

```text
tcgen05.commit
```

令指定的 `mbarrier` 追踪该线程此前发射的所有异步 `tcgen05` 操作。当硬件真正将所有部分积落盘到 TMEM 后，由硬件自动向该 `mbarrier` 发送到达（arrive）完成信号。

2. **消费者等待屏障**：其他 Warp 在 MMA 在途执行期间并行处理数据搬运或上一轮 Epilogue；当需要读取当前累加器时，先在 `mbarrier` 上等待（`mbarrier.try_wait`）。

3. **建立异步代理间的可见性栅栏**：等待 `mbarrier` 返回后，消费者**必须**执行：

```text
tcgen05.fence::after_thread_sync
```

为什么等完 `mbarrier` 还不算完？在 Blackwell 的异步代理（Async Proxy）内存模型中，`mbarrier` 完成的是**线程级同步通知**，而 `tcgen05.mma` 与 `tcgen05.ld` 属于异步张量引擎操作；`tcgen05.fence::after_thread_sync` 显式建立了“屏障同步完成 $\to$ 后续 TMEM 访问”的 happens-before 定序，防止硬件指令重排导致 `tcgen05.ld` 提前读到尚未稳定写入的旧 TMEM 数据。

4. **异步加载 TMEM 与等待落入寄存器**：消费者调用 `tcgen05.ld` 将 TMEM 中的累加器异步搬回通用寄存器，随后在使用这些目标寄存器执行类型转换、逐元素操作或写回 GMEM 之前，必须执行 `tcgen05.wait::ld` 确认加载完成。

---

## 4. TMEM 中的累加器物理结构

在 `sm_100a` 架构上，每个 CTA 独占一块二维的片上 TMEM：
- **行维（Lane 轴）**：固定 **128 条 Lane**（`TLane` $\in [0, 127]$），与 4 个 Warp（每个 Warp 32 线程）的硬件数据通路天然对齐（`warp-rank % 4` 对应 4 个 32-lane 分区）。
- **列维（Col 轴）**：固定 **512 列**（`TCol` $\in [0, 511]$），每个 `(TLane, TCol)` 单元宽 **32-bit**（恰好容纳 1 个 `f32` 或 2 个打包的 `f16`/`bf16`）。
- **总容量**：$128 \times 512 \times 4\text{ B} = 256\text{ KB / CTA}$。

在 Ampere 和 Hopper 中，累加器以分散的寄存器片段（Register Fragments）形态驻留于各线程 RF；而在 Blackwell 中，累加器全程驻留在 TMEM 中反复被 `tcgen05.mma` 原地更新，直到主循环结束才由 Epilogue 通过 `tcgen05.ld` 批量读入寄存器。代价是 Kernel 必须显式管理 TMEM 的动态分配与坐标布局（第 7 章《TMEM》将深入展开分配与 `tcgen05.ld/st` 寻址细节）。

---

## 5. `cta_group` 协同作用域与 2-CTA 协同 MMA 机制

### 5.1 单 CTA（`cta_group::1`）vs 双 CTA Pair（`cta_group::2`）底层机理

- **`cta_group::1`**：仅使用当前 CTA 自身的 SMEM 与 TMEM。常见稠密 A 路径从本 CTA 的 SMEM 读取 $A$ 和 $B$（部分变体亦可从 TMEM 读取 $A$），并只更新本 CTA 的 TMEM。
- **`cta_group::2`**：联合使用同一个 Cluster 中构成 **CTA Pair** 的两个 CTA 的 SMEM 与 TMEM。
  - **硬件配对规则**：两个 CTA 的 `%cluster_ctarank` **仅最低有效位（LSB）不同**，即 $\text{rank}_{\text{even}} = 2k$ 与 $\text{rank}_{\text{odd}} = 2k + 1$，分别称为**偶数 CTA（even CTA）**与**奇数 CTA（odd CTA）**。
  - **单线程跨 Pair 发射契约**：整个 CTA pair 中**只需 1 个线程**发射 `tcgen05.mma`（可位于 pair 中任意一个 CTA，前提是对端 peer CTA 保持活跃且已完成各自 SMEM 数据的准备）。工程实践中通常固定选举**偶数 CTA 中的 1 个线程**统一发射 MMA，并用 `tcgen05.commit` 通知同步屏障。

### 定量推导：为何 `cta_group::2` 能将 B 矩阵搬运量减半并放大流水线深度？

考虑计算一个 $M \times N \times K = 256 \times 256 \times K$ 的巨型分块（FP16/BF16，每元素 2 B）：

1. **方案 A（2 个独立 1-CTA，各自计算 $128 \times 256$）**：
   - 每个 CTA 必须独立在本地 SMEM 存放 $A_{\text{half}}(128 \times K)$ 与 **完整的** $B(K \times 256)$；
   - 单级流水线每 CTA 消耗 SMEM：$(128 + 256) \times K \times 2\text{ B} = 768K\text{ B}$；
   - 两 CTA 合计从 GMEM/L2 加载字节数：$2 \times 768K = 1536K\text{ B}$。
2. **方案 B（1 个 2-CTA Pair，协同计算 $256 \times 256$）**：
   - Even CTA 本地 SMEM 仅存放 $A[0:128, :]$ 与 **左半部** $B[:, 0:128]$；
   - Odd CTA 本地 SMEM 仅存放 $A[128:256, :]$ 与 **右半部** $B[:, 128:256]$；
   - 硬件 `tcgen05.mma.cta_group::2` 经由 Cluster 互联自动汇聚两份 SMEM 中的 $B$，完成全部 $256 \times 256$ 乘加并分别写回各自 TMEM！
   - 单级流水线每 CTA 仅消耗 SMEM：$(128 + 128) \times K \times 2\text{ B} = 512K\text{ B}$（**节省 33.3% 总 SMEM，其中 B 的存储与加载量直接砍半 50%！**）；
   - 两 CTA 合计仅需加载 $1024K\text{ B}$，Tile 级 GMEM 算术强度由 $\frac{2 \cdot 128 \cdot 256 \cdot K}{768K} \approx 85.3\text{ FLOP/B}$ 跃升至 $\frac{2 \cdot 256 \cdot 256 \cdot K}{1024K} = \mathbf{128.0\text{ FLOP/B}}$（**提升 1.5 倍**），同时释放出的 SMEM 空间可容纳更多 TMA 异步流水线 Stage，进一步掩盖全局内存延迟。

你可以直接在下方交互计算器中调节 Tile 尺寸、流水线 Stages 与 1-CTA / 2-CTA 模式，实时验证单 SM 的 228 KB SMEM 与 256 KB TMEM 预算边界：

<div data-widget="blackwell-pipeline"></div>

---

## 6. 四种 TMEM 累加器映射布局全推导

`tcgen05.mma` 将逻辑累加器坐标 $(m, n)$ 映射到哪个 CTA、哪条 `TLane` 与哪一列 `TCol`，严格由**四个要素**共同决定：
1. `cta_group`（`::1` 或 `::2`）；
2. 指令的 $M$ 尺寸；
3. $A$ 是稠密（dense）还是结构化稀疏（structured sparse）；
4. 指令是普通 `tcgen05.mma` 还是权重驻留形式 `tcgen05.mma.ws`。

对于本章讨论的 `f16`/`bf16` 路径，$N$ 由 `idesc` 指定且受步长约束：
- `cta_group::1`：$N \in \{8, 16, 24, \dots, 256\}$（步长 8）；
- `cta_group::2`：$N \in \{16, 32, 48, \dots, 256\}$（步长 16）。

下面四幅架构图遵循统一图例：**紫色**表示 SMEM 操作数，**橙色**表示 TMEM 累加器，**绿色**表示 Tensor Core MMA 路径。

### 6.1 `cta_group::1`，`M = 128`（直接 1:1 映射）

这是最直观的映射：单 CTA 计算 128 行输出分块，而单 CTA 的 TMEM 恰好拥有 128 条 Lane。因此：

$$\text{TLane} = m \in [0, 127], \qquad \text{TCol} = n \in [0, N-1]$$

结果完整占据该 CTA TMEM 的全部 128 条 Lane 与 $N$ 列；该 CTA 从自身 SMEM 读取 $A$、$B$，并将整个 $128 \times N$ 累加器存放在自身 TMEM 中。

![`cta_group::1`，`M=128`：逻辑行 m 直接映射到 TMEM 的 Lane m](/assets/images/mma_cg1_m128.svg)

### 6.2 `cta_group::1`，`M = 64`（非 `.ws`，Layout F 与双 Tile 列复用）

当 $M = 64$ 时，输出累加器 $C$ 的逻辑形状为 `64 × N`，但硬件 TMEM 仍然固定为 128 条 Lane，且按 4 个 Warp 数据通路（`warp-rank % 4 = 0, 1, 2, 3`）划分为 **4 个 32-lane 物理分区**。普通（非 `.ws`）`tcgen05.mma` 为保持 4 个 Warp 分区负载均衡，采用 **Layout F**：
- 将 64 个逻辑行拆分为 **4 组，每组 16 行**；
- 每组落入一个 32-lane 分区中，仅占用该分区的一半（16 条 Lane）。

设 $a \in \{0, 16\}$ 为 TMEM 的 **lane 对齐偏移（lane alignment）**，逻辑行 $m \in [0, 63]$ 的精确映射公式为：

```text
group        = m // 16
row_in_group = m % 16
TLane        = group * 32 + a + row_in_group
```

- **当 $a = 0$ 时（图中实心橙色条带）**：

```text
rows  0-15  -> lanes   0-15
rows 16-31  -> lanes  32-47
rows 32-47  -> lanes  64-79
rows 48-63  -> lanes 96-111
```

此时 `16-31`、`48-63`、`80-95`、`112-127` 四段 Lane 处于空闲状态。

- **互补复用：当第二个独立 `M=64` 分块取 $a = 16$ 时（图中斜线阴影条带）**：

```text
rows  0-15  -> lanes  16-31
rows 16-31  -> lanes  48-63
rows 32-47  -> lanes  80-95
rows 48-63  -> lanes 112-127
```

由于 $a=0$ 与 $a=16$ 对应的 Lane 集合完全互斥（并集恰好铺满 0–127），**两个独立的 `64 × N` 累加器分块可以共享完全相同的 $N$ 列 TMEM 列区间**，使 TMEM 空间利用率维持在 100%！$N$ 维仍沿 TMEM 列方向延伸。

![`cta_group::1`，`M=64`（非 `.ws`）：四个 16 行组采用步长为 32 的 Lane 映射；lane 对齐偏移 0 或 16 选择互补位置](/assets/images/mma_cg1_m64.svg)

### 6.3 `cta_group::2`，`M = 256`（M 维跨 Pair 连续切分）

当 $M = 256$ 时，单个 CTA 的 128 条 Lane 放不下全部行，因此硬件沿 $M$ 维直接平分到 CTA Pair 的两块 TMEM 中：
- **Even CTA**：存储逻辑行 `0-127`（占本地 `TLane 0-127`）；
- **Odd CTA**：存储逻辑行 `128-255`（占本地 `TLane 0-127`）；
- 两个 CTA 各自使用完整的 $N$ 列，物理上是两块独立的 $128 \times N$ TMEM，逻辑上无缝拼接为 $256 \times N$ 累加器。至于 $A$、$B$ 在两 CTA SMEM 中如何分布，取决于 Kernel 策略，不影响累加器映射本身。

![`cta_group::2`，`M=256`：M 维在 CTA pair 间连续切分，每个 CTA 各存 128 行](/assets/images/mma_cg2_m256.svg)

### 6.4 `cta_group::2`，`M = 128`（稠密 A：Layout B 的 N 维折叠）

当 2-CTA 协同计算 $M = 128$（稠密 A）时，硬件采用 **Layout B**：
1. **跨 CTA 切分 $M$**：Even CTA 负责逻辑行 `0-63`，Odd CTA 负责逻辑行 `64-127`；
2. **CTA 内按 $N$ 折半折叠到 128 条 Lane**：每个 CTA 手头只有 64 行，而本地 TMEM 有 128 条 Lane。Layout B 并没有像 Layout F 那样留空一半 Lane，而是把 **$N$ 维切成低半部（$0 \dots N/2-1$）与高半部（$N/2 \dots N-1$）**，把 64 个局部行分成两组 32 行，与两个 $N$ 半部构成 $2 \times 2$ 映射，塞满本 CTA 全部 4 个 32-lane 区域：

| N 范围 | CTA 内局部 M 行 | TMEM lanes | 对应局部列号 `TCol_offset` |
| --- | --- | --- | --- |
| `0 ... N/2-1` | `0-31` | `0-31` | `n` |
| `0 ... N/2-1` | `32-63` | `32-63` | `n` |
| `N/2 ... N-1` | `0-31` | `64-95` | `n - N/2` |
| `N/2 ... N-1` | `32-63` | `96-127` | `n - N/2` |

令 `m_local = m % 64`，逻辑坐标 `C[m, n]` 的归属 CTA 与 Lane 映射如下：

```text
CTA   = even,  if m < 64
        odd,   if m >= 64

TLane = m_local,       if n < N/2
        64 + m_local,  if n >= N/2
```

**数值算例验证（$N = 16$）**：
- `C[10, 3]`：$m = 10 < 64 \Rightarrow$ Even CTA，$m_{\text{local}} = 10$；$n = 3 < 8 \Rightarrow \text{TLane} = 10$，列偏移为 `3`。
- `C[10, 11]`：$m = 10 < 64 \Rightarrow$ Even CTA，$m_{\text{local}} = 10$；$n = 11 \ge 8 \Rightarrow \text{TLane} = 64 + 10 = 74$，列偏移为 `11 - 8 = 3`。

<div class="callout" markdown="1">

**关键架构洞察：Layout B 的列宽压缩与稀疏变体边界**
1. **列宽减半**：由于将 $N$ 的高半部折叠到了 `TLane 64-127`，每个 CTA 在 Layout B 下只需消耗 **$N/2$ 列 TMEM**（总计 $128 \times (N/2)$ 单元，正好等于每 CTA 负责的 $64 \times N$ 个元素），128 条 Lane 的带宽利用率达到 100%！
2. **结构化稀疏 A 例外**：Layout B 仅适用于**稠密 A**。若启用结构化稀疏 A，则 `cta_group::2, M=128` 会切换为 **Layout C**，不再服从上述映射。

</div>

![`cta_group::2`，`M=128`（稠密 A）：每个 CTA 存储 64 个 M 行，N 的两个半部分别映射到 Lane 轴的低半部与高半部](/assets/images/mma_cg2_m128.svg)

### 四种 TMEM 累加器布局工程速查表

| 模式配置 | 布局名称 | 参与 CTA | 逻辑形状 | 每 CTA 占用 Lane | 每 CTA 占用 Col | 坐标核心规则 |
| --- | --- | --- | --- | --- | --- | --- |
| `cg::1`, `M=128` | 直接映射 | 1 | $128 \times N$ | 128（满占） | $N$ | $\text{TLane} = m$ |
| `cg::1`, `M=64` (非 `.ws`) | **Layout F** | 1 | $64 \times N$ | 64（4 段各 16） | $N$（可双 Tile 共享） | $\text{TLane} = \lfloor m/16 \rfloor \cdot 32 + a + (m \bmod 16)$ |
| `cg::2`, `M=256` | M 维直切 | 2 (Pair) | $256 \times N$ | 128（满占） | $N$ | Even 存 `0-127`，Odd 存 `128-255` |
| `cg::2`, `M=128` (稠密 A) | **Layout B** | 2 (Pair) | $128 \times N$ | 128（满占） | **$N/2$** | Even `0-63` / Odd `64-127`；$n \ge N/2$ 时 $\text{TLane} + 64$ |

上述四种布局严格定义了 `tcgen05.mma` 的写目标。Epilogue 中的 `tcgen05.ld` 必须使用与之匹配的 TMEM 起始地址和加载形状，才能无误地还原逻辑矩阵 $C$。

---

## 7. 块缩放 MMA（MXFP8 / NVFP4）与两级缩放因子放置

在 MXFP8 与 NVFP4 等块缩放（Block-Scaled）低精度格式中，输入矩阵沿 $K$ 维每若干元素（如 32 或 16 个元素）共享一个缩放因子（Scale Factor）。设沿着 $K$ 维共有 $\text{SFK}$ 个缩放块，则输出元素的计算语义为：

$$C[m, n] = \sum_{b=0}^{\text{SFK}-1} \text{SFA}[m, b] \cdot \text{SFB}[n, b] \sum_{j \in \text{block } b} A[m, j] \cdot B[j, n]$$

其中 `SFA(M, SFK)` 为 $A$ 的每一行提供缩放因子，`SFB(N, SFK)` 为 $B$ 的每一列提供缩放因子。第 3 章已推导了 SFA/SFB 的打包与跨 Warp 复制布局，第 4 章已追踪了 `tcgen05.cp` 与 `scale_vec` 字节选择。在 Blackwell 上，块缩放 `tcgen05.mma` 需要**双路并行供给**：主体低精度数据仍来自 SMEM，而缩放因子必须先行通过 `tcgen05.cp` 驻留于 TMEM：

```text
A, B:     global memory -> SMEM -> tcgen05.mma
SFA, SFB: global memory -> SMEM -> tcgen05.cp -> TMEM -> tcgen05.mma
```

### 2-CTA Pair 中的两级缩放因子布局架构

对于任意输出元素 $(m, n)$，硬件同时依赖 `SFA[m, sfk]` 与 `SFB[n, sfk]`。在 2-CTA 协同计算 `M=256` 时，缩放因子的放置包含**跨 CTA 级**与**CTA 内级**两个正交层次：

#### 第一级：跨 CTA Pair 放置（SFA 切分，SFB 组播全量复制）

1. **SFA 沿 $M$ 维切分（Sharded）**：Even CTA 只计算输出行 `0-127`，Odd CTA 只计算输出行 `128-255`，因此双方只需持有各自负责行对应的 SFA：

```text
even CTA: SFA[0:128,   :]
odd CTA:  SFA[128:256, :]
```

2. **SFB 覆盖全 $N$ 维并双端完整持有（Replicated via Multicast）**：在常见的高性能实现中，每个 CTA 仅将 $B$ 的一半 $N$ 列加载到本地 SMEM，但协同 MMA 会对每一行 $m$ 计算完整的 $N$ 列输出，因此两个 CTA 各自计算其 128 行输出时都需要访问完整的 `SFB[0:N, :]`：

```text
SFB[0:N, :]
```

工程上的标准搬运链路是：先利用 **TMA Multicast** 将完整 SFB 组播写入两个 CTA 的本地 SMEM，随后用一条 **`tcgen05.cp.cta_group::2`** 指令同步把两份本地 SMEM 中的 SFB 各自拷入两边的本地 TMEM。

#### 第二级：CTA 内部 4 分区广播复制（`warpx4`）

进入单个 CTA 的 TMEM 后，为了匹配 TMEM 内部的四个 32-lane 硬件分区（`TLane 0-31`、`32-63`、`64-95`、`96-127`），无论是 SFA 还是 SFB，都通过 **`tcgen05.cp.32x128b.warpx4`** 指令将打包好的 32-lane 基础缩放布局一次性复制到全部四个 32-lane 分区中，确保每个分区内的 Tensor Core 子路径都能本地并行读取缩放因子而无跨区争用。

![块缩放 MMA 的数据放置：A 与 B 打包存放在 SMEM 中；SFA、SFB 与 C 驻留在 TMEM 中；SFA 沿 M 维切分，而 SFB 组播到整个 CTA pair](/assets/images/mma_block_scaled.svg)

---

## 8. 在 `tcgen05` 指令之间交接数据：三大核心不变量

纵观整章，虽然 `tcgen05.mma` 仅由单个线程发射，它调动的却是分块级乃至 2-CTA Pair 级的庞大硬件协同流水线。将 `tcgen05.cp`（搬运缩放因子）、`tcgen05.mma`（执行矩阵乘累加）与 `tcgen05.ld`（回读累加器至寄存器）正确串联起来，必须同时满足**三个充要不变量**：

| 核心检查维度 | 必须满足的硬件不变量 | 违反时的典型后果 |
| --- | --- | --- |
| **1. 资源作用域一致** | 指令的 `cta_group` 必须精确匹配目标单 CTA 或 Even/Odd CTA Pair，且对端 CTA 保持活跃 | 跨 CTA 访问错位、死锁或非法访存 |
| **2. 布局契约匹配** | 生产者的写入布局（SMEM Swizzle / TMEM Layout F, B, C / `warpx4` 缩放布局）必须与消费者的读取描述符与加载形状一致 | 静默数值错误（读错行/列坐标或错位缩放因子） |
| **3. 同步与定序完备** | 生产者通过 `tcgen05.commit` 通知 `mbarrier`；消费者等屏障后必加 `tcgen05.fence::after_thread_sync`，且在用 `tcgen05.ld` 目标寄存器前必加 `tcgen05.wait::ld` | 数据竞争（读到中途更新中的半成品累加器或未就绪寄存器） |

掌握 `tcgen05` 家族指令的心智模型，归根结底就是每次下笔写指令前始终拷问的三个问题：
1. **资源作用域**：这条指令作用于哪个 CTA 或 CTA Pair？
2. **坐标映射**：它把数据映射到了哪里的 `TLane` / `TCol`（或 SMEM 地址）？
3. **安全消费时机**：下一阶段在经过哪套屏障与栅栏后，才能安全消费其产出？

---

## 深度推导与工程自测题

{% details 自测 1：Layout B 坐标精算与 Layout F 双 Tile 列复用预算 %}

**题目**：
1. 在 `cta_group::2, M=128, N=256`（稠密 A，FP32 累加器）配置下，求逻辑元素 `C[95, 180]` 落在哪个 CTA、哪一条 `TLane` 以及相对累加器基址的哪一列 `TCol_offset`？每个 CTA 消耗了多少 TMEM 列（占 512 列总容量的几分之几）？
2. 若在 `cta_group::1, M=64, N=256`（非 `.ws`，Layout F）下同时驻留两个独立的 `64 × 256` FP32 累加器分块，最小需要多少列 TMEM？

**完整推导**：
1. **Layout B 坐标计算**（`cta_group::2, M=128, N=256`）：
   - 判定 CTA：$m = 95 \ge 64 \Rightarrow$ **Odd CTA**，局部行 $m_{\text{local}} = 95 \bmod 64 = 31$。
   - 判定 $N$ 半部：$N/2 = 128$，因 $n = 180 \ge 128$，落入高半部：
     $$\text{TLane} = 64 + m_{\text{local}} = 64 + 31 = \mathbf{95}$$
     $$\text{TCol\_offset} = n - N/2 = 180 - 128 = \mathbf{52}$$
   - TMEM 列消耗：每 CTA 负责 $64 \times 256 = 16{,}384$ 个 FP32 元素，铺满 128 条 Lane，因此每 CTA 仅需 $16{,}384 / 128 = \mathbf{128\text{ 列}}$（即 $N/2$ 列，仅占单 CTA 512 列总容量的 **25%**），剩余 384 列可充裕支持多缓冲累加器或存放块缩放因子！

2. **Layout F 双分块列复用**：
   - 第一个分块设置 `lane alignment a = 0`，占用 `TLane 0-15, 32-47, 64-79, 96-111`；
   - 第二个分块设置 `lane alignment a = 16`，占用互补的 `TLane 16-31, 48-63, 80-95, 112-127`；
   - 两者 Lane 完全不重叠，因此可复用同一段列区间，最小仅需 **$N = 256\text{ 列}$**（而非 512 列），节省了一半 TMEM 列预算。

{% enddetails %}

{% details 自测 2：为什么 2-CTA 协同下 B 矩阵可以按 N 切半存放，而 SFB 却要组播完整副本到两个 CTA？ %}

**思考问题**：在 `cta_group::2, M=256` 的块缩放 MMA 中，Even CTA 只加载了 $B$ 的一半列（如左半部），Odd CTA 加载了另一半列（右半部）。既然硬件已经能跨 CTA 读取 $B$，为什么 `SFB[0:N, :]` 却通常先组播到两份 SMEM，再分别拷贝进两个 CTA 各自的 TMEM？

**架构解析**：
- **数据依赖角度**：Even CTA 负责计算 $C[0:128, 0:N]$——也就是输出矩阵上半部的**全部 $N$ 列**。计算任意 $(m, n)$（$0 \le m < 128,\; 0 \le n < N$）时，都必须用到 `SFB[n, sfk]`。同理，Odd CTA 负责 $C[128:256, 0:N]$，同样需要全部 $0 \le n < N$ 的 `SFB[n, sfk]`。
- **硬件读路径与开销权衡**：
  1. 主体矩阵 $B$ 体积庞大（每个元素对应一个 $K$ 切片内全部数据），将其按 $N/2$ 切分放到两侧 SMEM 可直接砍半 SMEM 占用与 GMEM 带宽；
  2. 相比之下，缩放因子 `SFB` 沿 $K$ 维每 16 或 32 个元素才共享 1 个字节，体积仅为 $B$ 的 $1/16$ 至 $1/32$，极小；
  3. 块缩放 `tcgen05.mma` 的硬件微架构要求各 CTA 的张量引擎直接从**本地 TMEM** 低延迟读取对应的 `SFA` 和 `SFB`。因此，利用 TMA Multicast 顺手将极小的 `SFB[0:N, :]` 同时组播给两个 CTA 的 SMEM，再用 `tcgen05.cp.cta_group::2` 同步搬入各自本地 TMEM，既满足了硬件本地 TMEM 访问要求，增加的带宽与容量代价几乎可以忽略不计。

{% enddetails %}

{% details 自测 3：异步同步排障——漏写 `tcgen05.fence::after_thread_sync` 或 `tcgen05.wait::ld` 会触发什么故障？ %}

**场景**：某工程师编写了一个 Blackwell Warp 专业化 GEMM Kernel，Epilogue Warp 在 `mbarrier.try_wait` 返回后直接执行 `tcgen05.ld` 并在下一条指令立刻对目标寄存器做 `f32 -> bf16` 转换写回 GMEM，漏掉了 `tcgen05.fence::after_thread_sync` 与 `tcgen05.wait::ld`。请分别分析这两个遗漏导致的硬件行为。

**排障分析**：
1. **漏写 `tcgen05.fence::after_thread_sync`**：
   - `mbarrier.try_wait` 属于通用同步代理（Generic/Thread Proxy），而 `tcgen05.mma` 写 TMEM 与 `tcgen05.ld` 读 TMEM 属于异步张量引擎代理（Async `tcgen05` Proxy）。
   - 缺少该 fence 时，硬件流水线允许 `tcgen05.ld` 越过屏障同步边界提前发射或读取尚未对当前 Warp 内存序可见的 TMEM 单元，触发 **RAW（Read-After-Write）数据竞争**——表现为偶发性的结果错误（读到上一轮 K 迭代的中间累加值或上一个 Tile 的旧残值），且随指令调度时序波动、极难复现。
2. **漏写 `tcgen05.wait::ld`**：
   - `tcgen05.ld` 是非阻塞异步指令，发射后立刻将控制权交还给 Warp，后台硬件随后再将 TMEM 中的数据异步写入目标通用寄存器。
   - 若 Epilogue 在 `tcgen05.ld` 后直接执行 `cvt.rn.bf16x2.f32` 或 `st.global` 消费目标寄存器，则会读取到**加载尚未落盘前的寄存器旧值（脏数据）**，导致大面积数值损坏。必须通过 `tcgen05.wait::ld` 阻塞直至该 Warp 先前发射的 TMEM 加载全部写回寄存器文件。

{% enddetails %}
