评价一个 GPU Kernel 的性能不能脱离硬件上限谈绝对数字：330 TFLOP/s 若跑在峰值仅 312 TFLOP/s 的硬件上是极致优化，但跑在稠密 FP16/BF16 Tensor Core 持续吞吐达 **2 PFLOP/s** 的 NVIDIA B200 上，则意味着超过 83% 的算力处于闲置状态。本精学版以 B200（取整基准：**2 PFLOP/s 稠密 FP16/BF16 Tensor Core 算力**、**8 TB/s HBM3e 带宽**）为锚点，系统展开 **Roofline 数学建模**、**Little's Law 延迟隐藏推导**、**软件流水线时空重叠机制**与 **SM 占用率多维资源约束方程**，建立从理论上限诊断到硬件执行调度的完整定量分析体系。

<div class="callout" markdown="1">

**核心工程心智模型（本章三大支柱）**

1. **Roofline 边界定律**：确定 Kernel 的硬件瓶颈究竟在内存带宽（Memory-Bound）还是计算吞吐（Compute-Bound），并揭示**无计算-访存重叠时脊点处的 50% 性能惩罚**。
2. **Little's Law 并发定律**：$\text{在途字节数} = \text{带宽} \times \text{延迟}$。解释为何在 8 TB/s HBM3e 上打满带宽需要全芯片维持约 4 MB 在途访存，以及如何据此计算 TMA + UMMA 软件流水线的最小深度 $S$。
3. **Occupancy vs. Overlap 权衡定律**：SM 占用率不是最终指标，而是延迟隐藏手段之一；现代 Blackwell Tensor Core Kernel 主动以降低占用率换取更大的片上 Tile（提升算术强度）与更深的显式软件流水线（消除硬件气泡）。

</div>

---

## 一、Roofline 模型深度推导：理想重叠上界与无重叠惩罚

### 1.1 从执行时间视角严格推导 Roofline

任意 GPU Kernel 的核心活动均可拆解为两类物理过程：**算术计算（Compute）**与**数据搬运（Data Movement）**。设算法所需的总数学计算量为 $W$（单位：FLOPs；按惯例单次浮点加/乘为 1 FLOP，一次融合乘加 FMA `a * b + c` 计为 2 FLOPs），在指定存储层级搬运的总数据量为 $Q$（单位：bytes）。定义**算术强度（Arithmetic Intensity, AI）**：

$$
\mathrm{AI} = \frac{W}{Q} \quad (\text{单位：FLOP/byte})
$$

设当前计算路径（如 Tensor Core、CUDA Core 或 SFU）的峰值计算吞吐为 $P_{\text{peak}}$（单位：FLOP/s），所关注存储层级（默认为 HBM）的峰值带宽为 $B$（单位：bytes/s）。单独完成计算与单独完成访存所需的最小理论时间分别为：

$$
T_{\text{comp}} = \frac{W}{P_{\text{peak}}}, \qquad T_{\text{mem}} = \frac{Q}{B}
$$

根据计算与访存两类硬件管线是否并发重叠，可推导出两条关键边界：

- **理想完全重叠上界（Roofline 上界）**：当访存引擎与计算单元完全并行工作时，总耗时下界为二者最大值 $T_{\text{ideal}} = \max(T_{\text{comp}}, T_{\text{mem}})$，对应的可达性能上界为：

$$
P_{\text{attainable}} = \frac{W}{T_{\text{total}}} \le \frac{W}{\max\!\left(\frac{W}{P_{\text{peak}}},\ \frac{Q}{B}\right)} = \min\!\left(P_{\text{peak}},\ B \cdot \frac{W}{Q}\right) = \min(P_{\text{peak}},\ B \cdot \mathrm{AI})
$$

- **零重叠严格串行下界（Serial Bound）**：若 Kernel 未做任何异步预取或流水线重叠，每次必须等数据搬完再算、算完再搬，则 $T_{\text{serial}} = T_{\text{comp}} + T_{\text{mem}}$，此时即使单阶段都能跑满峰值，实际吞吐也受限于二者的**调和平均**：

$$
P_{\text{serial}} = \frac{W}{\frac{W}{P_{\text{peak}}} + \frac{Q}{B}} = \frac{1}{\frac{1}{P_{\text{peak}}} + \frac{1}{B \cdot \mathrm{AI}}} = P_{\text{peak}} \cdot \frac{\mathrm{AI}}{\mathrm{AI} + I^*}
$$

其中 $I^*$ 即为 Roofline 模型的**脊点（Ridge Point）**——带宽斜线 $P = B \cdot \mathrm{AI}$ 与计算水平线 $P = P_{\text{peak}}$ 的交点横坐标：

$$
I^* = \frac{P_{\text{peak}}}{B}
$$

代入 B200 的近似基准（$P_{\text{peak}} \approx 2000\text{ TFLOP/s}$，$B_{\text{HBM}} \approx 8\text{ TB/s}$）：

$$
I^*_{\text{B200, FP16/BF16}} \approx \frac{2000\text{ TFLOP/s}}{8\text{ TB/s}} = 250\text{ FLOP/byte}
$$

<div class="callout" markdown="1">

**关键推论：为什么脊点附近必须依赖异步重叠？**

将 $\mathrm{AI} = I^*$ 代入零重叠公式可得 $P_{\text{serial}}(I^*) = P_{\text{peak}} \cdot \frac{I^*}{I^* + I^*} = 0.5\, P_{\text{peak}}$。也就是说，**即便一个算子的算术强度恰好达到硬件脊点，如果不做计算与访存重叠，理论吞吐天花板也会被腰斩至峰值的 50%**！只有当 $\mathrm{AI} \gg I^*$ 时串行开销才趋近于零；而在现代 GPU 上脊点高达 250 FLOP/byte（FP8 下更是接近 500 FLOP/byte），软件流水线重叠已成为逼近屋顶线的刚性前提。

</div>

![B200 的 Roofline 模型与典型工作负载分布，展示了内存带宽屋顶线、计算吞吐屋顶线以及脊点](/assets/images/roofline.png)

### 1.2 瓶颈分类与层次化 Roofline（Hierarchical Roofline）

在实际分析中，比较算子的实测或估算 $\mathrm{AI}$ 与脊点 $I^*$ 可得到三类诊断区间：

| 算术强度区间 | 主导瓶颈 | 硬件表现特征 | 无效优化（反模式） | 有效优化方向 |
| :--- | :--- | :--- | :--- | :--- |
| **$\mathrm{AI} \ll I^*$（脊点左侧）** | **访存受限（Memory-Bound）** | 带宽斜线封顶；Tensor Core/ALU 大量空转 | 削减少量算术指令、微调 FMA 排布 | 算子融合、分块复用、降精度、合并/向量化访存、TMA |
| **$\mathrm{AI} \approx I^*$（脊点附近）** | **混合受限（Balanced）** | 访存与计算耗时量级相当，极易受串行气泡惩罚 | 单边优化而不做重叠 | 深度异步流水线、Warp 专业化、减少同步停顿 |
| **$\mathrm{AI} \gg I^*$（脊点右侧）** | **计算受限（Compute-Bound）** | 计算水平线封顶；HBM 带宽充裕 | 进一步压缩极小比例的 HBM 流量 | 使用 Tensor Core（`tcgen05.mma`）、消除 SMEM/TMEM/发射气泡 |

需要特别强调的是：**带宽和算术强度必须绑定到特定的存储层级**。一个 Kernel 在 HBM Roofline 下处于计算受限区，并不代表它不受存储限制——它完全可能在 L2 Roofline 或 SMEM Roofline 下撞上带宽墙或 Bank 冲突墙：

| 存储层级 | 流量统计口径 $Q$ | 典型带宽量级（B200 参考） | 对应脊点趋势 | 典型诊断用途 |
| :--- | :--- | :--- | :--- | :--- |
| **HBM3e（Global）** | 芯片片外显存读写总字节 | $\sim 8\text{ TB/s}$ | 最高（$\sim 250\text{ FLOP/B}$） | 默认 Roofline；诊断算子融合与算法级复用是否充分 |
| **L2 Cache** | 所有 SM 与 L2 之间传输字节 | 显著高于 HBM（数十 TB/s 级） | 显著低于 HBM 脊点 | 诊断 L2 缓存命中率、CTA 调度局部性（Swizzled Grid） |
| **Shared Memory（SMEM）** | SM 内部 SMEM 读写字节 | 极高（每 SM 数百 GB/s 级） | 最低 | 诊断 SMEM Bank 冲突、Swizzle 布局与 `ldmatrix`/UMMA 供数瓶颈 |

---

## 二、典型 MLSys 工作负载的算术强度精确分析

在动笔写第一行 Kernel 代码之前，先通过数学建模算出目标算子的理论 $\mathrm{AI}$，就能提前锁定主战场。

### 2.1 三类核心算子的 $\mathrm{AI}$ 建模对比

| 算子类别 | 代表算子 | 计算量 $W$ | 理想最小 HBM 流量 $Q$（单元素占 $s$ 字节） | 理论算术强度 $\mathrm{AI} = W/Q$ | 典型 Roofline 位置 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **逐元素 / 归约** | GELU、SiLU、RMSNorm、LayerNorm | $c \cdot N$（每元素数次～十余次 FLOP） | $2 s N$（读入 + 写出各一次） | $\frac{c}{2s} \approx 1\text{–}10\text{ FLOP/B}$ | 远低于脊点（极度访存受限） |
| **矩阵乘法** | GEMM $C_{M\times N} = A_{M\times K} B_{K\times N}$（$\beta=0$） | $2MNK$ | $s(MK + KN + MN)$ | $\frac{2}{s\left(\frac{1}{M} + \frac{1}{N} + \frac{1}{K}\right)}$ | 随最小维度增长，大矩阵进入计算受限 |
| **标准 Attention** | 显式物化 $S = QK^T, P = \text{softmax}(S), O = PV$ | $\approx 4 B H N^2 d$ | 含 $O(N^2)$ 中间分数矩阵读写 | 受 $N^2$ 读写拖累，显著偏低 | 中间矩阵 HBM 往返导致访存受限 |
| **FlashAttention / FA-4** | 片上分块融合，不物化 $S, P$ | $\approx 4 B H N^2 d$ | 仅读写 $Q, K, V, O$：$O(B H N d)$ | $\propto \frac{N d}{d} = O(N)$（受片上分块约束） | 算法级右移跨过脊点，进入计算受限 |

### 2.2 GEMM 算术强度的调和规律与分块（Tiling）复用推导

对于通用维度 $(M, N, K)$、元素位宽 $s$ 字节且 $\beta = 0$（无需读入旧 $C$）的 GEMM，假设 $A$、$B$ 各只从 HBM 读取一次、$C$ 只写回一次，且无元数据、Padding 或冗余流量：

$$
\mathrm{AI}_{\text{GEMM, ideal}} = \frac{2MNK}{s(MK + KN + MN)} = \frac{2}{s\left(\frac{1}{M} + \frac{1}{N} + \frac{1}{K}\right)}
$$

这个**调和形式**一眼就能揭示两个核心硬件直觉：
1. **方阵特例（$M = N = K$，FP16 即 $s=2$）**：$\mathrm{AI} = \frac{2N^3}{3 \cdot 2N^2} = \frac{N}{3}$。在 B200 上要让 $\frac{N}{3} \ge 250$，方阵维度至少需达到 $N \ge 750$（考虑实际冗余流量与非理想效率，通常需 $N \ge 1024\text{–}2048$ 才真正稳定进入计算受限区）。
2. **最小维度木桶效应**：在 LLM 推理 Decode 阶段，往往出现极小 Batch（如 $M = 16$ 或 $64$）配大权重矩阵（$N = K = 4096$）。此时 $\frac{1}{M}$ 主导分母，$\mathrm{AI} \approx \frac{2M}{s} = M$（FP16），无论 $N, K$ 多大都会被锁死在脊点左侧！

进一步下沉到**单个 CTA 的 K-Stage 分块模型**：设一个 CTA 负责计算 $C$ 中大小为 $B_M \times B_N$ 的分块；每个 K 维迭代步加载 $B_M \times B_K$ 的 $A$ 子块与 $B_K \times B_N$ 的 $B$ 子块。仅统计该阶段 $A/B$ 的全局内存读流量（暂忽略 $C$ 的回写与 L2 跨 CTA 命中）：

$$
\mathrm{AI}_{\text{tile}} \approx \frac{2 B_M B_N B_K}{s(B_M B_K + B_K B_N)} = \frac{2 B_M B_N}{s(B_M + B_N)}
$$

注意 $B_K$ 在分子分母中**完全消去**！当采用方形分块 $B_M = B_N = B$ 时：

$$
\mathrm{AI}_{\text{tile}} \approx \frac{B}{s}
$$

对比 FP16/BF16（$s = 2$ bytes）且 $B_K = 64$ 固定时的两种分块尺寸：

| CTA 分块尺寸 $B_M \times B_N$ | 单 K 阶段计算量 $2 B_M B_N B_K$ | 单 K 阶段 $A/B$ 读流量 $2(B_M B_K + B_K B_N)$ | Tile 级 $\mathrm{AI}_{\text{tile}}$ | 物理复用解释 |
| :--- | :--- | :--- | :--- | :--- |
| **$16 \times 16$** | $2 \times 16 \times 16 \times 64 = 32{,}768\text{ FLOPs}$ | $2 \times (16\times 64 + 64\times 16) = 4{,}096\text{ B}$ | **$8\text{ FLOP/B}$** | 每个 $A$ 元素仅被 16 个 $C$ 元素复用 |
| **$64 \times 64$** | $2 \times 64 \times 64 \times 64 = 524{,}288\text{ FLOPs}$ | $2 \times (64\times 64 + 64\times 64) = 16{,}384\text{ B}$ | **$32\text{ FLOP/B}$** | 每个 $A$ 元素被 64 个 $C$ 元素复用（复用率 $4\times$） |
| **$128 \times 256$** | $2 \times 128 \times 256 \times 64 = 4{,}194{,}304\text{ FLOPs}$ | $2 \times (128\times 64 + 64\times 256) = 49{,}152\text{ B}$ | **$85.3\text{ FLOP/B}$** | 结合 L2 复用与 2-CTA Multicast 可进一步倍增 |

<div class="callout" markdown="1">

**低精度格式与缩放因子（Scale Factors）的等效位宽修正**

从 FP32（$s=4$）降到 FP16/BF16（$s=2$）、FP8（$s=1$）乃至 FP4（$s=0.5$）能直接缩小分母、抬升 $\mathrm{AI}$。但对于 **Block-Scaled FP8 / FP4**（如 NVFP4 / MXFP4），每组 $G$ 个元素需要伴随一个占 $s_{\text{scale}}$ 字节的缩放因子（元数据），其**等效每元素字节数**变为：

$$
s_{\text{eff}} = s_{\text{data}} + \frac{s_{\text{scale}}}{G}
$$

例如每 16 个 FP4 元素（$s_{\text{data}} = 0.5$ B）配 1 个 8-bit 缩放因子（$s_{\text{scale}} = 1$ B），则 $s_{\text{eff}} = 0.5 + \frac{1}{16} = 0.5625\text{ B}$，实际流量削减略低于单纯的 $4\times$ 位宽比，且还需计入反量化或硬件缩放开销。

</div>

### 2.3 访存受限 Kernel 的两条工程路线

1. **右移算术强度（减少总搬运字节 $Q$）**：
   - **算子融合（Fusion）**：把生产者与消费者合并在同一 Kernel 内，让中间结果留在寄存器、SMEM 或 TMEM 中，消除 HBM 往返（例如 GEMM + Elementwise Epilogue 融合、Normalization 融合、FlashAttention 不物化 $QK^T$）。
   - **分块复用（Tiling / Blocking）**：扩大 $B_M, B_N$ 提高片上每字节的计算复用度，同时借助 L2 局部性与 2-CTA Cluster 共享加载进一步压缩片外流量。
   - **压缩位宽（Lower Precision）**：FP32 → FP16/BF16 → FP8 → FP4。
2. **逼近带宽斜线（当 $Q$ 已达算法下界时最大化有效带宽）**：
   - 每个字节严格只搬运一次，杜绝冗余读；
   - 使用**合并访存（Coalesced Access）**与 **128-bit 向量化访存**，减少访存事务碎片；
   - 对规整张量分块使用 **TMA（Tensor Memory Accelerator）**硬件异步批量搬运；
   - 依据 **Little's Law** 维持足够的在途（In-Flight）访存请求数，避免内存管线断流。

---

## 三、Little's Law 与延迟隐藏：定量推导在途请求与流水线深度

为什么很多访存受限 Kernel 即便做到了合并访存、零冗余读取，实测带宽仍远低于 8 TB/s？答案在于**未满足 Little's Law（利特尔法则）要求的在途并发度**。

### 3.1 硬件视角的 Little's Law

对于任何具备带宽（吞吐）$B$ 和往返延迟 $L$ 的硬件流水线（无论是 HBM 内存子系统、SMEM 管线还是 Tensor Core 指令发射管线），欲使管线达到 100% 满载，系统中同时处于“已发射但未完成（In-Flight）”状态的工作量 $C$ 必须满足：

$$
C_{\text{in-flight}} \ge B \times L
$$

将其代入 NVIDIA B200 的 HBM3e 内存子系统进行精确估算（取 $B_{\text{HBM}} = 8\text{ TB/s}$，典型 HBM 访问延迟 $L_{\text{HBM}} \approx 500\text{ ns}$，芯片规模按约 148 个 SM 估算）：

$$
C_{\text{GPU, in-flight}} = 8 \times 10^{12}\text{ B/s} \times 500 \times 10^{-9}\text{ s} = 4 \times 10^6\text{ B} = 4\text{ MB}
$$

平摊到单个 SM 上，每个 SM 在任意时刻都必须维持约：

$$
C_{\text{SM, in-flight}} \approx \frac{4\text{ MB}}{148} \approx 27.0\text{ KB/SM}
$$

这意味着什么？换算成具体的 GPU 访存指令：
- 若使用普通线程的 128-bit 向量化加载（`LDG.E.128`），单个 Warp（32 线程）发射一条指令可请求 $32 \times 16\text{ B} = 512\text{ B}$；要填满 $27.0\text{ KB/SM}$，单个 SM 需要同时维持 $\lceil 27{,}000 / 512 \rceil \approx \mathbf{53}$ **条未完成的 Warp 级向量加载事务**！
- 这就要求要么 SM 上常驻极多 Warp（高占用率），要么每个 Warp 内部具备较高的指令级并行度（ILP，循环展开提前发射多条独立加载），要么——使用 Blackwell 的 **TMA 硬件引擎**：**仅由单个线程发射一条 TMA 异步批量拷贝指令，即可瞬间将数十 KB 的整个张量分块推入在途状态**，彻底摆脱“靠堆线程/寄存器来维持在途字节数”的桎梏。

### 3.2 推导多阶段软件流水线的最小级数 $S$

同样的 Little's Law 直接决定了计算受限 GEMM 所需的**多阶段共享内存环形缓冲区级数（Pipeline Stages）$S$**。

设每个 K 阶段中，单 SM 上 Tensor Core 执行一次分块 MMA 耗时为 $T_{\text{MMA}}$，而 TMA 从发射拷贝到 `mbarrier` 通知完成的端到端延迟为 $L_{\text{TMA}}$。为了在计算当前阶段 $k$ 时完全隐藏未来阶段的 TMA 加载延迟，队列中必须至少保留 $S - 1$ 个正在预取的在途槽位（加上 1 个当前正在被 Tensor Core 消费的槽位）：

$$
(S - 1) \cdot T_{\text{MMA}} \ge L_{\text{TMA}} \quad \Longrightarrow \quad S_{\min} = 1 + \left\lceil \frac{L_{\text{TMA}}}{T_{\text{MMA}}} \right\rceil
$$

在 B200 上做一次真实数值校验：
- 全芯片算力 $2000\text{ TFLOP/s}$ 均摊到 $\sim 148$ 个 SM，单 SM 峰值算力 $P_{\text{SM}} \approx 13.5\text{ TFLOP/s}$。
- 取典型 CTA 分块 $B_M = 128, B_N = 256, B_K = 64$（FP16，$s = 2\text{ B}$）：
  - 单阶段计算量：$W_{\text{stage}} = 2 \times 128 \times 256 \times 64 = 4{,}194{,}304\text{ FLOPs} \approx 4.194\text{ MFLOPs}$；
  - 单阶段 MMA 耗时：$T_{\text{MMA}} = \frac{4.194 \times 10^6}{13.5 \times 10^{12}} \approx 311\text{ ns}$；
  - 单阶段 SMEM 占用（1-CTA）：$Q_{\text{stage}} = 2 \times (128 \times 64 + 64 \times 256) = 49{,}152\text{ B} = 48\text{ KB}$。
- 若 $L_{\text{TMA}} \approx 600\text{ ns}$，则 $S_{\min} = 1 + \lceil 600 / 311 \rceil = 3$ 级；计入访存抖动后工程上常取 **$S = 4$ 级**，共占用 $4 \times 48\text{ KB} = 192\text{ KB} \le 228\text{ KB}$（刚好装入单 SM 的 SMEM 上限！）。如果此时想进一步拉深到 $S = 5$（需 $240\text{ KB}$），就会超出 SMEM 容量——这正是后续引入 **2-CTA Cluster 协作**（两颗 CTA 分摊 A/B 加载，SMEM 压力减半）的根本硬件动因之一。

---

## 四、优化阶梯与时空重叠调度

Roofline 只告诉你天花板在哪，并不自动送你上去。哪怕一个大尺寸 FP16 GEMM 在理论上已经稳居计算受限区，朴素实现与 Tensor Core 峰值的差距往往仍高达数倍。

![B200 上的 GEMM 优化演进路线：从同步分块基线出发，经由 TMA、Warp 专业化、CTA Cluster 到多消费者执行的实测性能阶梯](/assets/images/gemm_perf.png)

### 4.1 B200 GEMM 优化阶梯逐级拆解

| 演进阶段 | 核心硬件/调度变更 | 消除的主要空闲气泡（Bubble） | 资源/结构代价 |
| :--- | :--- | :--- | :--- |
| **1. 同步分块基线** | 普通线程将 Tile 从 GMEM 拷贝至 SMEM，再同步执行计算 | —（基准：搬运与计算强串行，地址计算耗费大量寄存器与 ALU） | 存在大量同步停顿 |
| **2. TMA 驱动路径** | 将规整 Tile 搬运卸载给 TMA 硬件引擎（首次大幅性能跃升） | 消除线程级地址计算开销与大量标量/向量 LD/ST 发射压力 | 需构造 Tensor Map 描述符与异步屏障 |
| **3. 软件流水线 + Warp 专业化** | 拆分 Producer（TMA 发射）与 Consumer（MMA/Epilogue）Warp 角色 | 消除加载、MMA 与 Epilogue 之间的串行等待 | 初期可能因预留专用 Warp 与多级 SMEM 导致资源占用上升，但为深度重叠奠基 |
| **4. CTA Cluster（2-CTA）** | Cluster 内两颗 CTA 协同共享 A/B 数据与执行 2-CTA UMMA | 减少重复 HBM/L2 读取，倍增等效片上 Tile 与 SMEM 流水深度 | 需跨 CTA `mbarrier` 协同与 DSMEM/Multicast 配置 |
| **5. 多消费者（Multi-Consumer）** | 多组 Epilogue/Consumer 并发消化 TMEM 累加结果 | 消除 MMA 与 Epilogue 写回排空（Drain）阶段的计算停顿 | 更精细的 TMEM 双缓冲与动态寄存器重分配 |

### 4.2 串行调度 vs. 三阶段硬件重叠时序

对比原始朴素顺序调度与流水线重叠调度：

**顺序执行（各硬件单元轮流空转）：**

```text
load tile k
compute tile k
store tile k
load tile k + 1
compute tile k + 1
store tile k + 1
```

**三阶段流水线重叠（独立任务跨硬件单元并发）：**

```text
load tile k + 1
compute tile k
store tile k - 1
```

在 Blackwell 架构上，这三个阶段分别映射到**彼此物理独立的硬件执行引擎**，并由 `mbarrier` 异步屏障维护数据依赖与缓冲区所有权：

```text
时间轴 t ──►   |   Slot 0   |   Slot 1   |   Slot 2   |   Slot 3   |   Slot 4   |
---------------+------------+------------+------------+------------+------------+
[串行调度]
TMA / Copy     | Load T0    |    idle    |    idle    | Load T1    |    idle    |
tcgen05.mma    |    idle    | Compute T0 |    idle    |    idle    | Compute T1 |
Epilogue/Store |    idle    |    idle    |  Store T0  |    idle    |    idle    |
---------------+------------+------------+------------+------------+------------+
[Blackwell 流水线重叠 + mbarrier 协调]
TMA Engine     | Load T0    | Load T1    | Load T2    | Load T3    | Load T4    |
tcgen05.mma    |   (fill)   | Compute T0 | Compute T1 | Compute T2 | Compute T3 |
Epilogue/Store |   (fill)   |   (fill)   |  Store T0  |  Store T1  |  Store T2  |
```

重叠执行**从未破坏数据依赖**——`Compute T_k` 依然严格通过 `mbarrier` 等待 `Load T_k` 完成，`Store T_k` 也依然严格等待 `Compute T_k` 结束；流水线所做的，是将**跨分块的独立操作**填充进原本空转的硬件周期中。

---

## 五、SM 占用率（Occupancy）与多维资源压力方程

GPU 隐藏延迟有两条互补的架构路径：
1. **Warp 级切换隐藏（高 Occupancy）**：在一个 SM 上常驻大量 Warp；当某个 Warp 因访存或依赖停顿（Stall）时，Warp Scheduler 零开销切换至另一个就绪 Warp。
2. **CTA 内部显式重叠（低 Occupancy + 深流水）**：让少量常驻 CTA 独占大片 SMEM、寄存器与 TMEM，通过 TMA + `tcgen05.mma` + Epilogue 流水线让三大硬件引擎各自持续满载。

### 5.1 理论 SM 占用率的五维硬件约束方程

在单个 SM 上，最大常驻 CTA 数量 $N_{\text{CTA/SM}}$ 由 **CTA 槽位、Warp 槽位、寄存器文件、共享内存（SMEM）与 Tensor Memory（TMEM）**五项资源中**最紧的短板**决定：

$$
N_{\text{CTA/SM}} = \min\!\left(
N_{\text{CTA, max}},\ 
\left\lfloor \frac{W_{\max}}{W_{\text{CTA}}} \right\rfloor,\ 
\left\lfloor \frac{R_{\text{SM}}}{R_{\text{CTA}}} \right\rfloor,\ 
\left\lfloor \frac{S_{\text{SM}}}{S_{\text{CTA}}} \right\rfloor,\ 
\left\lfloor \frac{T_{\text{SM}}}{T_{\text{CTA}}} \right\rfloor
\right)
$$

其中理论 SM 占用率定义为常驻 Warp 数与硬件最大 Warp 槽位数之比：

$$
\text{Occupancy} = \frac{N_{\text{CTA/SM}} \times W_{\text{CTA}}}{W_{\max}}
$$

（注：硬件寄存器通常按 Warp 粒度和对齐块分配，因此实际 $R_{\text{CTA}}$ 需向上对齐到架构规定的寄存器分配粒度；而在 Blackwell `sm_100` 上典型资源上限为 $W_{\max}=64\text{ warps}$、$N_{\text{CTA,max}}=32$、$R_{\text{SM}}=65{,}536$ 个 32-bit 寄存器、可用 $S_{\text{SM}} \approx 228\text{ KB}$、$T_{\text{SM}} = 256\text{ KB}$。）

### 5.2 为什么现代 Blackwell Kernel 主动“牺牲”占用率？

现代高性能 GEMM 与 FlashAttention-4 Kernel 往往故意将 $N_{\text{CTA/SM}}$ 压低至 **1 或 2 个 CTA/SM**（Occupancy 仅 12.5%～25%），其背后的定量逻辑十分清晰：

| 策略维度 | 高占用率路线（High Occupancy） | 低占用率深流水路线（Low Occupancy + Deep Overlap） |
| :--- | :--- | :--- |
| **延迟隐藏机理** | 依赖海量常驻 Warp 轮转切换 | 依赖 TMA 多级预取 + 异步 UMMA + Epilogue 硬件并发 |
| **片上资源倾斜** | 压低单 CTA 寄存器与 SMEM，塞入更多 CTA | 单 CTA 吃满大 Tile（高 AI）、4+ 级 SMEM 环形队列、TMEM 累加器与专业化 Warp |
| **适用工作负载** | 访存不规则（Gather/Scatter、稀疏图、索引查找）、分支复杂或难以构建规则流水线的 Kernel | 规整高算力密度算子（稠密 GEMM、FlashAttention-4、卷积） |
| **核心评判标准** | 关键访存引擎（HBM/L2）持续高吞吐，避免因 Warp 匮乏引发延迟暴露 | 关键计算引擎（Tensor Core）与 TMA/Store 持续活跃，消除气泡而非盲目追高 Occupancy |

---

## 六、Roofline 实战闭环与深度自测

落到真实工程中，每一次 Kernel 优化都应遵循严格的三步闭环：

1. **先算账（Estimate AI）**：根据维度、数据类型与分块策略估算理论算术强度。
2. **定战场（Compare with Ridge Point）**：对照目标 GPU 的脊点判断属于访存受限、计算受限还是脊点过渡区。
3. **测差距、打瓶颈（Measure & Optimize Binding Resource）**：借助精确基准测试与硬件剖析器（详见**附录 A：可复现 GPU Kernel 基准测试与 Nsight 剖析工作流**——包括锁频计时、Proton 定位热点启动与 Nsight Compute 验证硬件假设），确认距离哪条屋顶线最远，把工程时间精准投入到真正起约束作用的资源上。

---

{% details 自测思考题 1：非方阵 GEMM 的 Roofline 诊断与脊点零重叠惩罚证明 %}

**题目**：在 NVIDIA B200（$P_{\text{peak}} = 2000\text{ TFLOP/s}$，$B_{\text{HBM}} = 8\text{ TB/s}$）上运行两个 FP16（$s=2$ 字节，$\beta=0$）GEMM：
- **场景 A（小 Batch 推理）**：$M = 64,\ N = 4096,\ K = 4096$；
- **场景 B（大 Batch Prefill）**：$M = 512,\ N = 4096,\ K = 4096$。

请：(1) 分别计算两者的理想 HBM 算术强度与 Roofline 性能上限；(2) 若某算子恰好落在脊点 $\mathrm{AI} = 250\text{ FLOP/B}$，证明不做计算-访存重叠时的理论最高吞吐只能达到 1000 TFLOP/s。

**解析**：

1. **利用 GEMM 调和算术强度公式** $\mathrm{AI} = \frac{2}{s(M^{-1} + N^{-1} + K^{-1})} = \frac{1}{M^{-1} + N^{-1} + K^{-1}}$（因 FP16 有 $s=2$）：
   - **场景 A（$M=64, N=K=4096$）**：
     $$\mathrm{AI}_A = \frac{1}{\frac{1}{64} + \frac{1}{4096} + \frac{1}{4096}} = \frac{4096}{64 + 1 + 1} = \frac{4096}{66} \approx 62.06\text{ FLOP/byte}$$
     由于 $62.06 < 250$，场景 A **严格访存受限**。其理论 Roofline 性能上限仅为：
     $$P_{\text{roof}, A} = 8\text{ TB/s} \times 62.06\text{ FLOP/byte} \approx 496.5\text{ TFLOP/s}$$
     不足 B200 峰值算力的 25%。此时优化 Tensor Core 发射率毫无收益，必须优先通过量化降位宽（如 FP8/FP4 权重）、增大 Batch $M$ 或融合相邻算子来减少 HBM 流量。
   - **场景 B（$M=512, N=K=4096$）**：
     $$\mathrm{AI}_B = \frac{1}{\frac{1}{512} + \frac{1}{4096} + \frac{1}{4096}} = \frac{4096}{8 + 1 + 1} = 409.6\text{ FLOP/byte}$$
     由于 $409.6 > 250$，场景 B 进入**计算受限**区，理论 Roofline 性能上限为 $P_{\text{roof}, B} = 2000\text{ TFLOP/s}$。优化重心应转向 TMA + `tcgen05.mma` 深度重叠、Warp 专业化与消除 Epilogue 气泡。

2. **脊点零重叠上限证明**：
   在脊点处有 $\mathrm{AI} = I^* = \frac{P_{\text{peak}}}{B}$，即 $B \cdot \mathrm{AI} = P_{\text{peak}}$，等价于计算耗时等于访存耗时：$T_{\text{comp}} = \frac{W}{P_{\text{peak}}} = \frac{Q}{B} = T_{\text{mem}}$。
   若完全不重叠，总耗时为 $T_{\text{serial}} = T_{\text{comp}} + T_{\text{mem}} = 2 T_{\text{comp}}$，故可达吞吐为：
   $$P_{\text{serial}} = \frac{W}{2 T_{\text{comp}}} = \frac{1}{2} P_{\text{peak}} = 1000\text{ TFLOP/s}$$

{% enddetails %}

{% details 自测思考题 2：用 Little's Law 与 SMEM 预算联合求解流水线深度 %}

**题目**：在 B200（单 SM 峰值 FP16 Tensor Core 算力取 $P_{\text{SM}} \approx 13.5\text{ TFLOP/s}$，每 SM 可用 SMEM 为 $228\text{ KB}$）上，某 1-CTA GEMM Kernel 采用 $B_M = 128, B_N = 128, B_K = 64$ 的 FP16 分块。假设 TMA 从 HBM 加载一个 K 阶段的端到端延迟为 $L_{\text{TMA}} = 550\text{ ns}$。
请计算：(1) 单阶段 MMA 耗时 $T_{\text{MMA}}$ 与完全隐藏 TMA 延迟所需的最小流水线级数 $S_{\min}$；(2) 该分块在 228 KB SMEM 容量下最多能容纳多少级流水线？

**解析**：

1. **单阶段计算量与 MMA 耗时**：
   $$W_{\text{stage}} = 2 \times 128 \times 128 \times 64 = 2{,}097{,}152\text{ FLOPs} \approx 2.097\text{ MFLOPs}$$
   $$T_{\text{MMA}} = \frac{2.097 \times 10^6}{13.5 \times 10^{12}} \approx 155.3\text{ ns}$$
   根据 Little's Law 推导的流水线深度条件：
   $$S_{\min} = 1 + \left\lceil \frac{L_{\text{TMA}}}{T_{\text{MMA}}} \right\rceil = 1 + \left\lceil \frac{550}{155.3} \right\rceil = 1 + \lceil 3.54 \rceil = 5\text{ stages}$$

2. **SMEM 容量核算**：
   单阶段需存储 $A$（$128 \times 64 \times 2 = 16\text{ KB}$）与 $B$（$64 \times 128 \times 2 = 16\text{ KB}$），合计 $32\text{ KB/stage}$。
   在 $228\text{ KB}$ 的 SMEM 预算内（预留少量字节给 `mbarrier` 与 Epilogue 缓冲，按 $\sim 224\text{ KB}$ 计）：
   $$S_{\max} = \left\lfloor \frac{224\text{ KB}}{32\text{ KB}} \right\rfloor = 7\text{ stages}$$
   因 $S_{\max} = 7 \ge S_{\min} = 5$，该配置有充足的 SMEM 余量支持 5～7 级深度流水线，从而在低占用率（1 CTA/SM）下仍能完整隐藏 HBM/TMA 延迟。

{% enddetails %}

{% details 自测思考题 3：五维 Occupancy 约束诊断与盲目压寄存器的反优化陷阱 %}

**题目**：设某 Blackwell Kernel 的单 CTA 配置为：256 线程（$W_{\text{CTA}} = 8$ warps）、每线程 128 个 32-bit 寄存器、每 CTA 消耗 $96\text{ KB}$ SMEM 和 $128\text{ KB}$ TMEM（硬件上限：$N_{\text{CTA,max}} = 32$、$W_{\max} = 64$、$R_{\text{SM}} = 65{,}536$、$S_{\text{SM}} = 228\text{ KB}$、$T_{\text{SM}} = 256\text{ KB}$）。
(1) 计算该 Kernel 的每 SM 最大常驻 CTA 数和理论占用率；
(2) 若工程师强行通过编译器选项将每线程寄存器上限压到 64 个，期望把占用率翻倍，实际会发生什么？

**解析**：

1. **逐项代入五维约束方程**：
   - CTA 槽位上限：$32$；
   - Warp 槽位上限：$\lfloor 64 / 8 \rfloor = 8$；
   - 寄存器上限：$R_{\text{CTA}} = 256 \times 128 = 32{,}768$，故 $\lfloor 65{,}536 / 32{,}768 \rfloor = 2$；
   - SMEM 上限：$\lfloor 228 / 96 \rfloor = 2$；
   - TMEM 上限：$\lfloor 256 / 128 \rfloor = 2$。

   取最小值：$N_{\text{CTA/SM}} = \min(32, 8, 2, 2, 2) = 2\text{ CTAs/SM}$。
   理论占用率为：
   $$\text{Occupancy} = \frac{2 \times 8}{64} = 25\%$$

2. **强行压低寄存器的后果**：
   当每线程寄存器降至 64 时，寄存器项放宽到 $\lfloor 65{,}536 / 16{,}384 \rfloor = 4$，但 **SMEM（$\lfloor 228/96 \rfloor = 2$）与 TMEM（$\lfloor 256/128 \rfloor = 2$）依然把 $N_{\text{CTA/SM}}$ 死死锁在 2**，理论占用率一分未涨（仍是 25%）！与此同时，强行腰斩寄存器会触发严重的 **Register Spilling（寄存器溢出到本地内存/L1/L2/HBM）**，引入大量额外访存流量与停顿周期，反而导致显著的负优化。这印证了优化 Occupancy 前必须先查明所有紧约束资源。

{% enddetails %}
