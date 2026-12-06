本章是整部教材从硬件原语迈向 SOTA Kernel 实战的起点：我们用 TIRx 在 Blackwell GPU 上分三步构建一个完全正确、结构透明的分块 GEMM 基线（`hgemm_v1` $\rightarrow$ `hgemm_v2` $\rightarrow$ `hgemm_v3`）。精学版在完整覆盖原文所有数据通路、代码演进与练习题的基础上，重点展开**分块算术强度（Roofline 量化）**、**TMEM 物理寻址与 `tcgen05` 累加/指令降级**、**`mbarrier` 相位状态机**，以及**同步加载与 Epilogue 写回中的 GMEM 非合并（Uncoalesced）访存放大与 SMEM Bank 数学分析**，帮你提前看透基线 Kernel 的每一个性能瓶颈。

<div class="callout" markdown="1">
**学习导航：阅读 TIRx Kernel 的三维视角**

在逐行追踪步骤 1–3 时，对每一段原语都追问三个问题：
1. **作用域（Scope）**：该操作由单个选举线程（`elect_sync`）、单个 Warp、整个 Warpgroup（128 线程），还是二维 CTA Grid 执行？
2. **布局（Layout）**：数据此刻驻留在哪一级存储（GMEM / SMEM / TMEM / RF），逻辑坐标 $(m, k)$ 或 $(m, n)$ 如何映射到物理偏移、Bank 与 Lane？
3. **派发（Dispatch）**：该分块操作降级为普通标量/向量 LD/ST 指令，还是异步硬件张量指令（`tcgen05.mma` / `tcgen05.ld`）？
</div>

## 1. GEMM 数学约定、数据通路与分块算术强度

### 1.1 问题定义与存储约定

本章采用线性层权重最常见的 **TN 风格（$B$ 预转置为 $N \times K$）** 内存布局：

- $A \in \mathbb{F}_{16}^{M \times K}$，$B \in \mathbb{F}_{16}^{N \times K}$，$D \in \mathbb{F}_{16}^{M \times N}$；
- 逐元素定义为：
$$D[m, n] = \sum_{k=0}^{K-1} A[m, k] \cdot B[n, k]$$
- 矩阵形式等价于 $D = A B^{\top}$，但由于 $B$ 沿 $K$ 维连续存储，Kernel 直接按行读取 $B[n, k]$，运行时无需显式转置。
- $A, B, D$ 存储精度为 `float16`（2 字节），而 Tensor Core 沿 $K$ 维以 `float32`（4 字节）在 TMEM 中累加，以抑制长 $K$ 维归约下的舍入误差漂移。
- 算力吞吐衡量标准（每次 FMA 计为 2 次浮点运算）：

$$\text{TFLOPS} = \frac{2 \times M \times N \times K}{t_{\text{seconds}} \times 10^{12}}$$

### 1.2 Blackwell GEMM 核心数据通路

![Blackwell GEMM 内存数据流：GMEM → SMEM → tcgen05.mma → TMEM → Epilogue（Registers）→ GMEM](/assets/images/memory_dataflow.png)

整条五级数据通路为：

$$\text{GMEM}\ (A, B\ \text{fp16}) \xrightarrow{\text{Load}} \text{SMEM}\ (\text{128B Swizzle}) \xrightarrow{\texttt{tcgen05.mma}} \text{TMEM}\ (\text{fp32}) \xrightarrow{\texttt{tcgen05.ld}} \text{RF}\ (\text{fp32}\!\to\!\text{fp16}) \xrightarrow{\text{Store}} \text{GMEM}\ (D\ \text{fp16})$$

后续两章（TMA、多级流水线、Warp 专业化、2-CTA Cluster）只会改变每一段箭头的**执行引擎与并发重叠方式**，数据流经的存储层级拓扑本身始终保持不变。

### 1.3 分块算术强度（Arithmetic Intensity）与 Roofline 量化推导

为什么必须把 $A$ 和 $B$ 先搬进 SMEM 再计算，而不是直接从 GMEM 喂给计算单元？我们用单个 CTA 负责的输出分块尺寸 $(B_M, B_N, B_K) = (128, 128, 64)$ 做精确的字节与计算量核算：

1. **单个 $K$-tile 迭代的计算量（FLOPs）**：
   $$\text{FLOPs}_{\text{step}} = 2 \cdot B_M \cdot B_N \cdot B_K = 2 \times 128 \times 128 \times 64 = 2{,}097{,}152\ \text{FLOPs} \approx 2.10\ \text{MFLOPs}$$
2. **单个 $K$-tile 迭代的 GMEM $\rightarrow$ SMEM 搬运量（fp16，2 字节/元素）**：
   $$\text{Bytes}_{A} = B_M \cdot B_K \cdot 2 = 128 \times 64 \times 2 = 16{,}384\ \text{B}\ (16\ \text{KB})$$
   $$\text{Bytes}_{B} = B_N \cdot B_K \cdot 2 = 128 \times 64 \times 2 = 16{,}384\ \text{B}\ (16\ \text{KB})$$
   $$\text{Bytes}_{\text{step}} = \text{Bytes}_A + \text{Bytes}_B = 32{,}768\ \text{B}\ (32\ \text{KB})$$
3. **主循环稳态算术强度（忽略单次 Epilogue 写回）**：
   $$\text{AI}_{\text{main}} = \frac{2 \cdot B_M \cdot B_N \cdot B_K}{2 \cdot (B_M B_K + B_N B_K)} = \frac{B_M \cdot B_N}{B_M + B_N}\ \text{FLOP/Byte}$$
   代入 $B_M = B_N = 128$，且注意到 $B_K$ 在分子分母中**完全消去**：
   $$\text{AI}_{\text{main}}(128, 128) = \frac{128 \times 128}{128 + 128} = 64\ \text{FLOP/Byte}$$
4. **计入 Epilogue 写回后的整块算术强度（给定总深度 $K$）**：
   Epilogue 只需在 $K$ 循环结束后将 $D$ 写回 GMEM 一次，字节数为 $2 \cdot B_M \cdot B_N = 32\ \text{KB}$：
   $$\text{AI}_{\text{total}}(K) = \frac{2 B_M B_N K}{2 K (B_M + B_N) + 2 B_M B_N} = \frac{B_M B_N}{B_M + B_N + \frac{B_M B_N}{K}}$$
   当 $K = 64$（步骤 1）时，$\text{AI}_{\text{total}}(64) = \frac{16384}{256 + 256} = 32\ \text{FLOP/Byte}$；当 $K = 4096$ 时，$\text{AI}_{\text{total}}(4096) = \frac{16384}{256 + 4} \approx 63.0\ \text{FLOP/Byte}$。

<div class="callout" markdown="1">
**Roofline 工程洞察：为什么 $128 \times 128$ 还不够，后续需要 2-CTA 与 L2 复用？**

以 Blackwell B200 级别硬件为例，FP16 稠密 Tensor Core 峰值算力约 $2250\ \text{TFLOPS}$，HBM 峰值带宽约 $8\ \text{TB/s}$，硬件算术强度拐点（Ridge Point）为：
$$\text{AI}_{\text{ridge}} = \frac{2250\ \text{TFLOPS}}{8\ \text{TB/s}} \approx 281\ \text{FLOP/Byte}$$
单 CTA $128 \times 128$ 分块的冷缓存算术强度仅为 $64\ \text{FLOP/Byte}$，远低于 $281$！因此要打满 Blackwell Tensor Core，后文优化路线中必须结合两类杠杆：
- **提高逻辑分块尺寸**（2-CTA Cluster 协同 $256 \times 256$ 将单块算术强度翻倍至 $128\ \text{FLOP/Byte}$）；
- **提高 L2 缓存命中率**（持久调度 + Rasterization/Tile Swizzling，使多个共享同一行 $A$ 或同一列 $B$ 的 CTA 在 L2 中命中复用，将等效 HBM 流量再压缩 $3\times \sim 4\times$）。
</div>

### 1.4 六大进阶优化路线总览

本章的基线 Kernel 故意将性能因素剥离，后续章节将依次通过 TIRx 原语叠加以下六项机制：

| 优化阶段 | 核心机制 | 解决基线中的哪一瓶颈 |
|---|---|---|
| **1. TMA 异步搬运** | Blackwell 硬件张量引擎 GMEM $\leftrightarrow$ SMEM | 消除标量线程拷贝指令开销、地址计算与非合并访存 |
| **2. 软件流水线** | 多 Stage SMEM 环形缓冲 + `mbarrier` | 将下一轮 $K$ 搬运与当前轮 `tcgen05.mma` 时间重叠 |
| **3. 持久调度** | 固定 CTA 池 + Tile Scheduler | 消除短生命周期 CTA 启停开销与尾波不均，优化 L2 局部性 |
| **4. Warp 专业化** | Producer / MMA Consumer / Epilogue 解耦 | 消除线程角色切换同步，独立分配寄存器配额 |
| **5. CTA Cluster（2-CTA）** | 双 CTA 协同执行单条更大 `cta_group::2` MMA | 算术强度翻倍，并用 TMA Multicast 减半 $A$/$B$ 访存 |
| **6. 多消费者执行** | 多 MMA Consumer + 多 Epilogue 共享 $B$ 分块 | 进一步扩大 $M$ 维有效分块并隐藏 Epilogue 写回延迟 |

---

## 2. 步骤 1：顺序单分块 GEMM（`hgemm_v1`）深度剖析

步骤 1 固定 `M = N = 128, K = 64`、`Grid = [1, 1]`、`Block = 128`（单个 Warpgroup，4 个 Warp），无循环地完整执行一次 `Allocate → Load → Compute → Writeback → Release`。

### 2.1 `SMEMPool` 物理内存映射与对齐约束

```text
SMEM 字节偏移布局（单 Stage 总计 33,792 Bytes ≈ 33 KB）
┌───────────────────┬──────────────────┬─────────────────────────┬─────────────────────────┐
│ 0 .. 3 (4B)       │ 8 .. 15 (8B)     │ 1024 .. 17407 (16 KB)   │ 17408 .. 33791 (16 KB)  │
│ tmem_addr (u32)   │ mma_bar (u64)    │ Asmem (128×64 fp16)     │ Bsmem (128×64 fp16)     │
│ [控制区]          │ align=8          │ SWIZZLE_128B_ATOM       │ SWIZZLE_128B_ATOM       │
│                   │ (16..1023 保留)  │ align=1024              │ align=1024              │
└───────────────────┴──────────────────┴─────────────────────────┴─────────────────────────┘
```

- **为什么调用 `pool.move_base_to(1024)` 且 `align=1024`？**
  Blackwell 的 `SWIZZLE_128B_ATOM` 描述符要求共享内存基址满足高对齐约束（1024 字节对齐保证低 10 位地址为 0，从而 XOR Swizzle 掩码计算无需处理进位）。将 `tmem_addr`（4B）和 `mma_bar`（8B，需 8B 对齐）放在 `0..1023` 低地址控制区，可避免控制变量与操作数张量在对齐填充上互相干扰。
- **单次分配的 SMEM 字节验证**：
  `Asmem`: $128 \times 64 \times 2 = 16{,}384\ \text{B}$；`Bsmem`: $128 \times 64 \times 2 = 16{,}384\ \text{B}$。二者正好是 1024 字节的整数倍（$16 \times 1024$），因此 `Bsmem` 紧接在偏移 `17408` 处无缝对齐。

### 2.2 TMEM 分配协议、几何地址与 `tcgen05.mma` 降级数学

步骤 1 的初始化段执行了两项关键硬件初始化（仅在 `warp_id == 0` 内）：

1. **`mbarrier.init.shared.b64(mma_bar, 1)`**：仅 `lane_id == 0` 执行，将 `mma_bar` 的预期到达计数（expected arrival count）设为 `1`（对应后续单次 `tcgen05.commit` 产生的 1 次 arrival）。
2. **`tcgen05.alloc.cta_group__1(..., 512)`**：**必须由整个 Warp 0（32 个 Lane 同步对齐）共同调用**，申请 512 列 TMEM，并将其基址写回共享内存 `tmem_addr[0]`。

随后，所有线程执行两条内存栅栏与一次 CTA 同步：
- `T.ptx.fence.proxy.async_.shared__cta()`：确保通用代理（Generic Proxy）对共享内存的写入对异步代理（Async Proxy，包括 Tensor Core / TMA）可见；
- `T.ptx.fence.mbarrier_init.release.cluster()`：发布 `mbarrier.init` 的初始化状态，使其对 Cluster 内的异步到达操作可见；
- `T.cuda.cta_sync()`：确保全部 4 个 Warp 在读取 `tmem_addr[0]` 和使用 `mma_bar` 之前，Warp 0 已完成初始化。

接着通过 `T.cuda.decl_tmem` 将 TMEM 声明为二维逻辑张量：
```python
TileLayout(S[(128, 512) : (1@TLane, 1@TCol)])
```
- **硬件几何**：Blackwell 每个 SM 的 TMEM 物理组织为 **128 条 Lane（行）$\times$ 512 列 $\times$ 32-bit = 256 KB**。
- **本项目切片**：`tmem.sub[:, :BLK_N]` 取前 `128` 列（列号 `0..127`），占用 $128 \times 128 \times 4\ \text{B} = 64\ \text{KB}$（仅占整个 TMEM 容量的 $1/4$；剩余列可在多缓冲累加或 FlashAttention 双 MMA 中分配为第二块累加器）。

再看 MMA 发射段中的 `rearrange` 与 `Tx.apply` 降级过程：

```python
if warp_id == 0:
    if T.cuda.elect_sync():
        Tx.apply(
            T.ptx["tcgen05.mma.cta_group::1.kind::f16"],
            tmem.sub[:, :BLK_N].rearrange("(mr m) (nr n) -> mr nr m n", m=128, n=128),
            Asmem.sub[:, :].rearrange("(mr m) (kr k) -> mr kr m k", m=128, k=16),
            Bsmem.sub[:, :].rearrange("(nr n) (kr k) -> nr kr n k", n=128, k=16),
            instruction_shape=(128, 128, 16), accum=False)
        T.ptx.tcgen05.commit.cta_group__1.mbarrier__arrive__one.shared__cluster.b64(
            mma_bar.ptr_to([0]))
```

让我们把维度展开写透：
- 输出 `tmem[:, :128]` 经 `rearrange` 变为 `(mr=1, nr=1, m=128, n=128)`；
- `Asmem` 形状 `(128, 64)` 经 `rearrange` 变为 `(mr=1, kr=4, m=128, k=16)`；
- `Bsmem` 形状 `(128, 64)` 经 `rearrange` 变为 `(nr=1, kr=4, n=128, k=16)`。

因此，TIRx 编译器将这一条 `Tx.apply` **在编译期展开为 4 条背靠背的硬件 `tcgen05.mma` 指令**（对应 $k_{\text{sub}} \in \{0, 1, 2, 3\}$，分别计算 $K \in [0,16), [16,32), [32,48), [48,64)$）：

| 子指令序号 $k_{\text{sub}}$ | $K$ 维切片 | `accum=False` 时的硬件累加标志 (`idate`/enable-input-d) | `accum=True` 时的硬件累加标志 |
|---:|---|---|---|
| 0 | `[0:16]` | **0（清零覆盖 TMEM）** | **1（从 TMEM 读旧值累加）** |
| 1 | `[16:32]` | **1（累加到 $k_{\text{sub}}=0$ 的结果）** | **1（继续累加）** |
| 2 | `[32:48]` | **1（继续累加）** | **1（继续累加）** |
| 3 | `[48:64]` | **1（继续累加）** | **1（继续累加）** |

<div class="callout" markdown="1">
**关键细节：为什么必须用 `warp_id == 0` + `T.cuda.elect_sync()` 单线程发射？**

Blackwell 的 UMMA（`tcgen05.mma`）采用**单线程异步发射模型**：只需要 CTA 内**恰好 1 个线程**将指令与描述符送入 Tensor Core 队列即可驱动整个 $128 \times 128 \times 16$ 的硬件矩阵乘加。如果 128 个线程都执行 `Tx.apply`，硬件会收到 128 份重复的 MMA 命令（不仅白白浪费 $128\times$ 算力，还会在 `accum=True` 时把累加和错算 128 倍，并触发 128 次 `tcgen05.commit` 彻底破坏 `mbarrier` 计数）。
</div>

### 2.3 Epilogue 写回：TMEM $\rightarrow$ RF 布局、寄存器开销与 GMEM 非合并放大推导

当 `mbarrier_wait` 返回后，所有 4 个 Warp 确认 TMEM 中的 $128 \times 128$ fp32 累加器已经就绪，随后执行：
1. **`T.ptx.tcgen05.fence__after_thread_sync()`**：在线程同步（`mbarrier_wait`）之后、访问 TMEM 之前建立必要的 TMEM 内存序栅栏。
2. **`tcgen05.ld.sync.aligned.32x32b.x128.b32`（`scope="warpgroup"`）**：
   - 将 `tmem[:, :128]` 重塑为 `(4, 32, 128)`，分别对应 `(warp_id, lane_id, col)`；
   - `Dreg_wg` 通过 `TileLayout(S[(128, 128) : (1@tid_in_wg, 1)])` 把第 0 维绑定到 Warpgroup 线程号 `tid_in_wg = warp_id * 32 + lane_id`，第 1 维绑定到每线程私有的寄存器数组 `Dreg[0..127]`；
   - 因此，Warp $w$ 的第 $\ell$ 号 Lane 恰好一次性从 TMEM 第 $32w + \ell$ 号 Lane 读取全部 128 列 32-bit 浮点数（`32x32b.x128` 含义：32 条硬件 Lane 并行，每条 Lane 读 128 个 32-bit 字）。
3. **`T.ptx.tcgen05.wait__ld.sync.aligned()`**：等待异步 TMEM 加载完全落入寄存器文件（RF）。
4. **fp32 $\rightarrow$ fp16 转换与 GMEM 写回**：
   ```python
   for cast_col in T.unroll(128):
       Dreg_f16.sub[:][cast_col] = T.float16(Dreg.sub[:][cast_col])
   m_thr = T.meta_var(m_st + warp_id * 32 + lane_id)
   for store_col in T.unroll(128):
       D.sub[m_thr, n_st : n_st + BLK_N][store_col] = Dreg_f16.sub[:][store_col]
   ```

现在我们从硬件架构师的视角对这段 Epilogue（以及同步 Load）做两项硬核定量审计：

#### 审计 A：寄存器文件（RF）压力
- `Dreg`（128 个 `float32`）：消耗 **128 个 32-bit 寄存器**；
- `Dreg_f16`（128 个 `float16`，通常两两打包为 `half2`）：消耗 **64 个 32-bit 寄存器**；
- 仅这两个局部数组就消耗约 **192 个寄存器/线程**（加上地址与控制寄存器逼近单线程 255 寄存器上限）。在高性能 Kernel 中，通常沿 $N$ 维切分为 2 或 4 批（例如每次 `tcgen05.ld ... x32`），复用小容量寄存器窗口，把寄存器占用从 192 压降至 $\le 64$。

#### 审计 B：GMEM 写回（及同步加载）的非合并访存放大数学证明

在写回循环的第 $c$ 步（`store_col = c`），同一个 Warp $w$ 内的 32 个线程（$\ell = 0, 1, \dots, 31$）同时向全局内存 $D$ 发射一次 2 字节存储指令，第 $\ell$ 号 Lane 的字节地址为：

$$\text{Addr}_D(w, \ell, c) = \text{Base}_D + \Bigl((m_{\text{st}} + 32w + \ell) \cdot N + (n_{\text{st}} + c)\Bigr) \times 2\ \text{Bytes}$$

相邻两个 Lane（$\ell$ 与 $\ell + 1$）在同一条指令中的地址步长（Stride）为：

$$\Delta_{\text{lane}} = \text{Addr}_D(w, \ell + 1, c) - \text{Addr}_D(w, \ell, c) = 2 N\ \text{Bytes}$$

考虑真实规模 $N = 4096$：
- $\Delta_{\text{lane}} = 2 \times 4096 = 8192\ \text{Bytes}$！
- GPU 的全局内存事务最小粒度为 **32-Byte Sector**（4 个 Sector 组成 128-Byte Cache Line）。
- 当 32 个 Lane 以 8192 字节跨度同时写入时，**每个 Lane 落在完全不同的 32B Sector 中**：
  - **有效数据量**：$32\ \text{lanes} \times 2\ \text{B} = 64\ \text{Bytes}$（理想合并时仅需 **2 个 32B Sector**）；
  - **实际触发内存事务**：**32 个独立的 32B Sector = 1024 Bytes**；
  - **写回合并效率**：$\eta_{\text{coalesce}} = \frac{64}{1024} = 6.25\%$，造成高达 **$16\times$ 的带宽放大**！

同理，步骤 1–3 中的同步 GMEM $\rightarrow$ SMEM 加载循环：
```python
for copy_col in T.serial(BLK_K):
    Asmem.sub[:, :][warp_id * 32 + lane_id, copy_col] = A.sub[:, :][warp_id * 32 + lane_id, copy_col]
```
同一条指令中相邻 Lane 的 GMEM 地址步长为 $2 K\ \text{Bytes}$，同样是典型的列跨步非合并访问（当 $K \ge 16$ 且为 16 的倍数时，跨度 $\ge 32\ \text{Bytes}$，32 个 Lane 触发 32 个 Sector，读放大同样高达 $16\times$）。这正是下一章用 **TMA（硬件二维张量搬运引擎）** 替代标量拷贝，以及在后续 Epilogue 优化中引入 **RF $\rightarrow$ SMEM 中转 + TMA Store（或向量化 `st.global.v4` 行合并写回）** 的根本原因！

{% details 深度推导：SMEM 128B Swizzle Bank 映射与同步加载的 Bank 分布检验 %}
在 `SWIZZLE_128B_ATOM` 布局下，`Asmem` 形状为 $(128, 64)$ `float16`，每行恰好 $64 \times 2 = 128\ \text{Bytes}$，分成 8 个 16-Byte（8 个 fp16）原子块 $b \in \{0, 1, \dots, 7\}$。

Swizzle 将逻辑行 $r$、逻辑 16B 块索引 $b = \lfloor \text{col} / 8 \rfloor$ 映射到物理 16B 块索引：
$$b_{\text{phys}}(r, b) = b \oplus (r \bmod 8)$$
由于每个 16B 块跨越 4 个连续的 32-bit SMEM Bank（总计 32 个 Bank，编号 $0\dots 31$），逻辑坐标 $(r, c)$ 的 Bank 编号为：
$$\text{Bank}(r, c) = \Bigl(4 \cdot \bigl(\lfloor c / 8 \rfloor \oplus (r \bmod 8)\bigr) + \lfloor (c \bmod 8) / 2 \rfloor\Bigr) \bmod 32$$

现在检验同步加载循环 `Asmem[32w + lane_id, copy_col]` 中单个 Warp（32 个 Lane，$\ell = 0\dots 31$）在固定 `copy_col = c` 时的 SMEM Bank 冲突情况：
- 当 $\ell$ 遍历 $0\dots 31$ 时，$r \bmod 8 = \ell \bmod 8$ 遍历 $\{0, 1, \dots, 7\}$，每个余数恰好出现 **$32 / 8 = 4$ 次**（例如 $\ell \in \{0, 8, 16, 24\}$ 具有相同的 $r \bmod 8 = 0$）。
- 因此，这 4 个 Lane 计算出的 $b_{\text{phys}}$ 完全相同，且列内偏移 $c \bmod 8$ 相同，所以它们全部落在**同一个 SMEM Bank** 上！
- 整个 Warp 的 32 次 16-bit 写操作仅分布在 8 个不同的 Bank 中，每个 Bank 发生 **4-way Bank Conflict**！
- 反过来，如果采用 **TMA** 或让同一 Warp 的线程沿行内连续写 128-bit 向量（每个线程负责不同 16B 块或不同行的交错排布），32 个 Bank 将被均匀打满，实现 **0 Bank Conflict**。
{% enddetails %}

### 2.4 TMEM 释放协议与完整运行规范

Kernel 退出前必须安全归还 TMEM（否则会污染同一 SM 上后续 CTA 的硬件资源）：
1. `T.cuda.cta_sync()`：确保全部 4 个 Warp 都已执行完 `tcgen05.wait__ld`，不再访问 TMEM；
2. 仅 `warp_id == 0`（32 线程同步）调用：
   - `T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()`：声明本 CTA 不再发起新的 TMEM 分配，允许硬件将分配许可转交给其他待调度 CTA；
   - `T.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(tmem_addr[0], 512)`：释放此前申请的全部 512 列 TMEM。

**编译与验证要点**：
- 通过 `tvm_tirx.tirx.compile(tvm_tirx.IRModule({"main": kernel}), target=Target("cuda"))` 编译后，`ex.mod(A_tensor, B_tensor, D_tensor)` 可直接接收 PyTorch CUDA Tensor；
- 校验采用相对误差 + 绝对误差容限 `torch.testing.assert_close(D_tensor, D_ref, rtol=2e-2, atol=1e-2)`——因为矩阵乘输出幅值随 $\sqrt{K}$ 增长，固定绝对容限在大 $K$ 下必然误报；
- 由于示例复用内部函数名且编译器维护会话状态，**每次运行新版本的 `hgemm_vX` 前需重启 Python 会话**；
- 正式性能报告不能只靠 10 次 CUDA Event 冒烟循环，而应遵循附录 A 的锁频、L2 刷新与独立剖析协议。

---

## 3. 步骤 2：K 维循环累加（`hgemm_v2`）与 `mbarrier` 状态机

步骤 2 解除 $K = 64$ 的限制，引入外层串行设备循环 `for i in T.serial(K_TILES):`（`K_TILES = K // 64`），同时**保持 SMEM 缓冲与 TMEM 累加槽位零增量复用**。

### 3.1 增量差异清单（对比步骤 1）

在 `hgemm_v2` 中，仅增加/修改了 4 处核心逻辑：
1. **分块切片加载**：`A.sub[:, i*BLK_K:(i+1)*BLK_K]` 与 `B.sub[:, i*BLK_K:(i+1)*BLK_K]` 每次读取第 `i` 个 $K$ 切片写入同一块 `Asmem`/`Bsmem`；
2. **动态累加标志**：`accum = (i != 0)`——第 0 轮覆写清零 TMEM，后续轮次持续在 TMEM 原地累加；
3. **屏障相位翻转**：`T.cuda.mbarrier_wait(mma_bar.ptr_to([0]), phase_mma)` 之后紧跟 `phase_mma ^= 1`；
4. **循环尾部栅栏**：`T.cuda.cta_sync()` 确保所有 4 个 Warp 都完成本轮 `mbarrier_wait`，再进入下一轮重写 SMEM 与提交新 MMA。

### 3.2 `mbarrier` 相位翻转状态机时序图

Blackwell 的 `mbarrier` 内部包含一个 1-bit 的当前相位寄存器 `bar.phase`（初始化为 `0`）和一个到达计数器 `pending_arrivals`（初始化为 `1`）。当硬件完成一批 MMA 并在 `tcgen05.commit` 处报告到达时，`pending_arrivals` 归零，硬件自动翻转 `bar.phase ^= 1` 并重载 `pending_arrivals = 1`。

`mbarrier_wait(bar, expected_phase)` 的语义是：**阻塞等待，直到 `bar.phase != expected_phase`**（即屏障离开 `expected_phase`）。

```text
时间轴 ──►
K-iter 0 (accum=False)                      K-iter 1 (accum=True)                       K-iter 2 (accum=True)
──────────────────────────────────────────  ──────────────────────────────────────────  ─────────────────────────────
[软件 phase_mma = 0]                        [软件 phase_mma = 1]                        [软件 phase_mma = 0]
[硬件 bar.phase = 0]                        [硬件 bar.phase = 1]                        [硬件 bar.phase = 0]
  │                                           │                                           │
  ├─ Load A_0, B_0 -> SMEM + cta_sync         ├─ Load A_1, B_1 -> SMEM + cta_sync         ├─ Load A_2, B_2 -> SMEM
  ├─ Warp0.Lane0: tcgen05.mma (x4)            ├─ Warp0.Lane0: tcgen05.mma (x4)            ├─ Warp0.Lane0: tcgen05.mma
  ├─ Warp0.Lane0: tcgen05.commit(mma_bar)     ├─ Warp0.Lane0: tcgen05.commit(mma_bar)     ├─ Warp0.Lane0: commit
  ├─ All warps: wait(mma_bar, 0)              ├─ All warps: wait(mma_bar, 1)              ├─ All warps: wait(mma_bar, 0)
  │    ... Tensor Core 异步计算中 ...           │    ... Tensor Core 异步计算中 ...           │    ... 计算中 ...
  │    [MMA_0 完成! bar.phase: 0 -> 1]        │    [MMA_1 完成! bar.phase: 1 -> 0]        │    [MMA_2 完成! 0 -> 1]
  ├─ wait 返回!                                ├─ wait 返回!                                ├─ wait 返回!
  ├─ phase_mma ^= 1  (0 -> 1)                 ├─ phase_mma ^= 1  (1 -> 0)                 ├─ phase_mma ^= 1  (0 -> 1)
  └─ cta_sync() ─────────────────────────────►└─ cta_sync() ─────────────────────────────►└─ cta_sync() ──► Epilogue
```

| $K$ 迭代轮次 `i` | `accum` 标志 | 传入 `mbarrier_wait` 的 `phase_mma` | 等待前 `bar.phase` | MMA 完成后 `bar.phase` | 翻转后新 `phase_mma` |
|---:|:---:|---:|---:|---:|---:|
| 0 | `False` | 0 | 0 | 1 | 1 |
| 1 | `True` | 1 | 1 | 0 | 0 |
| 2 | `True` | 0 | 0 | 1 | 1 |

{% details 深度推导：漏写 `phase_mma ^= 1` 的静默错误轨迹 & 尾部 `cta_sync()` 的双重必要性 %}
**1. 如果删除 `phase_mma ^= 1` 会发生什么？**
- **第 0 轮（`i = 0`）**：`bar.phase` 初始为 0，`wait(mma_bar, 0)` 正常阻塞直至 `MMA_0` 完成，随后硬件将 `bar.phase` 翻转为 `1`。第 0 轮本身结果正确。
- **第 1 轮（`i = 1`）**：Warp 0 异步发射 `MMA_1` 与 `commit`。此时 `MMA_1` 仍在 Tensor Core 队列中执行，`bar.phase` **仍为 1**。由于 `phase_mma` 没有翻转，所有线程调用 `wait(mma_bar, 0)`——检查条件 `bar.phase (1) != expected (0)` **瞬间成立，等待立刻返回**！
- **灾难性后果**：
  - 若 `K_TILES == 2`，线程立刻进入 Epilogue 执行 `tcgen05.ld`，读出尚未被 `MMA_1` 更新（或部分更新）的 TMEM 脏数据；
  - 若 `K_TILES >= 3`，线程立刻进入 `i = 2` 并覆写 `Asmem`/`Bsmem`，与仍在读取 `Asmem`/`Bsmem` 的 `MMA_1` 形成严重的 **Write-After-Read（WAR）数据竞争**；更糟糕的是，当 `MMA_1` 最终完成把 `bar.phase` 翻回 `0` 后，后续偶奇轮次可能交替出现“提前放行”或“永久死锁”。

**2. 为什么在 `mbarrier_wait` 之后还需要一行 `T.cuda.cta_sync()`？**
细心的读者会问：`mbarrier_wait` 返回不就已经保证 `MMA_i` 读完 `Asmem`/`Bsmem` 了吗？为什么还要额外加一次 `cta_sync()`？
原因有两重：
1. **Warp 间进度不同步导致的屏障相位回绕死锁（Phase Wrap-around Hazard）**：4 个 Warp 退出 `mbarrier_wait` 并不是严格同周期的。如果没有 `cta_sync()`，假设 Warp 0 抢先冲进第 `i+1` 轮，完成了拷贝并发射了 `MMA_{i+1}` 和 `commit`；如果 `MMA_{i+1}` 极快完成并将 `bar.phase` 再次翻回 `phase_mma`，此时恰好被调度延迟的 Warp 3 才刚开始检查第 `i` 轮的 `mbarrier_wait(mma_bar, phase_mma)`，它会看到 `bar.phase == phase_mma` 而**永久卡死**！
2. **与下一轮 Load-to-SMEM 协同**：确保没有任何慢速 Warp 滞留在上一轮，所有 Warp 齐步进入下一轮 SMEM 填充阶段。
{% enddetails %}

---

## 4. 步骤 3：二维空间分块与多 CTA 并行（`hgemm_v3`）

步骤 3 保持 CTA 内部的数据通路、SMEM/TMEM 布局与 $K$ 循环逻辑一字不改，仅将输出矩阵 $D \in \mathbb{R}^{M \times N}$ 划分为 $(M / 128) \times (N / 128)$ 个互不重叠的 $128 \times 128$ 分块，并映射到二维 CUDA Grid。

### 4.1 二维 Grid 坐标与张量切片映射

```text
Grid 维度: [gridDim.x, gridDim.y] = [M // 128, N // 128]

           N 维度 (by = 0, 1, ..., N/128 - 1)
         ┌──────────────┬──────────────┬───────────┐
         │ CTA (0, 0)   │ CTA (0, 1)   │   ...     │  ◄── 同 bx 行共享 A[0:128, :]
M 维度   ├──────────────┼──────────────┼───────────┤
(bx)     │ CTA (1, 0)   │ CTA (1, 1)   │   ...     │  ◄── 同 bx 行共享 A[128:256, :]
         ├──────────────┼──────────────┼───────────┤
         │     ...      │     ...      │ CTA(bx,by)│
         └──────────────┴──────────────┴───────────┘
                ▲              ▲
                │              └── 同 by 列共享 B[128:256, :]
                └── 同 by 列共享 B[0:128, :]
```

对于任意 CTA `(bx, by)`：
- 起始坐标：`m_st = bx * BLK_M`，`n_st = by * BLK_N`；
- 每次 $K$ 迭代加载：
  - `A[m_st : m_st + 128, i*64 : (i+1)*64]`
  - `B[n_st : n_st + 128, i*64 : (i+1)*64]`
- 最终写回：`D[m_st : m_st + 128, n_st : n_st + 128]`。

### 4.2 冗余全局内存流量量化（为什么需要 L2 局部性与 2-CTA Multicast）

在 `hgemm_v3` 中，各个 CTA 完全独立地从 GMEM 加载自己的 $A$ 和 $B$ 分块，未做跨 CTA 显式共享。令 $G_M = M / B_M$，$G_N = N / B_N$：
- 同一行分块上的 $G_N$ 个 CTA（固定 `bx`，遍历所有 `by`）各自独立读取一遍 `A[m_st : m_st + B_M, :]`，导致矩阵 $A$ 在逻辑上被重复请求 **$G_N$ 次**；
- 同一列分块上的 $G_M$ 个 CTA（固定 `by`，遍历所有 `bx`）各自独立读取一遍 `B[n_st : n_st + B_N, :]`，导致矩阵 $B$ 在逻辑上被重复请求 **$G_M$ 次**；
- 在硬件层面，如果相邻调度的 CTA 能同时驻留并在时间上对齐，L2 Cache 可以吸收一部分重复读取；但标准二维 Grid 按线性顺序排布 CTA 时，大矩阵下 L2 容易发生容量驱逐（Thrashing）。下一章与第 14 章将通过 **TMA 异步搬运、Tile Swizzling（L2 友好调度）以及 2-CTA Cluster TMA Multicast（硬件级跨 CTA 共享 SMEM 写入）** 彻底消除这部分冗余流量。

---

## 5. 三版本演进全景对比表

| 维度 | Step 1 (`hgemm_v1`) | Step 2 (`hgemm_v2`) | Step 3 (`hgemm_v3`) |
|---|---|---|---|
| **支持问题规模** | $M=128, N=128, K=64$ | $M=128, N=128, K=64k$ | $M=128p, N=128q, K=64k$ |
| **Grid 形状** | `[1, 1]`（1 个 CTA） | `[1, 1]`（1 个 CTA） | `[M // 128, N // 128]` |
| **SMEM 占用/CTA** | 33 KB（单 Stage） | 33 KB（跨 $K$ 复用） | 33 KB（每 CTA 独立） |
| **TMEM 占用/CTA** | 512 列申请（用前 128 列，64 KB） | 512 列申请（同槽位原地累加） | 512 列申请（每 CTA 独立） |
| **`accum` 参数** | 固定 `False` | `i != 0`（首轮清零，后续累加） | `i != 0` |
| **`mbarrier` 同步** | 单次 `wait(bar, 0)` | 循环 `wait(bar, phase)` + `phase ^= 1` + `cta_sync()` | 同 Step 2 |
| **计算-访存重叠** | 无（完全串行） | 无（每轮 `Load → MMA → Wait` 串行） | 无（仅跨 CTA 粗粒度并行） |
| **主要剩余瓶颈** | 规模受限 + 标量非合并拷贝 | 规模受限 + 串行无流水 + 非合并访存 | 串行无流水 + 非合并 Load/Epilogue + 无跨 CTA 复用 |

---

## 6. 课后练习题与完整解析

以下给出原章全部 3 道练习题的完整工程解答，建议先独立推导再展开核对。

1. 在步骤 1–3 中，CTA 线程会在 MMA 之前将 $A$ 和 $B$ 分块搬运到 SMEM。为什么在 `Tx.apply` 读取这些 SMEM 分块之前，Kernel 必须执行 `T.cuda.cta_sync()`？
2. 在步骤 2 中，如果从 $K$ 维循环中移除 `phase_mma ^= 1` 会发生什么？Kernel 还会等待每一次 MMA 吗，还是后续的等待会过早放行？
3. 当 `M=N=4096` 且 `BLK_M=BLK_N=128` 时，步骤 3 的 Grid 形状是什么，总共启动了多少个 CTA？对于 CTA `(bx, by)`，哪些其他 CTA 会独立地读取相同的 $A$ 分块，哪些会独立地读取相同的 $B$ 分块？当前 Kernel 是否显式共享了这些数据？

{% details 展开查看全部 3 道练习题的完整解答 %}
### 练习 1 解析：为什么 MMA 发射前必须执行 `T.cuda.cta_sync()`（及 `fence.proxy.async`）？

这里存在两层并发冒险，缺一不可：
1. **线程间执行同步（`T.cuda.cta_sync()`）**：$A$ 和 $B$ 的 $128 \times 64$ 分块是由整个 CTA 的全部 128 个线程（4 个 Warp）协作写入 SMEM 的——Warp 0 写第 0–31 行，Warp 1 写第 32–63 行，Warp 2 写第 64–95 行，Warp 3 写第 96–127 行。但发起 MMA 的**只有 Warp 0 中的 1 个选举线程**。如果没有 `T.cuda.cta_sync()`，Warp 0 在写完前 32 行后就会立刻发射 `tcgen05.mma`，此时 Warp 1–3 负责的第 32–127 行可能尚未写入 SMEM，造成严重的 **Read-After-Write（RAW）数据竞争**，Tensor Core 会读取到未初始化或上一轮的陈旧数据。
2. **跨内存代理可见性（`T.ptx.fence.proxy.async_.shared__cta()`）**：在 Blackwell 内存一致性模型中，普通线程对 SMEM 的存储指令属于 **Generic Proxy**，而 `tcgen05.mma` 读取 SMEM 属于 **Async Proxy**。仅有 `cta_sync()` 只能保证线程间执行顺序，配合 `fence.proxy.async.shared::cta` 才能保证所有线程通过 Generic Proxy 写入的 SMEM 数据对 Async Proxy 的 Tensor Core 硬件完全可见。

---

### 练习 2 解析：移除 `phase_mma ^= 1` 的后果

**不会等待每一次 MMA；从第 1 轮（`i = 1`）开始，等待会过早放行。**

具体演化过程：
- 初始化时 `bar.phase = 0`，`phase_mma = 0`。
- **第 0 轮（`i = 0`）**：`mbarrier_wait(mma_bar, 0)` 等待 `bar.phase != 0`。只有当 `MMA_0` 完成并触发 `tcgen05.commit` 到达后，硬件才会将 `bar.phase` 翻转为 `1`，等待才返回。因此第 0 轮正常等待。
- **第 1 轮（`i = 1`）**：发射 `MMA_1` 后，由于 `phase_mma` 仍保持为 `0`，线程调用 `mbarrier_wait(mma_bar, 0)`。此时 `MMA_1` 尚未完成，但 `bar.phase` 依然停留在上一轮遗留的 `1`，满足 `bar.phase (1) != expected (0)`，因此 **`mbarrier_wait` 立即返回，完全不等待 `MMA_1`**！
- 结果是：若 `K_TILES == 2`，Epilogue 会提前读取尚未累加完的 TMEM；若 `K_TILES > 2`，第 2 轮的 Load 会立刻覆写 `MMA_1` 正在读取的 `Asmem`/`Bsmem`，导致结果静默损坏甚至后续轮次因相位失配产生死锁。

---

### 练习 3 解析：`M = N = 4096, BLK_M = BLK_N = 128` 的 Grid 几何与冗余访存

1. **Grid 形状与 CTA 总数**：
   $$\text{gridDim} = \left[\frac{4096}{128},\ \frac{4096}{128}\right] = [32,\ 32]$$
   总共启动 $32 \times 32 = 1024$ 个 CTA。
2. **独立读取相同 $A$ 分块的 CTA 集合**：
   对于 CTA `(bx, by)`，所有具有**相同 `bx`、不同 `by`** 的其他 31 个 CTA，即集合：
   $$\{(bx,\ y) \mid y \in \{0, 1, \dots, 31\},\ y \neq by\}$$
   都会独立读取相同的 $A$ 行条带 `A[bx*128 : (bx+1)*128, :]`（整个 $A$ 矩阵被重复请求 $32\times$）。
3. **独立读取相同 $B$ 分块的 CTA 集合**：
   所有具有**相同 `by`、不同 `bx`** 的其他 31 个 CTA，即集合：
   $$\{(x,\ by) \mid x \in \{0, 1, \dots, 31\},\ x \neq bx\}$$
   都会独立读取相同的 $B$ 行条带 `B[by*128 : (by+1)*128, :]`（整个 $B$ 矩阵同样被重复请求 $32\times$）。
4. **是否显式共享**：
   **没有**。步骤 3 中每个 CTA 独立分配自己的 SMEM 并各自从 GMEM 加载数据，不存在跨 CTA 的显式数据共享（只能被动依赖 L2 缓存的隐式复用）。显式跨 CTA 共享将在后续的 **2-CTA Cluster + TMA Multicast** 章节中引入。
{% enddetails %}
