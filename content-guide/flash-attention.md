<div class="callout" markdown="1">

**精学导航：从 GEMM 到 Blackwell FlashAttention-4 的架构跃迁**

如果说 Blackwell GEMM 是把 **TMA → SMEM → `tcgen05.mma` → TMEM → Epilogue** 打造成一条笔直的硬件高速公路，那么 FlashAttention-4（FA4）则是在两条高速矩阵乘（`QKᵀ MMA` 与 `PV MMA`）之间强行嵌入了一座**片上非线性转换枢纽（在线 Softmax + 条件重缩放）**。读懂本章的关键在于抓牢四条硬件级主线：
1. **数学不变量**：延迟重缩放（Delayed Rescaling，$\tau=8$）如何在不破坏 Softmax 精确性的前提下，把绝大多数 `O` 的 TMEM 往返访问直接砍掉；
2. **执行单元协同**：为何仅靠 `exp2` 仍会卡死在 MUFU 吞吐瓶颈上，以及如何把指数求值拆给 **MUFU + FP32 FMA 三次多项式**并发消化；
3. **存储时空复用**：512 列 TMEM 如何在不增加 1 比特容量的前提下，让 `P0/P1` 复写 `S0/S1` 的后半区，并靠 `K_SPLIT`（96+32 / 64+64）实现两段 PV MMA 提前点火；
4. **结构零拷贝特化**：因果掩码的块级跳过与位掩码谓词化（`mask_r2p`），以及 GQA 如何借 TMA 4D 视图把多个查询头无痛折叠进 `128 × 128` 矩阵行维度。

</div>

## 1. 算法本质：在线 Softmax 与延迟重缩放的严格推导

标准自注意力对长度为 $L$、头维度为 $d$ 的单头输入 $Q, K, V \in \mathbb{R}^{L \times d}$ 计算：

$$O = \mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d}}\right)V$$

若显式物化分数矩阵 $S = QK^{\top} \in \mathbb{R}^{L \times L}$，仅 fp32 存储就需 $4L^2$ 字节（当 $L=16384$ 时单头即达 $1\text{ GiB}$），HBM 读写带宽立刻成为二次方增长的绝对瓶颈。FlashAttention 固定一个查询块 $Q_{\text{block}} \in \mathbb{R}^{B_M \times d}$，流式遍历键/值块 $(K^{(t)}, V^{(t)}) \in \mathbb{R}^{B_N \times d}$，每行仅维护三个片上状态：指数参考基准 $r_i$、未归一化分母 $\ell_i$（`row_sum`）与未归一化输出累加器 $o_i$（`O`）。

### 1.1 Base-2 改写与延迟重缩放不变量证明

硬件无原生自然指数指令，仅提供以 2 为底的快速近似指令 `ex2.approx.ftz.f32`。令缩放系数：

$$\alpha = \frac{\log_2(e)}{\sqrt{d}} \quad (\text{代码变量 } \texttt{scale\_log2})$$

则任意分数 $s_{ij} = q_i \cdot k_j$ 相对参考基准 $r_i$ 的权重精确等价于：

$$p_{ij} = \exp\!\left(\frac{s_{ij} - r_i}{\sqrt{d}}\right) = 2^{(s_{ij} - r_i)\alpha}$$

设已处理前 $t-1$ 个 K/V 块（键索引集合 $\mathcal{J}_{t-1}$），且归纳假设当前状态满足**相对参考基准 $r_{\mathrm{old}}$ 的精确不变量**：

$$\ell_i^{(t-1)} = \sum_{j \in \mathcal{J}_{t-1}} 2^{(s_{ij} - r_{\mathrm{old}})\alpha}, \qquad o_i^{(t-1)} = \sum_{j \in \mathcal{J}_{t-1}} 2^{(s_{ij} - r_{\mathrm{old}})\alpha} v_j$$

注意：**该不变量并不要求 $r_{\mathrm{old}}$ 等于历史精确最大值 $m_i^{\max}$！** 只要分子 $o_i$ 与分母 $\ell_i$ 使用同一个 $r_{\mathrm{old}}$，最终相除 $o_i / \ell_i$ 时公因子 $2^{-r_{\mathrm{old}}\alpha}$ 严格约去。

现在进入第 $t$ 个 K/V 块，测得块内行最大值 $m_{\mathrm{block}} = \max_{j \in \mathcal{B}_t} s_{ij}$，构造候选基准与 base-2 域有符号差值：

$$r_c = \max(r_{\mathrm{old}}, m_{\mathrm{block}}), \qquad \delta = (r_{\mathrm{old}} - r_c)\alpha \le 0$$

FA4 引入阈值 $\tau = \log_2(256) = 8$（`rescale_threshold = 8.0`），分两种分支维持上述不变量：

1. **分支 A（延迟重缩放，$\delta \ge -8$）**：保持 $r_{\mathrm{new}} = r_{\mathrm{old}}$，令 $a_{\mathrm{scale}} = 1$。当前块权重直接按旧基准求值 $p_{ij} = 2^{(s_{ij} - r_{\mathrm{old}})\alpha}$，直接累加：
   $$\ell_i^{(t)} = \ell_i^{(t-1)} + \sum_{j \in \mathcal{B}_t} p_{ij}, \qquad o_i^{(t)} = o_i^{(t-1)} + \sum_{j \in \mathcal{B}_t} p_{ij} v_j$$
   **不变量显然保持**，且**完全无需触碰 TMEM 中的旧 $o_i^{(t-1)}$**。
2. **分支 B（触发重缩放，$\delta < -8$）**：切换基准 $r_{\mathrm{new}} = r_c$，计算转换因子 $a_{\mathrm{scale}} = 2^{\delta} = 2^{(r_{\mathrm{old}} - r_c)\alpha}$。由指数律：
   $$2^{(s_{ij} - r_c)\alpha} = 2^{(s_{ij} - r_{\mathrm{old}})\alpha} \cdot 2^{(r_{\mathrm{old}} - r_c)\alpha} = 2^{(s_{ij} - r_{\mathrm{old}})\alpha} \cdot a_{\mathrm{scale}}$$
   先将旧状态乘以 $a_{\mathrm{scale}}$，再叠加新块贡献：
   $$\ell_i^{(t)} = a_{\mathrm{scale}}\,\ell_i^{(t-1)} + \sum_{j \in \mathcal{B}_t} 2^{(s_{ij} - r_c)\alpha}, \qquad o_i^{(t)} = a_{\mathrm{scale}}\,o_i^{(t-1)} + \sum_{j \in \mathcal{B}_t} 2^{(s_{ij} - r_c)\alpha} v_j$$
   合并求和区间 $\mathcal{J}_t = \mathcal{J}_{t-1} \cup \mathcal{B}_t$，不变量在新基准 $r_c$ 下依然严格成立。

<div class="callout" markdown="1">

**硬件精度视角：为什么阈值 $\tau$ 恰好取 $8$ 而不是 $16$ 或 $2$？**

- **上界约束（防 FP16 溢出）**：Softmax 算出的 $P$ 必须从 FP32 转为 **FP16** 写回 TMEM 供 `tcgen05.mma` 消费。FP16 最大有限正规数为 $65504 \approx 2^{16}$。当 $-\delta \le 8$ 时，保留旧基准会导致当前块最大权重达到 $p_{\max} = 2^{-\delta} \le 2^8 = 256$，距离 FP16 上溢线仍有足足 $8$ bit 指数余量（$256 \ll 65504$）；若 $\tau$ 逼近 $16$，极易产生 `inf` 导致整行 `NaN`。
- **下界约束（防频繁 TMEM 往返）**：基础在线 Softmax 等价于 $\tau = 0$，只要新块最大值比旧值大哪怕 $10^{-5}$ 就会触发一次代价高昂的 `O` 重缩放（TMEM → 寄存器 → 乘法 → TMEM）。取 $\tau = 8$ 允许 $256\times$ 的局部波动而不重缩放，实测可跳过绝大部分迭代的校正数据通路。
- **全掩码 `-inf` 保护与 LSE 还原**：若某行迄今所有键都被因果掩码盖掉，则 $r_{\mathrm{new}} = -\infty$，直接算 $S - r_{\mathrm{new}}$ 会触发 $(-\infty)-(-\infty)=\text{NaN}$。因此引入 `row_max_safe = 0 if new_ref == -inf else new_ref`，使 $2^{-\infty} = 0$。全部块结束后，即使最终 $r_i \ne m_i^{\max}$，训练反向所需的对数求和指数仍可无损还原：
  $$\mathrm{LSE}_i = \ln\!\left(\sum_{j} \exp\!\left(\frac{s_{ij} - r_i}{\sqrt{d}}\right)\right) + \frac{r_i}{\sqrt{d}} = \ln(\mathrm{row\_sum}_i) + \frac{r_i}{\sqrt{d}}$$
  （注：当前前向参考内核仅写出 `O`，不写 `LSE`。）

</div>

### 1.2 两级条件重缩放过滤器与 TMEM 带宽节省量化

在真实硬件上，延迟重缩放与 Warp 级投票构成**两级过滤器**：

| 过滤层级 | 硬件指令 / 机制 | 作用域 | 触发条件 |
|---|---|---|---|
| **一级（逐行过滤）** | `if acc_scale_ >= -8.0: acc_scale = 1.0` | WG0/WG1 单线程（1 行） | 单行新旧基准差在 8 个 base-2 指数单位内 |
| **二级（Warp 级跳过）** | `T.ptx.vote_sync.any.pred(any_needs_rescale, acc_scale < 1.0, 0xFFFFFFFF)` | WG2 单个 Warp（32 行） | 该 Warp 负责的全部 32 行均满足 `acc_scale == 1.0` |

一旦 `any_needs_rescale == 0`，该 WG2 Warp 直接跳过整个 TMEM 回读与写回循环——每个被跳过的 Warp 省去 $32 \text{ 行} \times 128 \text{ 列} \times 4\text{ B} \times 2\text{ (读+写)} = 32\text{ KiB}$ 的 TMEM 往返流量（整个 WG2 4 个 Warp 合计省去 **$128\text{ KiB}$ / 迭代**）与 $4096$ 次 FP32 乘法！

**工程铁律**：跳过数据通路**绝对不能**跳过同步协议。即便 `any_needs_rescale == 0`，WG2 的每个 Warp 仍必须执行 `p_o_rescale.arrive(i_q)` 与 `softmax_corr.empty.arrive(1 - i_q)`，否则 PV MMA 或另一个 Softmax Warpgroup 将永久死锁。

---

## 2. MUFU `exp2` 瓶颈分析与 FMA 三次多项式并发重叠

将自然指数写成 `exp2` 只是代数恒等变形，**并未消除指数计算吞吐瓶颈**。在 Blackwell SM 上，Tensor Core 的算力相对于特殊函数单元（MUFU，执行 `ex2.approx.ftz.f32`）极度膨胀：

### 2.1 算力失衡的定量拆解

以单个 `128 × 128` 分数 Tile（`HEAD_DIM = 128`）处理一个 K/V 块为例：
- **两次 `tcgen05.mma` 的总 FLOPs**：
  $$\text{FLOPs}_{\text{MMA}} = \underbrace{2 \times 128 \times 128 \times 128}_{QK^\top} + \underbrace{2 \times 128 \times 128 \times 128}_{PV} = 8{,}388{,}608\text{ FLOPs}$$
- **中间 Softmax 的指数求值次数**：
  $$N_{\exp} = 128 \times 128 = 16{,}384\text{ 次}$$
- **MUFU 与 Tensor Core 的吞吐比失配**：在 Blackwell 架构上，FP16 Tensor Core 算力相较 Hopper 再次倍增，而每 SM 的 MUFU 吞吐并未等比例扩容（单周期全 SM 仅能消化极少量 `ex2` 指令），而 FP32 FMA 流水线（CUDA Core）在 Softmax 期间则处于大量空闲状态！若全部 $16{,}384$ 个元素都挤在 MUFU 队列中，Softmax 的延迟将彻底超出两次 MMA 的执行时间，导致 Tensor Core 周期性饿死（stall）。

### 2.2 FMA 三次多项式近似原理与 TIRx 分流策略

为了同时榨干 **MUFU 流水线** 与 **FP32 FMA 流水线**，FA4 将每个元素 $x = (s_{ij} - r_i)\alpha$ 的 $2^x$ 求值按比例分流：
- **路径 1（MUFU 硬件指令）**：直接发射 `T.exp2(x)`（`ex2.approx.ftz.f32`）；
- **路径 2（FMA 软件模拟 `ex2_emulation_tile`）**：将输入拆分为整数部分 $k = \lfloor x \rfloor$ 与小数部分 $u = x - k \in [0, 1)$，利用 IEEE-754 浮点指数域特性合成 $2^k$，并对 $2^u$ 在 $[0, 1)$ 上采用霍纳法则（Horner's scheme）展开三次极小极大（minimax）多项式：
  $$2^x = 2^k \cdot 2^u \approx 2^k \cdot \Big(c_0 + u\big(c_1 + u(c_2 + u c_3)\big)\Big)$$
  全程仅消耗 FP32 FMA 与整数位操作，完全不占用 MUFU 发射槽！

审视 TIRx 源码中的实际分流谓词（每行 128 列拆为 4 个 32 列片段 `frag_idx ∈ {0,1,2,3}`，每对 2 个元素循环 `i ∈ [0, 16)`）：

```python
if (i * 2 % 16 < 16 - 2 * emu_pairs or frag_idx >= 3
        or frag_idx < emu_start or apply_mask):
    s_chunk_local[idx] = T.exp2(s_chunk_local[idx])
    s_chunk_local[idx + 1] = T.exp2(s_chunk_local[idx + 1])
else:
    ex2_emulation_tile(s_chunk_local, idx, 2)
```

这四个 `or` 条件个个暗藏硬件微架构巧思：
1. **周期交错配比（`i * 2 % 16 < 16 - 2 * emu_pairs`）**：在每 16 个连续元素（8 对）中，前 `8 - emu_pairs` 对走 MUFU，后 `emu_pairs` 对走 FMA 多项式。交错排布让硬件指令发射器在每个 16 元素窗口内同时向 MUFU 与 FMA 两个独立管线背靠背派发指令，最大化双发射/乱序重叠。
2. **首尾片段限制（`frag_idx < emu_start or frag_idx >= 3`）**：最后一个 32 列片段（`frag_idx == 3`）直接走低延迟硬件 `exp2`，避免临近写回 `P` 尾声时拖长多项式指令链，加速触发 `p_ready_2`。
3. **掩码块回退（`or apply_mask`）**：跨越因果边界的块包含大量 `-inf` 元素。硬件 `ex2.approx(-inf)` 原生返回 `0.0`，无需分支判断；而多项式模拟对 `-inf` 做减法/整数转换会产生 `NaN`。因此含掩码块全部安全回退至硬件 `exp2`。

---

## 3. Warp 角色分工、寄存器重分配与完整数据流

Blackwell CTA 包含 **4 个 Warpgroup（共 16 个 Warp，512 个线程）**，每个角色高度特化，并通过 `setmaxnreg` 打破传统“每线程均分寄存器”的硬件牢笼。

### 3.1 静态角色矩阵与 `setmaxnreg` 寄存器账本

| 线程组 | 角色 | 每线程寄存器上限 | 组内总寄存器 | 核心硬件通路 |
|---|---|---:|---:|---|
| **WG0**（128 线程） | Q stage 0 Softmax（因果模式兼 Epilogue） | **200** | 25,600 | `tcgen05.ld` + MUFU/FMA + `tcgen05.st` |
| **WG1**（128 线程） | Q stage 1 Softmax（因果模式兼 Epilogue） | **200** | 25,600 | `tcgen05.ld` + MUFU/FMA + `tcgen05.st` |
| **WG2**（128 线程） | O 校正（非因果模式兼 Epilogue） | **64** | 8,192 | `tcgen05.ld` + FP32 Mul + `tcgen05.st` |
| **WG3**（128 线程） | Warp 0: MMA / Warp 1: TMA Load / Warp 2: TMA Store | **48** | 6,144 | 单当选线程发射 TMA / `tcgen05.mma` |
| **CTA 合计（512 线程）** | — | — | **65,536** | **精准吃满单 SM 全部 65,536 个 32-bit 寄存器！** |

**为何必须动态重分配？**
WG0/WG1 每个线程独占分数矩阵一整行（`128` 个 fp32 值，仅 `s_chunk_buf` 就吃掉 **128 个寄存器**，再加上 64 个打包 fp16 的 `p_chunk_buf` 寄存器以及累加/临时变量，刚性需求逼近 200 寄存器/线程）。如果不做特化、给全部 512 线程统一分配 200 寄存器，总需求将高达 $512 \times 200 = 102{,}400 > 65{,}536$，直接触发海量寄存器溢出（spill to local memory）或无法启动 CTA！通过把纯指令发射角色 WG3 压到 48、轻量化校正角色 WG2 压到 64，省出的寄存器额度恰好补齐 WG0 与 WG1 的缺口：

$$128 \times (200 + 200 + 64 + 48) = 128 \times 512 = 65{,}536$$

### 3.2 端到端 Tile 原语与内存层级全景

与标准 GEMM 相比，FA4 多出了 **Softmax 回读/写回 TMEM**、**带 TMEM 左操作数的 PV MMA** 以及 **WG2 的 TMEM 往返重缩放** 三条新通路：

| 阶段 | 数据搬运 / 计算路径 | TIRx 关键原语 | 是否为 FA4 新增（相对 GEMM） |
|---|---|---|---|
| **Load Q/K/V** | GMEM → SMEM | `cp.async.bulk.tensor.4d...`（TMA 4D） | 否（但 Q 采用 GQA 4D 打包视图） |
| **QKᵀ MMA** | SMEM(Q, K) → TMEM(`S`) | `tcgen05.mma.cta_group::1.kind::f16` (`accum=False`) | 否 |
| **Softmax 读** | TMEM(`S`) → 寄存器(`s_chunk_buf`) | `tcgen05.ld.sync.aligned.32x32b.x32.b32` × 4 | **是**（4 次 32 列分片读满 128 列） |
| **Softmax 写** | 寄存器(`p_chunk_buf`) → TMEM(`P` fp16) | `tcgen05.st.sync.aligned.32x32b.x16.b32` × 4 + `wait::st` | **是**（拆为 `P_SPLIT_Q` 与 `4-P_SPLIT_Q` 两批） |
| **PV MMA** | TMEM(`P`) + SMEM(`V`) → TMEM(`O`) | `tcgen05.mma...` (`b_major="mn"`, 两段 `K_SPLIT`) | **是**（A 操作数直接来自 TMEM！） |
| **Correction** | TMEM(`O`) → 寄存器 → TMEM(`O`) | `tcgen05.ld` / `*= acc_scale` / `tcgen05.st`（条件执行） | **是**（Warp 级 `vote_sync.any` 门控） |
| **Epilogue** | TMEM(`O`) → 寄存器 → SMEM(`O_smem`) → GMEM | `tcgen05.ld` + 除以 `row_sum` + fp16 转换 + TMA Store | 类似 GEMM（多了逐行归一化） |

<div class="callout" markdown="1">

**论文原版 vs. 当前 TIRx 实现的两处关键工程差异**

1. **WG0/WG1 指数交错屏障（`bar_s0_s1_sequence`）**：论文中显式插入屏障错开 WG0 与 WG1 的指数高密段，避免双 Warpgroup 同时冲击 MUFU；当前 `flash_attention4_tileop.py` 保留了代码框架但默认 `USE_S0_S1_BARRIER=False`。
2. **统计量通信介质**：论文借用空闲 TMEM 传递缩放统计量；当前 TIRx 实现改用 **SMEM 邮箱 `sScale`** 配合硬件命名 Barrier（`T.ptx.bar.arrive` / `T.ptx.bar.sync`）与 `softmax_corr.empty` 实现双向握手。因果特化版本把最终 Epilogue 搬进 WG0/WG1 内部，因此省去了最后一次 `row_sum` 邮箱传递。

</div>

---

## 4. TMEM 物理列布局与 `S`/`P` 零额外空间复用

每个 CTA 申请了完整的 **128 行 × 512 物理列** TMEM（每个单元格 32 bit，每行共 $512 \times 32 = 16{,}384$ bits）。光是为两个 Q 阶段存放 fp32 的 `S0, S1` 与 `O0, O1`，就已经恰好把 512 列吃干抹净：

$$2 \text{ stages} \times (128 \text{ cols for } S + 128 \text{ cols for } O) = 512 \text{ physical columns}$$

**那么 `P0` 和 `P1` 放哪里？答案是：利用 `tmem.view("float16")` 在时间维度上原位覆写 `S0` 与 `S1` 的后半区！**

### 4.1 比特级列映射公式推导

`tmem_as_f16 = tmem.view("float16")` 不申请任何新内存，只是把每行的 512 个 32-bit 物理列重新索引为 1024 个 16-bit 逻辑槽位：

$$\text{fp16 逻辑列 } c \;\longmapsto\; \text{物理列 } p = \left\lfloor \frac{c}{2} \right\rfloor \quad (\text{槽位 } 2p \text{ 占低 16 位，} 2p+1 \text{ 占高 16 位})$$

源码对视图执行重排：
- `S_region = tmem.rearrange("m (s n) -> s m n", n=128)` → 切为 4 个 128 物理列区段（`s=0,1` 给 `S0,S1`；`s=2,3` 别名给 `O0,O1`）。
- `P_region = tmem_as_f16.rearrange("m (s two n) -> s two m n", two=2, n=128)` → 每 256 个 fp16 槽位（即 128 物理列）一分为二，`two=1` 恰好选中高半区（逻辑起始偏移 `+128`）：
  - **Stage 0（`P0`）**：`P_region[0, 1, :, n]` → `tmem_as_f16[:, 128 + n]` → 物理列 $64 + \lfloor n/2 \rfloor \in [64, 128)$，精准覆盖 `S0` 后半区！
  - **Stage 1（`P1`）**：`P_region[1, 1, :, n]` → `tmem_as_f16[:, 384 + n]` → 物理列 $192 + \lfloor n/2 \rfloor \in [192, 256)$，精准覆盖 `S1` 后半区！

![S、P 和 O 槽位共享同一份 TMEM 分配](/assets/images/tmem_layout_v3.png)

| 区域 | 数据类型与宽度 | 逻辑视图表达式 | 占用物理列（32-bit 单元） | 冲突与保护关系 |
|---|---|---|---:|---|
| `S0` | 128 × fp32 | `S_region[0, :, :]` | `[0, 128)` | 与 `P0` 共享 `[64, 128)` |
| `P0` | 128 × fp16 | `P_region[0, 1, :, :]` | `[64, 128)` | 须等 `S0` 全部 `tcgen05.ld` 完毕后才可覆写 |
| `S1` | 128 × fp32 | `S_region[1, :, :]` | `[128, 256)` | 与 `P1` 共享 `[192, 256)` |
| `P1` | 128 × fp16 | `P_region[1, 1, :, :]` | `[192, 256)` | 须等 `S1` 全部 `tcgen05.ld` 完毕后才可覆写 |
| `O0` | 128 × fp32 | `O_region[2, :, :]` | `[256, 384)` | 独立独占，跨所有 K/V 块持续驻留 |
| `O1` | 128 × fp32 | `O_region[3, :, :]` | `[384, 512)` | 独立独占，跨所有 K/V 块持续驻留 |

### 4.2 防止别名区踩踏的三道硬件时序锁

由于 `S` 与 `P` 共享物理比特，仅靠源码书写顺序完全无法防止异步硬件乱序踩踏，必须由三条硬性链条首尾咬合：
1. **写 `S` → 读 `S`（RAW）**：QKᵀ MMA 通过 `tcgen05.commit` 绑定 `s_ready`；Softmax 等待 `s_ready` 后执行四次 `tcgen05.ld` + `tcgen05.wait__ld`，确保 128 列分数已全部落入线程寄存器，之后 `S` 的物理比特才彻底失效。
2. **写 `P` → 读 `P`（RAW）**：Softmax 执行 `tcgen05.st` 写 `P` 后，必须先调 `tcgen05.wait__st` 确保异步存储真正落地 TMEM，再向 `p_o_rescale` / `p_ready_2` 报告到达；PV MMA 等待对应 Barrier 后再读 `P`。
3. **读 `P` → 下一轮写 `S`（WAR）**：下一轮 QKᵀ MMA 与本轮 PV MMA 均由 **WG3 warp 0 的同一个当选线程** 按固定 `tcgen05` 序列发射，硬件 `tcgen05` 管线结合编译器降级保留的依赖确保：本轮 PV MMA 读完 `P` 之前，下一轮 QKᵀ MMA 绝不覆写同一 Q 阶段的 `S`。

---

## 5. 双 MMA 流水线交错、Barrier 状态机与 SMEM 邮箱握手

理解 FA4 并行性能的核心，是将**正确性依赖图（Barrier Handoff）**与**时序重叠图（Pipeline Timeline）**分开审视。

### 5.1 两次 MMA 的闸门条件与 `K_SPLIT` 提前点火

![QKᵀ MMA 等待 Q 和 K；两段 PV MMA 分别等待对应的 P 和 V 范围以及 O 就绪](/assets/images/flash_attention_main_handoff.png)

为什么要把 `P(128×128) @ V(128×128)` 拆成两段？
Softmax 以 4 个 32 列分片把 `P` 写回 TMEM。如果不拆分，Tensor Core 必须干等到全部 4 个分片都 `tcgen05.wait__st` 完成才能启动 PV MMA。拆分后：
- **非因果路径（`K_SPLIT = 96`，即 `96 + 32`）**：Softmax 写完前 **3 个分片（96 列）** 立刻 `wait__st` 并 `p_o_rescale.arrive(wg_id)`；此时只要 WG2 也完成了 `O` 准备（贡献另 128 次到达，总计 **256 次到达**）且 `kv_load.full` 确认 V 已在 SMEM，PV MMA 立即点火执行前 6 个 `MMA_K=16` 步！与此同时，Softmax 并发写完最后 1 个 32 列分片并通过 `p_ready_2`（**128 次到达**）放行第二段 `accum=True` 的 MMA（无需再等 `kv_load.full`）。
- **因果路径（`K_SPLIT = 64`，即 `64 + 64`）**：因果块因含掩码判断与不同的指令节奏，将切分点前移至前 **2 个分片（64 列）**，进一步提前 PV MMA 的点火时机。

### 5.2 Softmax 与 WG2 的双向邮箱握手（含双阶段交错）

![Softmax 与 WG2 通过命名就绪 Barrier 与空槽归还 Barrier 复用同一个 SMEM 邮箱](/assets/images/flash_attention_softmax_correction.png)

Softmax 与 WG2 共享 SMEM 缓冲区 `sScale` 传递逐行 `acc_scale`（以及非因果末尾的 `row_sum`），其双向协议为：
- **数据就绪边（Softmax → WG2）**：使用无显式相位参数的**硬件命名 Barrier**（`T.ptx.bar.arrive` / `T.ptx.bar.sync`）。
  - 当 `GQA_RATIO != 1` 时，每个 Q 阶段使用 **1 个 256 线程命名 Barrier**（整个 Softmax WG + 整个 WG2）；
  - 当 `GQA_RATIO == 1` 时，细化为 **4 个 64 线程命名 Barrier**，让 Softmax WG 与 WG2 对应的 32 线程 Warp 两两配对同步，降低全组同步拖尾！
- **空槽归还边（WG2 → Softmax）**：使用带相位奇偶翻转的 `MBarrier`——`softmax_corr.empty`（期望 128 次到达）。
- **关键微架构细节——跨阶段交替放行**：在稳态校正循环中，WG2 处理完阶段 `i_q` 后，调用的是 `softmax_corr.empty.arrive(1 - i_q)` 而非 `i_q`！这种交叉释放强制 WG0 与 WG1 按严格的 `stage 0 ↔ stage 1` 节奏交替前进，防止两个 Softmax Warpgroup 失步堆积；唯独在非因果收尾读完最终 `row_sum` 后，WG2 才归还同阶段 `i_q` 的槽位。首块虽然没有旧 `O`，双方依然走一遍空握手以维持相位严格对齐。

### 5.3 多深度异步流水线与时间线重叠

FA4 内部并非单一流水线深度，而是三条解耦的循环队列：
- **Q 流水线（深度 2）**：双阶段 `Q0/Q1` 绑定 `WG0/WG1`，令两个 Q Tile 始终错峰推进；
- **KV 流水线（深度 3）**：K 与 V 按**逆序**（`n-1, n-2, ..., 0`）流经 3 个 SMEM 槽位，同一份 K/V 块供 `Q0` 和 `Q1` 复用两次，显著放大算术强度；
- **TMEM 流水线（深度 2）**：两套 `S/P/O` 槽位独立翻转局部 `phase_tmem`。

![FA4 流水线中 TMA 加载、QKᵀ 与 PV MMA、Softmax、校正与 TMA 存储的重叠执行](/assets/images/flash_attention_pipeline_v2.png)

将图中的稳态循环抽丝剥茧，可以看到 WG3 warp 0 对 Tensor Core 的**交错排程（Interleaved Dual-MMA Schedule）**如何把 Softmax 与校正延迟彻底藏在两类 MMA 的缝隙里：

```text
时间推进 ──────────────────────────────────────────────────────────────────────────────►
WG3-Load  : [Q0] [K n-1] [Q1] [V n-1] [K n-2]      [V n-2]      [K n-3] ...
WG3-MMA   :      [QK: Q0·K n-1] [QK: Q1·K n-1] [PV: P0·V n-1] [QK: Q0·K n-2] [PV: P1·V n-1] [QK: Q1·K n-2] ...
WG0 (Q0)  :                     [Softmax S0→P0]               [等待 S0']     [Softmax S0'→P0'] ...
WG1 (Q1)  :                                    [Softmax S1→P1]                              [Softmax S1'→P1'] ...
WG2 (Corr): [pre-release O0/O1]                               [Corr O0]      [Corr O1]      ...
```

观察上述排程的精妙之处：
1. **为何首轮要 `pre-release O0/O1`？** 第一块进入时 TMEM 里还没有历史 `O`，WG2 在主循环启动前直接提前向两个 `p_o_rescale` 槽位各贡献 128 次到达，使首次 `P0·V[n-1]` 与 `P1·V[n-1]` 只要等到 `P` 写回即可立即以 `accum=False` 初始化 `O0/O1`。
2. **为何交错发射 `PV(P0)` → `QK(Q0, K_next)` → `PV(P1)` → `QK(Q1, K_next)`？** 当 Tensor Core 正在做 `QK: Q1·K[n-1]` 时，WG0 正忙着把刚产出的 `S0` 算成 `P0`；当 `P0` 写回前 `K_SPLIT` 列时，Tensor Core 恰好腾出手来做 `PV: P0·V[n-1]`，与此同时 WG1 正在算 `S1 → P1`！由于两个 Q 阶段交替掩护，Tensor Core 几乎在每一拍都有就绪的 QKᵀ 或 PV 任务可发射，几乎消除流水线气泡。

### 5.4 全内核 12 类 Barrier 速查矩阵

| Barrier | 类型 | 槽位数 | 期望通知者与计数 | 放行的下游操作 |
|---|---|---:|---|---|
| `q_load.full` | `TMABar` | 2 | 1 线程 + Q 字节数归零 | QKᵀ MMA 读取该 Q 阶段 SMEM |
| `q_load.empty` | `TCGen05Bar` | 2 | 1 MMA 线程（`tcgen05.commit`） | TMA 覆写该 Q 阶段 SMEM |
| `kv_load.full` | `TMABar` | 3 | 1 线程 + K/V 字节数归零 | QKᵀ 或 PV MMA 读取当前 K/V SMEM |
| `kv_load.empty` | `TCGen05Bar` | 3 | 1 MMA 线程（读该槽的两次 MMA 完结） | TMA 复用该 K/V SMEM 槽 |
| `s_ready` | `TCGen05Bar` | 2 | 1 MMA 线程（QKᵀ MMA 完结） | Softmax 读取 TMEM 中的 `S` |
| `p_o_rescale` | `MBarrier` | 2 | 128 Softmax + 128 WG2 = **256** | 第 1 段 PV MMA 读 `P[:, :K_SPLIT]` 并写/累加 `O` |
| `p_ready_2` | `MBarrier` | 2 | 128 Softmax = **128** | 第 2 段 PV MMA 读 `P[:, K_SPLIT:]` 并累加 `O` |
| `o_ready` | `TCGen05Bar` | 2 | 1 MMA 线程（最终 PV MMA 完结） | Epilogue 读回最终 `O` 累加器 |
| 统计量命名 Barrier | 硬件命名 Barrier | 2（或 2×4） | Softmax `bar.arrive` + WG2 `bar.sync` | WG2 读邮箱 `acc_scale` / 最终 `row_sum` |
| `softmax_corr.empty` | `MBarrier` | 2 | 128 WG2 = **128** | Softmax 推进并复用邮箱槽位 |
| `corr_epi.full` | `MBarrier` | 2 | 128 WG2 = **128** | TMA Store Warp 读取 `O_smem` |
| `corr_epi.empty` | `MBarrier` | 2 | 32 TMA Store = **32** | Epilogue 复用 `O_smem` 槽位 |

---

## 6. 因果掩码跳过、`mask_r2p` 与 LPT/L2-Swizzle 调度

在自回归解码或预填充（prefill）中，因果注意力禁止查询 $i$ 看到未来位置的键。为同时兼容等长自注意力与 $L_Q \ne L_{KV}$（如 KV-cache 追加多 Token）场景，FA4 采用**右下角对齐（bottom-right-aligned）**边界公式：

$$j_{\max}(i) = \min\!\big(i + L_{KV} - L_Q,\; L_{KV} - 1\big)$$

### 6.1 块级三分类与 `mask_r2p` 寄存器位掩码优化

设当前查询块覆盖查询行区间 $[i_{\min}, i_{\max}]$，第 $b$ 个 K/V 块覆盖键列区间 $[b B_N,\; (b+1)B_N - 1]$：

| 块类型 | 数学判据 | 硬件执行行为 |
|---|---|---|
| **完全有效块（Interior）** | $(b+1)B_N - 1 \le j_{\max}(i_{\min})$ | 零掩码开销，全列保留，启用 MUFU + FMA 双路指数分流 |
| **跨越边界块（Boundary）** | $b B_N \le j_{\max}(i_{\max})$ 且非完全有效 | 运行 QKᵀ MMA，Softmax 通过 `mask_r2p` 置 `-inf`，指数回退纯硬件 `exp2` |
| **完全无效块（Skipped）** | $b B_N > j_{\max}(i_{\max})$ | 被 `n_block_max_of(...)` 直接截断，**零 TMA 访存、零 MMA、零 Softmax** |

**为何用 `mask_r2p` 代替逐元素 `if col > limit` 比较？**
如果对每行 128 列逐元素做整数比较 `col > limit`，会消耗 128 条整数比较与选择指令。`mask_r2p(...)` 直接利用每行的相对有效宽度，用极少数位移运算构造出 4 个 32-bit 位掩码（每个掩码覆盖 32 列），再直接映射到 GPU 原生 **Register-to-Predicate（R2P）** 硬件指令，一次性批量生成谓词寄存器来将越界列置为 `-inf`，大幅压缩边界块的指令发射数。

### 6.2 因果与非因果双调度器设计对比

因果块截断导致不同 `m_block` 的工作量呈**三角分布**：第 0 个 `m_block` 可能只算 1 个 K/V 块，而最后一个 `m_block` 要算完全部 K/V 块！如果按正序调度，最后几个长尾 CTA 会在其余 SM 全部空闲后独自运行，造成严重的尾延迟（wave quantization / tail effect）。

| 维度 | 非因果模式 (`FlashAttentionLinearScheduler`) | 因果模式 (`FlashAttentionLPTScheduler`) |
|---|---|---|
| **任务负载特征** | 所有 `(batch, kv_head, m_block)` 任务工作量完全相同 | 沿 `m_block` 线性递增，首尾差异悬殊 |
| **CTA 发射模式** | 固定常驻 CTA（B200 调优 `max_ctas = 148`），循环领取任务 | 一任务一 CTA（执行完当前任务后 `next_tile()` 即退出） |
| **遍历顺序** | 线性递增步进 `+= num_ctas` | **LPT（最长处理时间优先）**：逆序调度 `m_block`，最重的块最先上线，短任务自动填补尾部空隙 |
| **L2 局部性优化** | 常规顺序 | 按 `L2_SWIZZLE`（基于 `L2_SIZE = 50 MiB` 可用预算推导）对展平的 `batch × kv_head` 分组，先扫完组内所有任务再切换 `m_block`，锁住 K/V 热工作集在 L2 |
| **内核微调差异** | `K_SPLIT = 96+32`；Epilogue 在 WG2 执行 | `K_SPLIT = 64+64`；Epilogue 移入 WG0/WG1，省去末次 `row_sum` 邮箱传递 |

---

## 7. GQA 头组打包与 4D TMA Swizzle 零开销映射

在现代 LLM（如 Llama-3、Qwen 等）中，分组查询注意力（GQA）让 `GQA_RATIO = num_qo_heads // num_kv_heads` 个查询头共享同一份 K/V 头。如果为每个查询头分别启动独立 CTA，同一份 K/V 会被重复加载 `GQA_RATIO` 次，白白浪费 HBM 带宽；若在 SMEM 中手动搬运重排，又会增加额外开销。

FA4 给出了极其优雅的 **TMA 4D 坐标折叠方案**：令 `SEQ_Q_PER_TILE = BLK_M // GQA_RATIO`（例如 `BLK_M=128, GQA_RATIO=4` 时，`SEQ_Q_PER_TILE = 32`），把单个 `128 × 128` 查询 Tile 的 128 行重新解释为 `(SEQ_Q_PER_TILE, GQA_RATIO)` 的二维笛卡尔积：

$$\text{seq\_offset} = \left\lfloor \frac{\text{row}}{\texttt{GQA\_RATIO}} \right\rfloor, \qquad \text{q\_head\_offset} = \text{row} \bmod \texttt{GQA\_RATIO}$$

$$\text{q\_head} = \texttt{kv\_head\_idx} \times \texttt{GQA\_RATIO} + \text{q\_head\_offset}$$

```text
GMEM 自然布局 Q[batch, seq, qo_head, dim]                SMEM 物理布局 Q_smem[stage, 128, 128]
┌─────────────────────────────────────────┐              ┌───────────────────────────────────────┐
│ seq=s+0: [h0] [h1] [h2] [h3]            │              │ row 0: (seq=s+0, h0)                  │
│ seq=s+1: [h0] [h1] [h2] [h3]            │  TMA 4D      │ row 1: (seq=s+0, h1)                  │
│ ...                                     │ ───────────► │ row 2: (seq=s+0, h2)                  │
│ seq=s+31:[h0] [h1] [h2] [h3]            │  box=(1,32,4,64)│ row 3: (seq=s+0, h3)               │
└─────────────────────────────────────────┘  ×2 (d_half) │ row 4: (seq=s+1, h0) ... row 127      │
                                                         └───────────────────────────────────────┘
                                                                       │
                                              QKᵀ MMA 直接当作平坦 (128, 128) 读取，零重排！
```

### 7.1 为何 TMA 4D 加载要把 `HEAD_DIM=128` 拆成两个 64 元素 Box？

观察 TIRx 加载代码中的 `for d_half in T.unroll(2)` 与 `box=(1, SEQ_Q_PER_TILE, GQA_RATIO, 64)`：
- `HEAD_DIM = 128` 在 FP16 下行宽为 $128 \times 2\text{ B} = 256\text{ B}$；
- Blackwell TMA 最高支持 **128B Swizzle（`swizzle=3`）**，其原子宽度恰好为 $128\text{ B} / 2\text{ B} = 64$ 个 FP16 元素！
- 因此把列维拆成两个 64 元素的 4D Box，刚好严丝合缝匹配 128B TMA Swizzle 原子，既消除 SMEM Bank Conflict，又让 TMA 硬件在 DMA 搬运途中直接完成 4D 坐标到平坦 `128 × 128` 行布局的零开销打包；输出 `O` 写回 GMEM 时只需套用镜像对称的 4D TMA Store 视图即可还原！
- **下游全透明**：`QKᵀ MMA`、Softmax、`PV MMA` 以及 WG2 校正的代码完全无需感知 GQA——所有 `GQA_RATIO` 个查询头天然共享同一份 `K_tile` 与 `V_tile`，K/V 的 GMEM 流量严格缩减为原来的 $1 / \texttt{GQA\_RATIO}$。只有调度器步长与因果掩码的行坐标换算需要读取 `SEQ_Q_PER_TILE` 与 `GQA_RATIO`。

---

## 8. 工程落地约束与数值误差诊断指南

在编译与验证 `flash_attention4_tileop.py`（依赖含 uniform-root 矩阵描述符支持的 `tvm-tirx` 分支）时，需严格核对以下特化形状契约：
- `NUM_QO_HEADS % NUM_KV_HEADS == 0` 且 `GQA_RATIO ∈ {1, 2, 4, 8}`（保证 `128 % GQA_RATIO == 0`）；
- `HEAD_DIM == 128`（与 512 列 TMEM 分区、PV MMA 与 Epilogue 硬绑定）；
- `SEQ_LEN_KV % 128 == 0`（因果与非因果均要求 `BLK_N=128` 整除）。

与 PyTorch FP32 `scaled_dot_product_attention` 对比时，容差设为 `rtol=1e-2, atol=1e-2` 源于四类正常有限精度差异：FP16 输入/权重舍入、MUFU `exp2` 与 FMA 三次多项式近似误差、分块逆序累加导致的浮点非结合律，以及最终 `O` 截断为 FP16。若误差远超 $10^{-2}$，按以下排查清单快速定位：
1. **整块输出全为 0 或 NaN**：检查 `s_ready` 是否遗漏等待、因果全掩码行是否漏掉 `row_max_safe` 保护，或 `apply_mask` 块是否误入多项式近似分支；
2. **局部若干行结果缩放失真**：检查 `p_o_rescale` 是否正确等待 WG2、`acc_scale` 邮箱命名 Barrier 是否相位错位，或 WG2 跳数据通路时是否误跳了 `arrive`；
3. **后半列贡献丢失**：检查 `p_ready_2` 等待与第二段 PV MMA 的 `accum=True` 标志。

---

## 9. 深度推导与全练习精解（Exercises 1–8）

以下三个折叠模块覆盖教材全部 8 道练习的完整解析与数值验算，建议先独立推导再展开对照。

{% details 深度验算 1：条件重缩放数值追踪与 LSE 不变性（覆盖 Exercise 1） %}

**题目条件**：单行状态 `scale_log2 = 1`，`rescale_threshold = 8`，`row_max = 2`，`row_sum = 3`，`O = [4, 6]`；下一块 `V = [[1, 0], [0, 1]]`（单位阵，故 $P \cdot V = P$）。

**情形 A：`S = [5, 4]`**
1. 块最大值 $m_{\mathrm{block}} = \max(5, 4) = 5$，候选基准 $r_c = \max(2, 5) = 5$。
2. 差值 $\delta = (r_{\mathrm{old}} - r_c)\cdot \alpha = (2 - 5) \times 1 = -3$。
3. 阈值判定：$\delta = -3 \ge -8$ → **保留旧基准！**
   - `new_ref = 2`，`acc_scale = 1`。
4. 计算权重（相对旧基准 `2`）：
   $$P = \big[2^{(5-2)\times 1},\; 2^{(4-2)\times 1}\big] = [2^3, 2^2] = [8, 4]$$
5. 更新状态：
   - `row_sum` $= 3 \times 1 + (8 + 4) = 15$；
   - `O` $= [4, 6] \times 1 + [8, 4] \cdot I = [12, 10]$。

**情形 B：`S = [11, 10]`**
1. 块最大值 $m_{\mathrm{block}} = 11$，候选基准 $r_c = \max(2, 11) = 11$。
2. 差值 $\delta = (2 - 11) \times 1 = -9$。
3. 阈值判定：$\delta = -9 < -8$ → **超出阈值，切换新基准并触发重缩放！**
   - `new_ref = 11`，`acc_scale` $= 2^{-9} = \frac{1}{512}$。
4. 计算权重（相对新基准 `11`）：
   $$P = \big[2^{(11-11)\times 1},\; 2^{(10-11)\times 1}\big] = [1,\; 0.5]$$
5. 更新状态：
   - `row_sum` $= 3 \times 2^{-9} + (1 + 0.5) = \frac{3}{512} + 1.5 \approx 1.505859$；
   - `O` $= [4, 6] \times \frac{1}{512} + [1, 0.5] = \left[1 + \frac{4}{512},\; 0.5 + \frac{6}{512}\right] = [1.0078125,\; 0.51171875]$。

**核心洞察**：情形 A 中若保留旧基准，最大权重仅 $2^3 = 8 \le 256$，远未威胁 FP16 动态范围，直接累加省去了对 `O` 的 TMEM 回读与重写；情形 B 若强行保留旧基准，权重会飙升至 $2^9 = 512 > 256$，触碰阈值红线，故必须先将旧状态缩小 $512\times$ 统一到新尺度。注意两种情形最终归一化输出 $O / \text{row\_sum}$ 与精确 Softmax 完全一致（忽略有限精度舍入）。

{% enddetails %}

{% details 深度验算 2：TMEM 物理列映射、Barrier 协议、寄存器与双路指数（覆盖 Exercises 2–6） %}

**Exercise 2（四条数据通路与 GEMM 差异）**：
1. `SMEM(Q,K) → TMEM(S)`：WG3 warp 0，`tcgen05.mma`（SMEM 操作数），GEMM 已有；
2. `TMEM(S) → TMEM(P)`：WG0/WG1，`tcgen05.ld` + 寄存器 Softmax + `tcgen05.st`，**GEMM 无此通路**；
3. `TMEM(P) + SMEM(V) → TMEM(O)`：WG3 warp 0，带 TMEM 左操作数的 `tcgen05.mma`，**GEMM 无 TMEM-to-MMA 输入通路**；
4. `TMEM(O) → GMEM(O)`：WG2（或因果 WG0/WG1）执行 `tcgen05.ld` + 归一化写 `O_smem`，WG3 warp 2 执行 TMA Store；GEMM 已有基础框架但无逐行除 `row_sum` 及迭代中的 `O` 重缩放回路。

**Exercise 3（TMEM 物理列推导）**：
利用 $p = \lfloor c/2 \rfloor$：
- `S0`: fp32 列 `[0, 128)` → 物理列 **`[0, 128)`**；
- `S1`: fp32 列 `[128, 256)` → 物理列 **`[128, 256)`**；
- `P0`: fp16 列 `128 + n` ($n \in [0, 128)$) → 物理列 $64 + \lfloor n/2 \rfloor =$ **`[64, 128)`**（与 `S0` 后半区重叠）；
- `P1`: fp16 列 `384 + n` ($n \in [0, 128)$) → 物理列 $192 + \lfloor n/2 \rfloor =$ **`[192, 256)`**（与 `S1` 后半区重叠）；
- `O0`: fp32 列 `[256, 384)` → 物理列 **`[256, 384)`**；
- `O1`: fp32 列 `[384, 512)` → 物理列 **`[384, 512)`**。
防踩踏机制：`s_ready` + `tcgen05.wait__ld` 保证读完 `S` 再写 `P`；`tcgen05.wait__st` + `p_o_rescale`/`p_ready_2` 保证写完 `P` 再读 `P`；WG3 warp 0 单线程顺序发射 `tcgen05` 保证消费完 `P` 后下一轮 QKᵀ 才覆写 `S`。

**Exercise 4（四大 Barrier 与 `K_SPLIT` 重叠）**：
- `s_ready`：WG3 warp 0 当选线程 commit → WG0/WG1 等待 → 安全消费 `S`；
- `p_o_rescale`：WG0/WG1（128）+ WG2（128）= **256 到达** → WG3 warp 0 等待 → 同时确认 `P[:, :K_SPLIT]` 写入完毕且 `O` 已就绪（首块预释放或后续块校正完），启动第 1 段 PV MMA；
- `p_ready_2`：WG0/WG1（128 到达）→ WG3 warp 0 等待 → 安全消费 `P[:, K_SPLIT:128]`，启动第 2 段 PV MMA；
- `o_ready`：WG3 warp 0 末次 PV MMA commit → Epilogue 等待 → 安全读取最终 `O`。
将 `P` 拆为 96+32 / 64+64 允许 Tensor Core 在 Softmax 还在写入最后 1–2 个 32 列 `P` 分片时就提前消费前 `K_SPLIT` 列，隐藏 TMEM 写回与同步延迟。

**Exercise 5（寄存器预算）**：
- 特化方案：$128 \times (200 + 200 + 64 + 48) = \mathbf{65{,}536}$ 个 32-bit 寄存器（恰好等于单 SM 硬件上限）；
- 统一 200 方案：$512 \times 200 = \mathbf{102{,}400}$ 个寄存器，超出硬件上限 $36{,}864$ 个！
- Softmax 每线程需常驻 128 个 fp32 分数 + 64 个打包 fp16 权重 + 归约状态；将仅负责单线程发指令的 WG3 压缩至 48 寄存器释放了海量寄存器池给 WG0/WG1。

**Exercise 6（MUFU 瓶颈与 FMA 并发）**：
`exp2` 仅把底数从 $e$ 换成了 $2$，若所有 $128 \times 128$ 元素仍全走 MUFU，受限于 SM 内 MUFU 发射宽度，Softmax 延迟仍会堵死流水线。将部分元素分流给 FP32 FMA 三次多项式后，MUFU 管线与 FMA 管线并行消化指数工作，提升整体执行单元利用率；而在线 Softmax 的参考基准选择、$\delta$ 阈值判定、$a_{\mathrm{scale}} = 2^\delta$、$\ell_i$ 与 $o_i$ 递推公式全部保持原封不动。

{% enddetails %}

{% details 深度验算 3：因果掩码边界分类与 GQA 打包坐标映射（覆盖 Exercises 7–8） %}

**Exercise 7（右下角对齐因果掩码，`SEQ_LEN_Q=6, SEQ_LEN_KV=8, BLK_N=4`）**：
边界公式 $j_{\max}(i) = \min(i + 8 - 6,\; 7) = \min(i + 2,\; 7)$。K/V 块划分为：块 0 覆盖键 `[0, 1, 2, 3]`，块 1 覆盖键 `[4, 5, 6, 7]`。
- **查询位置 $i = 0$**：最大可见键 $j_{\max}(0) = 0 + 2 = \mathbf{2}$。
  - 块 0 `[0..3]`：键 `0,1,2` 有效、键 `3` 被掩码 → **部分有效（Partially valid）**；
  - 块 1 `[4..7]`：起始键 `4 > 2` → **跳过（Skipped）**。
- **查询位置 $i = 5$**：最大可见键 $j_{\max}(5) = 5 + 2 = \mathbf{7}$。
  - 块 0 `[0..3]`：全部 $\le 7$ → **完全有效（Fully valid）**；
  - 块 1 `[4..7]`：全部 $\le 7$ → **完全有效（Fully valid）**。
- **调度影响**：靠后查询需要处理的 K/V 块数远多于靠前查询，因此 `FlashAttentionLPTScheduler` 逆转 `m_block` 顺序，让重负载的尾部查询块最先调度，再用轻负载块填充执行尾部的空闲 SM，消除长尾负载不均。

**Exercise 8（GQA 坐标映射，`num_qo_heads=32, num_kv_heads=8, BLK_M=128, kv_head_idx=3`）**：
1. 计算常量：
   - `GQA_RATIO` $= 32 / 8 = \mathbf{4}$；
   - `SEQ_Q_PER_TILE` $= 128 / 4 = \mathbf{32}$。
2. 对 `kv_head_idx = 3`，该组查询头起始编号为 $3 \times 4 = 12$（覆盖查询头 `12, 13, 14, 15`）：
   - **row = 0**：`seq_offset = 0 // 4 = 0`，`q_head_offset = 0 % 4 = 0` → **`(seq_offset=0, q_head=12)`**；
   - **row = 5**：`seq_offset = 5 // 4 = 1`，`q_head_offset = 5 % 4 = 1` → **`(seq_offset=1, q_head=13)`**；
   - **row = 127**：`seq_offset = 127 // 4 = 31`，`q_head_offset = 127 % 4 = 3` → **`(seq_offset=31, q_head=15)`**。
3. **为何 128 行可共享同一 K/V Tile**：这 128 行包含的所有查询向量全部属于同一 KV 头组（`q_head ∈ {12,13,14,15}`，均对应 `kv_head_idx = 3`），它们与同一组键/值向量 `K[:, :, 3, :]` 和 `V[:, :, 3, :]` 做点积和加权求和，因此 TMA 仅需加载一份 `K/V` Tile 即可同时服务全部 128 行（4 个查询头 × 32 个序列位置），将 K/V 访存量直降 4 倍。

{% enddetails %}
