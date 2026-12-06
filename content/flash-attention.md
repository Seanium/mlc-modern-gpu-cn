<div class="callout" markdown="1">

**本章概览**

- FlashAttention 按块处理 `K` 和 `V`，并通过在线（online）Softmax 维护逐行状态，从而避免将完整的注意力分数矩阵写入 GMEM。
- FA4 针对 Blackwell 架构重组了流水线：不同角色分别执行 QKᵀ MMA、Softmax、PV MMA 与输出校正（correction），同时由 TMEM 在这些阶段之间传递 `S`、`P` 与 `O`。
- 条件重缩放（conditional rescaling）避免了大量针对 `O` 的 TMEM 往返访问，而硬件 `exp2` 与基于 FMA 的多项式近似则共同分担指数运算负载。

</div>

注意力机制（Attention）是 Transformer 模型的核心算子，也是长序列场景下最主要的性能与显存瓶颈之一。本章研究面向 Blackwell GPU 优化的注意力前向内核——Flash Attention 4（FA4）。给定查询（Query）`Q`、键（Key）`K` 和值（Value）`V`，它计算：

$$O = \text{softmax}(QK^{\top} / \sqrt{d})V$$

其中，`QKᵀ` 给出查询与键之间的注意力分数，$d$ 为每个注意力头的维度。除以 $\sqrt{d}$ 可使点积幅值保持受控；逐行 Softmax 将分数转换为注意力权重，再乘以 `V` 即得到输出 `O`。直接实现会将完整的分数矩阵物化（materialize）到内存中，导致随着序列长度增长产生巨大的访存流量。

FlashAttention 将计算划分为块，在片上仅保留当前分块（tile）与逐行 Softmax 状态，从而在避免物化完整分数矩阵的同时严格保持与标准注意力等价的计算结果。历代版本的核心差异主要在于如何将该算法映射到 GPU 硬件上：FlashAttention-2 改进了线程块（thread block）与 Warp 之间的任务划分；FlashAttention-3 在 Hopper 架构上利用 TMA、WGMMA 与 Warp 特化（warp specialization）将数据搬运、两次 MMA 以及 Softmax 交错执行；而 FA4 面向 Blackwell 架构，围绕 `tcgen05` 与 TMEM 重新组织了整条流水线。

前几章关于 GEMM 的内容已经介绍了这些 Blackwell 硬件通路：TMA 搬运 Tile，`tcgen05` 执行 MMA，TMEM 存放累加器。FA4 将它们串联成一条不同的计算链：QKᵀ MMA 计算分数 Tile `S = QKᵀ`，CUDA Core 将 `S` 转换为未归一化的注意力权重 Tile `P`，随后 PV MMA 利用 `P` 与 `V` 更新输出累加器 `O`。沿用 FA4 论文中的术语，本章将这两次矩阵乘分别称为 QKᵀ MMA 与 PV MMA。每当 Softmax 改变其指数参考基准时，TMEM 中已有的 `O` 必须先被转换到新的尺度下。

本章围绕三个核心问题展开：TMEM 如何连接两次 MMA 与 Softmax、条件重缩放如何减少对 `O` 的重缩放操作次数，以及多条浮点执行通路如何分担指数求值。我们首先推导数学依赖关系，再深入剖析 `S`、`P`、`O` 的 TMEM 布局、Warpgroup 之间的分工，以及交接数据与存储资源的 Barrier 协议。

## 算法结构

上述矩阵公式描述了完整的注意力计算。对于序列长度为 $L$ 的自注意力（self-attention），每个注意力头都对应一个 $L \times L$ 的分数矩阵 `S`，在 fp32 精度下占用 $4L^2$ 字节。如此庞大的完整矩阵无法常驻片上；若将其写回 GMEM 并在 Softmax 与第二次矩阵乘时重新读入，将引入随序列长度呈二次方增长的中间访存流量。FlashAttention 改为每次处理一个查询块，并以流式分块的方式遍历 `K` 与 `V`，从而彻底避免在 GMEM 中存放完整的 `S` 矩阵。

考虑长度为 $L$ 的单头自注意力操作，`Q`、`K`、`V` 的形状均为 $L \times d$。设 $i$ 索引查询位置，$j$ 索引键/值位置，对应的行向量记为：

$$q_i,k_j,v_j\in\mathbb{R}^d$$

$q_i$ 与 $k_j$ 的点积给出了位置 $(i,j)$ 处的标量分数：

$$s_{ij}=q_i\cdot k_j$$

固定查询向量 $q_i$ 并将其与所有键向量 $k_j$ 做点积，便得到该查询对应的所有分数 $s_{ij}$，构成矩阵 $S=QK^\top$ 的第 $i$ 行。令 $m_i^{\max}$ 表示该行精确的最大分数：

$$m_i^{\max}=\max_j s_{ij}$$

基础数值稳定 Softmax 使用 $m_i^{\max}$ 作为指数参考基准。在求指数前先减去该基准，可使该行最大的指数输入为 0，从而避免数值上溢；由于分子和分母同时施加了相同的平移，归一化后的 Softmax 结果保持不变。每个位置上的未归一化注意力权重为：

$$p_{ij}=\exp\left(\frac{s_{ij}-m_i^{\max}}{\sqrt d}\right)$$

对该行的 $p_{ij}$ 求和得到未归一化权重和 $\ell_i$；用同样的 $p_{ij}$ 对值向量加权求和，得到尚未除以 $\ell_i$ 的输出向量 $o_i$：

$$\ell_i=\sum_j p_{ij}$$

$$o_i=\sum_j p_{ij}v_j$$

最终输出为：

$$O_i=\frac{o_i}{\ell_i}$$

FlashAttention 按块处理 K/V。一旦当前块的分数被消费完毕，就可以直接丢弃。对于每一行，内核保留一个指数参考基准 $r_i$、滚动分母 $\ell_i$ 以及滚动加权和 $o_i$。基础在线 Softmax 总是将 $r_i$ 更新为迄今为止见过的最大分数，而 FA4 可能会暂时沿用旧基准。$\ell_i$ 与 $o_i$ 都是在当前 $r_i$ 的尺度下累积的。如果后续分块采用了更大的参考基准，就必须先把旧状态转换到新尺度下，再叠加当前块的贡献。

基础在线 Softmax 只要遇到更大的行最大值就会执行该尺度转换。FA4 则先检查旧参考基准与候选参考基准之间的差值：当差值足够小时，保留旧基准，避免立即对已累积的输出进行重缩放。为了理解这一优化，我们先推导更换参考基准所带来的尺度转换公式。

由于实现采用以 2 为底的指数运算，定义：

$$\alpha=\frac{\log_2(e)}{\sqrt d}$$

于是自然指数可改写为：

$$\exp\left(\frac{s-m}{\sqrt d}\right)=2^{(s-m)\alpha}$$

代码中将 $\alpha$ 命名为 `scale_log2`。设 $r_{\mathrm{old}}$ 为当前滚动状态所采用的参考基准，$m_{\mathrm{block}}$ 为当前块的行最大值。用下标 $c$ 表示候选值（candidate），则候选参考基准为：

$$r_c=\max(r_{\mathrm{old}},m_{\mathrm{block}})$$

定义二者在以 2 为底的指数域上的有符号差值为 $\delta$，对应代码变量 `delta`：

$$\delta=(r_{\mathrm{old}}-r_c)\alpha\le 0$$

$\delta$ 是旧参考基准减去候选参考基准在 base-2 指数单位下的度量，因此 $-\delta$ 即候选基准超出旧基准的幅度。由于 $r_c\ge r_{\mathrm{old}}$，$\delta$ 不可能为正。

[FA4 论文](https://arxiv.org/abs/2603.05451) 通常将阈值设为 $\tau=\log_2(256)=8$。当 $-\delta=8$ 时，保留旧基准会使当前块中最大的未归一化权重达到 $2^8=256$；反之，若切换至候选基准，则需要将旧状态乘以 $2^\delta=1/256$。因此，该阈值在触发重缩放前最多允许 256 倍的尺度差异：`delta >= -8` 时保留旧基准，而 `delta < -8` 时切换基准。利用该阈值延迟重缩放能够减少校正通路的数据搬运与乘法开销；阈值取 8 在减少重缩放次数与限制指数增长之间取得了平衡。

若本次迭代采纳候选参考基准 $r_c$，则在旧基准下累积的每一个指数项都必须乘以相同的因子：

$$e^{(s-r_c)/\sqrt d}
=e^{(s-r_{\mathrm{old}})/\sqrt d}
\cdot e^{(r_{\mathrm{old}}-r_c)/\sqrt d}$$

将该转换因子记为 $a_{\mathrm{scale}}$，可得：

$$a_{\mathrm{scale}}
=e^{(r_{\mathrm{old}}-r_c)/\sqrt d}
=2^\delta$$

切换到候选参考基准 $r_c$ 后，此前累积的分母 $\ell_i$ 与加权和 $o_i$ 仍处于旧尺度下。内核必须先将二者同乘以 $a_{\mathrm{scale}}=2^\delta$ 转换到新尺度，再累加当前块的贡献。在下方的伪代码中，$\ell_i$ 与 $o_i$ 对应 `row_sum` 与 `O`，而 `acc_scale = exp2(delta)` 负责计算该转换因子。

跨 K/V 块持续维护的三个量在伪代码中的对应关系如下：

- `row_max`：该行每个分数都要减去的指数参考基准 $r_i$。基础在线 Softmax 始终取迄今为止的最大分数；FA4 在阈值允许范围内可能会保留旧参考基准。因此，尽管名字叫 `row_max`，它在每次迭代中未必等于精确最大值 $m_i^{\max}$。
- `row_sum`：迄今为止已处理的所有键位置上 $p_{ij}$ 的总和，即 $\ell_i$。
- `O`：使用同一组 $p_{ij}$ 形成的加权和 $o_i$，仅在全部 K/V 块处理完毕后才除以 `row_sum`。

由此形成三种情形：

- 第一个 K/V 块不存在历史状态，直接采纳 `candidate_max`，并令 `acc_scale = 1`。
- 当 `delta >= -8` 时，内核保留旧基准，基于同一基准计算当前块，且由于旧状态无需转换，设 `acc_scale = 1`。
- 当 `delta < -8` 时，差值超过阈值，内核采纳 `candidate_max`，并令 `acc_scale = exp2(delta)` 将旧的 `row_sum` 与 `O` 转换到新尺度。

下方伪代码给出了单个查询块的核心算法循环。它暂时忽略了 Warpgroup 角色分工与流水线重叠；真实内核执行的是完全相同的数学步骤，只是将它们交错分配给不同角色：

```text
scale_log2 = log2(e) / sqrt(d)
rescale_threshold = 8

row_max = -inf
row_sum = 0
O = 0
first_block = true

for each (K_block, V_block):
    S = Q_block @ K_block.T

    if causal:
        S[masked positions] = -inf

    candidate_max = max(row_max, rowmax(S))

    if first_block:
        new_ref = candidate_max
        acc_scale = 1
    else:
        delta = (row_max - candidate_max) * scale_log2  # delta <= 0
        if delta >= -rescale_threshold:                 # gap stays within threshold
            new_ref = row_max
            acc_scale = 1
        else:                                           # gap exceeds threshold
            new_ref = candidate_max
            acc_scale = exp2(delta)

    row_max_safe = 0 if new_ref == -inf else new_ref
    P = exp2((S - row_max_safe) * scale_log2)
    row_sum = row_sum * acc_scale + rowsum(P)

    block_O = P @ V_block
    if first_block:
        O = block_O
    elif all(acc_scale == 1):
        O += block_O
    else:
        O = O * acc_scale[:, None] + block_O

    row_max = new_ref
    first_block = false

for each row:
    O[row, :] = O[row, :] / row_sum[row] if row_sum[row] != 0 else 0
store O
```

`new_ref` 是本次迭代选定的指数参考基准。如果保留旧基准，则 `acc_scale=1`，滚动状态无需转换，`block_O` 可以直接累加；如果采纳候选基准，内核会先用 `acc_scale` 转换旧的 `row_sum` 与 `O`，再叠加 `block_O`。此处的 `all(acc_scale == 1)` 是对“何时可跳过 `O` 重缩放”的紧凑表述。实际内核会在 WG2 中以每个 Warp 负责的 32 行为粒度分别执行此判定。只有当所有 K/V 块都处理完成后，内核才执行最终的 `O / row_sum`。后文“重缩放与写回”一节将详细展开这一判定机制。

如果某一行直到当前块（含当前块）都尚未遇到任何有效分数，那么其旧参考基准与当前块最大值均为 `-inf`，从而 `new_ref` 也为 `-inf`。若直接计算 `S - new_ref`，就会产生 `-inf - (-inf)`（NaN）。此时 `row_max_safe` 取 0，使被掩码掉的分数求指数后结果为 0，从而保持 `P`、`row_sum` 与 `O` 均为 0。如果更早的分块已经贡献过有效分数，后续完全被掩码的分块只会贡献 0，不会清零此前累积的 `row_sum` 或 `O`。

将自然指数改写为 base-2 形式只是一次代数变换，其本身并不能消除指数执行通路的吞吐瓶颈。如果每个元素仍然全部走硬件 `exp2` 单元，这些单元依然会限制 Softmax 的吞吐率。

为此，FA4 将指数求值拆分到两条执行通路上。在 [FA4 论文](https://arxiv.org/abs/2603.05451) 中，一部分元素使用硬件 `exp2` 指令，其余元素则使用由 FP32 FMA 指令求值的三次多项式近似。在当前 TIRx 实现中，`ex2_emulation_tile` 提供了后一条通路。硬件指数单元（MUFU）与 FMA 单元因此可以并发工作，降低对单一执行通路的依赖。这种拆分只改变了指数的求值方式，并未改变上述在线 Softmax 的递推关系。

当该算法映射到具体内核时，每个 K/V 块都会生成或更新三类 Tile，它们的存储位置决定了后续的布局与 Barrier 设计：

- `S` 是分数 Tile，由 QKᵀ MMA 写入 TMEM。
- `P` 是未归一化注意力权重 Tile，由 Softmax 从 TMEM 读出 `S` 到寄存器中，计算 `P = exp2((S - row_max_safe) * scale_log2)` 后再写回 TMEM。
- `O` 是输出累加器 Tile，由 PV MMA 从 TMEM 读取 `P`、从 SMEM 读取 `V`，再累加回 TMEM 中的 `O`。

当指数参考基准发生变化时，旧的 `O` 会被从 TMEM 读入寄存器、在寄存器中完成重缩放，并在下一次 PV MMA 累加之前写回 TMEM。

## Tile 原语数据流

明确 `S`、`P`、`O` 的角色后，我们可以将单个 K/V 块的处理展开为具体的数据通路：

```text
Q, K:  GMEM --TMA load--> SMEM --QKᵀ MMA--> S in TMEM
S:     TMEM --tcgen05.ld--> registers --softmax--> P in registers
P:     registers --TMEM store--> P in TMEM
V:     GMEM --TMA load--> V in SMEM
P, V:  P in TMEM + V in SMEM --PV MMA--> O in TMEM

when needed: O in TMEM --tcgen05.ld--> registers --rescale/TMEM store--> O in TMEM
at the end: O in TMEM --tcgen05.ld--> registers --normalize/cast--> O in SMEM --TMA store--> O in GMEM
```

QKᵀ MMA 仅读取 Q 与 K 并产出 `S`。随后 Softmax 从 TMEM 加载 `S`，在寄存器中计算 `P`，再将 `P` 存回 TMEM。PV MMA 将该 `P` 与 SMEM 中的 V 结合，更新 TMEM 中的 `O`。后续 K/V 块可能需要先对已有 `O` 进行重缩放；全部块处理完毕后，收尾阶段（epilogue）执行归一化并写回最终结果。

下表将这些数据通路映射到具体的 TIRx 原语与硬件指令：

| 阶段 | Tile 搬运或计算 | TIRx 原语 | 硬件通路 |
|---|---|---|---|
| 加载 Q/K/V | GMEM Tile -> SMEM Tile | `Tx.apply(T.ptx["cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes"], ...)` | TMA load |
| QKᵀ MMA | SMEM 中的 Q 与 K -> TMEM 中的分数 Tile `S` | `Tx.apply(T.ptx["tcgen05.mma.cta_group::1.kind::f16"], ...)` | `tcgen05.mma` |
| Softmax 读取 | TMEM 中的 `S` -> Warpgroup 寄存器 Tile | `Tx.apply(T.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"], ...)` | `tcgen05.ld` |
| Softmax 写入 | 寄存器中的未归一化权重 Tile `P` -> fp16 TMEM 视图 | `Tx.apply(T.ptx["tcgen05.st.sync.aligned.32x32b.x16.b32"], ...)` | TMEM store，随后执行 `tcgen05.wait::st` |
| PV MMA | TMEM 中的 `P` 与 SMEM 中的 V -> TMEM 中的输出累加器 `O` | `Tx.apply(T.ptx["tcgen05.mma.cta_group::1.kind::f16"], ...)` | 带 TMEM 操作数的 `tcgen05.mma` |
| 校正（Correction） | TMEM 中的 `O` -> 寄存器 -> TMEM 中的 `O` | TMEM 回读、寄存器乘法、TMEM 存储 | `tcgen05.ld` / TMEM store |
| 收尾（Epilogue） | TMEM 中最终的 `O` -> 寄存器 -> SMEM -> GMEM | TMEM 回读、`Tx.apply`、TMA store | `tcgen05.ld` + TMA store |

与 GEMM 相比，FA4 在两次 MMA 之间插入了 Softmax：`S` 必须从 TMEM 读入寄存器，再把 `P` 写回 TMEM。若指数参考基准发生变化，还会额外引入一轮针对 `O` 的 TMEM -> 寄存器 -> TMEM 往返重缩放。后文介绍的布局与 Barrier 机制正是为了保证这些访问严格按所需顺序发生。

## Warp 角色与作用域

数据通路明确之后，下一步是将每个阶段分配给特定的线程集合。一个 CTA 包含四个 Warpgroup，每个 Warpgroup 由 4 个 Warp（128 个线程）组成，共计 512 个线程。我们将 0 号至 3 号 Warpgroup 简记为 WG0 至 WG3。

内核同时保持两个 Q Tile 在途（in flight）。每个 Tile 使用一个可复用槽位，包含 SMEM 中的一块 Q 缓冲区、TMEM 中对应的 `S`、`P`、`O` 区域，以及保护这些数据的 Barrier。代码将这些槽位称为 Q 阶段（Q stages），编号为 stage 0 与 stage 1。WG0 负责 stage 0 的 Softmax，WG1 负责 stage 1 的 Softmax，WG3 负责为两个阶段发射 TMA 与 MMA 指令，WG2 则处理两个阶段的校正以及非因果路径上的收尾工作。

“校正（Correction）”即前文推导的对 `O` 的重缩放。当指数参考基准改变时，WG2 按需将 TMEM 中已有的 `O` 乘以 `acc_scale`。在非因果路径上，所有 K/V 块处理完毕后，WG2 还会将 `O` 除以 `row_sum`、转换输出数据类型，并写入 SMEM 暂存缓冲区以供 TMA 存储到 GMEM。

在下文重点追踪的非因果路径中，四个 Warpgroup 的分工如下：

| 归属者 | 角色 | 职责 |
|---|---|---|
| WG3，warp 1 | TMA load | 将 Q、K、V Tile 从 GMEM 加载到 SMEM |
| WG3，warp 0 | MMA | 发射 QKᵀ MMA 与 PV MMA |
| WG3，warp 2 | TMA store | 将最终 O Tile 从 SMEM 存回 GMEM |
| WG0 | Q stage 0 的 Softmax | 从 TMEM 读取 S、计算 P、将 P 写回 TMEM |
| WG1 | Q stage 1 的 Softmax | 为第二个 Q 流水线阶段执行相同工作 |
| WG2 | 校正与收尾 | 按需重缩放 TMEM 中的 `O`；最终归一化并转换结果，写入 SMEM 暂存缓冲区 |

因果特化版本会将最终收尾阶段（epilogue）移至 WG0/WG1 在完成 Softmax 之后自行执行；WG2 仍然承担校正任务，但省去了最后一次 `row_sum` 的邮箱往返传递。

代码通过两个线程坐标选择每个线程的角色：

```python
wg_id = T.cuda.warpgroup_id()
warp_id = T.cuda.warp_in_warpgroup()
```

`wg_id` 与 `warp_id` 的取值范围均为 0 到 3。前者标识线程所属的 Warpgroup，后者标识该线程在 Warpgroup 内的 Warp 编号。内核依据这两个值分支进入对应角色。

WG3 负责发射异步硬件指令：warp 1 发射 TMA load，warp 0 发射 QKᵀ 与 PV MMA，warp 2 发射 TMA store。对应 Warp 中仅由一个当选线程（elected lane）提交每次操作，实际的数据搬运或矩阵计算由 TMA 引擎或 Tensor Core 执行。WG0 与 WG1 各自使用完整的 128 线程 Warpgroup 执行对应 Q 阶段的 Softmax。WG2 同样以 Warpgroup 作用域运行，负责 `O` 的校正以及非因果路径下的最终收尾。

### 在角色间重分配寄存器

Warp 特化划分的不只是计算任务，还允许内核将寄存器容量集中分配给真正需要大寄存器文件的角色。WG3 主要发射 TMA 与 MMA 指令，并不保留大型中间 Tile；相比之下，WG0 与 WG1 要求每个线程在寄存器中常驻一整行 128 个 fp32 分数以及 Softmax 临时变量。如果为 CTA 内的全部 512 个线程都按这一最坏情况预留寄存器，将会超出 SM 可用的寄存器总量。

因此，内核使用 `setmaxnreg` 为不同角色动态调整每线程寄存器上限：

```python
if wg_id == 3:
    T.ptx.setmaxnreg.dec.sync.aligned.u32(48)        # WG3 releases excess registers
elif wg_id < 2:
    T.ptx.setmaxnreg.inc.sync.aligned.u32(200)        # WG0/WG1 acquire registers for softmax
elif wg_id == 2:
    T.ptx.setmaxnreg.dec.sync.aligned.u32(64)        # WG2 performs correction / non-causal epilogue
    ...
```

在这一配置下，每线程寄存器上限分别为：WG0 与 WG1 各 200 个，WG2 为 64 个，WG3 为 48 个。四个 128 线程的 Warpgroup 合计占用：

```text
128 × (200 + 200 + 64 + 48) = 65,536 32-bit registers
```

这一重分配让 Softmax 线程获得了足以容纳整行分数的寄存器空间，而不必为 WG3 中的指令发射线程浪费同样庞大的寄存器配额。

### 论文与当前 TIRx Kernel 的差异

本章遵循 `flash_attention4_tileop.py` 中的默认执行路径。它采用了论文提出的整体 FA4 流水线，但有两处实现选择有所不同。

第一，论文会将 WG0 与 WG1 的指数密集计算区间错开，以避免两个 Softmax Warpgroup 在同一时刻争抢硬件指数单元。当前实现虽然保留了 `bar_s0_s1_sequence` 及相应的同步分支，但默认设置 `USE_S0_S1_BARRIER=False`，因此本章描述的默认路径未启用该顺序约束。

第二，论文利用原本空闲的 TMEM 空间来传递校正所需的统计量；而当前 TIRx 实现改为将逐行的 `acc_scale` 值写入 SMEM 缓冲区 `sScale`，借助硬件命名 Barrier（named barrier）通知数据就绪，再通过 `softmax_corr.empty` 将可复用槽位归还给 Softmax Warpgroup。在非因果路径中，同一套机制还用于传递最终的 `row_sum`；因果路径则在 WG0/WG1 内直接完成收尾。后文所述的“邮箱（mailbox）”即指这一 TIRx 特有的 SMEM 通信路径，而非论文中的 TMEM 通信路径。

## 代码阅读约定

本章采用原生 TVMScript 与 CUDA Tile 指令来阐述 FA4 流水线，完整代码可参阅 [完整参考实现](https://github.com/mlc-ai/TIRx-kernels/blob/main/tirx_kernels/ported/flashattention/flash_attention4_tileop.py)。下文节选的代码引用了外围内核中定义的形状、阶段索引与相位变量。除非特别指出因果模式的差异，详细的交接分析与时间线追踪均以验证示例所采用的非因果配置为准。指令视图所需的形状常量在 `@T.function` 之前的 Python 工厂函数中预先计算。下表汇总了后文反复出现但并非字面自明的标识符：

| 名称 | 含义 |
|---|---|
| `q_stage`、`i_q` | 当前 Q 流水线阶段（0 或 1）；在 WG0/WG1 的 Softmax 分支内，`wg_id` 即为同一阶段索引 |
| `MMA_N` | 分数 Tile 与 TMEM 区域的基础宽度，当前为 128 列 |
| `MMA_K`、`K_SPLIT` | PV MMA 的每个内层 K 步长消耗 16 个位置；`K_SPLIT = (4 if is_causal else 6) * MMA_K`，对应因果模式 64+64、非因果模式 96+32 的拆分 |
| `should_accumulate` | 当前 PV MMA 是直接初始化 `O`，还是累加到已有 `O` 上 |
| `phase_tmem` | 当前 `P` 与 `O` 迭代中相关 Barrier 期望的相位奇偶值 |
| `should_rescale` | 逐行标志位，指示下一次 PV MMA 之前旧的 `O` 是否需要重缩放 |
| `rescale_threshold` | 延迟更新指数参考基准的阈值，当前为 8.0 |
| `scale_log2` | base-2 指数求值用的 Softmax 缩放因子，`log2(e)/sqrt(d)` |
| `acc_scale` | 由 Softmax 计算的逐行缩放因子，用于两处：Softmax 在本地用它更新旧 `row_sum`，WG2 接收后用它重缩放 TMEM 中的旧 `O` |

### Barrier 角色与完成条件

FA4 流水线维护了若干相互独立的交接状态：Q 与 K/V 的 SMEM 阶段在 TMA 与 MMA 之间交接；S、P、O 的 TMEM 槽位在 Tensor Core、Softmax 与校正角色之间交接；Softmax 与 WG2 复用一个邮箱；收尾阶段与 TMA store 复用 `O_smem`。由于不同角色在不同时刻完成各自事件，且每个事件保护不同的存储区域，内核对它们分别进行跟踪。

当存储空间被循环复用时，交接通常需要双向配对：`full` 或 `ready` 表示生产者已写好数据、消费者可以读取；`empty` 表示消费者已读取完毕、生产者可以覆写该存储。下方各 Barrier 正用于记录这些数据就绪与资源归还事件。

Barrier 的初始化计数并不总是线程数。普通 `MBarrier` 统计显式到达（arrive）次数，仅当 128 线程 Warpgroup 中每个线程各执行一次 `arrive` 时其计数才为 128。`TMABar` 等待一次生产者到达以及注册的传输字节数归零。`TCGen05Bar` 等待由 `tcgen05.commit` 绑定的单次 Tensor Core 完成通知。

在当前实现中，`q_load.full` 与 `kv_load.full` 使用 `TMABar`；`q_load.empty`、`kv_load.empty`、`s_ready` 与 `o_ready` 使用 `TCGen05Bar`；其余分阶段 Barrier 使用普通 `MBarrier`。Softmax 到 WG2 的统计量就绪边则改用硬件命名 Barrier。下表列出了每个 Barrier 槽位单个相位的完成条件。Q 流水线有 2 个槽位，K/V 流水线有 3 个槽位，表中其余分阶段 Barrier 各有 2 个槽位。

对于 `TCGen05Bar`，下表描述的是该 Barrier 的逻辑契约——即它保护哪份数据、完成后哪个角色可以推进。实际的 `tcgen05.commit` 会使该 Barrier 跟踪同一发射线程此前提交的相关异步 `tcgen05` 操作，未必仅局限于表中点名的单次 MMA。因此，表中 QKᵀ/PV MMA 标签应理解为与该交接相关的最后一次结果写入或最后一次使用，而底层硬件完成依赖可能更为保守。

| Barrier | 参与通知的线程 | 单个相位的完成条件 | 完成后安全的操作 |
|---|---|---|---|
| `q_load.full` | 1 个当选的 TMA-load 线程 | 该线程报告 1 次到达；随后 TMA 完成 `CTA_GROUP * BLK_M * HEAD_DIM * 2` 字节的 Q 传输 | QKᵀ MMA 可读取该 Q SMEM Tile |
| `q_load.empty` | 1 个当选的 MMA 线程 | 该线程提交完成通知；仍在读取该 Q 阶段的 QKᵀ MMA 完成后由 Tensor Core 更新 Barrier | TMA 可用下一个查询 Tile 覆写该阶段 |
| `kv_load.full` | 1 个当选的 TMA-load 线程 | 该线程报告 1 次到达；随后 TMA 完成 `CTA_GROUP * BLK_N * HEAD_DIM * 2` 字节的 K 或 V 传输 | QKᵀ 或 PV MMA 可读取当前 K/V SMEM Tile |
| `kv_load.empty` | 1 个当选的 MMA 线程 | 该线程提交完成通知；读取该阶段的两次 MMA 均完成后由 Tensor Core 更新 Barrier | TMA 可复用该 K/V 阶段 |
| `s_ready` | 1 个当选的 MMA 线程 | QKᵀ MMA 完成后 Tensor Core 报告 1 次通知 | Softmax 可读取 S TMEM Tile |
| `p_o_rescale` | 128 个 Softmax 线程 + 128 个 WG2 线程 | 两组线程共报告 256 次到达 | 第一段 PV MMA 可读取 `P[:, 0:K_SPLIT]` 并初始化或累加到 O |
| `p_ready_2` | Softmax Warpgroup 中的 128 个线程 | 该 Warpgroup 报告 128 次到达 | 第二段 PV MMA 可读取 `P[:, K_SPLIT:128]` |
| `o_ready` | 1 个当选的 MMA 线程 | 最终 PV MMA 分段完成后 Tensor Core 报告 1 次通知 | 收尾阶段（epilogue）可读取最终 O 累加器 |
| 统计量命名 Barrier（statistics named barrier） | 1 个 Softmax Warpgroup 与 WG2 配对（当 `GQA_RATIO=1` 时为对应 Warp 两两配对） | Softmax 执行 `T.ptx.bar.arrive`；WG2 以 `T.ptx.bar.sync` 汇合 | WG2 可从邮箱读取 `acc_scale` 或非因果路径的最终 `row_sum` |
| `softmax_corr.empty` | WG2 中的 128 个线程 | WG2 报告 128 次到达 | Softmax 可推进并复用邮箱 |
| `corr_epi.full` | WG2 中的 128 个线程 | WG2 报告 128 次到达 | TMA-store Warp 可读取已写好的 `O_smem` Tile |
| `corr_epi.empty` | TMA-store Warp 中的 32 个线程 | 等待 TMA store 完成后，该 Warp 报告 32 次到达 | 收尾阶段可复用该 `O_smem` 阶段 |

表中的每个计数均针对单个槽位在当前相位下的要求。多个槽位为不同流水线阶段维护各自独立的 Barrier 状态，并不会将期望到达次数倍增。后文将在具体的 `wait` 与 `arrive` 位置逐一回顾这些 Barrier。

## QKᵀ MMA 与 PV MMA

对于固定的 Q 阶段，内核逐一处理流式传入的 K/V 块。每个块依次经历三个步骤：

```text
Q, K -> QKᵀ MMA -> S
S    -> softmax   -> P
P, V -> PV MMA -> O
```

QKᵀ MMA 首先生成当前块的注意力分数 `S`。Softmax 将 `S` 转化为未归一化权重 `P`，随后 PV MMA 计算 `P @ V`。第一个 K/V 块初始化 `O`，后续块则累加到同一个 `O` Tile 上。全部块处理完成后，收尾阶段将 `O` 除以 `row_sum` 产出最终结果。

接下来的小节按顺序剖析这三个步骤。对于每项 Tile 操作，我们都会明确：由哪些线程执行、操作数与结果的内存布局如何、硬件分发选择哪条通路，以及由哪个 Barrier 将结果交接给下一角色。

代码中以 `S_region`、`P_region` 与 `O_region` 命名同一块 TMEM 分配上的不同视图，分别承载这三类 Tile。`q_stage` 与 `i_q` 都表示当前 Q 阶段，取值为 0 或 1。`S_region[q_stage, :, :]` 选中分数 Tile，`P_region[q_stage, 1, :, :]` 选中其 fp16 权重 Tile，而 `O_region[SMEM_PIPE_DEPTH_Q + q_stage, :, :]` 选中其输出累加器。后文“TMEM 布局与复用”一节将解释其中额外的索引维度及对应的物理列范围。

### QKᵀ MMA

对于当前 Q 阶段与 K 块，QKᵀ MMA 计算：

$$S = Q_{\text{block}}K_{\text{block}}^{\top}$$

`Q_block` 与 `K_block` 的形状均为 `128 x HEAD_DIM`。对 `K_block` 转置后，Q 的每一行与 K 的全部 128 行做点积，生成形状为 `128 x 128` 的分数 Tile：行对应查询，列对应当前 K 块中的键。结果写入 `S_region[q_stage, :, :]`；`MMA_N=128` 即该分数 Tile 的宽度。

```python
Q_tile = T.decl_tensor(Q_smem.ptr_to([q_stage, 0, 0]), ty_args=[T.Tensor(
    (BLK_M, HEAD_DIM), "float16", scope="shared.dyn", align=1024,
    layout=mma_shared_layout("float16", 3, (BLK_M, HEAD_DIM)))])
K_tile = T.decl_tensor(K_smem.ptr_to([kv_stage, 0, 0]), ty_args=[T.Tensor(
    (BLK_N, HEAD_DIM), "float16", scope="shared.dyn", align=1024,
    layout=mma_shared_layout("float16", 3, (BLK_N, HEAD_DIM)))])
T.ptx.tcgen05.fence__after_thread_sync()
if T.cuda.elect_sync():
    Tx.apply(
        T.ptx["tcgen05.mma.cta_group::1.kind::f16"],
        S_region.sub[q_stage, :, :].rearrange("(mr m) (nr n) -> mr nr m n", m=128, n=128),
        Q_tile.rearrange("(mr m) (kr k) -> mr kr m k", m=128, k=16),
        K_tile.rearrange("(nr n) (kr k) -> nr kr n k", n=128, k=16),
        instruction_shape=(128, 128, 16), accum=False,
    )
    s_ready.arrive(q_stage)
```

> **Tile 原语：QKᵀ MMA**
> - 作用域：WG3 warp 0 执行 Warp 级 Tile 操作；1 个当选线程提交完成通知。
> - 布局：SMEM 中的 Q、K → TMEM 中的 `S`（`S_region[q_stage, :, :]`）。
> - 分发通路：`tcgen05`。
> - 交接：`s_ready`（→ Softmax）。

`s_ready` 是一个跟踪 Tensor Core 完成状态的 `TCGen05Bar`。此处 `s_ready.arrive(q_stage)` 会发射一条 `tcgen05.commit` 指令，将此前发射的 QKᵀ MMA 与当前阶段的 Barrier 绑定起来。仅有 1 个当选线程负责发射该 commit。硬件仅在 Tensor Core 彻底写完 `S` 后才会报告完成，因此 Softmax Warpgroup 只需等待 `s_ready` 即可安全读取 `S_region[q_stage, :, :]`。

### 两次 MMA 之间的 Softmax

Softmax 位于两次 MMA 之间，将分数 Tile `S` 转化为未归一化注意力权重 Tile `P`。同样可以从四个维度分析：

> **Tile 原语：Softmax**
> - 作用域：WG0（Q stage 0）/ WG1（Q stage 1），完整 Warpgroup。
> - 布局：TMEM 中的 `S` → 寄存器 → fp16 TMEM 中的 `P`（`P_region[wg_id, 1, :, :]`）。
> - 分发通路：`tcgen05.ld` 读取 `S`，寄存器内执行逐行 Softmax，`tcgen05.st` 写回 `P`。
> - 交接：等待 `s_ready`；通过 `p_o_rescale` 报告前 `K_SPLIT` 列就绪，再通过 `p_ready_2` 报告其余列就绪。

每个分数 Tile 有 128 行，而每个 Softmax Warpgroup 恰好有 128 个线程，因此内核将逻辑第 `r` 行直接指派给第 `r` 号线程。寄存器视图的 `TileLayout` 编码了这一映射：每个线程最终独自处理一行 128 个分数。

每个线程在名为 `s_chunk_buf`、长度为 128 的 fp32 寄存器缓冲区中保存一整行数据。前文为 WG0 与 WG1 分配 200 寄存器上限，主要就是为了容纳这块缓冲区以及其余 Softmax 临时变量。WG0 或 WG1 等到 `s_ready` 之后，通过四次 32 列的 `tcgen05.ld` 操作而非一次整行加载来填充该缓冲区：

```python
s_chunk = T.decl_tensor(s_chunk_buf.data, ty_args=[T.Tensor(
    (128, BLK_N), "float32", scope="local",
    layout=TileLayout(S[(128, BLK_N):(1@tid_in_wg, 1)]))])
T.ptx.tcgen05.fence__after_thread_sync()
for chunk_idx in T.unroll(BLK_N // SOFTMAX_LD_CHUNK):
    start = chunk_idx * SOFTMAX_LD_CHUNK
    Tx.apply(
        T.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"],
        s_chunk.sub[:, start:start + SOFTMAX_LD_CHUNK].view(4, 32, SOFTMAX_LD_CHUNK),
        S_region.sub[wg_id, :, start:start + SOFTMAX_LD_CHUNK].view(4, 32, SOFTMAX_LD_CHUNK),
        scope="warpgroup",
    )
T.ptx.tcgen05.wait__ld.sync.aligned()
```

此处 `SOFTMAX_LD_CHUNK=32`。被分片的是 TMEM 加载操作，而不是 Softmax 计算本身。当前实现以四个 32 值片段读入整行，以控制单条 Tile 指令所涉及的寄存器元组规模。四次加载全部完成后，全部 128 个分数均驻留在各线程寄存器中。这只是当前内核选取的加载粒度，Softmax 依然针对完整一行进行计算。随后每个线程依次完成：

1. 求当前 128 个分数的最大值，结合已保存的 `row_max` 决定新的指数参考基准与 `acc_scale`；
2. 计算该行的各个 $p_{ij}$ 值，并将 fp32 结果转为 fp16 以构造 `P`；
3. 对这些 $p_{ij}$ 求和以更新 `row_sum`。

下方代码节选省略了性能剖析与可选的 WG0/WG1 顺序 Barrier，保留了核心计算逻辑。首先选定新参考基准，并用阈值判断是否需要重缩放旧的 `O`：

```python
if T.constexpr(is_first):
    tile_max[0] = T.float32(-float("inf"))
    for j in T.unroll(BLK_N):
        tile_max[0] = T.max(tile_max[0], s_chunk_buf[j])
else:
    row_max_old = row_max[0]
    tile_max[0] = row_max_old
    for j in T.unroll(BLK_N):
        tile_max[0] = T.max(tile_max[0], s_chunk_buf[j])

row_max_new = tile_max[0]
row_max_safe = T.if_then_else(tile_max[0] == -float("inf"), 0.0, tile_max[0])
if T.constexpr(is_first):
    acc_scale = T.float32(1.0)
else:
    acc_scale_ = (row_max_old - row_max_safe) * scale_log2
    if acc_scale_ >= -rescale_threshold:
        row_max_new = row_max_old
        row_max_safe = row_max_old
        acc_scale = T.float32(1.0)
    else:
        acc_scale = T.exp2(acc_scale_)
row_max[0] = row_max_new
```

接着将分数转换为 base-2 指数自变量，计算 fp32 权重，并强制转换为供 PV MMA 消费的 fp16 格式 `P`。实现中会在硬件 `exp2` 与 `ex2_emulation_tile` 之间进行分流：

```python
for j in T.unroll(BLK_N):
    T.ptx.fma.rn.f32(s_chunk_buf[j], s_chunk_buf[j], T.float32(scale_log2), -row_max_safe * scale_log2)
for frag_idx in T.unroll(4):
    s_chunk_local = s_chunk_buf
    for i in T.unroll(BLK_N // 4 // 2):
        idx = T.meta_var(frag_idx * BLK_N // 4 + 2 * i)
        emu_pairs = T.meta_var(EMU_PAIRS_CAUSAL if is_causal else EMU_PAIRS_NC)
        emu_start = T.meta_var(EMU_START_CAUSAL if is_causal else EMU_START_NC)
        if (i * 2 % 16 < 16 - 2 * emu_pairs or frag_idx >= 3
                or frag_idx < emu_start or apply_mask):
            s_chunk_local[idx] = T.exp2(s_chunk_local[idx])
            s_chunk_local[idx + 1] = T.exp2(s_chunk_local[idx + 1])
        else:
            ex2_emulation_tile(s_chunk_local, idx, 2)
    for j in T.unroll(BLK_N // 4):
        col = frag_idx * BLK_N // 4 + j
        p_chunk_buf[col] = T.float16(s_chunk_buf[col])
```

随后 Softmax 以四个 32 列分片将 `P` 写回 TMEM。因果特化版本先交接前两个分片，非因果特化版本先交接前三个分片。等待第一批写回完成后，向 Barrier 报告前 `K_SPLIT` 列已就绪：

```python
p_chunk = T.decl_tensor(p_chunk_buf.data, ty_args=[T.Tensor(
    (128, BLK_N), "float16", scope="local",
    layout=TileLayout(S[(128, BLK_N):(1@tid_in_wg, 1)]))])
for i in T.unroll(P_SPLIT_Q):
    Tx.apply(
        T.ptx["tcgen05.st.sync.aligned.32x32b.x16.b32"],
        P_region.sub[wg_id, 1, :, i * (BLK_N // 4):(i + 1) * (BLK_N // 4)].view("uint32").view(4, 32, 16),
        p_chunk.sub[:, i * (BLK_N // 4):(i + 1) * (BLK_N // 4)].view("uint32").view(4, 32, 16),
        scope="warpgroup",
    )
T.ptx.tcgen05.wait__st.sync.aligned()
p_o_rescale.arrive(wg_id)

for i in T.unroll(4 - P_SPLIT_Q):
    Tx.apply(
        T.ptx["tcgen05.st.sync.aligned.32x32b.x16.b32"],
        P_region.sub[wg_id, 1, :, (P_SPLIT_Q + i) * (BLK_N // 4):(P_SPLIT_Q + i + 1) * (BLK_N // 4)].view("uint32").view(4, 32, 16),
        p_chunk.sub[:, (P_SPLIT_Q + i) * (BLK_N // 4):(P_SPLIT_Q + i + 1) * (BLK_N // 4)].view("uint32").view(4, 32, 16),
        scope="warpgroup",
    )
T.ptx.tcgen05.wait__st.sync.aligned()
p_ready_2.arrive(wg_id)
```

fp32 精度的 `P` 值仍保留在 `s_chunk_buf` 中。待 WG2 消费完 `acc_scale` 并归还邮箱槽位后，Softmax Warpgroup 使用这些值更新分母：

```python
softmax_corr.empty.wait(wg_id, phase_q)
phase_q ^= 1
if T.constexpr(is_first):
    row_sum[0] = T.float32(0.0)
    for j in T.unroll(BLK_N):
        row_sum[0] += s_chunk_buf[j]
else:
    row_sum[0] = row_sum[0] * acc_scale
    for j in T.unroll(BLK_N):
        row_sum[0] += s_chunk_buf[j]
```

第一段 PV MMA 需要读取 `P[:, 0:K_SPLIT]` 并更新 `O`，因此必须同时等待两个独立条件：Softmax 已将该段 `P` 写入 TMEM，且 WG2 已使 `O` 处于可初始化或可累加状态。`p_o_rescale` 将这两个完成信号合二为一。其余列则通过独立的 `p_ready_2` 交接，使第一段 MMA 无需等待最后的 TMEM 存储完成。

既然 `P` 刚刚在寄存器中算出来，为何还要写回 TMEM？在该内核中，PV MMA 要求其左操作数 `P` 处于 MMA 可直接读取的 TMEM 布局中，而无法直接消费分散在 Softmax 各线程私有寄存器里的值。`P_region` 是同一块物理 TMEM 分配上的 fp16 视图，将 `P` 写入其中即可把逐线程算出的 Softmax 结果转换成下一次 MMA 所需的矩阵操作数。

### PV MMA

一旦当前块的 `P` 与 V 就绪，PV MMA 按如下方式更新 `O`：

```text
first K/V block: O = P_block @ V_block
later K/V blocks: O = O + P_block @ V_block
```

`P` 的形状为 `128 x 128`，V 块的形状为 `128 x d`，因此 `P @ V` 生成 `128 x d` 的输出 Tile。第一个 K/V 块没有历史结果，通过设置 `should_accumulate=false` 直接用乘积初始化 `O`；后续块则设置 `should_accumulate=true`。在这些累加型 MMA 发射之前，WG2 必须先完成对旧 `O` 的重缩放，或确认本轮无需重缩放。

该 MMA 的操作数来自不同内存空间：`P` 位于 TMEM，V 位于 SMEM，而 fp32 累加器 `O` 同样位于 TMEM。内核进一步在针对不同场景调优的 `K_SPLIT` 处将 128 个归约位置切分为两段：因果模式为 64，非因果模式为 96。两段 MMA 代码如下：

```python
V_tile = T.decl_tensor(V_smem.ptr_to([kv_stage, 0, 0]), ty_args=[T.Tensor(
    (BLK_N, HEAD_DIM), "float16", scope="shared.dyn", align=1024,
    layout=mma_shared_layout("float16", 3, (BLK_N, HEAD_DIM)))])

# Preserve the full V stage's layout when selecting either K segment.
T.ptx.tcgen05.fence__after_thread_sync()
if T.cuda.elect_sync():
    Tx.apply(
        T.ptx["tcgen05.mma.cta_group::1.kind::f16"],
        O_region.sub[SMEM_PIPE_DEPTH_Q + i_q, :, :].rearrange("(mr m) (nr n) -> mr nr m n", m=128, n=128),
        P_region.sub[i_q, 1, :, :K_SPLIT].rearrange("(mr m) (kr k) -> mr kr m k", m=128, k=16),
        V_tile.sub[:K_SPLIT, :].permute(1, 0).rearrange("(nr n) (kr k) -> nr kr n k", n=128, k=16),
        instruction_shape=(128, 128, 16), accum=should_accumulate, b_major="mn",
    )

p_ready_2.wait(i_q, phase_tmem)
T.ptx.tcgen05.fence__after_thread_sync()
if T.cuda.elect_sync():
    Tx.apply(
        T.ptx["tcgen05.mma.cta_group::1.kind::f16"],
        O_region.sub[SMEM_PIPE_DEPTH_Q + i_q, :, :].rearrange("(mr m) (nr n) -> mr nr m n", m=128, n=128),
        P_region.sub[i_q, 1, :, K_SPLIT:BLK_N].rearrange("(mr m) (kr k) -> mr kr m k", m=128, k=16),
        V_tile.sub[K_SPLIT:BLK_N, :].permute(1, 0).rearrange("(nr n) (kr k) -> nr kr n k", n=128, k=16),
        instruction_shape=(128, 128, 16), accum=True, b_major="mn",
    )
```

> **Tile 原语：PV MMA**
> - 作用域：WG3 warp 0 执行 Warp 级 Tile 操作。
> - 布局：TMEM 中的 `P` + SMEM 中的 V → TMEM 中的 `O`（`O_region[SMEM_PIPE_DEPTH_Q + i_q, :, :]`）。
> - 分发通路：带 TMEM 操作数的 `tcgen05`。
> - 交接：第一段等待 `kv_load.full` 与 `p_o_rescale`；第二段额外等待 `p_ready_2`。最后一个 K/V 块完成后，通过 `o_ready` 将结果交接给收尾阶段。

`kv_load.full` 确认 V 已进入 SMEM；`p_o_rescale` 同时确认 `P` 的前 `K_SPLIT` 列已写入 TMEM 且 `O` 已就绪可供初始化或继续累加。发射第一段 MMA 后，内核等待 `p_ready_2` 获取剩余列，再以 `accum=True` 发射第二段。第二段始终开启累加：即便在第一个 K/V 块中，`O` 里也已经保存了第一段产生的部分和。

这里的内层 K 维度即 `P(128×128) @ V(128×d)` 的归约维——当前 K/V 块内的 128 个位置。每个 `MMA_K=16` 步长消耗 16 个位置。非因果路径将 6 步合为 96 位置的第一段、留出 32 位置作为第二段；因果路径则每段各 4 步、均为 64 位置：

1. Softmax 将 `P` 分作四个 32 列分片写回。
2. 一旦非因果模式的前三个分片（或因果模式的前两个分片）写回完毕，PV MMA 即刻启动，计算 `P` 的前 `K_SPLIT` 列与 `V` 对应行的乘积。
3. 剩余分片通过 `p_ready_2` 等待同步。
4. 第二段 MMA 消费剩余分段，完成整个 Tile 的计算。

这种切分缩短了 Tensor Core 等待 `P` 写回的空转时间。如果将全部 128 个归约位置作为整体一次性交接，PV MMA 必须等到全部四个 `P` 分片都落入 TMEM 才能开始；拆分后，它可以在 Softmax 执行最后一段 TMEM 存储与完成通知的同时，提前启动前 `K_SPLIT` 列的计算。

## TMEM 布局与复用

FA4 为每个 CTA 分配了 128 行 × 512 物理列的 TMEM，每个行列坐标处为一个 32-bit 单元。两个 Q 阶段各自需要一个 128 列的 fp32 分数 Tile `S` 和一个 128 列的 fp32 输出累加器 `O`。仅这两类 Tile 就已恰好占满全部 512 列：

```text
2 stages × (128 columns for S + 128 columns for O) = 512 columns
```

源码首先在这块分配之上创建两个缓冲区视角。`move_base_to(0)` 将分配游标重置回起点，因此 `tmem_as_f16` 与 `tmem` 从完全相同的 TMEM 物理列起始：

```python
# The reference reserves all 512 columns, so its TMEM base is zero.
if (wg_id == 3) & (warp_id == 0):
    T.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
        tmem_addr.ptr_to([0]), N_COLS_TMEM)
tmem = T.cuda.decl_tmem(T.uint32(0), ty_args=[T.Tensor(
    (128, N_COLS_TMEM), "float32", scope="tmem",
    layout=TileLayout(S[(128, N_COLS_TMEM):(1@TLane, 1@TCol)]))])
tmem_as_f16 = tmem.view("float16")
```

这两个缓冲区每行包含完全相同的比特数：

```text
tmem:         512 × 32 bits = 16384 bits
tmem_as_f16: 1024 × 16 bits = 16384 bits
```

因此 `tmem_as_f16` 只是同一 TMEM 行的另一种索引视图，而非第二次物理分配。硬件仍然将每行划分为 512 个 32-bit 宽的单元，我们称单元编号为物理列（physical column）。透过 fp16 缓冲区视图，每个物理列呈现为两个可独立索引的 16-bit 元素槽位：

```text
physical column p (32 bits)
┌────────────────┬────────────────┐
│ fp16 slot 2p   │ fp16 slot 2p+1 │
└────────────────┴────────────────┘
```

由此，`tmem[:, p]` 将整个单元作为一个 fp32 值寻址，而 `tmem_as_f16[:, 2p]` 与 `tmem_as_f16[:, 2p+1]` 分别寻址其中的两个 fp16 值。

随后源码通过 `rearrange()` 在该分配上构造按阶段索引的视图：

```python
S_region = T.meta_var(tmem.rearrange("m (s n) -> s m n", n=MMA_N))
O_region = S_region
P_region = T.meta_var(
    tmem_as_f16.rearrange("m (s two n) -> s two m n", two=2, n=MMA_N)
)
```

这里 `MMA_N=BLK_N=128`，Q 流水线包含两个阶段。对 fp32 缓冲区做重排会划分出四个 128 列块：`S_region[0:2, :, :]` 选中两个分数阶段；`O_region` 与其别名共享同一视图，并取编号 `SMEM_PIPE_DEPTH_Q + i_q`（即 2 和 3）作为两个输出累加器。对 fp16 别名视图做重排，则将每个 256 元素块进一步拆为低半区和高半区各 128 个元素。`P_region[i_q, 1, :, :]` 选中的正是分数阶段 `i_q` 对应的高半区。

对于 `P0`，设 `n` 为 Tile 内的逻辑列号：

```text
P_region[0, 1, :, n]
    -> tmem_as_f16[:, 128 + n]       # col_start = 128
    -> physical column 64 + n // 2
```

因此，`P0[:, 0]` 与 `P0[:, 1]` 占据物理列 64 的两个 16-bit 半字，`P0[:, 2]` 与 `P0[:, 3]` 占据物理列 65。128 个 fp16 值共填满 64 个物理列 `[64, 128)`。

对于 stage 1，fp16 起始列为 `128 + 1 × 256 = 384`：

```text
P_region[1, 1, :, n]
    -> tmem_as_f16[:, 384 + n]
    -> physical column 192 + n // 2
```

因此 `P1` 占据物理列 `[192, 256)`。下图与表格汇总了所有区域的最终排布：

![S、P 和 O 槽位共享同一份 TMEM 分配](/assets/images/tmem_layout_v3.png)

| 区域 | 每行存储的数据 | 占用的物理列范围 |
|---|---:|---:|
| `S0` | 128 个 fp32 分数 | `[0, 128)` |
| `P0` | 128 个 fp16 权重 | `[64, 128)`，复用 `S0` 的后半区 |
| `S1` | 128 个 fp32 分数 | `[128, 256)` |
| `P1` | 128 个 fp16 权重 | `[192, 256)`，复用 `S1` 的后半区 |
| `O0` | 128 个 fp32 累加值 | `[256, 384)` |
| `O1` | 128 个 fp32 累加值 | `[384, 512)` |

内核并未为 `P` 单独预留区域。这里的重叠属于时间上的复用（temporal reuse），`S` 与 `P` 绝不会同时共存于同一段比特中。以 stage 0 为例，QKᵀ MMA 先把完整的 `S0` Tile 写入物理列 `[0, 128)`；Softmax 将全部 `S0` 读入寄存器后，把 128 个 fp16 的 `P0` 值每两个打包为一列写入 `[64, 128)`。这次写入覆写了不再需要的后 64 个 fp32 分数。

这种复用要求三项操作严格按序执行：首先，Softmax 必须把完整的 `S` Tile 读入寄存器之后，才能让 `P` 覆写 `S` 的后半区；其次，PV MMA 必须等到对应的 `P` 分片全部写回完成才能读取；最后，下一次 QKᵀ MMA 必须等到当前 `P` 已被消费完毕，才允许再次覆写该区域。

仅靠源码级的普通程序顺序并不足以保证这些条件。QKᵀ MMA 的 `tcgen05.commit` 通过 `s_ready` 报告完成并放行 Softmax；Softmax 只有在 TMEM 到寄存器的加载全部结束后才会使用这些分数。写回 `P` 时，先执行 `tcgen05.wait::st` 等待异步 TMEM 存储完成，再由 Softmax 线程向 `p_o_rescale` 或 `p_ready_2` 报告到达；PV MMA 读取前先等待对应的 Barrier。最后，WG3 warp 0 由同一发射线程按固定 `tcgen05` 序列依次发出 PV MMA 与紧随其后的 QKᵀ MMA，且编译降级（lowering）必须保留二者之间所需的 `tcgen05` 硬件依赖。正是这些完成通知与定序机制共同保障了别名重叠的 TMEM 区域不会被提前读取或提前覆写。

定义好上述视图后，计算代码即可通过结构化索引直接选用 `S`、`P` 与 `O`，而无需手动换算原始 TMEM 列号。

## 关键 Barrier 协议

前文的汇总表已经列出了每个 Barrier 的通知者、完成条件以及所放行的操作。本节重点展开最容易混淆的两套协议：QKᵀ 与 PV MMA 各自等待的就绪条件，以及 Softmax 与 WG2 通过“命名就绪 / 空槽归还”握手来复用 SMEM 逐行状态交换槽位的机制。

### 每次 MMA 等待的条件

下图展示了 QKᵀ MMA 以及两段 PV MMA 各自的就绪闸门（readiness gates）：即每段 MMA 在发射前必须满足哪些操作数与累加器就绪条件。

![QKᵀ MMA 等待 Q 和 K；两段 PV MMA 分别等待对应的 P 和 V 范围以及 O 就绪](/assets/images/flash_attention_main_handoff.png)

上半部分为 QKᵀ MMA：`q_load.full` 证明当前 Q 阶段已驻留 SMEM，`kv_load.full` 证明当前 K 阶段已驻留 SMEM。只有当两个条件同时满足时，QKᵀ MMA 才能计算并产出 `S`。

下半部分将 PV MMA 拆分为代码实际发射的两段，并以通用符号 `K_SPLIT` 标出分段边界（非因果路径 `K_SPLIT=96`，即 96+32；因果特化路径 `K_SPLIT=64`，即 64+64）。`kv_load.full` 证明完整的 `V` Tile 已驻留 SMEM，而 `p_o_rescale` 同时汇合了两个条件：`P[:, 0:K_SPLIT]` 已写入 TMEM，且 `O` 槽位已可供初始化或继续累加。第一个 K/V 块直接初始化 `O`；后续块则必须先完成必要的重缩放，或确认本轮无需重缩放。

发射第一段后，同一 MMA Warp 等待 `p_ready_2`，随后以 `P[:, K_SPLIT:128]` 与 `V[K_SPLIT:128, :]` 发射第二段，并通过 `accum=True` 更新同一块 `O` Tile。这里无需再次等待 `kv_load.full`，因为该 Barrier 早已证明整个 `V` Tile 全部就绪。`p_ready_2` 仅把关第二段，因此不会拖慢第一段的启动。

`p_o_rescale` 的期望到达计数为 256：Softmax Warpgroup 在存完 `P` 的前 `K_SPLIT` 列后贡献 128 次到达，WG2 在确认 `O` 就绪后贡献另外 128 次到达。对于第一个 K/V 块，不存在旧 `O`，WG2 会提前贡献其一半到达计数；在后续块中，WG2 则在完成重缩放或判定无需重缩放之后报告到达。全部 256 次到达凑齐后，第一段 PV MMA 才能开始。`p_ready_2` 的期望计数为 128，由 Softmax Warpgroup 在写完剩余列后贡献，仅放行第二段 PV MMA。

### 将逐行状态从 Softmax 传递至 WG2

Softmax Warpgroup 需要向 WG2 传递逐行的 `acc_scale`，告知其 TMEM 中旧 `O` Tile 的每一行应缩放多少倍；在非因果路径下，还要传递最终的 `row_sum[row]`，以便 WG2 计算 `O[row, :] / row_sum[row]`（因果路径改为由 WG0/WG1 直接执行该收尾步骤）。内核在 SMEM 缓冲区 `sScale` 中为每个 Q 阶段预留了一个可复用的交换槽位，下文称其为“邮箱（mailbox）”。Softmax 写入槽位后，通过硬件命名 Barrier 发送就绪信号；WG2 读取完毕后，通过 `softmax_corr.empty` 归还槽位。下图展示了单个邮箱槽位的双向握手：

![Softmax 与 WG2 通过命名就绪 Barrier 与空槽归还 Barrier 复用同一个 SMEM 邮箱](/assets/images/flash_attention_softmax_correction.png)

可以将命名 Barrier 与 `softmax_corr.empty` 理解为一对“生产者就绪 / 资源归还”配对：

1. Softmax 在复用缩放/求和槽位前，先等待 `softmax_corr.empty`。
2. Softmax 将 `acc_scale` 或最终的 `row_sum` 写入该槽位。
3. Softmax 对该阶段的命名 Barrier 执行 `T.ptx.bar.arrive`。
4. WG2 通过 `T.ptx.bar.sync` 汇合该 Barrier，然后读取槽位数据。
5. WG2 在 `softmax_corr.empty` 上报告到达。
6. Softmax Warpgroup 在下一相位即可安全复用该槽位。

当 `GQA_RATIO != 1` 时，每个 Q 阶段使用一个 256 线程命名 Barrier 将整个 Softmax Warpgroup 与 WG2 配对；当 `GQA_RATIO == 1` 时，则改用四个 64 线程命名 Barrier 将对应的 32 线程 Warp 两两配对。命名 Barrier 没有显式相位参数，而是按参与线程数自动循环复用；与之相对，`softmax_corr.empty` 是带有相位的 `MBarrier` 流水线。

第一个 K/V 块没有旧 `O`，本不需要 `acc_scale`，但 Softmax 与 WG2 仍然会同步一次并归还槽位，以确保后续迭代的相位严格对齐。随后的迭代通过同一邮箱传递 `acc_scale`；在非因果路径上，最后一次交接传递 `row_sum`。

内核交错执行两个 Q 阶段的校正。WG2 处理完阶段 `i_q` 后，会调用 `softmax_corr.empty.arrive(1 - i_q)` 放行另一个 Softmax 阶段，从而使 WG0 与 WG1 保持固定的交替顺序；而在非因果收尾阶段读完最终 `row_sum` 后，WG2 则归还同一阶段 `i_q` 的槽位。因此，上图描绘的是单个邮箱槽位的协议，而实际代码中的阶段索引还体现了这种双阶段交错机制。

`softmax_corr.empty` 与 `p_o_rescale` 服务于截然不同的目的：前者推进 Softmax 邮箱协议，后者则向 PV MMA 证明 `P` 与 `O` 均已满足第一段 MMA 的输入前提。

总体而言，FA4 相比 GEMM 新增的大多数 Barrier 都围绕着 Softmax 展开。寄存器计算、`P` 的 TMEM 覆写以及可选的 `O` 重缩放插入在 QKᵀ MMA 与 PV MMA 之间，因此每个边界都需要显式的就绪或复用信号。

## 流水线时间线

交接图说明了每个角色在消费 Tile 之前必须满足哪些前提条件，但它并未展现哪些角色可以在同一时刻并发执行。一个 Barrier 可能在消费者抵达之前就已完成，也可能迫使消费者停顿等待，因此数据依赖与执行时序需要用两张视图分别刻画。

由于不同 Tile 流的前进速率各不相同，这里不存在单一统一的流水线深度。内核为每条流分别维护循环阶段：

- **Q 流水线深度为 2**：单个 CTA 同时推进两个查询 Tile，由 WG0 与 WG1 分别承担阶段 0 与阶段 1 的 Softmax。
- **KV 流水线深度为 3**：K 与 V 块按逆序流经三个可复用的 SMEM 阶段，同时供给两个查询 Tile。
- **TMEM 流水线深度为 2**：两个查询 Tile 使用独立的 S/P/O 槽位，在各自交接完成后进入下一相位。

下图以非因果路径为时间线，展示了当这些流水线全部运转起来之后，各角色如何在大致相同的时间窗口内重叠执行，并区分了初始化（prologue）、稳态 K/V 循环（steady-state）以及最终排空（drain）三个时期：

![FA4 流水线中 TMA 加载、QKᵀ 与 PV MMA、Softmax、校正与 TMA 存储的重叠执行](/assets/images/flash_attention_pipeline_v2.png)

请用这张图观察各角色如何重叠执行，并配合前文的交接图核对生产者与消费者之间精确的等待与到达关系——两张图分别刻画了执行重叠与正确性依赖。

图中的每一行都对应代码中的一个角色分支：

- WG3 warp 1 发射 TMA 加载。
- WG3 warp 0 发射 QKᵀ MMA 与 PV MMA。
- WG0 与 WG1 分别为两个 Q 阶段运行 Softmax。
- WG2 在首次迭代前预释放两个 `O` 槽位，在后续迭代按需重缩放 `O`，最后执行输出归一化。
- WG3 warp 2 发射 TMA 存储。

从左向右阅读该图，可以看到流水线的一次典型推进。设 $n$ 为这两个查询 Tile 所需的 K/V 块总数。内核从最后一个有效块开始逆序遍历 `n-1`、`n-2` 等等。加载 Warp 依次启动 `Q0`、`K[n-1]`、`Q1`、`V[n-1]`，随后继续加载编号递减的 K/V 块。MMA Warp 产出 `S0` 与 `S1`，再由 WG0/WG1 将它们转换为 `P0` 与 `P1`。

MMA Warp **并非**先把所有 QKᵀ MMA 跑完再去跑所有 PV MMA。一旦两个 Q 阶段完成预热，它便交替发射两类 MMA：先执行当前 `V` 块的 PV MMA，紧接着执行下一个 `K` 块的 QKᵀ MMA，如此往复：

```text
score Q0*K[n-1]
score Q1*K[n-1]
value P0*V[n-1]
score Q0*K[n-2]
value P1*V[n-1]
score Q1*K[n-2]
value P0*V[n-2]
...
```

正是这种交错排程，才使得图中 QKᵀ MMA、Softmax、校正与 PV MMA 所在行能够并行重叠，而不是逐阶段串行推进。

时间线最左侧的 `pre-release O0/O1` 事件发生在主循环之前。此时 TMEM 中尚无旧 `O`，因此 WG2 立即向两个 `p_o_rescale` 槽位贡献到达计数，放行首轮 PV MMA 以 `accum=false` 直接初始化 `O0` 与 `O1`。进入稳态循环后，WG2 在对应 Softmax 产出 `acc_scale` 之后按需重缩放旧 `O`，随后放行下一次 PV MMA。省略号代表这一交错过程一直持续到 `V[0]`。待最后两次 PV MMA 全部完成后，WG2 对 `O0` 与 `O1` 执行最终归一化，WG3 warp 2 再按序发射两次 TMA 存储。

Q Tile、K/V 块与 TMEM 槽位以各自不同的节拍推进。内核使用 `PipelineState` 追踪 K/V 循环流水线的阶段索引与相位，并为 Q 与 TMEM 槽位维护独立的局部相位变量。各条通路因而能各自等待专属 Barrier，并在对应消费者使用完毕后独立复用存储空间。

## 重缩放与写回

前文“算法结构”一节已经推导出校正规则：当 `delta >= -8` 时，Softmax 保留旧参考基准，`acc_scale = 1`，TMEM 中的 `O` Tile 无需改动；当 `delta < -8` 时，Softmax 采纳新基准，旧 `O` 必须在继续累加之前乘以 `acc_scale = exp2(delta)`。

`row_sum` 常驻于 Softmax Warpgroup 的寄存器中，可以在常规更新时顺手乘以 `acc_scale`；但 `O` 存放在 TMEM 里，必须经由 WG2 走一条独立的数据通路。Softmax 将逐行 `acc_scale` 写入 SMEM 邮箱后，统计量命名 Barrier 放行 WG2，由其从 TMEM 读出当前 `O`、乘以缩放因子后再写回：

```python
o_row = T.alloc_local((RESCALE_TILE,), "float32")
o_row_wg = T.decl_tensor(o_row.data, ty_args=[T.Tensor(
    (128, RESCALE_TILE), "float32", scope="local",
    layout=TileLayout(S[(128, RESCALE_TILE):(1@tid_in_wg, 1)]))])
o_tile = O_region.sub[SMEM_PIPE_DEPTH_Q + i_q, :, d_start:d_start + RESCALE_TILE]
T.ptx.tcgen05.fence__after_thread_sync()
Tx.apply(T.ptx["tcgen05.ld.sync.aligned.32x32b.x16.b32"],
         o_row_wg.view(4, 32, RESCALE_TILE), o_tile.view(4, 32, RESCALE_TILE),
         scope="warpgroup")
T.ptx.tcgen05.wait__ld.sync.aligned()
for j in T.unroll(RESCALE_TILE):
    o_row[j] *= acc_scale
Tx.apply(T.ptx["tcgen05.st.sync.aligned.32x32b.x16.b32"],
         o_tile.view(4, 32, RESCALE_TILE), o_row_wg.view(4, 32, RESCALE_TILE),
         scope="warpgroup")
T.ptx.tcgen05.wait__st.sync.aligned()
```

WG2 中的每个 Warp 负责 32 行，并独立决定自己管辖的行是否需要校正。每个线程（lane）根据 `acc_scale` 生成逐行标志 `should_rescale`，再通过 `any_sync` 在当前 Warp 内归约这 32 个标志。如果全部 32 行的缩放因子均为 1，该 Warp 直接跳过整段 TMEM → 寄存器 → TMEM 数据通路；只要有任意一行需要校正，该 Warp 就处理自己的 32 行条带（其中缩放因子为 1 的行乘以 1 保持不变）。WG2 的其余 Warp 各自对所属行做出独立决策。

相应的控制流精简如下：

```python
should_rescale = T.Select(acc_scale < T.float32(1.0), 1, 0)
any_needs_rescale: T.uint32
T.ptx.vote_sync.any.pred(any_needs_rescale, T.ptx.pred(should_rescale != 0), T.uint32(0xFFFFFFFF))

if any_needs_rescale != 0:
    # This warp: TMEM -> registers -> multiply -> TMEM
    ...

# The correction loop returns the other Q stage in its alternating protocol.
p_o_rescale.arrive(i_q)
softmax_corr.empty.arrive(1 - i_q)
```

跳过数据通路**绝不会**跳过同步协议。每个 Warp 依然照常贡献 `p_o_rescale` 与 `softmax_corr.empty` 所需的到达计数，从而放行后续 PV MMA 并将 Softmax 邮箱归还复用。

因此，条件重缩放充当了一套两级过滤器：首先由阈值测试使大量行的 `acc_scale = 1`；随后由 `any_sync` 检验当前 Warp 负责的 32 行是否可以整体跳过校正数据通路。即便跳过了 TMEM 加载、乘法与写回，该 Warp 仍会按规程执行 Barrier 到达以推进流水线。

当确实需要校正时，各 Warp 对其负责的 `O` 行条带执行如下 TMEM → 寄存器 → TMEM Tile 操作：

> **Tile 原语：校正（重缩放）**
> - 作用域：WG2；各 Warp 独立判断并处理各自管辖的 32 行。
> - 布局：TMEM 中的 `O` → 寄存器 → TMEM 中的 `O`（`O_region[SMEM_PIPE_DEPTH_Q + i_q, :, :]`）。
> - 分发通路：`tcgen05.ld` 读取、TMEM store 写回，其间在寄存器中执行乘法。
> - 交接：汇合统计量命名 Barrier；分别在 `p_o_rescale`（→ PV MMA）与 `softmax_corr.empty`（→ Softmax）上报告到达。

从头至尾追踪这一同步链路：

1. Softmax 将缩放因子写入 SMEM。
2. WG2 汇合该阶段的统计量命名 Barrier。
3. WG2 的每个 Warp 检查其 32 行，仅在必要时更新 TMEM 中的 `O`。
4. 无论数据通路是否执行，WG2 均完成 `p_o_rescale` 与 `softmax_corr.empty` 所需的到达通知。
5. WG3 的 PV MMA 随即可以消费 `P` 并累加到已重缩放的 `O` Tile 上。

非因果 K/V 循环结束后，WG2 从校正模式切换至收尾模式（epilogue）。它等待最终的 `row_sum`、`o_ready` 以及一个可复用的 `O_smem` 阶段，随后从 TMEM 读回最终 `O`、乘以 `1 / row_sum`、转换为 fp16 并写入 `O_smem`。`corr_epi.full` 将该 Tile 交接给 WG3，由其 TMA store Warp 写回 GMEM。因果特化版本则改为在 WG0/WG1 中完成同样的归一化与 SMEM 暂存。

若要将该内核扩展用于训练时的前向传播，通常还需要额外写出对数求和指数（log-sum-exp，LSE）供反向传播复用，否则反向阶段必须重新计算。当前实现仅写出最终输出 `O`。

设 $r_i$ 为最终保存在 `row_max` 中的指数参考基准。源码从未经缩放的 $QK^\top$ 分数中选取该基准，仅在求指数时才乘上 `scale_log2`。延迟重缩放意味着 $r_i$ 未必等于精确的行最大值，但所有累积权重都是相对于同一个 $r_i$ 表示的：

$$
\mathrm{row\_sum}_i
= \sum_{j\in\mathrm{valid}}
  \exp\left(\frac{s_{ij}-r_i}{\sqrt d}\right)
= \sum_{j\in\mathrm{valid}}
  2^{(s_{ij}-r_i)\,\mathrm{scale\_log2}}.
$$

将参考基准加回，即得到缩放后 logits 的自然对数 LSE：

$$\mathrm{LSE}_i = \log(\mathrm{row\_sum}_i) + r_i / \sqrt{d}$$

该推导仅要求 `row_sum` 与 $r_i$ 采用相同的参考基准，并不要求 $r_i$ 必须是精确最大值。公式适用于 `row_sum > 0` 的有效行；没有任何有效键的行其 LSE 为 $-\infty$。当前实现不写出 LSE。

## 因果掩码

因果注意力（Causal attention）只允许每个查询关注不晚于自身位置的键。当 Q 与 K 长度相等时，有效区域位于分数矩阵的主对角线及其下方。对于不等长情形，当前实现采用右下角对齐（bottom-right-aligned）的因果掩码：查询位置 `i` 最多只能访问键位置 `i + SEQ_LEN_KV - SEQ_LEN_Q`（并以 `SEQ_LEN_KV - 1` 截断）。内核在两个层级处理该约束：完全无效的块直接跳过，跨越边界的块则对无效列施加掩码。

在块级，`n_block_max_of(...)` 返回当前 Q 任务所需 K/V 块的开区间上界。循环仅遍历 `0` 到 `n_block_max - 1`，绝不加载编号更高、不含任何有效分数的块。

跨越因果边界的块同时包含有效列与无效列。这类块仍会运行 QKᵀ MMA，但 Softmax 在求指数之前会将无效列掩盖掉：针对每一行，根据查询位置与块偏移推导出列上限，保留不超过上限的列，并在寄存器中将之后的列置为 `-inf`。这些列不会影响行最大值，求指数后的 $p_{ij}$ 严格为 0。

内核并没有为每个元素逐一做坐标比较，而是通过 `mask_r2p(...)` 将列上限转换为一组位掩码（bit masks）。每个掩码至多覆盖 32 个元素，并通过位测试生成谓词，从而降级为高效的寄存器到谓词（register-to-predicate）指令路径。完全落在因果边界内部的块保留全部列，根本不需要任何掩码操作。

因果模式保持了整体的 QKᵀ MMA → Softmax → PV MMA 链路，但在若干调度与交接细节上做出了调整：裁剪了 K/V 循环迭代次数，在寄存器驻留的 Softmax 中插入了掩码逻辑，将 PV 拆分改为 64+64，并将最终收尾移入 WG0/WG1 以省去最后一次发往 WG2 的 `row_sum` 交接。

## GQA 支持

分组查询注意力（Grouped Query Attention，GQA）允许多个查询头共享同一个 K/V 头，从而减少 K/V 的存储与访存流量。当存在 `num_qo_heads` 个查询头与 `num_kv_heads` 个 K/V 头时，每个 K/V 头服务 `GQA_RATIO = num_qo_heads // num_kv_heads` 个查询头。内核每次针对一个被调度的 `kv_head_idx` 处理整组查询头：

```python
GQA_RATIO = num_qo_heads // num_kv_heads
SEQ_Q_PER_TILE = BLK_M // GQA_RATIO
```

其核心技巧在于重新解释 Q Tile 的 128 行。当 `GQA_RATIO=4` 时，这 128 行代表 32 个序列位置 × 4 个查询头。对于 Tile 内的任意一行 `row`：

```text
seq_offset    = row // GQA_RATIO
q_head_offset = row % GQA_RATIO
q_head        = kv_head_idx * GQA_RATIO + q_head_offset
```

Q 的加载通过一个 4D 视图 `(stage, sequence, query head within the group, dim)` 表达这种打包关系：源张量是自然排布的 `Q[batch, seq, qo_head, dim]`，目标则是同一块 SMEM Tile——稍后 QKᵀ MMA 会直接将其视为平坦的 `128 x HEAD_DIM` 操作数来读取。该视图直接告诉 TMA 引擎如何解释源与目标坐标，无需额外的重排搬运步骤：

```python
# Two 64-element boxes match the 128-byte TMA swizzle atom.
for d_half in T.unroll(2):
    q_half = T.decl_tensor(Q_smem.ptr_to([i_q, 0, d_half * 64]), ty_args=[T.Tensor(
        (BLK_M, 64), "float16", scope="shared.dyn", align=1024,
        layout=mma_shared_layout("float16", 3, (BLK_M, 64)))])
    Tx.apply(
        T.ptx["cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes"],
        q_half.view(1, SEQ_Q_PER_TILE, GQA_RATIO, 64)[:, :, :, :], Q[:, :, :, :],
        box=(1, SEQ_Q_PER_TILE, GQA_RATIO, 64),
        coords=(batch_idx, m_start + i_q * SEQ_Q_PER_TILE,
                kv_head_idx * GQA_RATIO, d_half * 64),
        swizzle=3, mbar=q_load.full.ptr_to([i_q]),
    )
```

K 与 V 不会为每个查询头重复拷贝；打包进 Q 各行的全部 `GQA_RATIO` 个查询头共同复用 `kv_head_idx` 对应的同一份 K/V Tile。输出侧则与输入侧镜像对称：收尾阶段之后，借助匹配的 4D 视图将打包行直接存回 `O[batch, seq, qo_head, dim]`。

GQA 完全不改变 QKᵀ MMA、Softmax 或 PV MMA 的 Tile 形状：计算通路看到的仍然是普通的 `128 x HEAD_DIM` 查询操作数。仅 Q 加载与 O 存储使用 4D 视图在“按阶段索引的打包行”与“(序列位置, 查询头)”坐标间完成翻译；调度器的查询块步长以及因果掩码的行位置计算同样利用 `SEQ_Q_PER_TILE` 与 `GQA_RATIO` 来解析这些打包行。

## Tile 调度

调度器将每个 CTA 映射到一个 `(batch, kv_head, m_block)` 注意力任务。单个 `m_block` 包含前文介绍的两个 Q 阶段，因此每个任务同时推进两块查询 Tile。由于因果掩码使不同任务的计算量极不均衡，因果模式与非因果模式采用了截然不同的调度策略：

- **非因果模式**采用 `FlashAttentionLinearScheduler`。每个任务需要遍历相同数量的 K/V 块，因此内核启动固定数量的常驻（persistent）CTA。每完成一个任务，各 CTA 将其线性任务索引递增 `num_ctas` 并领取下一个任务。
- **因果模式**采用 `FlashAttentionLPTScheduler`。靠前的 Q 块可能只需访问 1 个 K/V 块，而靠后的 Q 块则可能要访问全部 K/V 块。该调度器首先逆转 `m_block` 的顺序，让靠后、计算量更重的块优先被调度，从而减轻启动尾部的负载不均；同时它按 `L2_SWIZZLE` 对展平后的 `batch × kv_head` 索引分组：在推进到下一个 `m_block` 之前，先遍历当前分组内的所有 batch/KV-head 任务，从而在沿 `m_block` 推进时使一组规模受控的 K/V 工作集常驻 L2 缓存。当前实现在因果模式下为每个任务启动一个 CTA。

上述调度常量是针对本书使用的 B200 配置调优的，并非所有 Blackwell GPU 的通用参数：`max_ctas=148` 将非因果常驻工作 CTA 数限制在 148 个；`L2_SIZE=50 MiB` 是计算 `L2_SWIZZLE` 时假定的可用缓存预算，而非 GPU 上报的完整 L2 容量。在具有不同 SM 数量或缓存配置的 Blackwell GPU 上，应当重新调优这些数值或根据目标硬件配置自动推导。

两种调度器对外暴露统一的循环接口：

```python
while scheduler.valid():
    m_block_idx = scheduler.m_block_idx
    batch_idx = scheduler.batch_idx
    kv_head_idx = scheduler.head_idx
    # process one Q block against its K/V block range
    scheduler.next_tile()
```

差异仅体现在 `next_tile()` 中：非因果模式下常驻 CTA 会推进至下一个任务，而因果模式下每个 CTA 仅归属当前单个任务，调用后随即退出循环。两种模式在循环体内执行的局部原语完全一致：TMA load、QKᵀ MMA、Softmax、PV MMA、校正与 TMA store。

## 编译与验证

运行完整的原生内核需要包含 [uniform-root 矩阵描述符支持](https://github.com/tlopex/tvm-tirx/tree/fix/hoist-uniform-tile-mma-descriptors) 的编译器构建版本；`apache-tvm-tirx==0.1.0a6` 尚未包含该特性。

要运行完整 FA4，请按 README 说明安装最新配套仓库，导入 `flash_attention4_tileop.py`，编译内核并将其输出与 PyTorch 参考结果对比。使用 `get_flash_attention4_kernel` 构造内核，使用 `build_tensor_maps` 编码入口函数所需的张量映射（tensor-map）描述符。

当前的 `flash_attention4_tileop.py` 是面向固定 Tile 形状的特化实现，而非通用注意力接口，其输入必须满足以下约束：

- `NUM_QO_HEADS` 必须能被 `NUM_KV_HEADS` 整除，得到整数 `GQA_RATIO`。
- `GQA_RATIO` 当前支持 1、2、4 和 8，以确保 128 个打包 Q 行能均匀映射回序列位置。
- `HEAD_DIM` 当前必须为 128；TMEM 分区、PV MMA 与收尾阶段均围绕该宽度组织。
- 无论因果还是非因果模式，入口点都要求 `SEQ_LEN_KV` 能被 `BLK_N=128` 整除。

下方示例在编译前会先校验这些前提条件：

```python
import torch
import torch.nn.functional as F
import tvm_tirx
from tirx_kernels.ported.flashattention.flash_attention4_tileop import (
    build_tensor_maps,
    get_flash_attention4_kernel,
)

B, S, Hq, Hkv, D = 1, 1024, 32, 8, 128   # GQA: 32 query heads share 8 KV heads
assert Hq % Hkv == 0
assert Hq // Hkv in (1, 2, 4, 8)
assert D == 128
assert S % 128 == 0

Q = torch.randn(B, S, Hq, D, dtype=torch.float16, device="cuda")
K = torch.randn(B, S, Hkv, D, dtype=torch.float16, device="cuda")
V = torch.randn(B, S, Hkv, D, dtype=torch.float16, device="cuda")
O = torch.empty(B, S, Hq, D, dtype=torch.float16, device="cuda")
kernel = get_flash_attention4_kernel(B, S, S, Hq, Hkv, D, is_causal=False)
target = tvm_tirx.target.Target("cuda")
with target:
    ex = tvm_tirx.tirx.compile(tvm_tirx.IRModule({"main": kernel}), target=target)
tensor_maps = build_tensor_maps(
    Q, K, V, O,
    batch_size=B, seq_len_q=S, seq_len_kv=S,
    num_qo_heads=Hq, num_kv_heads=Hkv, head_dim=D,
    is_causal=False,
)
ex.mod(*(desc.ptr for desc in tensor_maps))
torch.cuda.synchronize()

# torch reference; enable_gqa lets the 32 query heads share the 8 KV heads
qt, kt, vt = (x.transpose(1, 2).float() for x in (Q, K, V))
ref = F.scaled_dot_product_attention(qt, kt, vt, enable_gqa=True).transpose(1, 2).half()
torch.testing.assert_close(O, ref, rtol=1e-2, atol=1e-2)
print(f"FA4: B={B} S={S} Hq={Hq} Hkv={Hkv} D={D}, non-causal -> PASS")
```

**预期输出**：`... -> PASS`。尽管内核以 fp32 精度累积在线 Softmax，但若干有限精度效应仍会使其与上述 PyTorch float32 参考结果存在微小差异：输入与操作数的 fp16 存储及舍入误差、硬件 `exp2` 与三次多项式近似各自的有限精度、分块累加改变求和顺序带来的浮点结合律差异，以及最终将 `O` 转换为 fp16 时的舍入。

上述 `rtol`/`atol` 容差与源内核自带测试一致，综合涵盖了这些数值效应。如果出现明显更大的误差，通常需要回溯 Softmax 交接链路：例如遗漏了 `s_ready`、`p_o_rescale` 或 `p_ready_2` 的等待，或者 `row_max` / `row_sum` 的更新未能正确送达校正通路。

FA4 复用了此前 GEMM 内核中建立的 TMA、`tcgen05`、TMEM 与 Barrier 基础设施，但其依赖链条更长：QKᵀ MMA 产出 `S`，Softmax 将 `S` 变换为 `P`，PV MMA 再利用 `P` 与 `V` 更新 `O`。由于 `S`、`P` 与 `O` 在不同 Warpgroup 之间流转并共享同一块 TMEM 分配，内核必须在重叠各阶段执行的同时，严格确保每个 Tile 仅在对应交接完成后才被读取或覆写。

## 练习题

1. 考虑单个查询行，已知 `scale_log2=1`、`rescale_threshold=8`、`row_max=2`、`row_sum=3`、`O=[4,6]`。设下一块满足 `S=[5,4]` 且 `V=[[1,0],[0,1]]`。请计算 `candidate_max`、`delta`、`new_ref`、`acc_scale`、`P` 以及更新后的 `row_sum` 与 `O`。再将 `S` 改为 `S=[11,10]` 重复上述计算，并解释为何仅第二种情形触发了对旧状态的重缩放。
2. 分别追踪以下四条数据通路：SMEM 中的 Q/K → TMEM 中的 S、TMEM 中的 S → TMEM 中的 P、TMEM 中的 P + SMEM 中的 V → TMEM 中的 O，以及 TMEM 中的 O → GMEM 中的 O。针对每条通路，指明执行角色、源与目标存储位置、Tile 原语及硬件通路。其中哪些通路在前面的 GEMM 内核中并不存在？
3. fp16 视图中的列号 $c$ 映射到 32-bit 物理列 $\lfloor c/2\rfloor$。利用这一关系推导 `S0`、`S1`、`P0`、`P1`、`O0`、`O1` 的物理列范围。哪些区域存在重叠？又是哪些等待或 Barrier 机制防止重叠区域被过早读取或覆写？
4. 沿 `s_ready`、`p_o_rescale`、`p_ready_2` 与 `o_ready` 追踪单个 K/V 块的流转。针对每个 Barrier，指明等待者、贡献到达计数的参与者，以及完成后安全可消费的 Tile。为什么 `p_o_rescale` 期望 256 次到达？将 `P` 按因果 64+64 或非因果 96+32 列分两段交接给 PV MMA 获得了怎样的执行重叠？
5. 负责发射 TMA 与 MMA 指令的 WG3 将其寄存器上限降至每线程 48 个；两个 Softmax Warpgroup（WG0 与 WG1）将其上限提高至 200 个；WG2 使用 64 个。计算四个 128 线程 Warpgroup 的寄存器总预算，并与“给 CTA 内全部线程均分配 200 个寄存器”的方案对比。为什么 Softmax 角色需要最大的寄存器配额？压低 WG3 的上限如何使这一分配成为可能？
6. 内核已经将自然指数改写为以 2 为底的 `exp2`，为什么硬件指数通路仍可能成为 Softmax 瓶颈？请解释将元素拆分到硬件 `exp2` 与基于 FMA 的三次多项式近似这两条通路如何改变执行单元利用率，并指出哪些在线 Softmax 方程保持不变。
7. 设 `SEQ_LEN_Q=6`、`SEQ_LEN_KV=8`，采用右下角对齐的因果掩码。查询位置 0 与位置 5 可见的最大键索引分别是多少？当 `BLK_N=4` 时，将两个查询对应的各个 K/V 块分类为完全有效、部分有效或跳过。这种差异如何影响因果任务的计算开销与调度顺序？
8. 设 `num_qo_heads=32`、`num_kv_heads=8`、`BLK_M=128`。计算 `GQA_RATIO` 与 `SEQ_Q_PER_TILE`。对于 `kv_head_idx=3`，将打包行 0、5 与 127 映射为 `(序列偏移, 查询头编号)`，并解释为何全部 128 行可以共享同一份 K/V Tile。
