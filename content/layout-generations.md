<div class="callout" markdown="1">
**本章概览**

- 在 Ampere 架构上，`mma.sync` 从分布于单个 Warp 各线程中的寄存器读取 A、B 和 C，并将结果 D 保留在寄存器中。
- 在 Hopper 架构上，`wgmma.mma_async` 可以通过矩阵描述符（Matrix Descriptor）直接从共享内存读取输入；但累加器仍然分布在各个线程的寄存器中。
- 在 Blackwell 架构上，`tcgen05.mma` 将累加器迁入张量内存（TMEM）；块缩放矩阵乘累加（Block-Scaled MMA）所使用的缩放因子（Scale Factor）同样存放在 TMEM 中。
</div>

从数学上看，这三代架构执行的都是同一个矩阵乘累加运算：

$$
D = AB + C
$$

其中 A 和 B 是乘数矩阵，C 是输入累加器，D 是输出结果。但这个公式并未说明这些矩阵存放在物理硬件的何处，也没有说明 Tensor Core 按什么顺序读取其中的元素。

本章将补全这幅缺失的物理图景。Tensor Core 指令严格按照固定的硬件规则来解释寄存器、共享内存地址和 TMEM 坐标。只要有一个元素放错了位置，指令就会将其误认为另一个矩阵元素，从而产生错误的计算结果。

我们将依次沿着 Ampere、Hopper 和 Blackwell 追踪数据通路，并在每一代架构上都提出相同的三个问题：MMA 从哪里读取输入？它在哪里保存累加器？内核如何描述指令所期望的布局？我们将沿用前一章“数据布局”中引入的记法来书写具体的映射关系。

## 需要牢记的两项访存约束

在深入 Tensor Core 指令之前，先回顾另外两项已经对 GPU 布局构成约束的要求：单个 Warp 发出的全局内存地址应当合并（coalesce）为少量连续且对齐的内存事务；共享内存地址应当分散到不同的 Bank 上，以避免 Bank 冲突（Bank Conflict）。

一个实用的 Tensor Core 布局必须同时满足这三项约束：全局内存访问合并、共享内存访问无冲突，并且每个矩阵元素都位于 MMA 指令所要求的位置上。前两项约束已在前文讨论，本章将重点关注第三项。

## Ampere：操作数与累加器均位于寄存器

首先看 Ampere 架构。它的主要 Tensor Core 接口是 `mma.sync.aligned.m16n8k*` 指令族。`mma.sync` 从寄存器读取 A、B 和 C，并将结果 D 写回寄存器。

整个 Warp 以协同方式执行 `mma.sync`。PTX 规范精确规定了 A、B 以及 C/D 分块（Tile）如何在 32 个线程的寄存器之间分布。每个线程仅持有分块的一部分，这部分线程局部的数据称为该线程的**寄存器片段（Register Fragment）**。将 32 个线程的片段合在一起，就构成了完整的矩阵分块。

在发射 MMA 之前，Ampere 内核通常先将 A 和 B 暂存到共享内存中，再利用 `ldmatrix` 将元素搬运到正确的线程寄存器里：

```text
SMEM --ldmatrix--> registers
registers --mma.sync--> registers
registers --ordinary store--> SMEM or GMEM
```

在 `mma.sync` 实际执行的那一刻，硬件只关心寄存器中的内容。上述路径是常见的高性能通路，但普通的访存指令与寄存器操作同样可以构造出完全一致的寄存器片段。

### 一个具体的片段映射示例

考虑 `mma.sync.aligned.m16n8k16` 指令。假设 A 为行主序（row-major），B 为列主序（column-major），输入数据类型为 `fp16` 或 `bf16`，累加精度为 `fp32`。该 Warp 计算：

$$
D_{16\times8}=A_{16\times16}B_{16\times8}+C_{16\times8}.
$$

线程的 Lane ID 决定了它持有 A、B、C 和 D 中的哪些元素。我们从规律最直观的 C/D 累加器开始分析。

下图展示了完整的 `16x8` C/D 分块如何分布到 32 个 Lane 上。每个单元格标注了持有该元素的 Lane 编号；相同底色将分配给同一组（4 个 Lane）的两行关联起来，黑色粗边框则标出了 Lane 5 所持有的四个元素。

![mma.sync.m16n8k16 的 C/D 寄存器片段映射：每 4 个 Lane 组成一组，每个 Lane 在两行中各持有一对相邻列](/assets/images/mma_m16n8k16_fragment_en.svg)

可以分两步来读懂这张图：

1. 32 个 Lane 被划分为 8 组，每组 4 个 Lane。第 $g$ 组负责第 $g$ 行和第 $g+8$ 行。
2. 同组内的 4 个 Lane 均分 8 列。组内位置为 $t$ 的线程在这两行中负责第 $2t$ 列和第 $2t+1$ 列。

对于 Lane ID $l$，其所属组号和组内位置分别为：

$$
g=l\mathbin{//}4,\qquad t=l\bmod 4.
$$

因此，每个 Lane 持有四个 `fp32` 累加值，对应的矩阵坐标为：

$$
(g,2t),\qquad
(g,2t+1),\qquad
(g+8,2t),\qquad
(g+8,2t+1).
$$

图中高亮显示了 Lane 5。对于该 Lane：

$$
g=5\mathbin{//}4=1,\qquad t=5\bmod4=1,
$$

因此它持有以下四个 C/D 元素：

$$
(1,2),\quad(1,3),\quad(9,2),\quad(9,3).
$$

A 片段使用相同的 $g$ 和 $t$，但坐标为 $(m,k)$。每个 Lane 持有 8 个 `fp16` 或 `bf16` 元素，每两个相邻元素打包进一个 32 位寄存器：

$$
\begin{aligned}
\text{register 0}:&\ (g,\ 2t+\{0,1\}),\\
\text{register 1}:&\ (g+8,\ 2t+\{0,1\}),\\
\text{register 2}:&\ (g,\ 2t+\{8,9\}),\\
\text{register 3}:&\ (g+8,\ 2t+\{8,9\}).
\end{aligned}
$$

在两个 M 坐标（$m=g$ 与 $m=g+8$）上，该 Lane 在 K 维度的前半段和后半段各持有一对相邻元素。

B 片段使用 $(k,n)$ 坐标。每个 Lane 持有 4 个 `fp16` 或 `bf16` 元素，同样以每两个元素打包进一个 32 位寄存器的方式存放：

$$
\begin{aligned}
\text{register 0}:&\ (2t+\{0,1\},\ g),\\
\text{register 1}:&\ (2t+\{8,9\},\ g).
\end{aligned}
$$

对于 B 而言，$g$ 决定 $n$ 坐标，而 $t$ 与寄存器编号共同决定 $k$ 坐标。

现在，我们可以用前一章引入的布局记法来表达同样的映射。C/D 的前 8 行构成一个 `8x8` 的局部模式：

```text
S[(8, 4, 2) : (4@laneid, 1@laneid, 1@reg)]
```

其中的三个坐标分量依次为：

```text
(row, column_pair, element_in_pair)
```

每两个相邻列组成一个 `column_pair`，`element_in_pair` 则从中选择其中一列。因此，矩阵坐标 `(row, col)` 被转换为：

```text
(row, col // 2, col % 2)
```

前两个坐标决定 Lane ID，最后一个坐标决定该 Lane 内的片段槽位（slot）：

```text
lane_id = row * 4 + col // 2
slot    = col % 2
```

回到 Lane 5 持有的两个元素 `(1,2)` 和 `(1,3)`。它们的原子（atom）坐标分别是 `(1,1,0)` 和 `(1,1,1)`。两者都映射到 Lane `1*4+1=5`，最后一个坐标则分别选择槽位 0 或槽位 1。

完整的 C/D 片段沿着 M 维度包含两个这样的局部模式。这里的 `8x8` 原子只是便于描述布局的抽象方式；硬件执行的依然是一整条完整的 `mma.m16n8k16` 指令。

### `ldmatrix`：从共享内存构建寄存器片段

既然已经明确了 `mma.sync` 期望的寄存器片段布局，那么如何把共享内存中的 A 或 B 分块精准地搬运到对应的线程寄存器中？Ampere 为此提供了 `ldmatrix` 指令。下面是它的 `.m8n8.b16` 形式：

```text
ldmatrix.sync.aligned.m8n8.x1.shared.b16
ldmatrix.sync.aligned.m8n8.x2.shared.b16
ldmatrix.sync.aligned.m8n8.x4.shared.b16
```

整个 Warp 协同执行该指令。`.x1`、`.x2` 和 `.x4` 变体分别加载 1 个、2 个或 4 个 `8x8` 矩阵。对于第 `m` 个矩阵的第 `r` 行，由 Lane `m*8+r` 提供该行的基地址。因此，`.x1` 从 Lane 0–7 读取地址，`.x2` 从 Lane 0–15 读取地址，而 `.x4` 则需要全部 32 个 Lane 提供地址。

下图展示了 `.x1` 的工作方式。左侧的线程 T0–T7 提供 8 个行地址，但“提供地址”和“接收数据”是两个相互独立的角色：加载出的 64 个元素会分布到全部 32 个线程中。Lane $l$ 接收到的元素为：

```text
row  = l // 4
cols = 2 * (l % 4), 2 * (l % 4) + 1
```

例如，第 0 行的 8 个元素会分配给 Lane 0–3：Lane 0 接收第 0–1 列，Lane 1 接收第 2–3 列，以此类推。每个 Lane 接收到的两个 `fp16` 元素会打包进一个 32 位寄存器。图的左侧标明了由哪些 Lane 提供地址，右侧则展示了加载完成后各个 Lane 持有的数据分布。图中的反向箭头表示 `stmatrix`，它是 Hopper（`sm_90`）引入的指令，用于将寄存器片段存回共享内存。

可选的 `.trans` 限定符会以列主序（转置）格式加载每个 `8x8` 矩阵。内核当然也可以用普通加载指令和寄存器操作手工拼装片段，但那样就必须自行实现这种跨 Lane 的数据分发。

![ldmatrix 将 8x8 共享内存分块加载为 Warp 寄存器片段；反向的 stmatrix 路径从 Hopper sm_90 及后续架构开始提供](/assets/images/ldstmatrix.svg)

### 结果写回与共享内存 Swizzle

在 `mma.sync` 执行完毕后，C/D 依然停留在寄存器片段中。在 Ampere 上，尾声阶段（Epilogue）通常使用普通的逐线程存储指令将结果写入共享内存或全局内存，并在需要时配合 Warp Shuffle 或局部重排。

输入路径则带来了另一个布局难题：普通的存储操作偏向沿着行访问连续元素，而随后的 `ldmatrix` 则需要跨行读取。同一份共享内存布局必须同时服务好这两种访问模式。对于一个 `(8,64)` 的 `float16` 分块，每一行恰好占用 128 字节。按照常见的 4 字节 Bank 粒度，由于行步长（stride）为 128 字节，固定某一列上的 8 个元素全部映射到同一个 Bank，从而引发 8 路 Bank 冲突（8-way conflict）。

Ampere 内核通常会通过手写的异或（XOR）地址计算来调整共享内存中的物理摆放位置。这既保留了高效的连续行访问，又将跨行读取分散到了不同的 Bank 上。前一章已经详细推导了这一思路，下图再次展示了二者的对比。

![在普通行主序分块中，行写入分散在各个 Bank 上，但列读取会全部撞在同一个 Bank 上；XOR Swizzle 在不牺牲合并行写入的前提下，将列读取均匀打散到不同 Bank](/assets/images/swizzle_conflict.svg)

## Hopper：直接从共享内存读取操作数

### WGMMA：四个 Warp 协同执行一次 MMA

Hopper 将 MMA 的协同粒度从单个 Warp 扩大到了单个 **Warpgroup**。一个 Warpgroup 由四个连续的 Warp（共 128 个线程）组成，它们共同执行 `wgmma.mma_async`。

更关键的变化发生在输入路径上。B 操作数通过**矩阵描述符（Matrix Descriptor）**直接来自共享内存；A 操作数既可以来自共享内存，也可以来自寄存器。这两种形式通常称为 **SS** 和 **RS**：

```text
SS: A from SMEM, B from SMEM -> wgmma -> register accumulator
RS: A from registers, B from SMEM -> wgmma -> register accumulator
```

对于存放在共享内存中的操作数，内核不再需要用 `ldmatrix` 去构造 A 或 B 的寄存器片段。WGMMA 会直接从共享内存读取数据，但它仍然需要知道矩阵从哪里开始、在数据组之间要跨越多少字节，以及采用了哪种共享内存 Swizzle 模式。这些信息正是由矩阵描述符来承载的。

### 矩阵描述符如何定位分块

矩阵描述符是存放在寄存器中的一个 64 位数值。可以把它理解成一份交给 WGMMA 的寻址配方：矩阵数据留在共享内存中，而描述符告诉指令如何找到并遍历这个分块。

| 字段（Field） | 描述内容 |
|---|---|
| `matrix start address` | 矩阵在共享内存中的起始地址 |
| `leading dimension byte offset` (`ldo`) | 沿主维度（leading dimension）到达下一数据组的字节偏移 |
| `stride dimension byte offset` (`sdo`) | 沿步长维度（stride dimension）到达下一数据组的字节偏移 |
| `matrix base offset` | 矩阵起点在重复 Swizzle 模式中的相对偏移 |
| `swizzle mode` | 无 Swizzle，或 32 字节、64 字节、128 字节 Swizzle |

WGMMA 从 `matrix start address` 出发，随后利用 `ldo` 和 `sdo` 定位后续的数据组。上述三个地址/偏移字段全部以 **16 字节**为单位进行编码。主序模式（major mode）与 Swizzle 模式共同决定了矩阵的哪一个方向对应 leading dimension，哪一个方向对应 stride dimension。

对于带有 Swizzle 的 K-major 布局，`ldo` 使用固定编码 `1`，而 `sdo` 给出从一个 8 行数据组到下一个 8 行数据组的字节偏移。`swizzle mode` 决定了原子（atom）的形状以及原子内部的 XOR 置换规则。`matrix base offset` 标定矩阵起点在该重复模式中的位置；当起始地址与模式边界对齐时，该字段为 0。

下图使这一机制更加具体。A 操作数采用 128 字节 Swizzle 的 K-major 布局：K 沿水平方向展开，M 沿垂直方向展开，每个彩色块代表一个包含 8 行、每行 128 字节的原子。左上角的黑点标记 `start_address`。由于 K 方向遵循固定的原子内部布局，`ldo` 编码为 1；沿 M 方向向下移动 8 行时，使用 `sdo` 跳到下一组。一旦描述符定位到目标原子，Swizzle 模式就会进一步确定该原子内部的精确字节位置。

![对于 K-major 128 字节 Swizzle，矩阵描述符使用起始地址和 `sdo` 定位 8 行数据组；再由固定的原子布局与 XOR Swizzle 确定内部字节位置](/assets/images/wgmma_descriptor_kmajor.svg)

这也解释了为什么描述符必须与共享内存中的实际字节排布保持一致。如果 TMA 以 128 字节 Swizzle 写入一个分块，那么 WGMMA 描述符也必须以同样的 128 字节 Swizzle 来解释该分块。尽管 TMA 和 WGMMA 面向不同指令、使用各自的描述符，但它们必须描述同一套物理排布。

### 累加器依然驻留在寄存器中

虽然 WGMMA 直接从共享内存读取输入，但 C/D 累加器仍然分布在 Warpgroup 内各个线程的寄存器中。尾声阶段会直接消费这些寄存器片段。指令形状与累加数据类型决定了每个线程所持有的累加器元素数量。

因此，Hopper 内核需要同时驾驭两种布局表示：矩阵描述符用于描述共享内存中的 A 和 B，而逐线程寄存器片段用于描述来自寄存器的 A 以及 C/D 累加器。其中 B 始终走共享内存路径，A 则两条路径均可采用。

## Blackwell：将累加器迁入 TMEM

### 驻留在 TMEM 中的累加器

Blackwell 保留了 Hopper 基于描述符的输入路径。`tcgen05.mma` 使用描述符定位共享内存中的 A 和 B，并按所需布局读取数据；部分模式下也允许 A 来自 TMEM。

最重大的变革在于累加器的存放位置。Hopper 将 C/D 保存在参与计算的线程寄存器里，而 Blackwell 将其放入了**张量内存（Tensor Memory，简称 TMEM）**。当尾声阶段需要计算结果时，再通过 `tcgen05.ld` 将数据加载回寄存器：

```text
A/B in SMEM --tcgen05.mma--> C/D in TMEM
C/D in TMEM --tcgen05.ld--> register fragment --store--> GMEM
```

`tcgen05.mma` 以异步方式执行。发射指令后，内核必须等待 MMA 完成，尾声阶段才能使用 `tcgen05.ld` 读取结果。该加载操作同样是异步的，因此尾声阶段必须执行 `tcgen05.wait::ld` 之后才能使用目标寄存器。写入与读取两端的布局必须严格匹配：`tcgen05.mma` 将某个元素写入到哪一个 TMEM Lane 和 Column 坐标，`tcgen05.ld` 就必须从同一坐标将其读入对应的线程寄存器。

### 块缩放 MMA 的缩放因子

前一章“在 TMEM 中跨 Warp 广播缩放因子”一节以 `M=128`、`SFK=4` 为例，推导了缩放因子在 TMEM 中的打包方式以及 `.warpx4` 复制布局。现在我们顺着这条数据通路继续往下看：这些缩放因子是如何进入 TMEM 的？MMA 又是如何从中选出单次运算所需字节的？

块缩放 MMA（Block-Scaled MMA）使用两个缩放因子矩阵：

```text
SFA(M, SFK)
SFB(N, SFK)
```

`SFA[m,sfk]` 对应第 `sfk` 个 K 缩放块上 A 矩阵第 `m` 行的缩放因子；`SFB[n,sfk]` 对应 B 矩阵第 `n` 列的缩放因子。这里我们沿用前一章引入的逻辑索引顺序；PTX 文档表格将同一个 B 侧矩阵记为 `SFB[sfk,n]`，形状写作 `SFB_M x N`。

TMA 通常将 A 和 B 加载进共享内存，供 MMA 直接读取。然而缩放因子必须进入 TMEM，TMA 却只能止步于共享内存，因此缩放因子需要借助 `tcgen05.cp` 多走一步：

```text
A, B:     GMEM --TMA--> SMEM --tcgen05.mma--> Tensor Core
SFA, SFB: GMEM --TMA--> SMEM --tcgen05.cp--> TMEM --tcgen05.mma--> Tensor Core
```

### `tcgen05.cp` 如何写入 TMEM

回顾前一章推导出的完整布局：

```text
S[(4, 32, 4) : (4@TCol, 1@TLane, 1@TCol)]
+ R[4 : 32@TLane]
```

其中 `S[...]` 将 `(Mgroup, lane, sfk)` 映射到 TMEM 中的字节位置。在带类型的 TIRx 布局中，`@TCol` 的步长是以缓冲区元素（buffer element）为单位度量的。这里的缩放因子为 8 位，因此逻辑上的 TCol 位置是 `4*Mgroup+sfk`；每 4 个连续位置打包进一个 32 位硬件 TCol 单元。等价地，`hardware_TCol=(4*Mgroup+sfk)//4`，且 `byte_in_word=(4*Mgroup+sfk)%4`。

`R[...]` 则沿 `TLane` 维度增加了 4 份副本。`tcgen05.cp` 的 `.32x128b.warpx4` 变体正是通过将同一个基础分块多播（multicast）到四个 32-Lane Warp 窗口中，从而构造出这一布局的。

### `scale_vec` 的字内复制机制

数据进入 TMEM 后，在每个 32 位 TMEM 字（word）内部还会叠加一层布局规则。`scale_vec` 决定了 SFA 的每一行或 SFB 的每一列包含 1 个、2 个还是 4 个逻辑缩放因子。较短的缩放向量会在 4 字节字内部重复填充：

```text
scale_vec::1X: [SF0, SF0, SF0, SF0]
scale_vec::2X: [SF0, SF1, SF0, SF1]
scale_vec::4X: [SF0, SF1, SF2, SF3]
```

`SFA_ID` 或 `SFB_ID` 告诉 MMA 应当读取哪一份副本。在 `1X` 模式下，字节偏移可以是 0、1、2 或 3；在 `2X` 模式下，偏移 0 选择低半字（low half-word），偏移 2 选择高半字（high half-word）；在 `4X` 模式下，全部 4 个字节都被用上，因此 ID 必须为 0。

这种字内重复机制与 `R[4 : 32@TLane]` 是彼此独立的概念：前者是在单个 32 位字内部重复字节，后者则是跨四个 TMEM Lane 窗口复制数据。至于单个缩放因子在数学上复用于其所属块内全部 K 元素，则是第三个相互独立的概念。

![`scale_vec` 打包方式：1X 将单个缩放因子在 4 个字节内重复，2X 重复一对缩放因子，4X 则存放四个不同的 K 块缩放因子](/assets/images/sf_scale_vec.svg)

## 跨代演进中的逐线程寄存器片段

纵观这三代架构，矩阵数据在不同阶段都会经过分布于各线程中的寄存器片段，而具体的片段形状与映射关系取决于具体指令。

在 Ampere 上，`ldmatrix` 加载共享内存数据并构建出供 `mma.sync` 消费的寄存器片段。

在 Hopper 上，`wgmma` 将累加结果写入寄存器片段，交由尾声阶段处理。

在 Blackwell 上，累加器在计算阶段始终停留在 TMEM 中；直到尾声阶段开始前，才由 `tcgen05.ld` 将结果加载到寄存器片段中。

因此，寄存器片段所扮演的角色在代际间发生了明显转变：Ampere 和 Hopper 用它在计算期间保存累加器，而 Blackwell 主要在 TMEM 与尾声阶段的边界处使用它。前文展示的 `m8n8` 风格原子只是一个常见示例；`tcgen05.ld` 和 `tcgen05.st` 还提供了多种其他形状的数据搬运形式。

## 三代数据通路对比

| 架构 | 主要 MMA 指令 | A/B 的主要来源 | 累加器位置 | 共享内存布局的表达方式 |
|---|---|---|---|---|
| Ampere | `mma.sync` | 寄存器 | 寄存器 | 内核通常显式计算地址与 Swizzle |
| Hopper | `wgmma.mma_async` | A 可来自寄存器或 SMEM；B 来自 SMEM | 寄存器 | 由矩阵描述符记录步长与 Swizzle 模式 |
| Blackwell | `tcgen05.mma` | 主要来自 SMEM；部分模式下 A 可来自 TMEM | TMEM | 描述符负责 SMEM 输入；TMEM 布局描述累加器与缩放因子 |

将三代架构并排比较，演进脉络一目了然：Ampere 将输入组织为逐 Lane 的寄存器片段；Hopper 让 Tensor Core 通过描述符直接消费共享内存；Blackwell 则进一步将累加器与缩放因子迁入 TMEM。

在编写实际内核时，务必一步一步追踪数据流：上一条指令写入的布局，必须与下一条指令读取的布局严丝合缝。只要链条中有任意一步对物理排布的解释出现偏差，Tensor Core 就可能读错元素；即便最终结果侥幸正确，不匹配的访存模式也会白白浪费性能。
