<div class="callout" markdown="1">
**本章概览**

- **数据布局（Data Layout）** 将张量的逻辑索引映射到物理位置。这一映射不仅决定了程序能否读取到正确的数据，还决定了全局内存访问能否合并（Coalesce）、共享内存访问是否会遭遇 Bank 冲突，以及一个分块（Tile）是否具备特定硬件单元所要求的格式。
- **Shape-Stride 模型** 通过形状（Shape）和一组步长（Strides）来定义这一映射。将原始索引拆分出更多坐标后，分块（Tiling）依然使用同一模型来表达。具名坐标轴（Named Axes）将物理位置扩展到 TMEM、Warp 线程通道（Lane）和寄存器；而复制（Replication）与偏移（Offset）则分别表示数据副本与固定平移。
- **Swizzle（交错重排）** 在不改变 Tile 逻辑形状的前提下重新排列共享内存地址。在元素宽度、对齐方式和访问模式均匹配的情况下，XOR Swizzle 可以将访存分散到不同的内存 Bank 上，从而避免 Bank 冲突。
</div>

在同一块 GPU 上，对完全相同的数值执行完全相同的计算，仅因为这些数值在内存中的物理排列方式不同，性能就可能相差一个数量级。

张量的逻辑索引并没有说明它的字节实际存放在哪里，而硬件对这种物理摆放极其敏感。取决于访问模式，它决定了来自 32 个线程通道（Lane）的加载请求是能够合并成一次内存事务，还是被迫拆分成多达 32 次；决定了访问地址是落入不同的内存 Bank，还是发生碰撞并串行化；还决定了一个分块（Tile）是否具有 Tensor Core 能够直接读取的字节排布。

机器学习程序通常只通过逻辑形状来描述张量。**数据布局（Data Layout）** 补全了缺失的物理信息：它明确指出了逻辑索引 `(i, j, …)` 处的元素驻留在何处——无论是在内存中、寄存器中，还是在其他硬件存储空间中。

本章将从 Shape-Stride 模型出发，随后将同一套记号扩展到 TMEM、寄存器片段（Register Fragment）以及多 GPU 布局。本章最后将介绍 **Swizzling**，它通过重排物理地址来同时改善对同一分块的行向访问与列向访问性能。

## Shape-Stride 模型

在引入 GPU 专用布局之前，我们先从 Shape-Stride 模型开始。**形状（Shape）** 给出了张量每个维度的大小；对应的 **步长（Strides）** 说明了当逻辑索引沿某一维度增加 1 时，物理位置需要前进多少个元素。我们将这一对元数据记作 `S[(shape) : (strides)]`。某个逻辑索引对应的物理位置就是该索引与步长的点积。例如，一个行优先（Row-major）的 `4×4` 矩阵可以写作：

```text
S[(4, 4) : (4, 1)]

addr(i, j) = i·4 + j·1
```

PyTorch 和 NumPy 张量已经采用了这一模型：一段扁平的底层存储缓冲区，配合描述如何解释这段存储的 `shape` 和 `strides` 元数据。

```python
import torch

t = torch.arange(12).reshape(3, 4)
t.shape        # torch.Size([3, 4])
t.stride()     # (4, 1)        ← exactly S[(3, 4) : (4, 1)]
```

`t` 的底层存储仍然是一维的：

```text
[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
```

在这里，`t` 使用 `S[(3, 4) : (4, 1)]`：每一行占据 4 个连续元素，同一行中相邻的列在存储中也是相邻的。许多生成视图（View）的操作只需要修改 `shape` 和 `strides`，而无需重新排列底层元素。例如，对于二维张量，`permute(1, 0)` 等价于 `t.T`：

```python
tt = t.permute(1, 0)               # or t.T
tt.shape                           # torch.Size([4, 3])
tt.stride()                        # (1, 4)        ← strides swapped, no data moved
tt.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
                                   # True, still the same underlying storage
```

转置后的视图使用 `S[(4, 3) : (1, 4)]`，因此 `tt[i, j]` 的地址偏移为 `i·1 + j·4`，恰好对应 `t[j, i]` 的位置。对连续张量调用 `view`，或在现有布局兼容时调用 `reshape`，其工作原理完全相同。NumPy 遵循同样的模型，区别仅在于 NumPy 的 `.strides` 是以字节（Byte）而非元素个数为单位度量的。

## 分块布局（Tile Layout）

GPU Kernel 很少一次性处理整个矩阵，它们通常会将矩阵划分为更小的分块（Tile）。例如，我们可以将一个 `8×8` 矩阵划分为若干 `2×4` 的分块，分块之间按行优先顺序存放，且每个分块内部的元素也按行优先顺序存放。

下面先展示这种排布在逻辑矩阵与物理内存之间的对应关系。

<div class="callout" markdown="1">
**交互图示说明（Tile Layout 地址计算）**：原版在线教材在此嵌入了交互式可视化组件（[在线查看 `tiled_layout.html` ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/tiled_layout.html)）。下表静态呈现了该 `8×8` 矩阵按 `2×4` 分块后的物理地址排布（每个分块内 8 个元素连续存放）：

```text
逻辑 8×8 矩阵中各位置 (i, j) 对应的物理地址 addr：
            j=0   j=1   j=2   j=3  |  j=4   j=5   j=6   j=7
          -------------------------+-------------------------
i=0 (T0) |    0     1     2     3  |    8     9    10    11  (T1)
i=1      |    4     5     6     7  |   12    13    14    15
          -------------------------+-------------------------
i=2 (T2) |   16    17    18    19  |   24    25    26    27  (T3)
i=3      |   20    21    22    23  |   28    29    30    31
          -------------------------+-------------------------
i=4 (T4) |   32    33    34    35  |   40    41    42    43  (T5)
i=5      |   36    37    38    39  |   44    45    46    47
          -------------------------+-------------------------
i=6 (T6) |   48    49    50    51  |   56    57    58    59  (T7)
i=7      |   52    53    54    55  |   60    61    62    63
```
</div>

### 将分块表达为布局函数

要描述上述排布，既需要指明分块在矩阵中的位置，也需要指明元素在分块内部的位置。从逻辑矩阵坐标 `(i, j)` 出发，先按照原始 `8×8` 形状将其展平（Flatten）：

```text
x = i·8 + j
```

将矩阵划分为 `2×4` 分块后，行坐标被拆分为 4 个分块行（Tile Row）以及每个分块内的 2 行；列坐标被拆分为 2 个分块列（Tile Column）以及每个分块内的 4 列。因此，用于分解 `x` 的形状为：

```text
(4, 2, 2, 4)
```

布局函数会按照该形状对 `x` 进行反展平（Unflatten）：

```text
(c0, c1, c2, c3) = unflatten(x; 4, 2, 2, 4)

c0 = x // 16
c1 = (x // 8) % 2
c2 = (x // 4) % 2
c3 = x % 4
```

将 `x = i·8 + j` 代入上式可得：

```text
c0 = i // 2    = tile_row
c1 = i % 2     = row_in_tile
c2 = j // 4    = tile_col
c3 = j % 4     = col_in_tile
```

接下来将这四个坐标映射到物理地址。每个分块包含 `2×4=8` 个元素，每个分块行包含 2 个分块，而每个分块内的一行包含 4 个连续元素。因此：

$$
\begin{aligned}
f_D(x)
&=(c_0\cdot2+c_2)\cdot8+c_1\cdot4+c_3\\
&=c_0\cdot16+c_1\cdot4+c_2\cdot8+c_3\cdot1.
\end{aligned}
$$

由此得到的布局为：

```text
S[(4, 2, 2, 4) : (16, 4, 8, 1)]
```

在上面的图示中点击任意单元格，即可将其分块坐标和物理地址与反展平过程及 $f_D(x)$ 的计算结果进行对照。

### 通用布局函数

同样的计算可以推广到一般的 Shape-Stride 布局：

```text
S[(e0, e1, ..., en-1) : (s0, s1, ..., sn-1)]
```

对于一个展平后的逻辑索引 $x$，首先根据形状对其进行反展平：

$$
(c_0,c_1,\ldots,c_{n-1})
=\operatorname{unflatten}(x;e_0,e_1,\ldots,e_{n-1}).
$$

然后将所得坐标与步长求点积：

$$
f_D(x)=\sum_{k=0}^{n-1}c_k s_k.
$$

形状（Shape）决定了如何将 $x$ 分解为多维坐标，而步长（Strides）决定了这些坐标如何映射到物理位置。上面的分块布局正是选取形状 `(4, 2, 2, 4)` 与步长 `(16, 4, 8, 1)` 的结果。

## 具名坐标轴：从线性地址到物理坐标

前面讨论的布局将每个元素映射到一个一维线性内存地址。然而，某些 GPU 存储空间需要不止一个坐标才能确定物理位置。TMEM 和寄存器片段（Register Fragment）就是两个直接的例子。

### 二维 TMEM 地址空间

Blackwell 的 TMEM 本质上是二维的。每个 CTA 拥有 128 条 Lane 行（Lane Row）以及最多 512 个 32-bit 列（Column）。因此，TMEM 中的一个位置必须同时由 Lane 坐标和列坐标来确定。

![TMEM 采用二维地址空间，包含 128 条 TLane 行与最多 512 个 TCol 列；图中所示累加器占据 128×256 区域](/assets/images/tmem_grid.png)

单一的线性内存坐标轴无法区分这两个维度。我们使用 `@TLane` 和 `@TCol` 来分别表示 TMEM 的 Lane 轴与列轴。例如，一个 `128×256` 的累加器分块可以写作：

```text
S[(128, 256) : (1@TLane, 1@TCol)]

(row, col) = unflatten(x; 128, 256)
f_D(x) = row@TLane + col@TCol
```

在这里，$f_D(x)$ 不再返回单个整数地址，而是同时给出 `TLane=row` 和 `TCol=col`。相比之下，普通的线性内存只有一个地址轴 `@m`。如果把该标签显式写出，一个行优先的 `8×16` 内存分块即为：

```text
S[(8, 16) : (16@m, 1@m)]

(row, col) = unflatten(x; 8, 16)
f_D(x) = (row·16 + col)@m
```

### 寄存器片段（Register Fragment）

具名坐标轴同样出现在 Tensor Core 使用的寄存器片段中。考虑一个 m8n8 风格的片段：在逻辑上，它是一个包含 64 个元素的 `8×8` 分块；在物理上，这些元素分布在一个 Warp 的 32 个线程通道（Lane）中，因此每个 Lane 持有两个片段槽位（Fragment Slot）。

因此，仅有 Lane ID 并不足以唯一确定一个元素。它的物理位置由两部分构成：归属哪一个 Lane，以及占据该 Lane 内的哪一个片段槽位。对于该布局：

```text
laneid = row·4 + col//2
reg    = col%2
```

下图展示了该 `8×8` 分块是如何分布在 Warp 的各个 Lane 与寄存器槽位中的。

<div class="callout" markdown="1">
**交互图示说明（线程与寄存器布局）**：原版在线教材在此嵌入了交互式可视化组件（[在线查看 `thread_register.html` ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/thread_register.html)）。下表静态展示了 `8×8` 逻辑矩阵各单元映射到的 `(laneid, reg)` 物理位置（如单元格 43 位于 `(r5, c3)`，对应 `L21:r1`）：

```text
      c0      c1      c2      c3      c4      c5      c6      c7
r0 | L0:r0   L0:r1   L1:r0   L1:r1   L2:r0   L2:r1   L3:r0   L3:r1
r1 | L4:r0   L4:r1   L5:r0   L5:r1   L6:r0   L6:r1   L7:r0   L7:r1
r2 | L8:r0   L8:r1   L9:r0   L9:r1   L10:r0  L10:r1  L11:r0  L11:r1
r3 | L12:r0  L12:r1  L13:r0  L13:r1  L14:r0  L14:r1  L15:r0  L15:r1
r4 | L16:r0  L16:r1  L17:r0  L17:r1  L18:r0  L18:r1  L19:r0  L19:r1
r5 | L20:r0  L20:r1  L21:r0 [L21:r1] L22:r0  L22:r1  L23:r0  L23:r1
r6 | L24:r0  L24:r1  L25:r0  L25:r1  L26:r0  L26:r1  L27:r0  L27:r1
r7 | L28:r0  L28:r1  L29:r0  L29:r1  L30:r0  L30:r1  L31:r0  L31:r1
```
</div>

在左侧 `Logical 8×8 Matrix` 中点击位于第 `r5` 行、第 `c3` 列的单元格 43，图示会显示逻辑元素 `(5, 3)` 由 Lane 21 持有，并占据该 Lane 内的片段槽位 1。

我们用 `@laneid` 和 `@reg` 来表示这两个坐标。`@laneid` 轴代表 Warp 内部的 Lane ID；`@reg` 代表该 Lane 局部的片段槽位。这里的 `@reg` 是布局中的一个 Lane 局部坐标；具体硬件指令仍可能将多个低精度元素打包进同一个 32-bit 硬件寄存器中。

该 `8×8` 分块可以写作：

```text
S[(8, 4, 2) : (4@laneid, 1@laneid, 1@reg)]

(c0, c1, c2) = unflatten(x; 8, 4, 2)
             = (row, col//2, col%2)

f_D(x) = (c0·4 + c1)@laneid + c2@reg
```

## 复制与偏移（Replication and Offset）

### 在 TMEM 中跨 Warp 广播缩放因子

分块缩放矩阵乘加（Block-scaled MMA）并不是某一种具体的数据类型，而是一类带有逐块缩放因子（Per-block Scale Factor）的低精度 MMA 运算家族。常见的 Blackwell 格式包括 MXFP8 和 NVFP4。对于此处讨论的局部分块缩放，MXFP8 沿 K 维度每 32 个元素共享一个 E8M0 缩放因子，而 NVFP4 沿 K 维度每 16 个 E2M1 FP4 元素共享一个 E4M3 缩放因子。

无论哪种格式，核心思想都是相同的：沿 K 维度将矩阵 A 和 B 划分为若干缩放块（Scale Block），并为每个块分配一个缩放因子。如果每个缩放块沿 K 维度包含 `K_blk` 个元素，那么包含元素 `k` 的缩放块编号为：

```text
sfk = k // K_blk
```

从数学上看，分块缩放 MMA 等价于先用对应的缩放因子对 A 和 B 的元素进行缩放，再执行矩阵乘加：

```text
A_real[m, k] = A_low[m, k] · SFA[m, k // K_blk]
B_real[k, n] = B_low[k, n] · SFB[n, k // K_blk]
D = C + A_real × B_real
```

其中 `SFA[m, sfk]` 是矩阵 A 第 `m` 行、第 `sfk` 个 K 缩放块的缩放因子；`SFB[n, sfk]` 是矩阵 B 第 `n` 列对应的缩放因子。

下面以 NVFP4 的 SFA 为例，说明这些缩放因子是如何摆放在 TMEM 中的。该例取 `M = 128` 且 `SF_K = 4`。每个缩放因子占 1 字节，因此逻辑上 `128×4` 的 SFA 共包含：

```text
128 rows × 4 bytes/row = 512 bytes
```

负责搬运这份数据的 `tcgen05.cp.32x128b.warpx4` 指令具有 `.32x128b` 基础形状：32 条局部 Lane，每条 Lane 128 bit（即 16 字节）。因此它的基础分块（Base Tile）总容量同样是：

```text
32 local lanes × 16 bytes/lane = 512 bytes
```

两者大小恰好吻合。然而，基础分块只有 32 个 Lane 位置，因此 128 个不同的 `m` 无法各自占据一条独立的 Lane。取而代之，我们将 `m` 拆分为：

```text
local_lane = m % 32
Mgroup     = m // 32
```

`local_lane` 用于选择 32 条 Lane 之一，而 `Mgroup` 用于选择该 Lane 上的一个 TCol。对于某条固定的局部 Lane `l`，四组 SFA 行会并排存放：

```text
TCol 0: SFA[l,      0:4]
TCol 1: SFA[l + 32, 0:4]
TCol 2: SFA[l + 64, 0:4]
TCol 3: SFA[l + 96, 0:4]
```

每一行 SFA 包含 4 个单字节缩放因子，正好填满一个 32-bit 的 TCol 单元。坐标 `sfk = 0…3` 用于选择该单元内的具体字节。因此，完整的打包规则为：

```text
local_lane = m % 32
Mgroup     = m // 32
TCol       = Mgroup
byte       = sfk

byte_offset = TCol·4 + byte
```

例如，`SFA[64, 2]` 的 `local_lane = 0` 且 `Mgroup = 2`，所以它位于局部 Lane 0 上 TCol 2 的第 2 字节。`SFA[0, 2]`、`SFA[32, 2]`、`SFA[64, 2]` 和 `SFA[96, 2]` 都落在局部 Lane 0 上，但分别占据 TCol 0、1、2 和 3，它们并不会共享同一个 TMEM 单元。

至此，一份完整的 `128×4` SFA 已经被打包进了一个 32-Lane 基础分块中。执行分块缩放的 `tcgen05.mma` 会通过四个 32-Lane 分区（Partition）来读取 TMEM，并且要求每个分区都在相同的局部 Lane、TCol 和字节位置上提供完整的缩放因子分块。因此，[PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-block-scaling) 要求将 SFA 和 SFB 都复制到全部四个分区中：

```text
partition 0: TLane 0…31
partition 1: TLane 32…63
partition 2: TLane 64…95
partition 3: TLane 96…127
```

`.warpx4` 修饰符会将打包好的基础分块组播（Multicast）到这四个分区中。若 `p = 0…3` 表示分区索引，则物理 Lane 坐标为：

```text
TLane = local_lane + 32·p
```

TCol 和字节坐标保持不变。因此，`SFA[64, 2]` 会同时出现在四个 `(TLane, TCol, byte)` 坐标上：`(0,2,2)`、`(32,2,2)`、`(64,2,2)` 和 `(96,2,2)`。

这里出现了两组彼此无关的“4”。四个 `Mgroup` 沿 TCol 方向打包了 128 个逻辑 `m` 行；而四个分区（Partition）则是将该打包分块沿 TLane 方向做出的四份物理副本。交互图示同时展示了这两个方向。

SFB 遵循完全相同的硬件规则，只是用矩阵 B 的列索引 `n` 替换了矩阵 A 的行索引 `m`。例如，当 `N = 128` 且 `SF_K = 4` 时，其基础打包规则为 `local_lane = n % 32`、`TCol = n // 32` 和 `byte = sfk`；随后 `.warpx4` 会将其复制到全部四个 32-Lane 分区。

### 用复制记号表示多个物理位置

前文定义的函数 $f_D(x)$ 只为每个逻辑元素 $x$ 返回单一位置，无法表达 `.warpx4` 创建的额外副本。因此，我们在基础布局后追加 `R[shape : strides]`。例如，`R[n : s@axis]` 引入一个独立的副本坐标 `r = 0…n-1`，并产生 `r·s@axis` 的偏移。

对于上述 TMEM 示例，沿 `TLane` 轴的四份副本可以写作：

```text
S[(32, …) : (1@TLane, …)] + R[4 : 32@TLane]
```

在 `R[4 : 32@TLane]` 中，`r` 取值 `0`、`1`、`2` 和 `3`，分别产生 `0`、`32`、`64` 和 `96` 的 `TLane` 偏移。复制项并不会增加新的逻辑数据，它只是记录了这些副本所在的物理位置。

下图展示了 SFA 如何被打包进单个 32-Lane 基础分块，以及 `.warpx4` 如何将该分块复制到四个 TMEM 分区。

<div class="callout" markdown="1">
**交互图示说明（TMEM 中的缩放因子打包与 `.warpx4` 广播）**：原版在线教材在此嵌入了交互式可视化组件（[在线查看 `sf_tmem.html` ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/sf_tmem.html)）。以下示意图归纳了打包与四分区广播结构：

```text
32-Lane 基础分块（每条 local_lane 占 4 个 TCol × 4B = 16B）：
  local_lane l (0..31) | TCol 0: SFA[l, 0:4] | TCol 1: SFA[l+32, 0:4] | TCol 2: SFA[l+64, 0:4] | TCol 3: SFA[l+96, 0:4]

经 .warpx4 (R[4 : 32@TLane]) 广播到 128 条 TLane：
  Partition 0 (TLane  0..31 ) ← 完整基础分块副本 #0   (例: SFA[64,2] → ( 0, 2, byte 2))
  Partition 1 (TLane 32..63 ) ← 完整基础分块副本 #1   (例: SFA[64,2] → (32, 2, byte 2))
  Partition 2 (TLane 64..95 ) ← 完整基础分块副本 #2   (例: SFA[64,2] → (64, 2, byte 2))
  Partition 3 (TLane 96..127) ← 完整基础分块副本 #3   (例: SFA[64,2] → (96, 2, byte 2))
```
</div>

点击任意 SFA 单元格，即可查看它在 32-Lane 基础分块中的位置，以及经过 `.warpx4` 后在四个 TMEM 分区中的具体位置。

### GPU 网格中的复制与偏移

相同的复制结构也可以用来描述多 GPU 布局。**GPU 网格（GPU Mesh）** 将多块 GPU 沿着一个或多个逻辑设备轴组织起来。一个 `2×2` 的 GPU 网格包含 4 块 GPU，每块由坐标 `(@gpuid_x, @gpuid_y)` 唯一标识。

首先定义一个沿 `@gpuid_y` 切分（Sharded）的基础布局：

```text
base = S[(2, 4, 8) : (1@gpuid_y, 8@m, 1@m)]
```

将三个逻辑坐标记为 `(y, row, col)`。在该基础布局下，元素 `(1, 2, 3)` 映射到：

```text
gpuid_y = 1
m = 2·8 + 3 = 19
```

加上复制项后得到：

```text
base + R[2 : 1@gpuid_x]

Element (1, 2, 3) → devices {(0, 1), (1, 1)}, local offset = 19
```

复制项 `R[2 : 1@gpuid_x]` 将该元素同时放置在 `gpuid_x = 0` 和 `gpuid_x = 1` 两块设备上。而固定偏移（Fixed Offset）的行为则截然不同：

```text
base + O[1@gpuid_x]

Element (1, 2, 3) → device (1, 1), local offset = 19
```

这一偏移将基础位置沿 `@gpuid_x` 平移一个位置，但不会创建副本。下图将这两种情况与完全切分（Fully Sharded）布局进行了对比。通过控件可以在完全切分、切分 + 复制（Shard + Replica）和切分 + 偏移（Shard + Offset）三种模式之间切换。

<div class="callout" markdown="1">
**交互图示说明（GPU Mesh 分布式布局对比）**：原版在线教材在此嵌入了交互式可视化组件（[在线查看 `tile_distributed.html` ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/tile_distributed.html)）。三种分布式布局对逻辑元素 `(y=1, row=2, col=3)` 的映射对照如下：

| 布局模式 | 记号表达式 | 持有该元素的设备集合 `(gpuid_x, gpuid_y)` | 设备内局部偏移 `@m` |
| --- | --- | --- | --- |
| 完全切分（Fully Sharded） | `S[(2, 2, 4, 4) : (1@gpuid_x, 1@gpuid_y, 4@m, 1@m)]` | 唯一设备（按 x、y 双轴切分） | 对应分片内局部偏移 |
| 切分 + 复制（Shard + Replica） | `base + R[2 : 1@gpuid_x]` | `{(0, 1), (1, 1)}`（两份副本） | `19` |
| 切分 + 偏移（Shard + Offset） | `base + O[1@gpuid_x]` | `{(1, 1)}`（仅单份平移） | `19` |
</div>

点击任意单元格即可查看哪些设备持有对应的逻辑元素。

## Swizzle 布局

本章介绍的最后一种布局用于解决共享内存（Shared Memory）中的 Bank 冲突问题。

现代 NVIDIA GPU 将共享内存划分为 32 个内存 Bank。连续的 32-bit 字依次映射到连续的 Bank 上。对于本章采用的 Bank 宽度，字节地址 `addr` 所属的 Bank 为：

```text
bank = (addr // 4) % 32
```

如果同一个处理批次中的多个访问落入了同一个 Bank 内的不同地址，硬件就必须将它们串行执行，这就是 **Bank 冲突（Bank Conflict）**。反之，如果多个线程通道读取的是同一个地址，硬件可以将该字广播（Broadcast）给这些通道，从而不会产生冲突。

一条 Warp 指令可能会根据其访问位宽被拆分为多个处理批次。Nsight Compute 将每一个批次称为一个 **Wavefront**。对于连续且对齐的访问，单个 Wavefront 最多搬运 128 字节：从 32 个 Bank 中各取 4 字节。因此，每个 Lane 访问 4 字节时，全部 32 个 Lane 处于同一个 Wavefront；每个 Lane 访问 8 字节时，每 16 个 Lane 组成一个 Wavefront；每个 Lane 访问 16 字节时，每 8 个 Lane 组成一个 Wavefront。Bank 冲突只在同一个 Wavefront 内部进行判定。例如，在 8 字节访问中，即使 Lane 0 和 Lane 16 访问了同一个 Bank，它们也不会彼此冲突，因为二者分属不同的 Wavefront。

张量程序常常需要沿多个方向访问同一个分块（Tile）。矩阵代码可能在某个时刻读取连续的一行，而在另一个时刻提取一列。简单布局通常只能照顾其中一种访问模式。在行优先分块中，同一行相邻元素地址连续，通常能分散到不同的 Bank 上；而同一列相邻元素之间相隔一个行步长（Row Stride），如果该步长恰好匹配 Bank 映射周期，来自多个 Lane 的访问就会集中到同一个 Bank 上。列优先布局则面临完全相反的权衡。

**Swizzling（地址交错重排）** 通过改变物理地址排列（同时保持分块的逻辑形状不变）来缓解这一问题。一种常见手法是将行索引的一部分按位异或（XOR）到列索引中，使目标访问模式更均匀地分散到各个 Bank 上。

下面的 `8×8` 交互示例将 32 个物理 Bank 简化为 8 个。在左侧的普通行优先布局中，同一列的 8 个元素占据了同一个 Bank 中的不同地址：

```text
bank = logical_col
```

因此，选中第 3 列会把全部 8 次访问都发送到 Bank 3，造成 8 路（8-way）Bank 冲突。

右侧的布局应用了 XOR Swizzle：

```text
mapped_col = logical_col XOR row
bank       = mapped_col
```

`XOR` 表示按位异或运算。它将同一个逻辑列在不同行上映射到不同的 Bank。例如，读取 `logical_col = 0` 会将第 `0…7` 行分别映射到 Bank `0…7`，因此全部 8 次访问可以并行完成。

<div class="callout" markdown="1">
**交互图示说明（8×8 XOR Swizzle）**：原版在线教材在此嵌入了交互式可视化组件（[在线查看 `swizzle_8x8.html` ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/swizzle_8x8.html)）。下表对比了普通行优先与 XOR Swizzle 下，每个物理 Bank 位置 `(row, bank)` 存放的原始逻辑列号：

```text
普通行优先 (bank = col)              XOR Swizzle (bank = col ^ row)
        B0 B1 B2 B3 B4 B5 B6 B7              B0 B1 B2 B3 B4 B5 B6 B7
row 0 |  0  1  2  3  4  5  6  7      row 0 |  0  1  2  3  4  5  6  7
row 1 |  0  1  2  3  4  5  6  7      row 1 |  1  0  3  2  5  4  7  6
row 2 |  0  1  2  3  4  5  6  7      row 2 |  2  3  0  1  6  7  4  5
row 3 |  0  1  2  3  4  5  6  7      row 3 |  3  2  1  0  7  6  5  4
row 4 |  0  1  2  3  4  5  6  7      row 4 |  4  5  6  7  0  1  2  3
row 5 |  0  1  2  3  4  5  6  7      row 5 |  5  4  7  6  1  0  3  2
row 6 |  0  1  2  3  4  5  6  7      row 6 |  6  7  4  5  2  3  0  1
row 7 |  0  1  2  3  4  5  6  7      row 7 |  7  6  5  4  3  2  1  0
```
</div>

点击某个列索引，即可对比普通行优先布局与 XOR Swizzle 的 Bank 映射结果：前者需要 8 个周期，后者只需 1 个周期。

作为对照，下面这幅 NVIDIA 官方 PTX ISA 图示展示了 K-major 128B Swizzling 布局。它与上面的右侧“With Swizzle (XOR)”面板一一对应：两者使用了完全相同的 XOR 规则来置换每一行中的 8 个位置。

![NVIDIA PTX ISA 中的 K-major 128B Swizzling 布局（每个单元格代表一个 128-bit 元素）](/assets/images/async-warpgroup-smem-layout-128B-k.png)

*NVIDIA PTX ISA 中的 K-major 128B Swizzling 布局。每个单元格代表一个 128-bit 元素。来源：[NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)。*

两张图中的数字看起来不同，仅仅是因为编号方案不同。在每一行中，我们的演示图用 `0–7` 来标示每个元素原本的逻辑列号；而官方图示则将整个 `8×8` 矩阵从 `0` 到 `63` 连续编号。

例如，在我们的演示图中，第 1 行包含的逻辑列标签为 `1, 0, 3, 2, 5, 4, 7, 6`。官方图示在同样排列的基础上加上该行的起始偏移 `8`，从而得到 `9, 8, 11, 10, 13, 12, 15, 14`。

我们将图中的每一个 128-bit 单元格称为一个 16 B 的 **扇区（Sector）**。在 `SWIZZLE_128B` 中，一个原子块（Atom）的每一行包含 8 个扇区，总宽度为 128 B。在常见的 4 字节 Bank 粒度下，一个扇区内的 4 个 32-bit 字映射到 4 个相邻 Bank，因此一整行恰好覆盖全部 32 个 Bank。Swizzle 使用行坐标对该行内的 8 个扇区执行 XOR 置换。

一个 `SWIZZLE_128B` 原子块包含 8 行，因此其总大小为 `8 × 128 B = 1024 B`。需要注意的是，`128 B` 指的是每个原子块行沿连续维度的宽度，而非整个原子块的总大小。原子块（Atom）是地址置换的最小重复单元；更大的分块是通过平铺（Tiling）多个原子块构成的。

<div class="callout" markdown="1">
**交互图示说明（SWIZZLE_128B 布局与读取周期）**：原版在线教材在此嵌入了交互式可视化组件（[在线查看 `swizzle_128B.html` ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/swizzle_128B.html)）。在 `SWIZZLE_128B` 原子块中，每个 16 B 扇区 `s ∈ {0..7}` 覆盖连续 4 个 Bank `[4s, 4s+1, 4s+2, 4s+3]`；对任意固定逻辑列跨 8 行读取时，8 个访问分别命中互不重叠的 8 组 Bank（如 `Bank 0..3, 4..7, …, 28..31`），单周期无冲突完成。
</div>

图中的每个单元格代表一个 16 B 扇区。逐步步进读取周期，即可看到 XOR 如何将一次列访问分散到不同的 Bank 上。

其他 Swizzle 模式采用相同的层级结构，区别仅在于行宽不同。`SWIZZLE_64B` 和 `SWIZZLE_32B` 的原子块尺寸分别为 `8 × 64 B` 和 `8 × 32 B`。

下图直接对比了这些原子块，同时还包含一种不使用 XOR Swizzle 的 16 B 交错（Interleaved）模式。

<div class="callout" markdown="1">
**交互图示说明（各格式 Swizzle 原子块对比）**：原版在线教材在此嵌入了交互式可视化组件（[在线查看 `swizzle_atom_general.html` ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/swizzle_atom_general.html)）。四种模式的核心几何规格如下：

| Swizzle 模式 | 原子块形状（行 × 行宽） | 原子块总大小 | 每行 16 B 扇区数 | XOR 置换规则 |
| --- | --- | --- | --- | --- |
| `SWIZZLE_128B` | `8 × 128 B` | `1024 B` | 8 | `sector' = sector XOR (row % 8)` |
| `SWIZZLE_64B` | `8 × 64 B` | `512 B` | 4 | `sector' = sector XOR (row % 4)` |
| `SWIZZLE_32B` | `8 × 32 B` | `256 B` | 2 | `sector' = sector XOR (row % 2)` |
| 16 B Interleaved（无 XOR） | `8 × 16 B` | `128 B` | 1 | 无 XOR 重排 |
</div>

选择一种 Swizzle 格式与数据类型，即可查看对应的原子块形状（`8 × N B`）。将鼠标悬停在某个单元格上，即可看到该元素在原子块内被重映射到了何处。

应当如何选择 Swizzle 模式？一条实用的经验法则是：**选用当前分块所能支持的行宽最大的原子块**。一个行宽为 `N` 字节的原子块要求分块沿连续维度的宽度至少为 `N` 字节，并且最好能被 `N` 整除。

对于宽度至少为 128 字节（例如 64 个 `float16` 元素）的行，`SWIZZLE_128B` 通常是首选。如果连续维度窄于 128 字节，则退而选用所支持的最大替代方案：`SWIZZLE_64B` 或 `SWIZZLE_32B`。

对于上面展示的 fp16 访问模式，`SWIZZLE_128B` 使得连续行读取与跨 8 行的列读取均无 Bank 冲突。但这一保证仅在元素位宽、Swizzle 模式和访问模式均与硬件描述符匹配时才成立；改变元素位宽、对齐方式或访问模式都可能重新引入冲突。

在工程实践中，程序员不会手动计算经过 Swizzle 的地址。完整的映射可以看作两步：`S[...]` 首先将逻辑元素映射到 `@m` 轴上的线性内存地址，随后 Swizzle 再对该地址进行重排。由于 XOR 置换不是仿射变换（Affine Transformation），Swizzle 本身不属于仿射布局的一部分，而是与仿射布局复合在一起的一层独立地址变换。

访问同一分块的所有操作都必须使用相同的 Swizzle 模式，实际的地址变换则由复合布局统一处理。不同的硬件单元会施加不同的 Swizzle 约束，而且这些约束还会随着 GPU 架构的演进而变化。下一章将深入探讨这些跨代约束。
