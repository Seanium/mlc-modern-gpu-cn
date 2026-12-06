在同一块 GPU 上对同一批数值执行相同的算术运算，性能却可能相差一个数量级——决定成败的往往不是算法复杂度，而是张量在物理存储中的**数据布局（Data Layout）**。本精学版沿着「仿射 Shape-Stride 代数 → 具名多维存储坐标 → 复制与平移算子 → 非仿射 XOR Swizzle 严格证明」四条主线，把第 3 章的每一条记号、每一个硬件映射和每一组比特运算彻底展开推导。

<div class="callout" markdown="1">
**核心知识地图（全章零遗漏）**

1. **硬件为何对布局极度敏感**：合并访存（32-Lane 合并成 1 次事务 vs 拆成 32 次）、Shared Memory 32-Bank 串行冲突、Tensor Core 字节排布约束。
2. **Shape-Stride 模型与分块代数**：`S[(shape) : (strides)]`、混合基数反展平 `unflatten`、分块布局的步长置换本质与通用布局函数 $f_D(x)$。
3. **具名坐标轴（Named Axes）**：将一维 `@m` 推广到二维 Blackwell TMEM（`@TLane` / `@TCol`）与 Tensor Core 寄存器片段（`@laneid` / `@reg`）。
4. **复制 `R[...]` 与偏移 `O[...]`**：Blackwell Block-Scaled MMA（MXFP8 / NVFP4）中 `tcgen05.cp.32x128b.warpx4` 的打包与四分区组播，以及多 GPU Mesh 分布式布局对比。
5. **Shared Memory Swizzling**：Wavefront 128 B 判定边界、XOR 双射无 Bank 冲突的严格数学证明、`SWIZZLE_128B / 64B / 32B` 原子块选型法则与非仿射复合模型。
</div>

## 1. Shape-Stride 模型与混合基数布局代数

机器学习框架通常只暴露张量的逻辑形状，而 **数据布局** 定义的是从逻辑索引 $(i, j, \dots)$ 到物理存储位置的映射函数。最基础的模型是 **Shape-Stride 模型**，记作：

$$
\texttt{S}[(e_0, e_1, \dots, e_{n-1}) : (s_0, s_1, \dots, s_{n-1})]
$$

其中 $(e_0, \dots, e_{n-1})$ 为每个维度的逻辑大小（Shape），$(s_0, \dots, s_{n-1})$ 为每个维度的物理步长（Strides）。

### 1.1 零拷贝视图与 PyTorch / NumPy 对照

对于一个 `4×4` 行优先矩阵 `S[(4, 4) : (4, 1)]`，逻辑坐标 $(i, j)$ 的物理偏移为 $\text{addr}(i, j) = i \cdot 4 + j \cdot 1$。PyTorch 和 NumPy 本身就是「一维扁平底层缓冲区 + `(shape, strides)` 元数据」的直接体现：

```python
import torch

t = torch.arange(12).reshape(3, 4)
t.shape        # torch.Size([3, 4])
t.stride()     # (4, 1)        ← 精确对应 S[(3, 4) : (4, 1)]
# 底层一维存储: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
```

当执行转置 `permute(1, 0)`（等价于 `t.T`）时，底层内存纹丝不动，仅仅交换了形状与步长元组：

```python
tt = t.permute(1, 0)               # or t.T
tt.shape                           # torch.Size([4, 3])
tt.stride()                        # (1, 4)        ← 仅交换步长，零数据搬运
tt.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
                                   # True，指向同一块底层存储
```

| 视图操作 | 逻辑形状 | 步长记号 | 地址计算 | 是否搬运数据 |
| --- | --- | --- | --- | --- |
| 原张量 `t` | `(3, 4)` | `S[(3, 4) : (4, 1)]` | $i \cdot 4 + j \cdot 1$ | 否 |
| 转置视图 `t.T` | `(4, 3)` | `S[(4, 3) : (1, 4)]` | $i \cdot 1 + j \cdot 4$ | 否（等价于 `t[j, i]`） |
| 连续张量 `view` / 兼容 `reshape` | 拆分/合并维度 | 重新推导步长 | 保持一维存储指针不变 | 否 |

<div class="callout" markdown="1">
**工程细节提醒（PyTorch vs NumPy 步长单位）**：PyTorch 的 `.stride()` 以**元素个数**为单位，而 NumPy 的 `.strides` 以**字节（Bytes）**为单位。对于 `float32`（4 字节）的 `(3, 4)` 行优先数组，PyTorch 步长为 `(4, 1)`，NumPy 步长为 `(16, 4)`。
</div>

### 1.2 通用布局函数 $f_D(x)$ 与混合基数反展平

为什么需要引入展平索引 $x$ 与 `unflatten`？因为分块（Tiling）会把原本的二维坐标 $(i, j)$ 拆成四维、六维甚至更高维的层级坐标。为此，我们将逻辑空间统一编号为一维整数 $x \in [0, \prod_{k=0}^{n-1} e_k)$，布局函数 $f_D(x)$ 分两步计算：

1. **混合基数反展平（Mixed-Radix Unflatten）**：令第 $k$ 维右侧的后缀积为

$$
P_k = \prod_{j=k+1}^{n-1} e_j \quad (\text{约定 } P_{n-1} = 1),
$$

则 $x$ 按形状 $(e_0, e_1, \dots, e_{n-1})$ 唯一分解为多维坐标 $(c_0, c_1, \dots, c_{n-1}) = \operatorname{unflatten}(x; e_0, \dots, e_{n-1})$：

$$
c_k = \left\lfloor \frac{x}{P_k} \right\rfloor \bmod e_k, \qquad k = 0, 1, \dots, n-1.
$$

2. **步长点积（Stride Dot Product）**：将分解出的坐标与物理步长求内积：

$$
f_D(x) = \sum_{k=0}^{n-1} c_k s_k.
$$

### 1.3 分块布局（Tile Layout）的完整代数推导

考虑将一个 `8×8` 矩阵切分为 `2×4` 的分块（Tile），要求：**块间行优先、块内也行优先**。

- 原始逻辑展平索引：$x = i \cdot 8 + j$（$0 \le i, j < 8$）。
- 维度拆分：
  - 行方向 $8 = 4 \times 2$（4 个分块行 `tile_row`，每块内 2 行 `row_in_tile`）；
  - 列方向 $8 = 2 \times 4$（2 个分块列 `tile_col`，每块内 4 列 `col_in_tile`）。
- 拼接拆分后的四维形状：$(e_0, e_1, e_2, e_3) = (4, 2, 2, 4)$。

先计算后缀积：$P_3 = 1$，$P_2 = 4$，$P_1 = 2 \times 4 = 8$，$P_0 = 2 \times 2 \times 4 = 16$。代入反展平公式并替换 $x = i \cdot 8 + j$：

$$
\begin{aligned}
c_0 &= \lfloor x / 16 \rfloor = \lfloor (8i + j)/16 \rfloor = \lfloor i / 2 \rfloor = \texttt{tile\_row}, \\
c_1 &= \lfloor x / 8 \rfloor \bmod 2 = i \bmod 2 = \texttt{row\_in\_tile}, \\
c_2 &= \lfloor x / 4 \rfloor \bmod 2 = \lfloor j / 4 \rfloor = \texttt{tile\_col}, \\
c_3 &= x \bmod 4 = j \bmod 4 = \texttt{col\_in\_tile}.
\end{aligned}
$$

现在构造物理地址：每个分块含 $2 \times 4 = 8$ 个连续元素；第 $(c_0, c_2)$ 号分块的块编号为 $c_0 \cdot 2 + c_2$，其块首地址为 $(c_0 \cdot 2 + c_2) \cdot 8$；块内第 $(c_1, c_3)$ 个元素的块内偏移为 $c_1 \cdot 4 + c_3$。合并展开：

$$
\begin{aligned}
f_D(x)
&= (c_0 \cdot 2 + c_2) \cdot 8 + c_1 \cdot 4 + c_3 \\
&= c_0 \cdot 16 + c_1 \cdot 4 + c_2 \cdot 8 + c_3 \cdot 1.
\end{aligned}
$$

于是得到精确的 Shape-Stride 表达：`S[(4, 2, 2, 4) : (16, 4, 8, 1)]`（可结合原版交互演示 [`tiled_layout.html` ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/tiled_layout.html) 对照验证）：

```text
8×8 矩阵划分为 4×2 个 2×4 分块后的物理地址表：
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

以 $(i, j) = (5, 6)$ 为例：$x = 5 \times 8 + 6 = 46$，反展平得 $(c_0, c_1, c_2, c_3) = (2, 1, 1, 2)$，点积 $2 \cdot 16 + 1 \cdot 4 + 1 \cdot 8 + 2 \cdot 1 = 32 + 4 + 8 + 2 = 46$，与上表 `(i=5, j=6)` 处的 `46` 完全一致！再验 $(i, j) = (1, 4)$：$c = (0, 1, 1, 0)$，$f_D = 0 + 4 + 8 + 0 = 12$，正好落在分块 `T1` 的第二行首元素。

{% details 深度推导：为什么「行优先 → 分块布局」等价于一次步长置换？ %}
把原始 `8×8` 行优先矩阵 `S[(8, 8) : (8, 1)]` 在逻辑上拆分成同样的四维形状 `(4, 2, 2, 4)`，且保持底层顺序不变，其步长就是后缀积 `(P_0, P_1, P_2, P_3) = (16, 8, 4, 1)`：

- **原始行优先（四维展开）**：`S[(4, 2, 2, 4) : (16, 8, 4, 1)]`
- **`2×4` 分块布局**：`S[(4, 2, 2, 4) : (16, 4, 8, 1)]`

对比两者的步长向量：仅仅是把中间两个维度的步长 `(8, 4)` 交换成了 `(4, 8)`！
- 在行优先下，维度变化从快到慢的顺序是 `col_in_tile (1) → tile_col (4) → row_in_tile (8) → tile_row (16)`；
- 在分块布局下，维度变化从快到慢的顺序是 `col_in_tile (1) → row_in_tile (4) → tile_col (8) → tile_row (16)`。

也就是说，**分块本质上就是把 `row_in_tile` 与 `tile_col` 的物理变化优先级互换**——让同一分块内的 `row_in_tile` 先变化完，再跳到下一个 `tile_col`。这正是后续第 11 章 TIRx Layout API 与 CuTe 布局组合代数的核心直觉。
{% enddetails %}

## 2. 具名坐标轴（Named Axes）：超越一维线性地址

普通全局内存或共享内存是一维字节数组，但现代 GPU 中至少有两类关键存储空间天然是**多维物理地址**：Blackwell 的 **TMEM（Tensor Memory）** 和 Tensor Core 的 **Warp 寄存器片段（Register Fragment）**。通过在步长后附加 `@axis` 标签，同一套 `S[shape : strides]` 语法就能无损统一地描述它们。

### 2.1 二维 TMEM 地址空间（`@TLane` 与 `@TCol`）

Blackwell TMEM 是每个 CTA 独享的二维片上阵列：纵向 **128 条 Lane 行（`@TLane`）**，横向最多 **512 个 32-bit 列（`@TCol`）**。

![TMEM 采用二维地址空间，包含 128 条 TLane 行与最多 512 个 TCol 列；图中所示累加器占据 128×256 区域](/assets/images/tmem_grid.png)

因此，一个 `128×256` 的累加器分块直接写作：

```text
S[(128, 256) : (1@TLane, 1@TCol)]

(row, col) = unflatten(x; 128, 256)
f_D(x) = row@TLane + col@TCol
```

此处 $f_D(x)$ 返回的是一个坐标向量 `(TLane = row, TCol = col)` 而非单个标量。若把传统线性内存轴显式记为 `@m`，则行优先 `8×16` 内存分块与 TMEM 的记号在形式上完全对称：

```text
S[(8, 16) : (16@m, 1@m)]
f_D(x) = (row·16 + col)@m
```

### 2.2 寄存器片段（`@laneid` 与 `@reg`）

以 Tensor Core 经典的 `m8n8` 风格片段为例：逻辑上是一个 `8×8 = 64` 元素的矩阵，物理上分散在同一个 Warp 的 32 条线程通道（Lane）中，每条 Lane 持有 `64 / 32 = 2` 个片段槽位（Fragment Slot）。映射规则为：

$$
\texttt{laneid} = \texttt{row} \cdot 4 + \lfloor \texttt{col} / 2 \rfloor, \qquad
\texttt{reg} = \texttt{col} \bmod 2.
$$

把列维度 `8` 拆分为 `(4, 2)`，即得形状 `(8, 4, 2)`，对应 `unflatten(x; 8, 4, 2) = (row, col // 2, col % 2)`，布局记号为：

```text
S[(8, 4, 2) : (4@laneid, 1@laneid, 1@reg)]
f_D(x) = (c0·4 + c1)@laneid + c2@reg
```

对照下表验证原版交互图 [`thread_register.html` ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/thread_register.html) 中的示例单元格 43（位于 `r5, c3`）：`c0 = 5, c1 = 3 // 2 = 1, c2 = 3 % 2 = 1`，故 `laneid = 5·4 + 1 = 21`、`reg = 1`，即 `L21:r1`：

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

<div class="callout" markdown="1">
**区分逻辑槽位 `@reg` 与物理 32-bit 寄存器**：`@reg` 是布局层的 Lane 局部元素槽位坐标，并不等同于物理硬件寄存器编号。对于 FP16 / BF16 等低精度数据，一条 Tensor Core 指令往往会把两个连续的 `@reg` 槽位（`r0` 和 `r1`）打包（Pack）进同一个 32-bit 硬件寄存器中。
</div>

### 2.3 四大 GPU 存储域的具名坐标轴一览

| 存储空间 | 具名坐标轴 | 物理范围 / 语义 | 典型布局示例 |
| --- | --- | --- | --- |
| GMEM / SMEM 线性存储 | `@m` | 一维线性元素/字节偏移 | `S[(8, 16) : (16@m, 1@m)]` |
| Blackwell TMEM | `@TLane`, `@TCol` | 128 Lane 行 × ≤512 个 32-bit 列 | `S[(128, 256) : (1@TLane, 1@TCol)]` |
| Warp 寄存器片段 | `@laneid`, `@reg` | Warp 内 0–31 号 Lane × Lane 局部槽位 | `S[(8, 4, 2) : (4@laneid, 1@laneid, 1@reg)]` |
| 多 GPU 集群网格 | `@gpuid_x`, `@gpuid_y`, `@m` | 逻辑设备网格坐标 + 卡内局部偏移 | `S[(2, 4, 8) : (1@gpuid_y, 8@m, 1@m)]` |

## 3. 复制（`R[...]`）与平移偏移（`O[...]`）

标准映射 $f_D(x)$ 是**单值函数**——每个逻辑元素 $x$ 只能映射到一个物理坐标。但在两类关键场景中，单个逻辑元素必须对应**多个物理副本**，或整体发生**固定平移**：
1. Blackwell 分块缩放 MMA 的缩放因子向 TMEM 四个 32-Lane 分区广播；
2. 多 GPU 网格中的张量复制（Replication）与设备轴平移（Offset）。

### 3.1 Block-Scaled MMA 与 TMEM 缩放因子打包

分块缩放 MMA（Block-scaled MMA）不是单一数据类型，而是一类沿 $K$ 维每 $K_{\text{blk}}$ 个低精度元素共享 1 个缩放因子的 MMA 家族：

| Blackwell 格式 | 矩阵数据精度 | 缩放因子格式 | 缩放块大小 $K_{\text{blk}}$ |
| --- | --- | --- | --- |
| **MXFP8** | FP8 | 1 B `E8M0` | 沿 $K$ 每 32 个元素共享 1 个 |
| **NVFP4** | `E2M1` (FP4) | 1 B `E4M3` | 沿 $K$ 每 16 个元素共享 1 个 |

令 $\texttt{sfk} = \lfloor k / K_{\text{blk}} \rfloor$，分块缩放 MMA 在数学上等价于先缩放再做乘加：

$$
A_{\text{real}}[m, k] = A_{\text{low}}[m, k] \cdot \text{SFA}[m, \lfloor k / K_{\text{blk}} \rfloor], \qquad
B_{\text{real}}[k, n] = B_{\text{low}}[k, n] \cdot \text{SFB}[n, \lfloor k / K_{\text{blk}} \rfloor],
$$

$$
D = C + A_{\text{real}} \times B_{\text{real}}.
$$

以 **NVFP4 的 SFA** 为例（$M = 128, \text{SF\_K} = 4$，每因子 1 B）：
- **逻辑总量**：$128 \text{ rows} \times 4 \text{ B/row} = 512 \text{ B}$。
- **硬件指令基础块**：`tcgen05.cp.32x128b.warpx4` 的 `.32x128b` 基础分块为 $32 \text{ local lanes} \times 16 \text{ B/lane} = 512 \text{ B}$，字节数严丝合缝。

由于基础分块只有 32 条 Lane，无法容纳 128 个 `m`，必须将 `m` 沿 32 折叠并横向排进 4 个 32-bit `TCol`：

$$
\begin{aligned}
\texttt{local\_lane} &= m \bmod 32 \in \{0, \dots, 31\}, \\
\texttt{Mgroup} &= \lfloor m / 32 \rfloor \in \{0, 1, 2, 3\} \implies \texttt{TCol} = \texttt{Mgroup}, \\
\texttt{byte} &= \texttt{sfk} \in \{0, 1, 2, 3\}, \\
\texttt{byte\_offset} &= \texttt{TCol} \cdot 4 + \texttt{byte} \in \{0, \dots, 15\}.
\end{aligned}
$$

对于任意固定的 `local_lane = l`，这 16 字节恰好按 4 个 `TCol` 并排存放：

```text
TCol 0 (bytes  0..3 ): SFA[l,      0:4]
TCol 1 (bytes  4..7 ): SFA[l + 32, 0:4]
TCol 2 (bytes  8..11): SFA[l + 64, 0:4]
TCol 3 (bytes 12..15): SFA[l + 96, 0:4]
```

**极易混淆的两个「4」**（务必区分清楚！）：
1. **逻辑压缩方向的 4（`Mgroup = 0..3` → 沿 `TCol` 排列）**：将 128 个不同的逻辑行 $m$ 折叠装进 32 条局部 Lane 的 4 个不同 `TCol` 中。例如 `SFA[0, 2]`、`SFA[32, 2]`、`SFA[64, 2]`、`SFA[96, 2]` 虽同在 `local_lane = 0`，但分占 `TCol 0, 1, 2, 3`，互不冲突。
2. **物理广播方向的 4（`partition p = 0..3` → 沿 `TLane` 组播）**：根据 [PTX ISA 规范](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-mma-block-scaling)，分块缩放 `tcgen05.mma` 通过 4 个 32-Lane 分区（`TLane 0..31`, `32..63`, `64..95`, `96..127`）读取 TMEM，且要求每个分区都持有完整副本。`.warpx4` 修饰符将整个 32-Lane 基础块组播 4 份：

$$
\texttt{TLane} = \texttt{local\_lane} + 32 \cdot p, \qquad p \in \{0, 1, 2, 3\}.
$$

因此 `SFA[64, 2]`（`local_lane = 0, TCol = 2, byte = 2`）最终同时出现在四个 `(TLane, TCol, byte)` 坐标：`(0, 2, 2)`、`(32, 2, 2)`、`(64, 2, 2)` 和 `(96, 2, 2)`。SFB 完全对称，仅需将 $m$ 替换为矩阵 $B$ 的列索引 $n$（当 $N = 128, \text{SF\_K} = 4$ 时，`local_lane = n % 32`、`TCol = n // 32`、`byte = sfk`，再由 `.warpx4` 广播至全部 4 个分区）。

### 3.2 形式化记号：`R[shape : strides]` 与 `O[offset]`

为了在布局代数中表达多物理副本，我们引入集合值算子 `R[n : s@axis]`，它生成独立副本索引 $r \in \{0, 1, \dots, n-1\}$ 并叠加偏移 $r \cdot s\texttt{@axis}$：

$$
\left(f_D + \texttt{R}[n : s\texttt{@axis}]\right)(x)
= \left\{ f_D(x) + r \cdot s\texttt{@axis} \;\middle|\; r = 0, 1, \dots, n-1 \right\}.
$$

上述 TMEM 缩放因子布局即可简洁写作（对应在线交互演示 [`sf_tmem.html` ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/sf_tmem.html)）：

```text
S[(32, …) : (1@TLane, …)] + R[4 : 32@TLane]
```

其中 $r \in \{0, 1, 2, 3\}$ 精确对应 `TLane` 偏移 `0, 32, 64, 96`。复制项**不增加新的逻辑元素**，仅记录物理副本的位置集合。

同样一套记号无缝扩展到 `2×2` **GPU Mesh**（设备坐标 `(@gpuid_x, @gpuid_y)`）。以沿 `@gpuid_y` 切分的基础布局 `base = S[(2, 4, 8) : (1@gpuid_y, 8@m, 1@m)]` 为例（元素 `(y=1, row=2, col=3)` 在基础布局下落在 `gpuid_y = 1`, `m = 2·8 + 3 = 19`），对照三种多 GPU 布局（对应在线演示 [`tile_distributed.html` ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/tile_distributed.html)）：

| 分布式布局类型 | 布局表达式 | 逻辑元素 `(1, 2, 3)` 所在设备 | 卡内偏移 `@m` | 语义区别 |
| --- | --- | --- | --- | --- |
| **完全切分（Fully Sharded）** | 沿 `@gpuid_x` 与 `@gpuid_y` 双轴切分 | 唯一设备 | 对应分片偏移 | 每份数据全集群仅存 1 份，无冗余 |
| **切分 + 复制（Shard + Replica）** | `base + R[2 : 1@gpuid_x]` | `{(0, 1), (1, 1)}` | `19` | 沿 `gpuid_x` 复制 2 份（集合基数 ×2） |
| **切分 + 偏移（Shard + Offset）** | `base + O[1@gpuid_x]` | `{(1, 1)}` | `19` | 沿 `gpuid_x` 平移 +1，**不产生副本** |

## 4. Shared Memory Bank 冲突与 XOR Swizzle 严格证明

Shared Memory（SMEM）是片上高带宽 SRAM，但要跑满其理论带宽，必须消除 **Bank 冲突（Bank Conflict）**。

### 4.1 32-Bank 映射规则与 Wavefront 判定边界

现代 NVIDIA GPU 将共享内存划分为 **32 个 4-Byte（32-bit）宽的 Bank**，字节地址 `addr` 所属 Bank 为：

$$
\text{bank}(\text{addr}) = \left\lfloor \frac{\text{addr}}{4} \right\rfloor \bmod 32.
$$

两条核心硬件判定规则：
1. **冲突 vs 广播**：同一处理批次中，若多个 Lane 访问同一 Bank 内的**不同地址**，硬件被迫串行化（$k$-way 冲突耗时 $k$ 周期）；若多个 Lane 读取**完全相同的地址**，硬件执行**广播（Broadcast）**，**零冲突**。
2. **Wavefront 边界（Nsight Compute 术语）**：对于连续对齐访存，单个 Wavefront 最多吞吐 **128 字节**（32 Banks × 4 B/Bank）。**Bank 冲突仅在同一个 Wavefront 内部判定**：

| 每 Lane 访存宽度 | 单个 Wavefront 包含的 Lane 数 | 一条 Warp 指令拆分的 Wavefront 数 | 跨 Wavefront 示例 |
| --- | --- | --- | --- |
| 4 B（32-bit，如 `ld.shared.u32`） | 32 Lanes（全部） | 1 | 全 Warp 任意两 Lane 均可能冲突 |
| 8 B（64-bit，如 `ld.shared.u64`） | 16 Lanes（0–15 / 16–31） | 2 | Lane 0 与 Lane 16 同命中 Bank 0 **不冲突** |
| 16 B（128-bit，如 `ld.shared.v4.u32`） | 8 Lanes（0–7 / 8–15 / …） | 4 | 每组 8 个 Lane 独立判定，互不干扰 |

### 4.2 交互实验室：探索 128B / 64B / 32B XOR Swizzle

矩阵计算往往既需要按行读取（如加载或沿 $K$ 维连续访存），又需要按列读取（如转置或 Tensor Core 矩阵操作数读取）。普通行优先布局行读无冲突，但当行步长是 128 B 的倍数时，同一列元素全部撞进同一个 Bank。**Swizzling** 通过将行号的低 $B$ 比特异或到列（16 B 扇区）编号中，同时实现行向与列向无冲突。

先动手拖动下面的交互组件，观察不同 Swizzle 模式 $B \in \{0, 1, 2, 3\}$ 下，任意行的 16 B 扇区物理重排以及第 0 列跨 8 行的 Bank 命中情况：

<div data-widget="blackwell-swizzle"></div>

### 4.3 比特级数学证明：为什么 XOR Swizzle 能同时做到行、列零冲突？

将共享内存按 **16 B 扇区（Sector，即 128-bit）** 划分。由于每个 Bank 宽 4 B，一个 16 B 扇区恰好占据连续的 **4 个 Bank**：扇区号 $s \in \{0, 1, \dots, 7\}$ 对应 Bank 集合 $\{4s, 4s+1, 4s+2, 4s+3\}$，一行 8 个扇区（128 B）正好严密覆盖全部 32 个 Bank。

设 Swizzle 参数为 $B \in \{1, 2, 3\}$（分别对应 `32B`、`64B`、`128B` 模式），每原子块行包含 $2^B$ 个 16 B 扇区，扇区索引 $c \in \{0, 1, \dots, 2^B - 1\}$，行索引 $r \in \{0, 1, \dots, 7\}$。XOR Swizzle 定义物理扇区索引为：

$$
c' = \Phi(r, c) = c \oplus \left(r \bmod 2^B\right).
$$

下面我们借助有限阿贝尔群 $(\mathbb{Z}_2^B, \oplus)$ 的群论性质（封闭性、结合律、单位元 $0$、每个元素皆为自身逆元 $a \oplus a = 0$）给出严格证明：

**定理 1（连续行访问严格无冲突）**：
固定任意行号 $r$，令 $r_B = r \bmod 2^B \in \mathbb{Z}_2^B$。考虑映射 $g_r(c) = c \oplus r_B$。若 $g_r(c_1) = g_r(c_2)$，两边同时异或 $r_B$ 得：

$$
c_1 \oplus r_B = c_2 \oplus r_B \implies c_1 \oplus r_B \oplus r_B = c_2 \oplus r_B \oplus r_B \implies c_1 = c_2.
$$

故 $g_r$ 是有限集 $\mathbb{Z}_2^B$ 上的**单射，从而是双射（置换）**。因此当一行内读取全部 $2^B$ 个逻辑扇区时，其映射到的物理扇区 $c'$ 两两互异，占据的 $4 \cdot 2^B$ 个连续 Bank 完全不重合。特别地，在 `SWIZZLE_128B`（$B = 3$）中，整行 128 B 严格覆盖全部 32 个独立 Bank，**行访问 0 Bank 冲突**。

**定理 2（跨行同列访问严格无冲突，当 $B = 3$ 时覆盖 8 行）**：
固定任意逻辑扇区列号 $c \in \{0, \dots, 7\}$，让行号 $r$ 遍历连续 8 行 $\{0, 1, \dots, 7\}$。在 `SWIZZLE_128B`（$B = 3$）下，$r \bmod 8 = r$，考虑映射 $h_c(r) = c \oplus r$。同样地，若 $h_c(r_1) = h_c(r_2)$，两边同时异或 $c$ 得：

$$
c \oplus r_1 = c \oplus r_2 \implies r_1 = r_2.
$$

故 $h_c$ 也是 $\{0, 1, \dots, 7\}$ 上的**双射**！当 8 个 Lane（一个 16 B 访存 Wavefront）同时读取同一逻辑列 $c$ 在 8 个连续行上的 16 B 扇区时，它们的物理起始 Bank 为：

$$
\text{bank}_{\text{start}}(r) = 4 \cdot (c \oplus r) \pmod{32}, \qquad r = 0, 1, \dots, 7.
$$

因为 $c \oplus r$ 遍取 $\{0, 1, \dots, 7\}$ 各一次，8 个访问精确命中 8 组互不相交的 4-Bank 区间 `[0..3], [4..7], [8..11], [12..15], [16..19], [20..23], [24..27], [28..31]`，覆盖全部 32 个 Bank，**8 路冲突（8 周期）彻底降为 1 路无冲突（1 周期）**！

**定理 3（一般字节地址位运算形式 `Swizzle<B, M, S>`）**：
对于行宽 128 B（$2^7$ B）、16 B 扇区（$2^4$ B）的线性字节地址 `addr`：
- bit `[3:0]` 是扇区内字节偏移（$M = 4$）；
- bit `[6:4]` 正是行内扇区列号 $c \in [0, 7]$（共 $B = 3$ bit）；
- bit `[9:7]` 正是原子块内行号 $r \in [0, 7]$（偏移 $S = 3$ 位高于列域）。

因此 `SWIZZLE_128B` 的完整位级地址变换只需 3 条整数位指令（右移、按位与、异或），完全等价于 CuTe / PTX 中的 `Swizzle<B=3, M=4, S=3>`：

$$
\text{addr}' = \text{addr} \oplus \Big( (\text{addr} \gg 3) \mathbin{\&} \big((2^3 - 1) \ll 4\big) \Big)
= \text{addr} \oplus \big((\text{addr} \gg 3) \mathbin{\&} \texttt{0x70}\big).
$$

### 4.4 对照 NVIDIA PTX ISA K-major 128B 图示

将上面证明的 `8×8` XOR 置换（在线交互演示 [`swizzle_8x8.html` ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/swizzle_8x8.html) 与 [`swizzle_128B.html` ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/swizzle_128B.html)）与 NVIDIA 官方 PTX ISA 中的 K-major 128B 图示直接比对：

![NVIDIA PTX ISA 中的 K-major 128B Swizzling 布局（每个单元格代表一个 128-bit / 16 B 扇区）](/assets/images/async-warpgroup-smem-layout-128B-k.png)

*图：NVIDIA PTX ISA 中的 K-major 128B Swizzling 布局。每个单元格为一个 128-bit（16 B）扇区。来源：[NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)。*

两者的置换规则**完全一致**，唯一的表面差异只是编号基准：
- 相对列号记法（每行独立标 `0–7`）：第 1 行是 $c \oplus 1 \implies \texttt{1, 0, 3, 2, 5, 4, 7, 6}$；
- PTX 官方全局编号（`0–63`）：在第 1 行加上行首偏移 $1 \times 8 = 8$，得到 $\texttt{9, 8, 11, 10, 13, 12, 15, 14}$。

注意：**`SWIZZLE_128B` 中的 `128B` 指的是原子块（Atom）每一行沿连续维度的字节宽度，而非整个原子块大小**。一个 `SWIZZLE_128B` 原子块高 8 行，总容量为 $8 \times 128\text{ B} = 1024\text{ B}$；更大的共享内存分块由多个原子块平铺（Tiling）而成。

### 4.5 Swizzle 原子块家族对比与工程选型法则

结合原版多格式交互对比 [`swizzle_atom_general.html` ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/swizzle_atom_general.html)，将硬件支持的四种模式整理如下：

| 模式 | 原子块尺寸（行 × 连续宽） | 原子块总字节 | 每行 16 B 扇区数 | XOR 位数 $B$ | 连续维度最低 FP16 元素数 | 适用场景与选型优先级 |
| --- | --- | --- | --- | --- | --- | --- |
| **`SWIZZLE_128B`** | `8 × 128 B` | `1024 B` | 8 | $B = 3$ | ≥ 64 | **首选**：连续维 ≥ 128 B（最好整除 128 B），8 行列读 0 冲突 |
| **`SWIZZLE_64B`** | `8 × 64 B` | `512 B` | 4 | $B = 2$ | ≥ 32 | 次选：连续维在 `[64 B, 128 B)` 之间时使用 |
| **`SWIZZLE_32B`** | `8 × 32 B` | `256 B` | 2 | $B = 1$ | ≥ 16 | 连续维窄至 `[32 B, 64 B)` 时的最大可用模式 |
| **16 B Interleaved** | `8 × 16 B` | `128 B` | 1 | 无 XOR | ≥ 8 | 仅做 16 B 交错分块，不施加 XOR 重排 |

<div class="callout" markdown="1">
**三条工程铁律**

1. **选型法则**：始终选择当前 Tile 连续维度所能支持的**行宽最大**的 Swizzle 原子块（连续维度字节宽 $\ge N$，且最好能被 $N$ 整除）。
2. **非仿射复合模型**：因为按位 XOR 不是线性/仿射变换，Swizzle 不直接写进 `S[shape : strides]` 内部，而是作为外层变换与仿射布局复合：$\text{phys\_addr}(x) = \text{Swizzle}\big(f_D(x)\big)$。实际编程中由编译器或硬件描述符自动完成，无需手算地址。
3. **一致性与前提条件**：无 Bank 冲突保证只在**元素位宽、对齐方式、访问模式与硬件描述符完全一致**时才成立；并且读写同一 SMEM Tile 的所有操作（如 TMA 写入与 Tensor Core / `ldmatrix` 读取）必须约定相同的 Swizzle 模式。下一章将系统剖析跨代硬件（Ampere → Hopper → Blackwell）的布局约束演进。
</div>

## 5. 自测思考题与完整推导

{% details 自测题 1：分块布局的逆向定位（给定物理地址反求逻辑坐标） %}
**题目**：在 `8×8` 矩阵的 `2×4` 分块布局 `S[(4, 2, 2, 4) : (16, 4, 8, 1)]` 中，物理地址 `addr = 41` 存放的是哪一个逻辑矩阵元素 $(i, j)$？请写出推导步骤。

**解答**：
1. 物理地址的步长按从大到小排序为 `(16, 8, 4, 1)`，依次对应坐标 `(c0, c2, c1, c3)`，且各坐标取值范围满足 $c_0 \in [0, 4)$、$c_2 \in [0, 2)$、$c_1 \in [0, 2)$、$c_3 \in [0, 4)$。
2. 对 `41` 做按步长从大到小的带余除法：
   - $c_0 = \lfloor 41 / 16 \rfloor = 2$，余数 $41 - 32 = 9$；
   - $c_2 = \lfloor 9 / 8 \rfloor = 1$，余数 $9 - 8 = 1$；
   - $c_1 = \lfloor 1 / 4 \rfloor = 0$，余数 $1$；
   - $c_3 = 1$。
3. 还原逻辑行列坐标：
   - $i = 2 c_0 + c_1 = 2 \cdot 2 + 0 = 4$；
   - $j = 4 c_2 + c_3 = 4 \cdot 1 + 1 = 5$。
4. 正向验算：$(i, j) = (4, 5) \Rightarrow (c_0, c_1, c_2, c_3) = (2, 0, 1, 1) \Rightarrow 2\cdot 16 + 0\cdot 4 + 1\cdot 8 + 1\cdot 1 = 41$，完全正确！
{% enddetails %}

{% details 自测题 2：NVFP4 SFA 在 TMEM 中的打包与 `.warpx4` 四副本坐标计算 %}
**题目**：在 $M = 128, \text{SF\_K} = 4$ 的 NVFP4 块缩放 MMA 中，求缩放因子 `SFA[101, 3]` 在 32-Lane 基础分块中的 `(local_lane, TCol, byte, byte_offset)`，以及经过 `tcgen05.cp.32x128b.warpx4` 组播后的全部 4 个 TMEM 物理坐标 `(TLane, TCol, byte)`。

**解答**：
1. 代入基础分块打包规则（$m = 101, \text{sfk} = 3$）：
   - $\texttt{local\_lane} = 101 \bmod 32 = 5$；
   - $\texttt{Mgroup} = \lfloor 101 / 32 \rfloor = 3 \implies \texttt{TCol} = 3$；
   - $\texttt{byte} = \texttt{sfk} = 3$；
   - $\texttt{byte\_offset} = \texttt{TCol} \cdot 4 + \texttt{byte} = 3 \cdot 4 + 3 = 15$（即 `local_lane 5` 上 16 字节中的最后一个字节）。
2. 施加 `.warpx4`（即 `+ R[4 : 32@TLane]`），$p \in \{0, 1, 2, 3\}$ 给出 $\texttt{TLane} = 5 + 32p \in \{5, 37, 69, 101\}$，而 `TCol` 与 `byte` 不变。
3. 最终 4 份物理副本位于：`(5, 3, 3)`、`(37, 3, 3)`、`(69, 3, 3)`、`(101, 3, 3)`。
{% enddetails %}

{% details 自测题 3：为什么在 128B 行宽的矩阵上用 `SWIZZLE_64B`（$B = 2$）跨 8 行读列仍会有 2-way Bank 冲突？ %}
**题目**：假设一个 Tile 每行宽 128 B（8 个 16 B 扇区），若错误地使用 `SWIZZLE_64B`（$B = 2$）而非 `SWIZZLE_128B`（$B = 3$），那么当一个 Wavefront 的 8 个 Lane 沿同一逻辑列 $c = 0$ 读取连续 8 行（$r = 0, \dots, 7$）的 16 B 扇区时，为什么会产生 **2-way Bank 冲突**？

**解答**：
1. 在 $B = 2$ 时，掩码为 $2^2 - 1 = 3$（二进制 `0b11`），行号只取低 2 位参与异或：$c'(r) = 0 \oplus (r \bmod 4) = r \bmod 4$。
2. 当 $r$ 遍历 $0, 1, \dots, 7$ 时，物理扇区索引序列为 $[0, 1, 2, 3, 0, 1, 2, 3]$。
3. 对应的起始 Bank 序列为 $[0, 4, 8, 12, 0, 4, 8, 12]$：
   - 行 $r = 0$ 与行 $r = 4$ 均命中 Bank `0..3`（地址相差 $4 \times 128 = 512$ B，属同一 Bank 不同地址，无法广播）；
   - 同理 $(r=1, 5)$、$(r=2, 6)$、$(r=3, 7)$ 两两冲突。
4. 8 个访问只分散到了 4 个独立扇区区间（16 个 Bank），每个区间撞车 2 次，形成 **2-way Bank 冲突**（耗时翻倍为 2 周期）。这正是「能用 `SWIZZLE_128B` 就不用 `SWIZZLE_64B`」的数学根源——你也可以在上面的交互实验室里把滑块调到 `64B Swizzle (B=2)` 直观验证！
{% enddetails %}
