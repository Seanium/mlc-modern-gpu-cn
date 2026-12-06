<div class="callout" markdown="1">

**本章概览**

- 发射一条 TMA 或 Tensor Core 指令仅仅是**启动**了一次异步操作。消费者在读取结果或复用资源之前，必须等待对应的完成信号。
- `mbarrier` 将生产者的 `arrive`（到达）与消费者的 `wait`（等待）解耦。它将普通线程的到达事件与硬件完成通知统一起来；对于 TMA，它还会同时追踪仍在传输途中的字节数。
- 多阶段流水线通常使用 `full` 屏障来通知某个阶段的数据已经就绪，并使用 `empty` 屏障来归还该阶段的缓冲区。屏障通过相位（phase）得以循环复用，因此 Kernel 需要追踪相位奇偶性（phase parity）以区分相邻的两次使用。

</div>

前面关于 TMA 和 Blackwell Tensor Core 的章节介绍了两类异步操作。在这两种情形中，线程发射一条指令后，硬件会独立继续执行数据搬运或矩阵乘累加，发射线程无需原地阻塞等待。

以一次 TMA 加载为例。程序顺序（program order）可以表明 TMA 指令在 MMA 读取 SMEM Tile 之前就已经发射，但这仅能证明传输**开始**得更早，而不能证明传输已经**完成**。如果 TMA 仍在向该 Tile 写入数据，MMA 就可能读到不完整的数据。同样的问题也出现在 `tcgen05.mma` 与 Epilogue 之间：在 Tensor Core 完成写入之前，Epilogue 绝不能读取 TMEM 中的累加器。

这类数据交接需要显式的完成信号。生产者在工作完成时上报信号，消费者在读取数据或复用资源前等待该信号。承载这一信号的硬件对象便是 `mbarrier`。

## `mbarrier`

`mbarrier` 是内存屏障（memory barrier）的简称。它是存储在共享内存（shared memory）中的硬件同步对象，其内部位编码对用户不透明。要理解它的行为，只需追踪**到达计数器（arrival counter）**与**相位（phase）**即可。到达计数器表示当前轮次中还缺少多少次到达；相位用于标识当前轮次。在基于奇偶性的等待机制中，Kernel 只需追踪 `phase % 2`，即一个取值为 0 或 1 的状态，称为**相位奇偶性（phase parity）**。对于 TMA 加载，屏障还会维护一个 `tx-count`（传输字节计数），用来追踪尚未传输完成的字节数。

<div class="callout" markdown="1">

**结构拆解：`mbarrier` 内部状态与核心操作**（原版交互演示：[mbarrier_mechanism.html ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/mbarrier_mechanism.html)）

一个位于共享内存中的 64 位 `mbarrier` 对象在概念上包含四个字段：

| 字段 | 含义与作用 |
| --- | --- |
| `phase parity` | 当前相位的奇偶性（0 或 1）。每当屏障向前推进一个相位时在 0 与 1 之间翻转。 |
| `pending arrival count` | 当前相位完成前仍需等待的到达次数。 |
| `expected arrival count` | 每个相位总共期望的到达次数，在 `init` 时设定，相位推进时用于自动重置 `pending arrival count`。 |
| `tx-count` | 尚未完成的异步传输字节数。`arrive.expect_tx` 会增加该计数；硬件在传输完成时通过 `complete_tx` 扣减该计数。 |

**核心操作语义：**

| 指令 / 原语 | 角色 | 对 `mbarrier` 状态的影响 |
| --- | --- | --- |
| `mbarrier.init` | 初始化（setup） | 设定每相位期望到达数：`phase = 0`、`expected_arrival_count = count`、`pending_arrival_count = count`、`tx_count = 0` |
| `mbarrier.arrive` | 生产者（producer） | 线程向屏障报告一次到达：`pending_arrival_count -= 1` |
| `mbarrier.arrive.expect_tx` | 参与者（participant） | 到达并声明预期的异步传输字节数：`pending_arrival_count -= 1`、`tx_count += byte_count` |
| `tcgen05.commit` | 生产者（producer） | 追踪该线程此前发射的异步 tcgen05 操作；待其全部完成后，由硬件系统自动执行一次 `arrive(count=1)` |
| `T.cuda.mbarrier_wait` | 消费者（consumer） | 等待指定相位完成；不修改屏障状态，内部自动重试轮询并在相位完成后返回 |

</div>

*关注上述每个字段在屏障状态中的角色。*

使用 `mbarrier` 前必须先对其进行初始化。在 `init` 阶段，Kernel 指定每个相位期望的到达次数。屏障从相位 0（phase 0）开始，其待到达计数（pending arrival count）被置为期望到达数（expected arrival count），进入等待相关生产者或资源使用者报告完成的状态。

每一次到达都会减少屏障仍在等待的工作量。Kernel 中的不同参与者通过不同方式报告到达。

对于 TMA 加载，常见路径是使用 `mbarrier.arrive.expect_tx(bytes)`。该操作同时做两件事：首先，发射线程贡献一次到达，使待到达计数减 1；其次，它将 TMA 引擎预期需要搬运的字节数累加到 `tx-count` 中。

因此，线程自身的到达并不意味着屏障已经完成。随着 TMA 引擎完成每一笔传输，硬件会上报 `complete-tx` 更新以扣减 `tx-count`。只有当下面两个条件**同时满足**时，当前相位才会完成；随后屏障自动推进到下一相位，其相位奇偶性在 0 和 1 之间翻转：

```text
pending arrival count == 0
tx-count              == 0
```

正因如此，`expect_tx` 远不止是一次普通到达，它还向屏障登记了必须等待完成的传输字节数。相位的完成要求所有预期到达与所有关联的数据传输全部结束。

Tensor Core 的工作遵循另一条到达路径。仅发射 `tcgen05.mma` 本身并不会更新任何屏障。Kernel 必须使用 `tcgen05.commit...mbarrier::arrive`，将一次屏障到达与此前发射的异步 tcgen05 操作绑定起来。硬件仅在这些操作全部完成后才会上报该次到达。如果缺少这次 commit 到达，等待它的消费者将永远无法继续推进。

普通线程也可以直接执行 `mbarrier.arrive`。例如，当消费者读完一块共享内存缓冲区后，它可以执行一次到达操作，通知生产者该缓冲区现在可以被覆写并复用。

`wait` 是同一协议的消费者一侧。消费者等待当前迭代所对应的相位，只有在该等待完成后，才能读取数据或复用受保护的资源。底层的原始 PTX 指令 `mbarrier.try_wait.parity` 在相位尚未完成时可能返回 `false`，因此必须循环重试。本书所使用的 `T.cuda.mbarrier_wait` 操作封装了这一重试循环，会一直阻塞直到所请求的相位完成。由于 `arrive` 与 `wait` 是分离的，生产者可以在上报进度后立即继续处理其他工作，而消费者只需在真正需要结果时才执行等待。

背后的通用模式非常清晰：异步硬件独立运行，并通过屏障上报完成状态。TMA 可以宣告某个 SMEM Tile 已就绪，Tensor Core 可以宣告某份 TMEM 计算结果已完成，普通线程也可以宣告某块缓冲区不再被占用。在每一种场景中，都是生产者执行 `arrive`，消费者执行 `wait`。

## 相位如何区分连续的复用

同一个 `mbarrier` 可以被反复使用，每一轮使用称为一个**相位（phase）**。当一个相位完成后，屏障会自动进入下一相位，并开始等待新一轮的到达。如果消费者仅记录“屏障曾在某个时刻完成过”，就可能把上一轮的完成误认为当前轮次的数据已经就绪。相位奇偶性在 0 和 1 之间交替翻转，使消费者能够精确识别自己正在等待的那一次完成。

<div class="callout" markdown="1">

**时序示意：跨迭代的相位追踪**（原版交互演示：[phase_tracking.html ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/phase_tracking.html)）

单一屏障在连续迭代中按 `0 ↔ 1` 交替推进相位，无需重新初始化：

```text
迭代次序:  Iter 0  │  Iter 1  │  Iter 2  │  Iter 3  │  Iter 4  │  Iter 5  │  Iter 6  │  Iter 7
屏障相位:  phase=0 │  phase=1 │  phase=0 │  phase=1 │  phase=0 │  phase=1 │  phase=0 │  phase=1
```

每轮流程分为三步：（1）生产者在当前相位报告到达与预期传输字节数；（2）所有到达与传输完成后，硬件原子地将屏障推进至下一相位并重置待到达计数；（3）消费者的 `try_wait(phase)` 返回，随后 Kernel 翻转本地维护的相位奇偶变量（`phase_tma ^= 1`），从而严格区分“本次完成属于迭代 $i$ 还是迭代 $i-1$”。

</div>

*观察每次完整轮次结束后，相位奇偶性如何在 0 与 1 之间交替翻转。*

上图展示了单个屏障在相位 0 和相位 1 之间交替切换的过程。一个两阶段（two-stage）TMA 流水线拥有两块 SMEM 缓冲区——分别对应 stage 0 和 stage 1——以及为每个阶段各配一个 TMA 屏障。这样，消费者就可以独立地等待两个阶段的完成。

当流水线按照固定周期循环访问 stage 0 和 stage 1 时，只需一个 `phase_tma` 变量就能表示当前遍历环形缓冲区的轮次。当两个阶段都访问完毕后，翻转相位奇偶性：

```text
stage = iteration % 2
T.cuda.mbarrier_wait(tma_bar.ptr_to([stage]), phase_tma)

if stage == 1:
    phase_tma ^= 1
```

两个屏障均初始化为相位 0，`phase_tma` 的初始值同样为 0。前四次迭代的状态演进如下表所示：

| 迭代（iteration） | 阶段（stage） | 等待的相位奇偶性 | 完成后屏障的奇偶性 | 迭代结束后的 `phase_tma` |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 1 | 0 |
| 1 | 1 | 0 | 1 | 1 |
| 2 | 0 | 1 | 0 | 1 |
| 3 | 1 | 1 | 0 | 0 |

迭代 0 等待 stage 0 的相位 0。该相位完成后，stage 0 的屏障推进到相位 1，但当前这一圈对环形缓冲区的遍历尚未结束，因此 `phase_tma` 保持为 0。迭代 1 等待 stage 1 的相位 0。当两个阶段都访问完毕后，`phase_tma` 翻转为 1。

迭代 2 回到 stage 0，并等待相位 1。完成之后，stage 0 的屏障回到相位 0。迭代 3 对 stage 1 执行相同过程，随后 `phase_tma` 再次翻转回 0。

`phase_tma` 描述的是软件推进环形缓冲区的进度，它并不假设两次 TMA 传输在硬件上按任何特定顺序完成。因此，深度为 $S$ 的 TMA 流水线通常会为每个阶段配置一个 TMA 完成屏障（即 `full` 屏障），并借助相位奇偶性来区分同一阶段的连续复用。要形成完整的缓冲区复用协议，还需要引入下文介绍的 `empty` 屏障。

## 常见的同步交接场景

在 Tensor Core Kernel 中，`mbarrier` 通常负责协调三类数据交接。

**线程到异步硬件（Threads to asynchronous hardware）。** 如果线程向共享内存写入数据，而随后的 TMA Store 或 MMA 将读取这块内存，Kernel 必须先建立所需的同步与访存序（ordering）。否则，异步操作可能在线程写完缓冲区之前就开始读取。

**TMA 到 MMA（TMA to MMA）。** 一次 TMA 加载异步地填充一个 SMEM Tile。生产者通过 `mbarrier` 同时追踪自身到达与预期传输字节数。MMA 消费者在读取该 Tile 之前，会等待当前屏障相位完成，并满足指令所要求的访存序约束。下面的时间线展示了这一交接过程。

<div class="callout" markdown="1">

**时序拆解：使用单个 `mbarrier` 追踪两次 2,048 字节的 TMA 加载**（原版交互演示：[mbarrier_tma_timeline.html ↗](https://mlc.ai/modern-gpu-programming-for-mlsys/demo/mbarrier_tma_timeline.html)）

假设生产者线程 `T0` 发射两次 TMA 加载——分别为 2,048 字节的 `A` Tile 与 2,048 字节的 `B` Tile，随后通过 `arrive.expect_tx(4096)` 要求屏障等待全部 4,096 字节完成；消费者线程 `T1` 调用阻塞式 `try_wait(phase=0)` 等待读取：

| 时刻 | 生产者 `T0` | TMA 引擎 | `mbarrier` 状态（`parity`, `pending`, `tx`） | 消费者 `T1` | 状态说明 |
| --- | --- | --- | --- | --- | --- |
| `t=0` | `init(mbar, 1)`（后接线程同步） | 空闲 | `parity=0, pending=1, tx=0` | 空闲 | 初始化屏障并同步线程，使初始化对其他参与者可见 |
| `t=1` | `TMA copy A (2048B)` | 搬运 A | `parity=0, pending=1, tx=0` | 空闲 | 发射 2,048 B 的 A Tile 拷贝并关联至该屏障 |
| `t=2` | `TMA copy B (2048B)` | 搬运 A/B | `parity=0, pending=1, tx=0` | 空闲 | 发射 2,048 B 的 B Tile 拷贝，两笔传输在硬件并行进行 |
| `t=3` | `arrive.expect_tx(4096)` | 搬运 A/B | `parity=0, pending=0, tx=4096` | `try_wait(0)`：等待中 | `pending → 0`，`tx += 4096`；消费者开始等待相位 0 |
| `t=4` | 空闲 | `A complete_tx(2048)` | `parity=0, pending=0, tx=2048` | `try_wait(0)`：等待中 | A 拷贝完成，硬件扣减 2,048 B；`tx` 仍非零，消费者继续等待 |
| `t=5` | 空闲 | `B complete_tx(2048)` | `parity=1, pending=1, tx=0` | `try_wait(0)`：返回 | B 拷贝完成，`pending` 与 `tx` 同时归零，屏障原子翻转至相位 1 并重置 `pending=1`，释放消费者 |
| `t=6` | 空闲 | 空闲 | `parity=1, pending=1, tx=0` | MMA 读取 A/B | 消费者安全读取 SMEM 中的 A 与 B Tile |

</div>

*沿时间线逐步追踪两次 2,048 字节的 TMA 拷贝完成过程：只有当待到达计数与 `tx-count` 同时归零时，屏障才会原子地推进到下一相位，从而允许消费者的等待返回。*

**MMA 到 Epilogue（MMA to the epilogue）。** `tcgen05.mma` 异步更新 TMEM 累加器。发射 MMA 的线程调用 `tcgen05.commit` 将其完成事件绑定到一个 `mbarrier` 上。Epilogue 等待该屏障完成，并在从 TMEM 读取结果前施加 tcgen05 所需的排序栅栏（ordering fence）。

## 使用屏障复用流水线阶段

一个屏障既可以表达“数据已经就绪”，也可以表达“缓冲区已不再使用”。因此，流水线化的 Kernel 通常会为每个 SMEM 阶段配备**一对屏障**：`full[stage]` 表示 TMA 已经填满该阶段，而 `empty[stage]` 表示消费者已经用完该缓冲区。当流水线进入稳态后，单个阶段按照如下循环运转：

![单个 SMEM 阶段的 full/empty 双屏障复用协议](/assets/images/mbarrier_stage_reuse_v2.svg)

`full` 将数据从生产者交接给消费者，而 `empty` 将缓冲区从消费者归还给生产者。每个屏障的期望到达数取决于有多少个线程需要上报完成。当流水线反复使用同一对屏障时，必须分别独立追踪 `full` 与 `empty` 的相位奇偶性。

在阅读流水线 Kernel 中的 `wait` 与 `arrive` 时，应先明确三个要素：**生产者是谁、消费者是谁、以及正在交接的数据或资源是什么**。这样一来，每一次等待和到达都能精准对应到一件具体事件：数据就绪、计算结果可读，或缓冲区可被安全复用。
