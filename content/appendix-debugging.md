进阶 GEMM 章节中的 Step 7–9 将 TMA 加载、`tcgen05` MMA 以及 TMEM/SMEM 写回进行了异步重叠。同样的调试方法也适用于 Flash Attention 中 $QK^T$ MMA、Softmax、$PV$ MMA 与修正（correction）阶段之间的交接：先明确各个角色及其各自拥有的存储空间，再对照该模型核查生成的 CUDA 代码。

切忌一上来就重写整个内核。首先验证运行环境并用最小的正确性测试复现故障，随后检查生成的 CUDA 代码。在排除环境与编译期问题之后，这类内核的运行时故障通常都可归结为某处交接（handoff）断裂：屏障未初始化、到达计数（arrival count）错误、集合操作（collective）被藏进了角色分支守卫（role guard）内部、屏障相位（phase）过期，或者在生产者尚未使写入结果可见之前就复用了存储槽位。

## 调试内核之前的准备

首先排除运行时上下文问题：

```bash
python -c "import tvm_tirx, tvm_tirx.tirx; print(tvm_tirx.__file__, tvm_tirx.__version__)"
python -c "import torch; print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())"
```

这些内核面向 Blackwell（`sm_100a`）架构。如果 Python 导入了过期的 TVM 代码检出版本，或者当前 GPU 并非 Blackwell 级别架构，请在修改内核前先修复环境问题。随后，在关注性能之前，先运行该内核最小规模的正确性校验（例如 `run_correctness()`）。

## 调试工作流

1. 使用仍能触发故障的最小形状复现问题。如果故障表现为非法内存访问（illegal memory access），请在下一次运行前重启 Python 进程。
2. 如果编译失败，请在阅读运行时同步代码之前，先检查已安装的 API、目标架构（target）、分块操作（tile operation）和缓冲区作用域（buffer scope）。
3. 保存 `inspect_source("cuda")` 的输出。在重新阅读 Python 代码之前，先在生成代码中搜索角色守卫、`mbarrier_init`、`tcgen05`、`cp.async.bulk.tensor` 以及 `__syncthreads()`。
4. 为失败的内核路径写出“角色 / 存储 / 交接 / 生命周期”表。
5. 将生成的 CUDA 代码与该表逐项核对：屏障初始化是否位于角色分支之前、TMA 生产者是否符合预期、MMA 发射者是否符合预期、写回线程组是否正确，以及是否存在被错误放进单个 warpgroup 分支内部的 CTA 级集合操作。
6. 将本次运行归类为死锁（deadlock）、崩溃（crash）、结果错误（wrong result）或结果正确但性能偏慢（correct-but-slow），然后查阅下文对应的排查章节。
7. 每次只修改一处交接逻辑：初始化计数、arrive/wait 相位、角色守卫、内存栅栏（fence）、TMA 存储排空（store drain）、TMEM 分配/释放，或分块调度器（tile-scheduler）推进。
8. 在测试性能之前，重新运行正确性验证。

## 梳理数据交接关系

对于任何异步内核，在修改代码之前先列出如下简明工作表：

| 项目 | 需要记录的内容 |
|---|---|
| 角色（Roles） | 发射每项异步操作的具体线程、warp、warpgroup 或 CTA。 |
| 存储（Storage） | 每个分块在每一步的实时存放位置：GMEM、SMEM、TMEM 或寄存器。 |
| 交接（Handoff） | 生产者、消费者、同步信号对象、到达计数、相位，以及确保数据可见性的栅栏或排空操作。 |
| 生命周期（Lifetime） | 每个存储槽位最早可以被安全复用、读回或释放的时间点。 |

然后对照该工作表检查生成的 CUDA 代码：

- 角色守卫与“角色”表一致。
- 屏障初始化出现在受守卫保护的角色分支之前。
- 集合操作没有被 lane、warp 或 warpgroup 守卫意外收窄。
- Arrive/wait 的相位与“交接”表一致。
- 仅在“生命周期”表判定安全的时间点，才等待 TMA 存储完成、释放 TMEM 以及复用 SMEM。

无论是 TMA → MMA → 写回的 GEMM 流水线，还是 Flash Attention 中 $QK^T$ MMA、Softmax、$PV$ MMA 与修正阶段之间的交接，都适用同一份工作表。

## 编译失败排查

在调试运行时同步问题之前，先解决编译期故障：

| 现象 | 可能原因 | 首选检查项 |
|---|---|---|
| 未知的 TIRx API 或属性错误（attribute error） | 已安装的 wheel 包与教程代码不匹配 | 打印 `tvm_tirx.__file__` 和 `tvm_tirx.__version__`；对照 TIRx 语言参考附录核对 API 名称。 |
| 不支持的分块操作（tile operation） | 所选目标架构或原语不支持该路径 | 检查 `Tx.apply` 操作与目标架构能力；本教程中的 `tcgen05` 路径需要 Blackwell 架构。 |
| 缓冲区作用域不匹配（buffer scope mismatch） | 缓冲区正通过错误的硬件路径被访问 | 检查工作表的“存储”行：TMEM 必须通过 `tcgen05` 访问，TMA 操作数必须使用兼容的 GMEM/SMEM 布局。 |
| 编译成功，但生成的 CUDA 缺少预期路径 | 调度/降级（dispatch/lowering）未按预期执行 | 在修改算法之前，先检查生成的 CUDA 代码中是否存在 `tcgen05` 和 `cp.async.bulk.tensor`。 |

## 检查生成的 CUDA 代码

对于任意编译后的内核，将其 CUDA 源码保存下来，以便进行搜索和 diff 对比：

```python
from pathlib import Path

cuda_source = ex.mod.imports[0].inspect_source("cuda")
Path("artifacts").mkdir(exist_ok=True)
Path("artifacts/my_kernel.cu").write_text(cuda_source, encoding="utf-8")
print(cuda_source)
```

生成的代码将 TIRx 构造映射到 CUDA 的对应关系如下：

| TIRx | 生成的 CUDA |
|------|---------------|
| `wg_id == 0` | `(warp_id_in_cta >> 2) == 0` |
| `wg_id == 1` | `(warp_id_in_cta >> 2) == 1` |
| `warp_id == 0` | `(warp_id_in_cta & 3) == 0` |
| `warp_id == 3` | `(warp_id_in_cta & 3) == 3` |
| `lane_id == 0` | `(((int)threadIdx.x) % 32) == 0` |
| `.init()` 内部守卫 | `((int)threadIdx.x) < 1`（仅 CTA 线程 0） |
| `elect_sync()` | `tvm_builtin_elect_one_sync_op()` |

在通读完整内核代码之前，先扫描以下关键字：

| 生成的 CUDA | 检查要点 |
|---|---|
| `if (threadIdx.x < 1)` | 单 CTA 线程守卫，通常用于屏障初始化 |
| `mbarrier_init` | 确认屏障初始化存在，且位于角色分支之前 |
| `tcgen05` | 确认已生成 Tensor Core 执行路径 |
| `cp.async.bulk.tensor` | 确认拷贝操作已降级为 TMA |
| `__syncthreads();` | 由 `T.cuda.cta_sync()` 生成的 CTA 级屏障；绝不能位于 `wg_id` 分支内部 |

## Step 7 参考骨架

正确编译后的 Step 7 内核具有如下顶层结构。为便于阅读，下文守卫条件采用角色名书写；在生成的 CUDA 代码中，请对照上表搜索对应的表达式。

```text
// (1) Barrier inits: top level, CTA thread 0 only
if (threadIdx.x < 1) {
  mbarrier_init(tma2mma[0..1], 1);
  mbarrier_init(mma2tma[0..1], 1);
  mbarrier_init(mma2ld, 1);
  mbarrier_init(ld2mma, 128);   // arrived by all 128 WG0 threads
}

// (2) TMEM alloc: WG0 warp 0, all lanes of the issuing warp
if (wg_id == 0 && warp_id == 0) tcgen05_alloc(..., 512);

// (3) Fences + __syncthreads, then phase init: producer=1, consumer=0

// (4) Warp-specialized loop
if (wg_id == 1 && warp_id == 3 && elect_sync) { /* TMA  */ while(valid){ ... next_tile(); } }
if (wg_id == 1 && warp_id == 0 && elect_sync) { /* MMA  */ while(valid){ ... next_tile(); } }
if (wg_id == 0)                                { /* WB   */ while(valid){ ... next_tile(); } }

// (5) Cleanup: issuing warp, no lane guard
__syncthreads();
if (warp_id == 0) { tcgen05_relinquish_alloc_permit(); tcgen05_dealloc(..., 512); }
```

在修改算法之前，请先核查以下要点：

- 屏障初始化位于顶层作用域，而不在某个 `wg_id` 守卫内部。
- `tcgen05_alloc` 和 `tcgen05_dealloc` 带有 warp 守卫，但没有 lane 守卫；发射该指令的 warp 内所有 lane 都必须参与。
- TMA 循环与 MMA 循环均迭代 `K_TILES` 次。
- 相位初始值为：生产者（producer）=`1`，消费者（consumer）=`0`。

## 故障现象速查表

从故障现象入手，但仅将其视为排查线索，而非最终定论：

| 现象线索 | 可能原因 | 首选检查项 |
|---|---|---|
| 内核卡死（hang），随后运行时报告 unspecified launch failure | 死锁 | 屏障初始化位置、到达计数、`cta_sync()` 位置以及 `next_tile()` 的线程参与情况 |
| 非法内存访问、XID 错误，或后续无关的 CUDA 调用也一并失败 | 崩溃 / 上下文污染 | 重启 Python，然后检查指针范围、存储生命周期和集合操作的参与线程 |
| 错误行以 128 行或分块大小的条纹（stripe）形式出现 | 同步竞态或分块索引不匹配 | 生产者/消费者相位、调度器推进以及每个行条纹归属的 warpgroup |
| 出现 `NaN` 或明显异常的数值 | 描述符（descriptor）、操作数配置或累加器未初始化 | SMEM/TMEM 描述符配置、swizzle/布局以及累加器初始化 |
| 数值有限，但呈现出规律性错误模式 | 读取了陈旧或仅部分可见的数据 | 缺失栅栏、缺失 TMA 存储排空，或在生命周期表允许之前复用了存储 |
| 输出结果正确，但未获得预期加速 | 调度降级或资源瓶颈 | 生成的 CUDA 路径、流水线深度、占用率（occupancy）和寄存器溢出（register spill） |

## 何时需要重启 Python 进程

CUDA 错误并不总是能自行清理干净。在发生非法内存访问、XID 或“CUDA context poisoned（CUDA 上下文已污染）”错误之后，后续完全无关的调用（例如 `torch.randn`）也可能持续失败。在测试下一个修复方案之前，请务必重启 Python 进程，否则你调试的可能仍然是上一次崩溃遗留的故障，而非当前代码。

## 死锁排查

按以下顺序逐项检查：

- **到达计数与初始化计数不匹配。** 常见情形：调用了 `MBarrier.init(128)`，但 `arrive` 被包在了 `if warp_id == 0: if lane_id == 0:` 守卫内部，导致只有 1 个线程到达，`wait` 永远无法返回。

  | 屏障类型 | `init(count)` | 完成回报方式 | 到达次数（Arrivals） |
  |---|---|---|---|
  | `TMABar`（tma->mma） | 1 | 被选中的生产者线程调用 `arrive(stage, bytes)`；TMA 引擎随后完成对应字节数的传输 | 1 |
  | `TCGen05Bar`（mma->tma, mma->ld） | 1 | 被选中的 MMA 线程调用 `tcgen05.commit`；MMA 完成时由硬件回报到达 | 1 |
  | `MBarrier`（ld->mma） | 128 | WG0 全部线程各自调用 `arrive` | 128 |

- **屏障初始化嵌套在 `wg_id` 守卫内部。** `.init()` 会降级为 `if threadIdx.x < 1:`，即仅由 CTA 线程 0 执行。CTA 线程 0 位于 WG0 中，因此 `if wg_id == 1:` 会导致没有任何线程执行该初始化。所有初始化都必须位于顶层；在 `inspect_source()` 输出中运行 `grep mbarrier_init` 进行验证。

- **`cta_sync()` 位于单个 warpgroup 分支内部。** `cta_sync` 对应 `__syncthreads()`，要求整个 CTA 的全部线程共同到达。如果写在 `if wg_id == 0:` 内部，WG1 永远不会到达该点。单个 warpgroup 内部的同步应使用 `T.cuda.warpgroup_sync(10)`。

- **消费者 warpgroup 中的部分线程跳过了 `tile_scheduler.next_tile()`。** 调度器维护的是每线程（per-thread）状态；跳过该调用的线程可能会陷入无限循环。

- **TMA 与 MMA 对 K 维分块数（K-tile count）不一致。** 如果 MMA 执行了 `K_TILES - 1` 次而不是 `K_TILES` 次，屏障相位就会发生漂移，并在第二个外层分块（outer tile）处死锁。

- **`PipelineState` 初始相位错误。** 生产者以 `phase=1` 启动，从而第一次 `wait` 直接通过；消费者以 `phase=0` 启动，从而第一次 `wait` 阻塞等待。如果两者从相同相位启动，第一次交接就可能立刻死锁。

## 崩溃与上下文污染

常见原因包括：

- **在 `pool.commit()` 之后调用 `pool.alloc`。** 屏障封装对象会在内部调用 `alloc`。正确顺序应为：`tmem_addr -> barrier wrappers -> move_base_to(1024) -> Asmem / Bsmem / Dsmem -> commit()`。
- **给 `tcgen05.alloc` 或 `tcgen05.dealloc` 加了 lane 守卫。** 发射该指令的 warp 必须由全部 lane 共同参与。加上 `if lane_id == 0:` 会导致只有单个线程执行，属于未定义行为。
- **在 `tcgen05.dealloc` 之前缺失 `cta_sync()`。** 写回线程仍在读取数据时，TMEM 就已经被释放。
- **GMEM 或 SMEM 越界访问。** 将规模缩小至单个分块，检查调度器的 `m_idx` / `n_idx`，并确认当前张量形状是内核分块（tile）或 cluster 分块的整数倍。

## 计算结果错误

在凭猜测修改代码之前，先根据错误输出的特征模式进行分类。整条行条纹（row stripes）出错通常指向生产者/消费者相位、分块索引或角色归属不匹配；`NaN` 输出通常指向描述符配置、操作数配置或累加器未初始化；数值有限但呈规律性错误，通常意味着消费者读取到了旧分块、部分写入的分块，或存储操作尚未排空（drain）的数据。

- **`tcgen05.commit` 位于 `elect_sync` 之外。** 全部 32 个线程都会创建 commit group；其余 31 个空 commit group 会立即向 mbarrier 发出完成信号，导致 TMA 在 MMA 读取之前就覆写了 SMEM。
- **在 TMA 存储之前缺失 `fence.proxy_async("shared::cta")`。** TMA 引擎可能看不到普通线程对 SMEM 的写入。
- **在 TMA 存储之后缺失 `T.ptx.cp.async_.bulk.commit_group()` 以及 `T.ptx.cp.async_.bulk.wait_group.read(0)`。** 下一个分块可能在 TMA 引擎读完之前就复用了 Dsmem。
- **持久化内核（persistent kernel）在 `1024x1024` 等小尺寸下间歇性失败。** 较大尺寸下较长的 K 维循环可能会掩盖这一竞态。请重新检查分块之间的相位重置以及 TMA 存储的 commit/wait 配对。
- **在 MMA 完成与 TMEM 加载之间缺失 `fence.after_thread_sync()`。** 等待 `mma2ld` 完成确实确认了 MMA 已经执行完毕，但写回线程在发射 `tcgen05.ld` 之前，仍然需要调用 `T.ptx.tcgen05.fence__after_thread_sync()`。该栅栏用于将新线程的 TMEM 加载排序在跨线程完成通知之后。Step 7–9 将该栅栏紧接在 `mma2ld.wait` 之后。这是一条 `tcgen05` 专属的排序规则；它既不会等待 TMA 加载完成，也不会让普通线程的写入对 TMA 引擎可见——那些交接需要使用各自的 mbarrier 与 proxy-fence 协议。

## 结果正确但性能不达预期

如果输出结果正确但性能远低于预期，请沿用同样的检查流程：

| 现象线索 | 可能原因 | 首选检查项 |
|---|---|---|
| 生成的 CUDA 中没有 `cp.async.bulk.tensor` | 拷贝操作未降级为 TMA | 检查 TMA 的 `Tx.apply` 操作、目标架构能力以及操作数布局 |
| 生成的 CUDA 中没有 `tcgen05` 路径 | MMA 未降级为 Blackwell Tensor Core 指令 | 检查 `tcgen05` 的 `Tx.apply` 操作、目标架构能力以及操作数布局 |
| TMA 与 MMA 未实现重叠执行 | 流水线过浅，或相位配置将生产者/消费者串行化了 | 检查生成的 CUDA 中 wait / arrive / advance 的先后顺序 |
| 小尺寸下正确性良好，但大尺寸下速度很差 | 寄存器溢出、占用率不足或暂存缓冲区（staging-buffer）压力过大 | 检查编译器资源报告；减小分块尺寸、分块写回（chunk writeback）或降低流水线深度 |

## 提交高质量的 Issue

如果故障在完成上述全部排查后依然存在，请在向 [Apache TVM GitHub 仓库](https://github.com/apache/tvm/issues) 提交 Issue 之前先精简复现用例。请附上以下信息：

- `tvm_tirx.__file__` / `tvm_tirx.__version__` 的输出以及 GPU 计算能力（capability）；
- 能够稳定复现故障的最小张量形状；
- 故障分类：编译期失败、死锁、崩溃、结果错误，还是结果正确但性能偏慢；
- 最小可复现内核或 Notebook 单元格，连同其正确性检查代码；
- 保存的 `inspect_source("cuda")` 完整输出，或能够展示可疑守卫、屏障或调度路径的最小代码片段。
