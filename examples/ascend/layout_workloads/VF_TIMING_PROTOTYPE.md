# 真实 VF 的顺序与依赖时序原型

这是主机运行的实验工具，不调用 CANN、不执行 NPU kernel，也不改变编译器评分。
输入为完整直线型 `main_kernel_simt_vf_0` 反汇编和显式参数；时间线只在预测完成后比较。
目前用于本次 gemm_scale ownership/p8 对照，不是通用 ISA 模拟器。

## 输入与运行

使用设备实验提供的三个文件：

```text
DATA/ownership_32blk.asm
DATA/p8_32blk.asm
DATA/instructions.csv
```

先独立生成参数，默认只从 core 2 标定非访存指令的单条持续时间：

```bash
python examples/ascend/layout_workloads/estimate_vf_timing.py calibrate \
  --data-dir /实际路径/DATA --core 2 --output /tmp/vf-timing-parameters.json
```

再从 ISA 和该参数文件预测；`--trace` 可省略，此时完全不读取时间线：

```bash
python examples/ascend/layout_workloads/estimate_vf_timing.py predict \
  --data-dir /实际路径/DATA --parameters /tmp/vf-timing-parameters.json \
  --trace /实际路径/DATA/instructions.csv --output /tmp/vf-timing-prediction
```

输出：

- `predictions.json`：先于比较生成，含 ISA/参数 SHA256、全部假设和逐指令预测。
- `predicted_instructions.csv`：dispatch、entry 服务开始、完成、各就绪条件。
- `comparison.md/csv`：各 variant/core 的跨度、误差。
- `aligned_instructions.csv`：按 PC 对齐的相对启动时间及延迟，便于定位残差。
- `summary.json`：实际 ISA 计数和对照结果。

输入 CSV 字段为 variant、core_type、pc、name、start、end、dur。每组必须对应
一个完整 VF 实例；重复 PC、多次 launch/warp 混在同一组、缺失或指令不匹配均报错。
PC 从 ISA 读取并对齐，不使用摘要表的平均每轮周期来预测。

## 原型模型

按 ISA 顺序派遣，跟踪：

1. 寄存器 RAW/WAW 就绪，b64 load/store 正确覆盖两个寄存器。
2. 编码的 wait/ws/rs token；当前采用可配置的简化释放规则。
3. 前端静态 stall 间隔，以及 LDS、STS 各自的 2-cycle 派遣下限。
4. load/store 共享的单周期 entry 发布端；派遣后可排队，排队延迟进入完成时间。
5. LDS/STS 完成延迟为 27/20 + E - 1，其余指令来自参数文件。

本次每条 ownership 访存 E=1、p8 访存 E=16，是上游请求模型已有结果，不是从
LDS/STS 的实测持续时间倒推，也不是只由 opcode 能推出来的数值。
地址和 lane 分布变化后必须重新提供 E；本版不执行地址算术，也不处理内存别名依赖。

`stall_bias=0` 暂按编码值作为间隔，最小为 1；是否含当前发射周期仍需 ISA 资料确认。
WS 暂在完成时释放，RS 暂在派遣时捕获源值；额外释放延迟默认均为 0。
这些是显式假设，不是已经验证的 scoreboard 硬件规则。可修改参数做敏感性分析，
但不能据整段 kernel 时间反复调参后声称得到硬件常量。

尚未包含有限 outstanding、跨 warp/subcore 争用、DMA、同步和未解释气泡。
不支持分支、谓词、溢出访存和未知 opcode 时直接拒绝，不能静默按零成本处理。
这里只记录已知指令的寄存器依赖；捕获/释放源寄存器的完整时序仍未建模。

## 数据来源与首次结果

来源为用户提供的 [GitCode 数据仓库](https://gitcode.com/qq_50709267/tmp/)，
本次固定提交 `4764c12fd7daba4a4c893d394a101566403a559c`。
实验说明在小写 `readme.md`；仓库大写 README.md 描述的是其他实验。
原始 ELF 没有作为本次输入，因此 SHA256 只核对收到的 ISA/CSV/参数，不能重新证明
它们与原真机二进制逐字节相同。

单条非访存指令参数仅用 core 2 标定：FMUL=9、IADD=8、LEA=9、MOVI/LOP3/SHFI=7、
S2R=10、END=9 cycles。它们是这份实验的观测持续时间，不是公开指令性能表。
没有使用 core 3、访存实测延迟或总 kernel 时间标定这些值。

| 版本 | 原 UB 模型 | 本原型预测 | core 2 实测 | core 3 实测 |
| --- | --- | --- | --- | --- |
| ownership | 555 | 4873 | 5503 | 5744 |
| p8 | 2093 | 4347 | 5208 | 5421 |

边界统一为 first LDS.start 到 END.end。预测复现 ownership 较慢的方向，
但低估 11%～20%；core 3 只是同程序的保留对照，不能视为跨程序泛化验证。
首次原型没有据最终排序调节 token 延迟或拟合端到端系数。

另外，END.end 可能早于最后 STS.end。工具同时输出所有指令的 drain span，
不把 END 当作所有写入已完成的证明，也不将 VF span 换算成 32-block kernel 时间。

在输入记录中，p8 首个 LDS 延迟是 42，而后续是 57/53；按 E=16、参考基础延迟27，
首条恰好为 42。前一条 STS 服务 E=16 个 entry、后续 LDS 隔1/5周期派遣时，
共享发布端分别产生15/11周期排队，能解释57/53的局部数值对应。
这只是共享资源假说的证据，尚未证明真实硬件队列结构；原型也未精确复现这些派遣间隔。

下一步应独立确认 stall 计数及 scoreboard 释放规则，定位剩余长间隔，并补不同程序
的保留验证。当前结果不宜直接接入 IsBetterOwnership，更不应把整个更新循环强行串行化。

## 自动误差分解

已有预测和原时间线足够运行，不重跑设备、不改变预测参数：

```bash
python examples/ascend/layout_workloads/analyze_vf_residuals.py \
  --predictions /tmp/vf-timing-prediction/predictions.json \
  --trace /实际路径/DATA/instructions.csv --output /tmp/vf-residual-analysis
```

输出 `analysis.md/json`、`summaries.csv`、`load_intervals.csv`、`transitions.csv`、
`rmw_stages.csv` 和 `conditional_memory_replay.csv`。

从首个 LDS 到 END 的误差严格分解为：普通 LDS 间隔误差 + 长间隔误差 + 最后尾部误差。
长间隔按 observed gap > median + max(8, 6*MAD) 标记，阈值可调整；仅用于分类，不删除数据，
也不意味着已确定硬件阻塞原因。按 opcode 汇总的误差仅表示残差在哪条指令前变化，
不能当成某个执行单元的实际开销。

对本次输入得到：

| 版本/core | 总低估 | 普通间隔贡献 | 长间隔贡献 | 尾部 |
| --- | --- | --- | --- | --- |
| ownership/2 | 630 | 567 | 58 | 5 |
| ownership/3 | 871 | 570 | 296 | 5 |
| p8/2 | 861 | 283 | 575 | 3 |
| p8/3 | 1074 | 276 | 795 | 3 |

ownership 通常相邻 LDS 间隔为41/44，而原型恒为38；p8 通常72/73，而原型多数68。
ownership 的稳定间隔缺项更突出，p8 总误差则主要集中在少量长间隔。
长间隔贡献是该完整间隔的预测差值，不等于额外“气泡”的独立硬件成本。

观察到 load.end→首个 FMUL.start 通常有3 cycles；ownership 的 store.start→下一 LDS.start
交替为2/5 cycles，p8 大多为5。原型目前分别按0和2处理。这些差异值得进一步确认
scoreboard 释放、寄存器可见性和时间戳测点，但仅靠这些间隔不能唯一确定其硬件语义。

此外，将实测派遣时刻仅用于局部条件回放时，参考基础延迟 + entry排队可逐条匹配
768/768 条 LDS/STS 的持续时间。该回放**使用了实测到达时间，不是独立时序预测**，
支持优先排查派遣/等待，而非修改UB完成延迟；也不证明所有其他程序或硬件版本都符合此规则。

按 ISA 的上一 STS.rs 与下一 LDS.wait 位关联：ownership 两个 core 都是“不等待该RS位时
间隔2（63次），等待时5（64次）”；p8 等待时5（62次），首个不等待的间隔为1。
这把稳定间隔差异进一步定位到 token 调度相关路径，但不等于已证明读捕获需要5周期。

另外做了显式的敏感性对照：仅将参数文件中的 write_release_delay 设为3、
store_read_release 设为5，其余不变。这两个数来自 core2 局部观测，不是按总耗时拟合；
仍属于待验证假说，不改默认值或C++模型。可用单独参数文件运行同一个 predict 命令。

| 版本/core | 原型预测 | 3/5释放假说预测 | 观测 | 假说下普通间隔误差 | 长间隔误差 | 尾部误差 |
| --- | --- | --- | --- | --- | --- | --- |
| ownership/2 | 4873 | 5452 | 5503 | 0 | 52 | -1 |
| ownership/3 | 4873 | 5452 | 5744 | 0 | 293 | -1 |
| p8/2 | 4347 | 4542 | 5208 | 94 | 572 | 0 |
| p8/3 | 4347 | 4542 | 5421 | 90 | 789 | 0 |

ownership 的普通间隔误差归零，剩余差异集中到原始记录的长间隔；p8 仍有每轮约1～2周期
的正常调度差异及更大的长间隔。不能继续给所有指令统一加系数来覆盖这些少量事件。
这些结果支持继续验证 scoreboard/静态调度规则，不足以把3/5作为通用硬件参数。
