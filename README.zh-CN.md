# Lean MoE Routing · 混合专家路由

从 top-k 选路出发，追踪每个词元发往哪个专家、专家实际读到什么，以及返回值如何加权合并。

[English](README.md) · [专家执行记录](docs/workers.zh-CN.md) · [定理索引](docs/proofs.md) · [Hexagon 论文](https://hexagonmath.org/2612.12390v1) · [BibTeX](#引用) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory/blob/main/README.zh-CN.md)

> **专家把 −2 读成了 −1。三轮 Gloo 通信和四个词元的合并结果仍与正确执行完全一致。**

改动分发置换或专家槽位的填充布局后，可以用[检查器](scripts/workers.py)逐项比对
进程收到的特征和专家实际使用的特征。它沿着任务编号，跟踪两层线性变换、ReLU 和回传到源词元的结果。

## 定位读错的特征

在仓库根目录运行以下命令。用 Elan 安装 Lean 4.35.0，准备 Python 3.10 或更新版本。
离线复验已有 PyTorch 记录只需 Python 标准库和 Lean。

```sh
lake build
python3 -S scripts/workers.py examples/workers.json

# 反例，预期退出码 1
python3 -S scripts/workers.py examples/workers-bad.json
```

| 双进程实测 | 合并结果 `combined` | 退出码 | `error` |
|---|---|---:|---|
| [正常执行](examples/workers.json) | `[4,97,-1,180]` | 0 | `null` |
| [接收后改动特征](examples/workers-bad.json) | `[4,97,-1,180]` | 1 | `worker_input` |

第二份报告的 `detail` 将任务 5 定位到进程 1、本地专家 0 的槽位 1。
先检查接收缓冲区偏移 1 到该槽位的取数过程。第 0 个分量应为 −2，实测为 −1。
即使回传值没有变化，[Lean 证明](Moe/Workers.lean)也会核实这处差异。

[ReLU 为何掩盖错读](#专家读错输入为什么收发和最终结果都对) · [复验命令与证明](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-moe-routing)

## 证明边界

[路由检查器](docs/trace.md)还核验 Top-K 选择、专家容量、分发与加权合并。
当整数分数误差有界时，可计算最小安全统一容量，并在容量不足时给出溢出批次。

模型从整数分数和已解码的列表开始，容量不足则拒绝，不丢弃或改派任务。
最坏负载按每个分数可独立扰动计算，若误差之间存在相关性，实际所需容量可能更小。
基础格式和双文件 EP 格式接收稠密门控系数和专家响应。新记录从源特征和模型参数推导专家响应。
合并等价定理要求贡献固定并采用精确整数运算。
Softmax、浮点归约、JSON 解析、物理访存、运行时执行和记录来源仍需单独确认。

## 两个分差相同的词元，稳定性却不同

使用 Elan 安装 Lean 4.35.0。证明只依赖工具链自带的库。

```sh
lake build
.lake/build/bin/moe examples/tie.json
```

每个词元从两个专家中选一个。分数高的在前，平分时专家编号小的在前，
与 [ONNX TopK](https://onnx.ai/onnx/operators/onnx__TopK.html) 取最大值并按序输出的约定一致。

| 词元 | 分数 | 入选专家 | 能改变入选集合的最小整数扰动上限 |
|---:|---|---:|---:|
| 0 | [2, 0] | 0 | 2 |
| 1 | [0, 2] | 1 | 1 |

原始负载为 `[1,1]`，每个专家一个槽位刚好够用。允许每项分数独立变化 ±1 后，
分数可能变成 `[[3,-1],[1,1]]`。第二行打平，两个词元都选专家 0。
同一次检查中，`valid=true` 说明当前分发有效，`robustFits=false` 表示现有容量
无法覆盖全部允许的变化。最小统一容量 `robustCapacity` 是 2，见证记录在 `stress` 中。
[容量定理](Moe/RobustCapacity.lean) 允许所有词元和专家的分数同时变化。

## 计数相同，来源还对吗？

```sh
.lake/build/bin/moe examples/dispatch.json
.lake/build/bin/moe examples/reordered.json
.lake/build/bin/moe examples/duplicate.json  # 预期退出码 1
```

物理表的每行属于一个专家。槽位中记录 `[词元编号,入选名次]`，均从 0 开始。
前两份样本的物理顺序和填充位置不同，合并结果同为 `[15,49,22]`。
第三份样本中，专家 0 重复拿到来源 `[0,0]`，漏掉 `[2,0]`。
每个专家的任务数仍为 `[2,3,1]`，程序会拒绝专家 0 的第 2 号槽位。

也可以省略文件路径，从标准输入逐行读取 JSON。接受时退出码为 0，
当前容量不足或记录不匹配时为 1，输入格式、文件读写或用法错误时为 2。
批量输入返回最高退出码。详见[字段和限制](docs/trace.md)。

## 两个进程收发一致，仍可能派错任务

两个 CPU Gloo 进程按 [3,1] 和 [0,4] 分片发送八个任务编号，再反向返回专家输出。
第一条命令得到 `[-16,18,-11,-18]`。第二条命令使用的反例在收发两端同时交换
两个编号，[通信检查](https://github.com/shencebebetterme/lean-collectives)
仍通过，但任务顺序与路由约定不符，MoE 检查以 1 退出。

```sh
.lake/build/bin/moe --ep examples/ep.json examples/ep-transport.json
.lake/build/bin/moe --ep examples/ep.json examples/ep-transport-bad.json
.lake/build/bin/moe --emit-lean --ep examples/ep.json examples/ep-transport.json > /tmp/EP.lean
python3 scripts/verify_ep.py examples/ep.json examples/ep-transport.json /tmp/EP.lean --expect accept
```

另一组 [Gloo 记录](examples/ep-equal.json)中，所有专家都返回 2。
在进程 0 实际执行恢复之前交换两个逆置换位置，通信记录和最终输出仍完全相同。
检查器根据任务编号识别出这次错位。

```sh
.lake/build/bin/moe --ep examples/ep-equal-bad.json examples/ep-equal-transport.json  # 退出码 1，inverse
```

安装 [PyTorch CPU 依赖](requirements-torch.txt)后执行
`PYTHON=.venv/bin/python scripts/check.sh --gloo`，即可[复现差分测试](docs/parallel.md)。
双文件测试逐份重放 15 组正常批次和 1 组注入故障的证书。离线回归只需 `scripts/check.sh`。

[Lean 证明](Moe/Parallel.lean)把每个物理槽关联到全局专家及观测值，证明每项任务恰好传输一次、
逆置换覆盖每个物理位置，再从通信编号与返回缓冲区推导恢复值和稠密加权和。
小规模双文件记录的 L5 验证需运行上面的 `verify_ep.py`。它核对两份原始字节、指定判定和
独立解码的 Lean 字面量，仅重放本地重新生成的证明。追加一个换行也会导致证书错配。
`--expect accept` 复验接受，`--expect reject` 复验拒绝。复验成功退出码为 0，
证书或判定错配为 1，格式、读写、工具或重放错误为 2。详见[限制](docs/parallel.md#verify-a-paired-certificate)。

模型信任稠密参考表、采集过程与外部解析，假设机器整数运算不溢出。
样例在各进程复制输入，仅传输任务编号与标量输出。网络实现、浮点归约和生产运行时不在证明范围内。
如果仅交换两个完全相同的标量，所有记录中的编号和索引均不变，则无法观测这次交换。

## 专家读错输入，为什么收发和最终结果都对？

进程 0 将词元 2 发给全局专家 2。进程 1 上的[两层专家网络](docs/workers.zh-CN.md)
在第一个隐藏神经元计算 `x[0] − 3 × x[1] + x[2]`。两次执行仅第一个输入分量不同。

| 任务 5 | 专家读取的特征 | 神经元 0 激活前 | 隐藏向量 | 回传值 |
|---|---|---:|---|---:|
| 正常执行 | `[-2,3,1]` | −10 | `[0,6]` | −11 |
| 错读输入 | `[-1,3,1]` | −9 | `[0,6]` | −11 |

ReLU 将两个负数都截为零。逆置换恢复的八个标量全部相同，其中 −11 参与词元 2
的加权合并，结果为 `32 + 3 × (−11) = −1`。

执行 `lake build` 后，可用以下命令保存并复验证书，再对照一次确实改变回传值的故障。

```sh
out=$(mktemp -d)
python3 -S scripts/workers.py examples/workers.json --write "$out/Workers.lean"
python3 -S scripts/workers.py examples/workers.json --verify "$out/Workers.lean"
python3 -S scripts/workers.py examples/workers-output-bad.json  # 退出码 1，worker_output
```

[Lean 证明](Moe/Workers.lean)核对每个槽位的输入、本地参数分片、ReLU 向量及标量投影，
再从带编号的回包和实测逆置换推导出与单进程 Top-K 加权和相同的结果。
[第二种故障](examples/workers-output-bad.json)发生在计算输出时，
错误经反向通信传回源进程，词元 2 的加权和从 −1 变成 2。两份故障记录都通过了单独的通信检查。
`redistribute` 定理还覆盖将同一模型从两个进程重分到四个进程并逐一改变源词元归属的情况，
证明每个恢复标量与最终加权和在两种布局下均相同。

这条有界 L5 路径只需 Python 3.10 以上和 Lean。拒绝证书复验成功也返回 1，
证书错配、输入格式或内核重放错误返回 2。[采集与复验说明](docs/workers.zh-CN.md)
列出可信输入、[空收发记录](examples/workers-alt.json)以及在 2、3、4 个 CPU 进程上
重跑 15 组记录的命令。

## 用 Lean 内核复核自己的记录

```sh
.lake/build/bin/moe --emit-lean examples/onnx.json > /tmp/MoeReplay.lean
lake env lean -DwarningAsError=true /tmp/MoeReplay.lean
```

生成文件内含解码后的数据、当前和最坏负载、稳定性标志、容量定理和检查结论。
对通过的样例，还会证明任意固定的词元与专家整数贡献在重排后合并结果不变。
被拒绝的样例也能生成证明，结论为检查失败。复核时请同时查看结论和输入字面量。

## 本地验证

```sh
scripts/check.sh
```

默认检查使用 Lean 和 Python 3.10 以上版本，包含公理依赖审计、`leanchecker`
重放和[具体实例](tests/Examples.lean)。另用 Python 穷举 242,118 行扰动分数、
6,561 个完整批次，对照 200 个带权分发和重排记录。测试还会复核五份
示例证书，确认篡改分数后指定证明会失败。

### ONNX Runtime CPU 对照

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements-ort.txt
PYTHON=.venv/bin/python scripts/check.sh --ort
```

[可选脚本](scripts/ort.py)构建一个六维输入、线性路由、带偏置标量专家的合成 ONNX 图，
分别开启和关闭优化，运行 TopK、GatherElements、门控整数乘法和 ReduceSum。
NumPy 按专家分组、倒序、插入空槽，只计算入选的专家，再按来源合并。
本机固定版本的 40 组记录共 650 个词元、2,470 个任务，均与 Lean 检查结果一致。
[第一份记录](examples/onnx.json) 的合并结果为 `[38,88,76]`。无需下载模型和数据集。

## 引用

Ce Shen，[《Exact Robust Capacity for Top-k Expert Routing with lean-moe-routing》](https://hexagonmath.org/2612.12390v1)，Hexagon，2026 年。

[PDF](https://hexagonmath.org/pdf/2612.12390v1) · [下载 BibTeX](https://hexagonmath.org/api/bibtex/2612.12390v1)

```bibtex
@misc{hexagon:2612.12390v1,
  title={{Exact Robust Capacity for Top-k Expert Routing with lean-moe-routing}},
  author={{Ce Shen}},
  key={hexagon:2612.12390v1},
  howpublished={Hexagon preprint hexagon:2612.12390v1},
  year={2026},
  note={Contributor credit: Ce Shen. Text origin: Primarily AI-generated.
        All parts of this contribution have been checked and understood by a human.
        Declared AI tools: OpenAI generative AI tool (AI)},
  url={https://hexagonmath.org/2612.12390v1}
}
```
