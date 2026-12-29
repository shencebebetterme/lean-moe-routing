# 从 Gloo 数据包追溯到专家的实际输入

[English](workers.md) · [定理索引](proofs.md#7-worker-operands-and-two-layer-experts) · [双文件 EP 格式](parallel.md)

[专家计算记录](../examples/workers.json)包含真实使用的特征向量和两层线性投影参数。
每个进程起初只持有自己的源词元和本地专家分片。路由器为每对入选的词元和专家分配任务编号，
随后用三次 CPU Gloo 通信依次交换任务数、带特征的任务以及带编号的回包。

## 离线复验

需要 Lean 4.35.0 和 Python 3.10 以上版本的标准库。

```sh
lake build
out=$(mktemp -d)
python3 -S scripts/workers.py examples/workers.json --write "$out/Good.lean"
python3 -S scripts/workers.py examples/workers.json --verify "$out/Good.lean"
python3 -S scripts/workers.py examples/workers-alt.json
```

[检查器](../scripts/workers.py)先核对格式、预测判定，再用整数字段生成封闭的 Lean 项，
并运行 `lake env lean --trust=0`。复验完成后输出 JSON，含判定、实测输出、各维度、
原始输入和证明的 SHA-256 摘要。故障记录采用相同流程。

| 退出码 | 意义 |
|---:|---|
| 0 | 内核已证明记录通过检查并满足语义定理 |
| 1 | 内核已证明具体失败阶段及该记录应被拒绝 |
| 2 | 输入无效、超限、证书错配、读写或工具错误 |

`--write` 需要新的输出路径。`--verify` 先比较传入证书和本地再生成的全部字节，
仅在一致后才在私有临时目录内编译本地再生成的源码。换成另一份合法记录、
给输入追加一个换行或在证明中追加命令都会报 `certificate mismatch`。
移动文件但保持字节不变仍可复验。证书也可以证明拒绝，因此需要检查退出码。

## 被 ReLU 掩盖的输入错误

[正常记录](../examples/workers.json)中的词元 2 属于进程 0，入选专家为 1 和 2，
门控系数分别是 1 和 3。任务 5 交给全局专家 2，即进程 1 的本地第 0 行。
该进程将接收缓冲区偏移 1 的内容读入物理槽位 1，随后计算

```text
h = ReLU([[1, -3, 1], [0, 2, 1]] × x + [0, -1])
y = 4 × h[0] - 2 × h[1] + 1
```

| 实际运行 | 专家输入 x | h | 返回值 y | 词元 2 的输出 | 判定 |
|---|---|---|---:|---:|---|
| [正常](../examples/workers.json) | [−2, 3, 1] | [0, 6] | −11 | −1 | 通过 |
| [取数后改动输入](../examples/workers-bad.json) | [−1, 3, 1] | [0, 6] | −11 | −1 | worker_input |
| [写回前将结果加一](../examples/workers-output-bad.json) | [−2, 3, 1] | [0, 6] | −10 | 2 | worker_output |

只核对通信载荷和最终输出无法发现第一处错误。第二处错误经正确的通信传回源进程。
三次运行中专家 1 均返回 32，词元 2 的加权和都是按 32 + 3 × y 计算。
[另一组输入](../examples/workers-alt.json)更换了模型参数、输入和隐藏层宽度以及 k，
其中进程 1 不发送任何任务，进程 0 不接收任何任务。

## 输入格式

一个 UTF-8 JSON 对象，版本为 1。下标从零开始，数值为有符号 int64，
计数和下标非负。拒绝重复或额外字段、浮点数、布尔值和不规则数组。
下表是离线工具的规模限制，Lean 库中的定理对尺寸参数泛化。

| 字段 | 含义及边界 |
|---|---|
| `version`、`k`、`perRank`、`width` | 版本 1、每词元入选专家数、每进程专家数 M 为 1..4，含填充的行宽为 1..32 |
| `scores`、`gates` | 形状 T × E，词元数和专家数均至多 8。E = R × M，1 ≤ k ≤ E，T × k ≤ 24 |
| `sources`、`features` | T 个源进程编号和 T × D 个特征值，1 ≤ D ≤ 8 |
| `experts` | E 组参数，每组含 `up`（H × D）、`bias`（H）、`down`（H）、`shift`（单个整数）。1 ≤ H ≤ 8 |
| `transport` | [lean-collectives v1](https://github.com/shencebebetterme/lean-collectives#trace-v1)，参与组依次为 0..R−1，2 ≤ R ≤ 4 |
| `workers` | R × M 个物理行，每行含实际使用的 `layer` 和长度为行宽的 `slots` 数组。E × width ≤ 64 |
| `inverse`、`restored`、`weights` | 按任务编号展开，各 T × k 项。逆置换指向按源进程顺序拼接的带编号回包 |
| `combined` | T 个实测标量输出 |

输入文件至多 64 KiB，每个通信缓冲区至多 24 条记录。按分数降序、同分专家编号升序选择。
任务编号等于词元编号 × k + 入选名次。全局专家 e 对应进程 ⌊e/M⌋ 和本地行 e mod M。
按目标进程分组发送，每个目标内按任务编号升序排列。接收时按源进程顺序拼接。

每个进程记录三次 `int64` 的 `all_to_all`。`send` 和 `recv` 按标量个数计，包含编号字段。

1. 每对进程交换一个任务数。
2. 发送 `[任务编号, 本地行, 特征 0, …, 特征 D−1]`。
3. 按任务在接收缓冲区内的原始位置返回 `[任务编号, 标量输出]`。

有效槽位记录接收偏移 `offset`、任务编号 `job`、特征 `features`、
ReLU 后的 `hidden` 和投影值 `value`。空槽位为 null。
进程在含填充的特征张量上运行两层投影，仅写回有效槽位。
每行可重排并留空。[离线测试](../tests/workers.py)还在保留接收偏移的前提下移动空槽和反转任务顺序。

## 证明结论和可信边界

[单进程引理](../Moe/Worker.lean)从带偏移的接收记录、两层计算和反向写回导出有序回包。
[Trace.slot_provenance](../Moe/Workers.lean)从任一有效槽位追溯到入选的全局专家、
源词元、源端收发缓冲区、参数、实际输入、激活值、投影结果和恢复后的标量。

`WorkerReplay.checked` 证明类型化记录的判定。
`WorkerReplay.result` 使用 `Moe.Workers.Trace.sound`，证明最终输出与单进程 Top-K 加权和相等、
每个恢复标量正确、逆置换覆盖所有位置，且实测计算是全局参考计算的置换。
判定只用记录中的恢复值检查最终聚合。输入无需提供稠密专家响应表。
`WorkerReplay.provenance` 和 `WorkerReplay.reverseOrder` 分别给出逐槽位及逐源进程结论。
拒绝时生成 `failure` 和 `rejected`。若专家输入、激活或投影值出现数值差异，
JSON 的 `detail` 字段给出物理位置、任务编号、接收偏移以及预期值和观测值。
生成的 `discrepancy` 定理核验该坐标上的差异。

首个失败阶段可为 `shape`、`counts`、`dispatch`、`worker_model`、`worker_input`、
`worker_hidden`、`worker_output`、`worker_scatter`、`return_path`、`inverse`、
`gate` 或 `combine`。

假设源特征、打分、门控、进程分配和全局模型代表预期计算。还需信任采集、解码、文件绑定和本地工具。
SHA-256 绑定字节，无法认证来源。内核使用无界整数。对实际任务涉及的点积及加权和，
Python 适配器保守地要求各乘积的绝对值之和再加偏置绝对值不超出有符号 int64。
应用到机器仍需要运行时忠实执行。浮点数、路由器或 softmax 生成过程、丢弃任务、
复制专家、训练、被忽略的填充值、通信活性以及 PyTorch 本身的正确性均在证明范围外。

## 复采与独立差分对照

```sh
lake build
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements-torch.txt
out=$(mktemp -d)
GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    .venv/bin/python scripts/capture_workers.py --export "$out"
for f in examples/workers*.json; do cmp "$f" "$out/${f##*/}"; done
PYTHON=.venv/bin/python scripts/check.sh --gloo
```

[采集脚本](../scripts/capture_workers.py)使用 PyTorch 2.10.0+cpu、NumPy 2.4.3、
本地文件会合和回环 Gloo。默认重建四份双进程记录。完整套件增加 `--extended`，
共运行 10 组正常输入和 5 组注入故障。额外三种故障分别改变发送的特征值、
使用过期的本地偏置、交换两个写回位置。三进程和四进程案例各覆盖 24 个任务，
最大规模为 8 个专家和 8 × 8 输入投影。正常记录均与单独的稠密 PyTorch 计算一致，
15 次判定均经 Lean 内核重放。

直接给采集脚本传入 `--extended` 可以保留额外的 [redistributed.json](../examples/extended/redistributed.json)。
该运行把原始四个专家从两个进程重分到四个进程，每进程一个专家，
更换所有词元的来源进程并将行宽改成 6。脚本对本地刚生成的两份证明应用
`Moe.Workers.Trace.redistribute`，只要求 k、分数、门控、特征和全局专家参数一致，
由内核推导两次恢复值及最终输出完全相同。

在同级目录已构建 lean-collectives 的情况下，可独立核对输出故障的三轮通信。

```sh
out=$(mktemp -d)
python3 -c 'import json; print(json.dumps(json.load(open("examples/workers-output-bad.json"))["transport"]))' > "$out/wire.json"
../lean-collectives/.lake/build/bin/collectives "$out/wire.json"
```

该通信检查返回 `"valid":true`，同一记录的专家计算检查返回 1。
