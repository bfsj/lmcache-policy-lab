# 主机缓存限写与长输入调度

Qwen3-4B，BF16，单张 RTX 4090。两组实验都通过 vLLM 0.32.0 与 LMCache 0.5.9 MP 提供流式服务。每次最多提交两条请求，这一批全部结束后再提交下一批。每条固定输出 16 个 token，后续请求沿用语料中的历史。

在仓库根目录用 Python 3.11 或更高版本运行，不需要权重、网络或第三方包。

```bash
python -B experiments/test_policy.py
python -B experiments/verify.py
```

[CPU 测试](test_policy.py)检查配额取整、会话分组、阈值触发与异常后的配置恢复。测试中仅替换 vLLM 的调用入口，不执行模型前向。

[复算脚本](verify.py) 从 1,216 次调用的相对时间戳重算每轮延迟、吞吐与输出分歧，核对同一输入的配对关系、两批会话的隔离和留出集的 12,590 次调度记录。每个实验包含两组输入，A 组每轮 36 条，B 组每轮 40 条。两种设置交替运行，各重复四轮，故每种设置共 304 次调用。

## 1. 固定调度器下的写入配额对照

主机缓存使用 LRU。把一条很长的会话全部写回，容易挤掉其他会话下次还要读取的开头。反过来，如果完整会话原本就能留在缓存里，限制写入会让下一轮多算一段。

[配额计算](bench/session_budget.py) 预留四分之一余量，再将 10 GiB 的容量分给 8 个会话槽。每块 512 token，36 层、8 个 KV 头、每头 128 维，K 和 V 各占两个字节乘以元素数，合计 72 MiB。每条请求的上限为 `floor(10240 × 0.75 / 8 / 72) × 512 = 6656` token。通过 LMCache 已有的 `lmcache.max_offload_tokens` 参数限制写入，完整输入照常提交。

[主实验](bench/session_bench.py) 两边都开启 GPU 前缀缓存、分块预填充和 LMCache。对照组保留默认写入。每步总预算固定 1,024 token，使用原生 vLLM 调度。

| 开发集 | 首 token 延迟 P95 | 平均出字间隔 P95 | 整窗输出吞吐 | 最长停顿 P95 |
|---|---:|---:|---:|---:|
| A | −17.36% | +22.56% | +15.76% | +18.34% |
| B | −19.22% | +12.12% | +15.21% | +12.43% |

各列为同轮限写相对默认写入的变化率，再取四轮中位数。[逐轮记录](evidence/write/rounds.csv)中，A 的主机逻辑写入量从 68.70 降至 13.57 GiB，B 从 80.54 降至 13.57 GiB。写入量由 `stored / 512 × 72 / 1024` 换算，未测 PCIe 流量。输入来源计数中，两组需要本地计算的 token 都少了约 21%。但已开始输出的请求有时要等更久。

## 2. 固定写入配额下的长输入分块对照

[留出集驱动](bench/holdout_bench.py) 换用同一公开语料中 32 个未参与选阈值的会话。[分块策略](bench/late_scheduler.py) 在 vLLM 调度前读取当前序列状态。两边均执行上面的写入额度，单步总预算仍为 1,024，基线的单条预填充上限为 512。当已有请求进入解码，且仍在预填充的输入中至少一条已处理到 16,384 个位置时，候选策略临时把当步的单条上限降到 384。两边都保留 vLLM 对单条请求的例外处理。

| 留出集 | 最长停顿 P95，ms | 固定 512 每轮超限调用 | 条件 384 每轮超限调用 | 平均出字间隔 P95 变化 | 整窗吞吐变化 |
|---|---:|---|---|---:|---:|
| A | 95.71 → 86.87 | 1、0、0、1 | 0、0、0、0 | −9.44% | +0.24% |
| B | 112.91 → 91.39 | 5、5、6、5 | 0、0、0、0 | −4.92% | +0.44% |

[逐轮记录](evidence/decode/rounds.csv)中，两种设置分别有 **23/304 和 0/304** 次调用出现过大于 100 ms 的相邻输出间隔。A 有两轮基线本就零超限，未达到预设的两组每轮超限数都下降的要求。八对比较的最长停顿 P95 均缩短，吞吐变化每轮不到 0.6%。两项研究使用不同输入和基线，不能叠加两张表的收益。

[逐步记录](evidence/decode/steps.csv)保留每步运行中的解码数、预填充的最大已处理位置（没有时为 −1）、实际阈值、最大的非解码分配和总调度量。候选策略共触发 414 次，触发步中最大单条分配为 384。复算只重放决策函数，不模拟模型执行。客户端输出停顿还包含交付路径的波动。

## 数据与口径

- [开发集逐请求记录](evidence/write/requests.csv)和[留出集逐请求记录](evidence/decode/requests.csv)保留公开会话序号、轮次、输入长度和摘要、写入额度、窗口内相对起点、请求耗时、非空 SSE 事件到达毫秒数和对应 token 数。未附原始语料、输出 token 或设备进程日志。
- 开发集的标签后缀为 `default` 和 `quota`。留出集均为 `quota`，编号 1–4 对应固定上限，5–8 对应同轮条件上限。窗口顺序见 `order`。两个实验各自的 A、B 标签只在本实验内配对。
- TTFT 从客户端发出请求到首个非空事件。TPOT 为首末事件时间差除以 15。每条调用先取最大相邻事件间隔，再对调用取最近秩 P95。合并发送的多个 token 不插值。吞吐按全部输出 token 数除以首个请求开始至末个请求完成的秒数，包含等待首 token 的时间。
- `output_classes` 对同一输入的每个输出位置分别按首次出现顺序赋予 A、B 等类别。只在相同输入、相同位置比较字符。主实验完整输出相同 **294/304**，留出集 **279/304**。两组首 token 都相同，严格逐 token 等价未通过。留出集同一设置四轮两两比较，固定与条件上限分别有 426/456 和 413/456 次完全一致。尚未定位分叉原因。
- 上述结果适用于固定历史、短输出和双并发闭环回放。GPU 入场要求连续空闲 120 秒，计分段未观测到本卡存在外部计算进程。主机仍有其他任务，不能排除 CPU、PCIe 竞争和采样间短时干扰。

## GPU 采集流程

仅复核历史结果时运行本文第一条命令即可。以下采集需要 Linux、支持 BF16 的 NVIDIA GPU、已安装的 [Python 依赖](bench/requirements.txt)及与本机 CUDA、PyTorch 匹配的 LMCache 原生扩展。原环境为 Python 3.11、PyTorch 2.13.0、tokenizers 0.23.3。权重需自行准备，文件摘要见 [model.sha256](bench/model.sha256)。[语料转换](bench/session_trace.py)会读取 [Inferact Codex SWE-bench Pro](https://huggingface.co/datasets/Inferact/codex_swebenchpro_traces/tree/0d52ae8c75738117be9e58c7071bd9a5b43ff78f) 的固定版本并校验摘要。脚本只将对话作为文本处理。

从仓库根目录开始。将 `MODEL` 设为 Qwen3-4B 本地绝对路径，`GPU` 设为可使用的物理设备编号。每次使用新的空目录，缓存预热和清理均在计时区间外。

```bash
cd experiments/bench
: "${MODEL:?set MODEL}" "${GPU:?set GPU}"
manifest="$PWD/model.sha256"
(cd "$MODEL" && sha256sum -c "$manifest")
python -B session_trace.py --tokenizer "$MODEL/tokenizer.json" \
  --dest data/agent-prefix --manifest data/agent-prefix/corpus.json.gz
out="$(mktemp -d)"
echo "$out"
python -B gpu_guard.py --gpu "$GPU" --host --idle 120 --wait 900 --log "$out/write.jsonl" \
  -- python -B session_bench.py "$MODEL" "$out/write" data/agent-prefix --ready-timeout 900 --budget 1024
python -B gpu_guard.py --gpu "$GPU" --host --idle 120 --wait 900 --log "$out/decode.jsonl" \
  -- python -B holdout_bench.py "$MODEL" "$out/decode" data/agent-prefix --ready-timeout 900 --budget 1024
```

[分组代码](bench/session_replay.py)按会话哈希排序，开发集从 128、144 开始各取 16 个，留出集从 208、240 开始各取 16 个。每个窗口清空两级缓存并换盐。vLLM 通过私有 Unix socket 接受请求，LMCache MP 只监听本机。采集目录内的 `batches.jsonl` 和 `windows.jsonl` 记录新请求和窗口，新调度实验另有 `steps.jsonl`。不要直接发布采集目录。仓库中的 CSV 仅保留脱敏字段，复算脚本固定读取这批归档。
