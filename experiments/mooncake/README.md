# Mooncake 轨迹上的 KV 写入准入、热点补写与回读合并

单卡 Qwen3-4B 的前缀缓存命中时，请求直接复用显存中的 KV。GPU 前缀缓存清空后，已补写到主机的热点前缀可由首个请求回读，后续请求再复用恢复的 GPU 缓存。

实验使用 Mooncake 公开轨迹，分别验证按访问频率准入、热点前缀补写与并发回读合并。四批真实服务测试合计 5,664 条调用记录，包含四轮重复、多个策略及重复出现的输入。各批在独立窗口测量，数据不能相加当成一次提速。

[主机写入策略](bench/joint_policy.py) · [有界计数与回读所有者](bench/retention_policy.py) · [连接器](bench/retention_connector.py) · [逐轮计数](evidence/windows.csv) · [逐请求时刻](evidence/requests.csv)

## 完整读写对照

在同一调度器管理的 ToolAgent 工作负载中，先发两批请求，等待全部完成，**仅清空 GPU 前缀缓存**，保留主机层和策略状态，再发第三批。未预先灌入热点。两窗各四轮，单个策略共 464 次请求，其中重置后 140 次。

| 策略 | 主机写入块 | 主机回读块 | 回读操作 | 本地计算 token | 合计输出 token/s | 与默认完整输出相同 |
|---|---:|---:|---:|---:|---:|---:|
| 默认 default | 1,853 | 395 | 66 | 1,036,016 | 52.16 | 基线 |
| 热点准入并补写 promote | 144 | 450 | 72 | 1,036,016 | 52.65 | 420/464 |
| 另合并至少差 2,048 token 的回读 merge2k | 144 | 196 | 76 | 1,033,456 | 52.51 | 427/464 |
| 另合并所有长度的回读 merge | 144 | 144 | 24 | 1,036,016 | 52.69 | 416/464 |

补写已经减少了写入，但回读增加。再合并相同前缀的回读，可使每个窗口每轮只回读 18 块。相对默认读写，**合计 2,248 → 288 块，减少 87.19%**。每块 512 token，BF16 下按 36 层、8 个 KV 头、每头 128 维和 K、V 两份折合 72 MiB。按此推算减少 137.81 GiB 逻辑 KV，有重复也计数。没有测 PCIe 总线字节。

| 合并回读减默认 | 含正常期与重置后两段的逐轮吞吐变化 | 配对中位数 | 重置后首 token 延迟 P95 配对差 |
|---|---|---:|---:|
| A | −0.04%、+1.26%、+2.27%、+7.22% | +1.77% | −56.17 ms |
| B | −2.21%、−0.62%、+0.47%、+1.85% | −0.07% | +46.70 ms |

两种策略的本地计算总量相同。数据搬运明显减少，吞吐与首 token 延迟的收益方向随窗口变化。**严格输出等价未通过**，现有数据不能逐例确定原因。

## 单项策略对照

### 1. 访问频率准入对主机写入量的影响

在独立的 `admission` 实验中，用 [4 行计数草图](bench/joint_policy.py)记录完整前缀。键含此前所有块，当前请求计入频率，只允许连续达到两次访问的前缀写入。比较 `write` 和 `default`，两者都按原逻辑查询主机。另两臂 `query` 和 `joint` 分别检查只用 Bloom 过滤查询和同时启用两种规则。

| 窗口 | 每轮请求数 | 四轮默认写入 → 频率准入（块） | 输出吞吐配对变化 |
|---|---:|---:|---:|
| Conversation | 27 | 792 → 4 | +0.09% |
| ToolAgent | 60 | 1,504 → 38 | +0.81% |

写入合计 **2,296 → 42 块，减少 98.17%**，完整输出相同 298/348。两个窗口冷启动，默认也只读回 10 块。没有充分检验少写对长期回访的影响。这里仅比较写入量，和上面的读写总量是两次不同测试。

### 2. GPU 命中时的热点前缀补写

在 `promotion` 实验，两种策略都采用最近 4,096 个前缀键的 LRU 计数，含本次至少三次访问才允许写入。两边都用 Bloom 记录提交过的 STORE。Bloom 阳性只允许发起查询，最终命中由 LMCache 核实。该方案限定单写者、空命名空间和完整块。

`window` 对照仅在重算后写入。热点多次直接命中 GPU 时，哪怕热度达标也可能没有进入主机。`promote` 在下列条件成立时把待写起点退回至首个未提交块：GPU 已覆盖、准入达标、Bloom 否定、没有在途查询。由引擎按原路径提交实际 STORE。

两组最终各写了 144 块，重置前的写入分别为 10 和 144 块。与 `window` 相比，`promote` 的效果如下。

| 窗口 | 重置后 TTFT P95 差 | 重置后输出吞吐变化 | 两段合计输出吞吐变化 |
|---|---:|---:|---:|
| A | −493.51 ms | +11.91% | +2.28% |
| B | −335.19 ms | +9.37% | +3.24% |

完整输出相同 418/464。此处的改善来自与**同样限制写入、但不补写**的策略比较。若改与这批实验的默认组比较，两段合计吞吐变化为 −1.54% 和 −0.90%。

### 3. 同前缀并发回读合并

在 `read` 实验，先从前两批生成 3 个固定种子（512、2,560、6,144 token），主机已有 18 块。清空 GPU 前缀后，只测第三批并禁止新写入。比较 `base` 与 `all`，[回读连接器](bench/retention_flight.py)让同一前缀的其他读者先让出调度机会，再由 vLLM 重新检查本地命中。500 ms 仅是再次调度时的回退条件，无法保证等待最多 500 ms。

主机回读合计 515 → 144 块，两边都在本地计算 285,556 token。A、B 两窗吞吐分别提高 3.48% 和 2.77%，但 TPOT P95 分别增加 7.85 ms 和 9.52 ms。完整输出相同 128/140。合并减少了重复传输，同时可能改变排队与服务顺序。

## 复算

从仓库根目录运行。Python 3.11 及以上，仅需标准库。

```bash
python -B experiments/mooncake/test_policy.py
python -B experiments/mooncake/verify.py
```

[测试](test_policy.py)覆盖前缀链、计数淘汰、同一请求重试去重、等待和释放、补写起点及轮换次序。连接器测试用最小替身检查调度逻辑，不执行 GPU 读写。

[复算入口](verify.py)按 192 个计时阶段校验输入、来源计数、每次主机操作和逐请求结果。CSV 采用以下口径。

- `windows.csv` 里的 `stored` 和 `retrieved` 为 MP 服务日志每次实际写入、回读的 token 数组。每项除以 512 得到块数。与 vLLM 的有效命中数分开，后者可能少于传入的完整块。
- `requests.csv` 的起止时间相对该阶段第一条请求发出时刻，单位毫秒。TTFT 从客户端实际发出到首个含输出的 SSE。TPOT 用最后与首次输出的时间差除以输出长度减一。P95 取最近秩。没有为合并事件插值。
- 吞吐为输出 token 数除以阶段内从首发到末次完成的墙钟秒数。两段合计时累加时间和输出，排除人为重置及空档。百分比按同轮相除后减一，再取四轮中位数。总吞吐则按所有轮次加总计算。
- `output_group` 对同一实验同一请求的完整生成序列作等价编号，编号相同表示所有 token 一致。公开表可核对分歧数，不含原始文本、生成 token、logits 或主机标识。不同研究的编号不能相互比较。

## 输入、运行与边界

采用 [Mooncake FAST25-release](https://github.com/kvcache-ai/Mooncake/tree/8cdb4290380e2854cbb73b49fa0fccfcde93d497/FAST25-release) 的匿名块身份及长度。[数据摘要](../../traces.json)固定两份文件的 SHA-256 与条数。[输入映射](bench/tools.py)用块身份生成确定性 token。所有输入保持对应长度，输出限制为轨迹长度与 16 的较小值，贪心解码。不能用匿名重建内容评价回答质量。

- `admission` 选取按时间稳定排序后适配上下文和并发容量的完整时间组。Conversation 取索引 4665–4691，ToolAgent 取 10382–10441，均从零开始、含端点。原先另一次运行遇到外部进程及连接中断，整次排除。表中只纳入完整重跑。
- 其余三组使用同一套 ToolAgent 输入。A（half）、B（late）从 50% 和 75% 分位所在时间戳各取三批，保留输入不超过 15,000、输出至少 2 的请求。前两批合计 49 / 32 条，第三批 12 / 23 条。重置是受控操作，未模拟完整故障和恢复时间。每种策略冷启动，四轮轮换顺序，样本量不支持线上 P95 外推。
- 每批单张 RTX 4090，Qwen3-4B BF16、vLLM 0.32.0、LMCache 0.5.9 MP，开启 GPU 前缀缓存及分块预填充。eager、每步预算 1,024、上下文 24,576、最多 4 个在途序列、主机 LRU 配置 10 GB。设备预检连续空闲至少 15 秒，正式运行采样未见额外计算进程。同机其他卡仍可能繁忙，无法排除主机竞争及短时干扰。跳查有时伴随 LMCache 跳过热度更新的警告。未验证多写者和长期驻留行为。

### 重新采集

Linux 环境准备参见[构建说明](../../results/20261215/BUILD.md)及[依赖](../bench/requirements.txt)。`MODEL` 为 Qwen3-4B 本地目录，`GPU` 为已获准使用的物理 GPU 序号，`LAB_LMCACHE_ROOT` 指向编译版 LMCache。使用 Bash 从仓库根目录运行。首次下载两份轨迹后检查文件摘要。以下命令依次启动四次独立服务，所有新日志写入新的临时目录。

```bash
set -eu
: "${MODEL:?}" "${GPU:?}" "${LAB_LMCACHE_ROOT:?}"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export VLLM_NO_USAGE_STATS=1 LMCACHE_TRACK_USAGE=false DO_NOT_TRACK=1
bench=experiments/mooncake/bench
python -B "$bench/tools.py" data
out=$(mktemp -d)
echo "$out"
run_trial() {
  label=$1
  driver=$2
  shift 2
  python -B experiments/bench/gpu_guard.py --gpu "$GPU" --host --idle 15 --wait 120 \
    --log "$out/$label.jsonl" -- python -B "$bench/$driver" "$MODEL" "$out/$label" data "$@"
}
run_trial admission joint_gpu.py
run_trial promotion retention_gpu.py
run_trial read retention_gpu.py --flight
run_trial combined retention_gpu.py --combo
```

[频率准入驱动](bench/joint_gpu.py)与[补写和合并驱动](bench/retention_gpu.py)各自记录 `windows.jsonl` 及本地服务日志。后者的前缀重置只通过本次服务的私有 Unix socket 执行。仓库的离线验证命令读取随附的固定表，新的测量不应覆盖这些表。
