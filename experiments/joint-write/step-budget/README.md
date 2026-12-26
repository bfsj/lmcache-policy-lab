# 混合批次的预填充总预算

在 Qwen3-4B 的四并发编程对话中，长输入各自遵守分块上限，同一步仍可能累计处理 1,023 个输入 token。此时已有请求的下一个输出也要等这个批次做完。把上限改为整步共享后，两组对话的请求 TPOT P95 分别下降 36.26% 和 38.67%，整窗输出吞吐下降 2.40% 和 3.50%。适用于优先保持连续输出的负载。

## 调度规则

[调度器](../../bench/aggregate_scheduler.py)记录当前解码数、等待与预填充候选数、最长预填充进度，再调用 vLLM 的原分配器。[预算函数](../../bench/aggregate_plan.py)只读当步状态。四组共用同一服务、采集逻辑和 1,024 token 的全局上限，每窗清空两级缓存，切换前先排空在途请求。

| 标记 | 写入规则 | 预填充规则 |
| --- | --- | --- |
| native | LMCache 默认 | 不加单条上限，保留观测插件 |
| default | LMCache 默认 | 单条上限 512，沿用原分配器的单请求例外 |
| previous | 每次最多写入 6,656 token | 单条 512，解码与长输入并行且已处理至少 16,384 个输入 token 时降至 384 |
| aggregate | 同 previous | 混合步共用 512 或 384，按在场解码数另留输出位置 |

例如，1 条流在解码，3 条长输入争用预填充预算。进度低于 16K 时，每条输入最多取 160 个 token（按 16 对齐），合计 480。过了阈值，每条最多取 128，合计 384。调度器保留原有 FCFS 顺序，未用满的额度可能造成碎片。纯预填充和纯解码沿用 previous，临时阈值在每次调度返回时恢复。

## 配对结果

单张 RTX 4090，Qwen3-4B BF16，vLLM 0.32.0 异步调度，LMCache 0.5.9 MP，主机缓存 10 GiB、8 个会话槽，最多 4 个执行请求。A 组每轮 36 次调用，B 组 40 次，来自[上一组实验](../README.md)的同一批输入。每条固定生成 16 token，每批全部完成后发下一批。两种并发独立启动。每档每种策略各 304 次调用。

下表为 aggregate 相对各基线的变化率。先逐轮计算新值 / 对照值 − 1，再取四轮中位数。TTFT 为首次非空 SSE 事件时间，TPOT 为首末输出事件时间差除以 15。按请求计算后以最近秩取 P95。整轮输出吞吐按首条请求发出到末条完成的墙钟时间计算。

| 并发 | 对照 | 组别 | 输出吞吐 | TTFT P95 | TPOT P95 | 端到端 P95 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 2 | previous | A / B | −0.07% / +0.36% | +0.23% / −0.13% | +1.65% / −1.75% | 0.00% / +0.02% |
| 4 | previous | A / B | −2.40% / −3.50% | +2.75% / +4.15% | −36.26% / −38.67% | +9.13% / +4.14% |
| 2 | native | A / B | +11.28% / +14.66% | −9.70% / −10.23% | −32.34% / −42.18% | −4.13% / −9.54% |
| 4 | native | A / B | +6.04% / +11.59% | −13.17% / −10.49% | −30.50% / −33.07% | −12.69% / −9.19% |
| 2 | default | A / B | +10.68% / +13.16% | −20.17% / −17.52% | −10.25% / −17.55% | −17.09% / −16.44% |
| 4 | default | A / B | +2.90% / +9.90% | −9.96% / −9.23% | −29.87% / −30.64% | −9.75% / −9.60% |

四并发相对 previous 的 8 个配对窗口均降低 TPOT P95。A 组逐轮降幅 33.27%–38.76%，B 组 37.26%–39.40%。出现相邻非空事件间隔大于 100 ms 的调用从 131/304 降至 5/304，超限间隔从 890 次降至 5 次。混合步中，实际输入超过 512 的步数从 933/1,670 降至 0/1,942。双并发原本就没有超过 512 的混合步，新增调度的增益很小。

## 性能分析与边界

- [PyTorch Profiler 逐步记录](evidence/profile.csv)来自独立采集。四并发 B 组同一批次中，previous 与 aggregate 的混合步输入中位数为 1,022 和 480 token，GPU 执行跨度中位数为 118.00 和 68.09 ms，总调度步数从 62 增至 78。双并发 A 组对应的混合步均为 512 token，GPU 跨度为 74.44 和 74.46 ms。步骤变短的同时长输入可能需要更多步骤才能出首字。
- 按相同输入和轮次核对全部 16 个输出 token，previous 与 aggregate 的双并发完全一致 286/304，四并发 279/304。严格等价未通过。此次没有测量任务质量，不能据此排除数值或缓存问题。
- [额外两轮](sensitivity.py)在主机负载较高时独立复测。四并发超限调用从 67/152 降至 13/152，TPOT P95 降低 34.08% 和 39.30%。B 组 TTFT P95 增加 6.19%，超过预设的 5% 界限。不要把这两轮合并到主表。
- [独立原生服务](stock.py)完全不加载调度插件。四轮输出吞吐中位数在双并发 A / B 为 10.55 / 9.36 token/s，四并发为 11.59 / 9.90 token/s。主机 CPU 使用率中位数约 71%，主表约 49%，因此它只作绝对值参考。表内 native 与之分开。
- [监控摘要](evidence/monitor.csv)中各次启动均经过至少 120 秒空闲检查。双、四并发主实验分别记录 4,384 和 4,143 次运行采样，未发现同卡外部计算 PID，最大采样间隔 671 和 593 ms。同机其他任务、短于采样间隔的干扰、持续线上流量下的效果仍有不确定性。

## 离线核验和采集

在仓库根目录执行以下命令。离线核验只需 Python 3.11 标准库。每个 c2a / c4a 目录对应双 / 四并发主对照，c2b / c4b 对应额外两轮。windows 记录顺序与读写账本，requests 记录输入摘要、相对事件时刻及同一输入下的输出等价编号，allocations 记录逐步候选数、实际分配与上限。stock 表的 −1 表示未导出跨服务输出编号。公开表不含原文、输出 token 列表或设备 PID。

```bash
python -B experiments/joint-write/step-budget/verify.py
python -B experiments/bench/test_aggregate_plan.py
```

GPU 采集需先按[基础实验](../../README.md)准备语料、依赖及权重。设置 MODEL 和物理 GPU 编号 GPU，保持其他任务隔离，用新目录保存日志。

```bash
set -eu
: "${MODEL:?set MODEL}" "${GPU:?set GPU}"
out=$(mktemp -d)
echo "$out"
d=experiments/joint-write/step-budget
python -B experiments/bench/test_aggregate_scheduler.py
for width in 2 4; do
  python -B experiments/bench/gpu_guard.py --gpu "$GPU" --host --idle 120 --wait 1800 \
    --log "$out/$width.jsonl" -- python -B experiments/joint-write/aggregate.py \
    "$MODEL" "$out/run$width" experiments/bench/data/agent-prefix "$width"
  python -B "$d/extract.py" "$out/run$width" "$out/table$width"
  python -B "$d/verify.py" --width "$width" --run "$out/table$width"
done
```
