# 长前缀回读与在途请求的输出停顿

客户端收到请求 A 的第 4 个 token 时，提交带有主机缓存前缀的请求 B。实验记录 B 回读 KV 期间 A 的输出间隔，并通过 CUPTI 测量回读与模型计算的重叠时间。

在一次 16K 前缀的设备采集中，LMCache 原生异步回读与模型计算有 **29.53 ms** 重叠。在独立的六轮服务测量中，与提交后强制等待相比，原生异步使 A 的最长输出停顿缩短 **96.5 ms**（同轮差值中位数）。尝试逐块提交后，虽然测得的重叠增加，A 的最长停顿没有稳定缩短。

## 离线复算

在仓库根目录运行，只需 Python 3.11 及以上版本的标准库。

```bash
python -B experiments/async-read/verify.py
```

### 服务延迟

[回放程序](driver.py)在单张 RTX 4090 上运行 Qwen3-4B BF16，使用 vLLM 0.32.0、LMCache 0.5.9 MP，eager 模式。每步预算 1,024 token，GPU 缓存池 32,768 个位置，主机 LRU 4 GiB，关闭提前预取和延迟写入。合成 token 输入，贪心生成，忽略 EOS。

每轮先清两级缓存，用 B 的输入预热主机。随后每个方案开始前仅清 GPU 缓存，探针请求不回填。A 输入 257 个 token，输出 32 个。B 复用 4,096 或 16,384 个 token，另有一个本地计算的后缀 token，输出 8 个。每轮按相同输入试三种方案，六轮覆盖三种方案的全部执行顺序，按轮交换两档长度的顺序。

| 方案 | 改动 | 4K 时 A 最长停顿 (ms) | 16K 时 A 最长停顿 (ms) | 16K 时 B 首 token 延迟 (ms) |
|---|---|---:|---:|---:|
| serial | [同一回读提交后强制等待 future](read_connector.py) | 60.09 | 145.07 | 331.43 |
| native | 沿用 [LMCache MP 原生异步回读](https://github.com/LMCache/LMCache/blob/v0.5.9/lmcache/integration/vllm/lmcache_mp_connector.py) | 42.43 | 50.99 | 352.78 |
| single | 保留异步，每次只提交一个 512-token 块的[直接传输](instrument.py) | 38.22 | 50.82 | 359.47 |

[逐请求记录](evidence/sse.csv)保留 A 的 32 个非空 SSE 事件相对时间、B 相对 A 的提交时刻、B 首事件时间和两者总耗时。客户端通过私有 Unix socket 发送 HTTP 请求。先对 A 的 31 个相邻间隔取最大值，再对六轮取中位数。B 首 token 延迟从提交 B 起算。重置、预热、指标核对均在计时区间外。

对比策略时先在同轮相减，再取中位数。16K 下，native 相对 serial 六轮均缩短了 A 的停顿，幅度为 80.11–102.69 ms。B 的首 token 延迟差中位数为 +20.04 ms，范围为 −7.35 至 +47.58 ms。single 相对 native 的 A 停顿差为 −0.36 ms，范围为 −7.69 至 +3.27 ms。

两档长度合计，比对同轮 native 的完整输出，serial 的 A 为 10/12 条相同，single 为 12/12 条。B 两种比较均为 12/12 条相同；和首次写入时完整计算的输出比，各为 8/12 条相同。仅保存相等标记，不能据此判断回答质量。

### GPU 传输与计算时间线

最初的 Nsight Systems 2024.6 导出仅识别到 8 KiB 辅助拷贝，无法对上整段 KV。单独重跑每种方案各一次，使用 [C++ CUPTI 采集器](activity.cc)从两个进程记录设备活动，均注册同一台机器的 `CLOCK_REALTIME` 时钟。[采集入口](collector.py)检查丢记录与错误状态。[导出脚本](extract.py)核对进程、设备、回读路径及预期字节数，以 worker 发起回读为各自时间原点，取开始于[发起至观察完成区间](evidence/windows.csv)内的事件。不将这次采集的客户端延迟纳入服务测量。

每个 512-token 块包含 36 层、8 个 KV 头、头维 128、K 和 V 各占 2 字节，共 72 MiB。三种方案每次都观察到 32 批有效 H2D，合计 2,304 MiB，底层 copyCount 合计 36,864。另有 8 KiB 元数据。单块提交改变的是软件提交粒度。

| 16K 单次采集 | H2D 活跃时间 (ms) | 与计算核重叠 (ms) | 与全部 worker 核重叠 (ms) |
|---|---:|---:|---:|
| serial | 97.24 | 0.00 | 0.00 |
| native | 103.91 | 29.53 | 31.06 |
| single | 110.58 | 33.88 | 35.62 |

[设备区间](evidence/intervals.csv)以纳秒记录。符号 0 为 MP 的 H2D，保留至少 32 KiB 的传输作有效负载；其余符号对应 [worker 内核名](evidence/symbols.csv)。[复算脚本](verify.py)按 GEMM、GEMV、CUTLASS、Flash 前向和注意力等名称筛选计算核。对每类区间先求并集，再用两类活跃时长之和减去合并后的时长，避免重复计数。按名称分类可能漏掉其他计算核。29.53 ms 只说明这次设备活动有交集，无法直接换算成用户少等的时间。

两次服务启动前分别观察到约 15 秒空闲，运行期监控未识别出明确的外部 GPU 计算进程。部分容器内外进程标识无法直接对应，采样也可能漏掉短时负载。

## Linux 环境下的 GPU 采集流程

需要同版本的 [服务依赖](../bench/requirements.txt)、Qwen3-4B 本地权重、匹配 PyTorch 2.13.0 与 CUDA 13 的 LMCache 原生扩展、支持批量直拷的设备环境、g++ 和 CUPTI。归档环境使用 Python 3.11。脚本通过 [仓库的服务工具](../bench/runtime.py)启动回环地址上的 MP 和本机 vLLM 进程，在实验进程内插桩。设置 `MODEL` 为权重绝对路径、`GPU` 为可用物理卡编号，从仓库根目录执行。

```bash
set -eu
: "${MODEL:?set MODEL}" "${GPU:?set GPU}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
exp=experiments/async-read
out="$(mktemp -d)"
echo "$out"
python -B experiments/bench/gpu_guard.py --gpu "$GPU" --idle 15 --wait 900 --log "$out/plain.jsonl" \
  -- python -Bu "$exp/driver.py" "$MODEL" "$out/plain" --rounds 6
python -B experiments/bench/gpu_guard.py --gpu "$GPU" --idle 15 --wait 900 --log "$out/profile.jsonl" \
  -- python -Bu "$exp/capture.py" "$MODEL" "$out/profile"
python -B "$exp/extract.py" "$out/plain" "$out/profile" "$out/tables"
python -B "$exp/verify.py" --input "$out/tables"
```

[capture.py](capture.py)默认在 Python 环境的 `nvidia/cu13` 下查找 `include/cupti.h` 和 `lib/libcupti.so.13`，可用 `--cuda` 指定对应目录。对照要求三组均使用直接传输，并恢复指定长度的全部前缀。缺少设备记录、切到其他路径或字节不全时，脚本会中止。原始服务日志和 token 保留在临时目录内。
