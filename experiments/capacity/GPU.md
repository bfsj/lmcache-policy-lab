# LMCache 容量实验复测流程（双卡独立运行）

每张卡运行独立的 Qwen3-4B BF16 服务。A 和 B 是两组不同的公开编码会话。同一窗口内比较默认写入与按槽限写，分别检查五档主机 L1 容量。每个容量档重启 vLLM 和 LMCache MP，预热一次，再交替做四轮配对。两卡之间不分片、不交换 KV。

| 窗口 | 原设备序号 | L1 容量顺序（GiB） | 每个策略每轮 | 每轮先执行的策略 |
|---|---:|---|---|---|
| A | 0 | 10 → 4 → 24 → 8 → 16 | 20 批，36 请求，601,679 输入 token | 默认、限写、限写、默认 |
| B | 1 | 16 → 8 → 24 → 4 → 10 | 22 批，40 请求，668,855 输入 token | 限写、默认、默认、限写 |

[队列入口](run_gpu.py)调用[设备守卫](../bench/gpu_guard.py)与[会话基准](../bench/session_bench.py)。只有显式传入 `--gib` 才使用容量实验参数。单跑 B 时保留它在 A/B 联合计划中的第二个位置，原有命令的默认值不变。

## 1. 准备模型、服务与语料

从仓库根目录使用 Bash。实测环境为 Linux、两张 RTX 4090、Python 3.11、PyTorch 2.13.0、vLLM 0.32.0、LMCache 0.5.9、服务侧 tokenizers 0.23.3。先激活相同版本的服务环境，核对[依赖](../bench/requirements.txt)与[原生扩展构建说明](../../results/20261215/BUILD.md)。LMCache 的 `cuda_ops` 和 `lmcache_native` 需与当前 PyTorch 匹配，`LAB_LMCACHE_ROOT` 指向含编译模块的目录。双卡运行时两个服务可能同时配置 24 GiB 主机缓存，需另留运行时内存。设备编号须核对当前可用的 NVML 索引。

另设一个轻量的分词环境，按归档清单中的 **tokenizers 0.22.2** 制备输入。环境不与服务共用。以下示例中的模型目录和模块目录请替换为本机位置。输出与语料留在本地，不要发布新采集的原始日志。

~~~bash
set -euo pipefail
umask 077
export MODEL="$PWD/models/Qwen3-4B"
export LAB_LMCACHE_ROOT="$PWD/build/overlay2"
export DATA="$PWD/data/agent-prefix"
mkdir -p "$PWD/runs" "$DATA"
export OUT="$(mktemp -d "$PWD/runs/capacity.XXXXXXXX")"
export LOCKS="$PWD/runs/gpu-locks"
python3.11 -m venv "$OUT/encode"
"$OUT/encode/bin/python" -m pip install tokenizers==0.22.2
"$OUT/encode/bin/python" -B experiments/bench/session_trace.py \
  --source "$PWD/data/codex_swebenchpro.json" \
  --tokenizer "$MODEL/tokenizer.json" \
  --dest "$DATA" --manifest "$DATA/corpus.json.gz"
~~~

[语料转换](../bench/session_trace.py)读取固定版本的 [Inferact 编码会话](https://huggingface.co/datasets/Inferact/codex_swebenchpro_traces/tree/0d52ae8c75738117be9e58c7071bd9a5b43ff78f)，校验源文件与分词器摘要。对话只作为文本输入。若源文件已在指定路径，则直接校验并使用。转换 610 份会话，每份至多八轮，提示上限 24,560 token。后续提示沿用归档的原始对话历史，模型新生成的短回答不会替代它。

[分组程序](../bench/session_replay.py)按会话编号的哈希排序，从偏移 128、144 分别取 16 份会话。每次启动核对[模型 12 个文件](../bench/model.sha256)、规范化后的 610 份会话记录与当前窗口实际选用的 16 份 token 文件。规范摘要基于解压后的记录，避开不同 gzip 实现的文件头差异。

## 2. 命令检查与数据采集

先打印两条队列。此步只依赖 Python 标准库，不检查模型，不访问 GPU，也不创建输出。

~~~bash
common=(--model "$MODEL" --data "$DATA" --out "$OUT" --locks "$LOCKS")
run=(python -B experiments/capacity/run_gpu.py)
"${run[@]}" "${common[@]}" --window A --gpu 0 --plan
"${run[@]}" "${common[@]}" --window B --gpu 1 --plan
~~~

实际采集使用激活服务环境的 `python`。以下示例复用实测 CPU 亲和性。请先用 `taskset -pc $$` 查看可用核号，按照本机分配改为两组互不重叠的 CPU，或去掉两个 `--cpus` 选项并记录区别。需要 Linux 的 `flock`、`taskset` 和 `sha256sum`。同机参与互斥的作业应使用同一个锁目录。

~~~bash
"${run[@]}" "${common[@]}" --window A --gpu 0 --cpus 36-43,108-115 &
job_a=$!
"${run[@]}" "${common[@]}" --window B --gpu 1 --cpus 44-51,116-123 &
job_b=$!
status=0
wait "$job_a" || status=1
wait "$job_b" || status=1
test "$status" = 0
~~~

只需复跑一档时，在新输出目录使用同一命令并追加 `--gib 10` 等单档选项。若某档退出非零，该队列会停止，保留已产生的记录，不覆盖同名文件。排查后用新的输出目录重跑整个失败档。

**监控条件。** 原采集在租用容器中跳过入场空闲检查，保留互斥和运行监控。公开入口沿用仓库守卫，连续空闲 15 秒才启动，最长等待 900 秒，运行中约每 250 ms 记录目标卡进程及全机负载。守卫需要 NVML 进程号与系统进程树处于相同命名空间。若容器只暴露宿主进程号，须改用能够核验归属的环境。不能把无法归因的进程当作本次服务。服务就绪等待另外最多 900 秒，均不计入请求时延。

## 3. 核对每档运行记录

在同一目录用下列命令将新采集单独导出到 `$OUT/public`。导出会检查命令行、输入内容、监控归属和相关日志，保留相对事件时间和完整输出的摘要。已有证据目录不受影响。

~~~bash
for name in A B; do
  for gib in 4 8 10 16 24; do
    python -B experiments/capacity/export.py "$OUT/$name$gib" "$DATA" "$OUT/public" || exit 1
  done
done
python -B experiments/capacity/verify.py --evidence "$OUT/public" --write
python -B experiments/capacity/verify.py --evidence "$OUT/public"
~~~

如果只运行一档，导出对应的单个目录，再用 `--partial` 查看结果。部分结果不进行全量验收。

- 以 A10 为例，`$OUT/A10.jsonl` 是设备监控，`$OUT/A10.log` 记录启动命令和批次进度，`$OUT/A10/` 内有 `plan.json`、`windows.jsonl`、`batches.jsonl`、`engine.log` 与 `mp.log`。每档计划应有 8 条策略窗口，A 共 288 次请求，B 共 320 次请求。
- vLLM 使用 eager、私有 Unix socket、原生前缀缓存、分块预填充。每步最多 1,024 token，最大长度 24,576，最多 4 条在途序列。LMCache MP 只监听回环地址，512 token 分块，LRU，关闭 eager prefetch。每个策略窗口开始前清理本地和外部缓存并更换命名空间。
- 应用维护 8 个轮转会话槽，最多两个调用者同时提交，等待这一批全部结束后再发下一批。每次固定生成 16 个 token，忽略 EOS。调度的序列上限、调用者数量和会话槽数是三个不同参数。
- [限写预算](../bench/session_budget.py)以 72 MiB 的完整 K/V 块计算。先取容量的 75%，除以 8 个槽并向下取整到 512 token。4、8、10、16、24 GiB 对应每请求上限 2,560、5,120、6,656、10,752、16,384 token。默认组不传限写参数，限写组只增加 `lmcache.max_offload_tokens`。实际命中需核对后端计数。
- 比较时对齐同一窗口、容量和轮次。A、B 使用不同输入和设备，不合并成单机容量曲线。原始记录含输出、设备信息与本地环境细节，应保留在受控的实验目录中。
