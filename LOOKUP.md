# LMCache 主机查询、回读和重算

[回到项目首页](README.md) · [多轮对话写入额度和流式调度](experiments/README.md)

仓库中可离线复算的记录保留了每次请求的时间、输入摘要、输出 token 及来源计数。实验机路径、GPU 标识和入场失败日志中的外部进程号已替换为示例值，重跑时请使用自己的实验目录和设备。

从仓库根目录用 Python 3.11 检查归档，无需安装 GPU 依赖。

```bash
python -B -m unittest discover -s . -v
python -B summarize_load.py results/20261215-load
python -B audit_deep.py results/20261215-replay
```

## 同一份 KV 经过主机内存之后，下一步还相同吗？

重放最初 74 个分叉点和 24 个对照。一次预填充后分别从显存复用和主机回读，两条路径在 98/98 个样本里选出相同的下一 token，前十候选分数也相同。与重算相比仍有 15 处选择不同，每处至少有一条路径的两个候选并列最高分。结论仅限固定历史的单步打分，原有并发生成的严格一致性仍未通过。

另用 1,044 个性能请求测试按当前输入工作量决定是否重算。单请求短命中有收益，8 并发仍可能拖慢其他请求。保留默认回读，预算选择只用于实验。[同来源复验、工作量对照和运行命令](results/20261215-replay/README.md)

一条长请求到达时，vLLM 可能已经在 GPU 上找到了公共前缀。剩下的输入是否值得让 LMCache 去查主机内存？查到后，回读会比直接重算更快吗？本项目在 LMCache 0.5.9 多进程接口上分别验证这两个决定。

## 扩大到 1、4、8 并发后

在单张 RTX 4090 上用 Qwen3-4B BF16 测了 1,236 次正式请求。新分支跳过空预取的 TTFT 只在 54 个配对批次中快了 27 批，串行小样本的收益没有稳定复现。实际命中后，2,048 和 3,072 token 前缀回读相对重算在 36 个配对批次里都能更快返回首 token。这个收益来自复用已有 KV，不能算到跳过查询的策略上。

固定只回读至少 1,024 token 的策略仍保留为实验选项。混合批次中，12 条短命中的首 token 都更快，但同批 36 条长命中里有 29 条更晚完成，逐 token 输出也未完全一致。暂时保留默认回读行为。[逐请求对照、TTFT、TPOT 与复算方法](results/20261215-load/README.md) · [命中后选择](after_hit.py)

## 为什么要看 GPU 命中之后的块

在 RTX 4090 的真实服务上，公共开头已命中 GPU 而后续为全新分支时，自定义策略相对 LMCache 默认策略在 9 对请求中快 8 对，首 token 时间的配对差中位数为 −7.99 ms。主机已有完整可用前缀时，9 对仅快 5 对。两组均为合成输入、串行小样本。[逐轮结果、失败记录与复算](results/20261215/README.md)

假设两次请求都以相同的 512 个 token 开头，第二块分别是不同的工单。只检查第一块，两条请求看起来可以复用同样的缓存。如果第一块已经在 GPU 上，去查主机内存有没有价值，取决于第二块。

客户端为最多 8 个完整块生成累积前缀摘要。服务端读取 `lmcache.hint.engine_computed_tokens`，找到第一个尚未由引擎完整覆盖的块。在最近见过的摘要中找不到该前缀时，跳过本轮后端预取，交给引擎计算。以后再遇到同一个前缀，允许正常查询。缺少摘要、格式异常或超出摘要覆盖范围时走常规查询。尊重显式 `lmcache.skip_load`。

[策略代码](policy.py) · [LMCache 扩展类](plugin.py) · [真实策略工厂检查](check_plugin.py)

实现使用 `lmcache.v1.multiprocess.kv_load_policy.KVLoadPolicy`，由 `lmcache server --kv-load-policy plugin:RecentPrefixPolicy` 加载。上游 `lmcache/v1/multiprocess/modules/lookup.py` 会先收取请求、构建查询上下文，再调用策略。因此即使拒绝预取，客户端到 LMCache 的 RPC、计算摘要和部分查找准备工作仍然存在。策略记录的是近期见过的前缀，不掌握真实缓存驻留状态。用户提供的摘要只影响是否尝试读取，实际 KV 匹配仍由引擎做。实验限单一信任域使用。

## 在公开请求上能跳过多少次预取

使用 [Mooncake FAST’25 原始轨迹](https://github.com/kvcache-ai/Mooncake/tree/8cdb4290380e2854cbb73b49fa0fccfcde93d497/FAST25-release)，两份文件共 35,639 个请求，按原始 SHA-256 和请求数检查。完整块 512 token。对比默认策略、固定 1,024 token 下限、两种首块历史容量、两种剩余前缀历史容量。每种容量组合从空状态开始。

下表固定模拟 GPU 64 块、主机 512 块，历史目录 2,048 条。分母为扣除本地已有的全部完整块后仍可查询的请求数。每轮使用同一份可用前缀账本。

| 轨迹 | 总请求 | 默认可查 | 只看首块跳过 | 看首个未覆盖块跳过 | 少复用的 token |
|---|---:|---:|---:|---:|---:|
| Conversation | 12,031 | 10,762 | 1 | 7,776（72.25%） | 0 |
| ToolAgent | 23,608 | 18,324 | 4 | 8,495（46.36%） | 0 |

**反例决定了目录大小的选择。** 固定 GPU 64 块，把主机扩大到 2,048 块，历史目录只有 256 条时，对话和工具轨迹分别错过 1,355,264 和 1,512,448 个可复用 token。主机还留着 KV 时，历史目录已经淘汰了对应摘要。两条轨迹都用于选型，尚无独立留出集。关闭 GPU 本地缓存时，2,048 条目录在主机 512 块配置里分别只跳过 1 和 15 次，收益高度依赖本地前缀覆盖。

[六组容量和六种策略的计数](results/serial.json) · [输入来源和摘要](traces.json) · [模拟器](offline.py) · [LMCache 插件复算日志](results/native-policy.log)

### 哪些已测，哪些仍待验证

- 本地标准库回放与 Linux 上 LMCache 0.5.9 的实际策略工厂回放结果一致。还用官方命令启动了独立 MP 服务，确认插件被加载、HTTP OpenAPI 返回 200 后关闭进程。[插件对照](results/plugin.log) · [服务启动记录](results/cpu-server2.log)
- GPU 与主机容量、缓存命中由串行 LRU 模拟，每条请求结束后按相同顺序写入所有完整块。每个策略都看到相同的存储状态。轨迹只含匿名块 ID，模拟用 ID 构建链式身份，不接触原文。忽略输出、并发、排队、真实传输、预取对淘汰顺序的反作用和半块重用。零损失仅表示这份固定账本中没有少复用 token。
- 上表是策略调用之后可省的模拟后端探测次数。不能解读为节省相同比例的 RPC、显存、PCIe 带宽或首 token 时间。下方单卡实验用合成请求直接区分本地命中、主机回读和重算。

## 复现

从本项目根目录运行，基础回放只用 Python 标准库。首次下载会把固定提交下的文件存入 data 目录。已有原始压缩文件时用 `--data <目录>` 代替 `--download`。

```bash
python -B -m unittest discover -s . -v
python -B offline.py --download --check
```

在 Linux x86-64 / Python 3.11 环境中验证官方策略工厂和多进程服务。实际版本见 [versions.txt](versions.txt)。Linux 的 Miniforge 环境需在当前终端设置 `export LD_PRELOAD=/opt/conda/envs/runtime/lib/libstdc++.so.6`，解决系统 C++ 运行库和 Python SQLite 的 ABI 冲突。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -c versions.txt
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
mkdir -p runs
CUDA_VISIBLE_DEVICES="" python -B check_plugin.py
CUDA_VISIBLE_DEVICES="" python -B check_connector.py
CUDA_VISIBLE_DEVICES="" python -B offline.py --native --check
CUDA_VISIBLE_DEVICES="" python -B server.py runs/plugin-startup.log
```

### 真实 GPU 验证

在 RTX 4090 上完成了主机回读与强制重算对照。2,048 token 已缓存前缀下，默认回读组的客户端首 token 时间三轮分别缩短 54.40、56.57、58.63 ms。512 token 时差值有正有负。这些数字描述默认回读相对重算的收益。自定义查询策略另行比较。

复现正式配置前，请按 [CUDA 与 C++ 扩展构建记录](results/20261215/BUILD.md) 设置 LAB_LMCACHE_ROOT。只安装 wheel 可能走 PyTorch 回退路径。检查各臂的实际回读量和服务日志后再解读时间结果。

2026-12-15 的 [连接器检查](results/connector.log) 确认 vLLM 能按配置找到 LMCacheMPConnector，前缀摘要经 CompletionRequest 和 SamplingParams 转换后可以被 LMCache 读取。测试手动给出引擎已计算 512 token 的提示，只验证进程内的参数传递。早些时候[卡 1 的入场检查](results/admit-cache.jsonl) 未通过，正式测量在卡 0 的另一时段完成。

[配对脚本](gpu_pairs.py) 固定 Qwen3-4B、BF16、eager 和 512-token 块，三臂依次为默认策略、强制重算外部前缀、自定义策略。回放使用合成 token 序列，控制前缀长度和分叉点。每臂启动自己的 LMCache 和 vLLM。每次使用新的输出目录。

```bash
export MODEL=/path/to/Qwen3-4B
python gpu_guard.py --gpu 1 --log runs/host-sample.jsonl -- python gpu_pairs.py "$MODEL" runs/host-sample --smoke
python gpu_guard.py --gpu 1 --log runs/host.jsonl -- python gpu_pairs.py "$MODEL" runs/host
python gpu_guard.py --gpu 1 --log runs/branch.jsonl -- python gpu_pairs.py "$MODEL" runs/branch --local
```

第一组关闭本地前缀缓存，重复已存入主机的 512、1,024 和 2,048 token 前缀，检查真正的外部命中。第二组打开本地前缀缓存，先构造 512-token 公共开头，再接不同的第二块，检查本地命中后的空查询。使用 vLLM 的 `prompt_tokens_by_source` 分类计数核对本地计算、本地命中和外部传入的 token 数。计数不符时保留数据并中止。检查每个输出 token，记录含摘要计算的首 token 时间。正式实验三轮轮换顺序，样本适合解释机制，不能据此报告生产 P95。门禁要求至少连续 15 秒无其他计算进程、GPU 利用率为零、显存占用低于 1 GiB。若出现混入进程，保留日志并将成绩标为受干扰。
