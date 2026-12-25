# LMCache 0.5.9 的本地编译记录

使用独立的 Python 3.11 虚拟环境，PyTorch 2.13.0+cu130。Python 包版本见 [versions.txt](../../versions.txt)。以下均在 Linux 的测试目录操作，系统 PyTorch、系统 CUDA 和已有 Conda 环境保持不变。

## CUDA 扩展加载与版本兼容问题

1. [最初小样](p2-smoke/) 的 vLLM 能正常返回。LMCache 日志出现 `lmcache.cuda_ops compiled extension not found`，单独导入扩展报缺少符号 `_ZN3c104cuda19CUDAErrorLogCaptureC1Ev`。这一组使用 PyTorch 回退路径，数据只用于排查。
2. 编译 CUDA 扩展时，环境自动解析的 nvcc 13.5 与 13.0 运行库头文件不匹配。将编译工具放入独立目录，版本固定到 13.0。只重编 cuda_ops 后，原始 C++ 扩展的 PageBufferShapeDesc 无法传入 direct_copy_format_supported。HTTP 仍然成功。首轮对照应有的外部命中却全为 0，[存储日志](p2-host/0-default-mp.log) 明确记录了 TypeError 和写入失败。[校验器](p2-host.log) 随即停止后续测量。这一批不进入汇总。
3. 用相同的 Torch 头文件、编译器和 LMCache 0.5.9 sdist 同时构建 lmcache_native 和 cuda_ops。在独立模块目录加载两个扩展，先核验描述符对象跨模块传递，再以真实读回的 token 数判定。没有改动上游内核源码。[进程模块映射样本](host-02-module.jsonl)

## 重建

使用 Linux x86-64 和 RTX 4090，要求有 g++ 和 ninja。进入独立实验目录，下设 venv、build、lmcache-policy-lab，先按项目 README 安装 Python 依赖。以下脚本将输出写到虚拟环境旁边的 build 目录。为避免混用旧的对象文件，每次重建使用新的实验目录。

```bash
source venv/bin/activate
mkdir -p build
curl -fL 'https://pypi.mirrors.ustc.edu.cn/packages/7d/6a/41e830eb812ff7c7961c8bd4d446aa9fa0c1a988630f6380b793ffe05f81/lmcache-0.5.9.tar.gz' -o build/lmcache-0.5.9.tar.gz
uv pip install --python "$VIRTUAL_ENV/bin/python" --target build/toolkit -r lmcache-policy-lab/results/20261215/toolkit.txt
CUDA_VISIBLE_DEVICES="" python -Bs lmcache-policy-lab/results/20261215/build_extensions.py
export LAB_LMCACHE_ROOT="$PWD/build/overlay2"
```

[编译脚本](build_extensions.py) 在解包前校验 sdist 的 SHA-256，调用官方构建配置，仅选 8.9 架构。运行期间 server.py 和 gpu_pairs.py 启动的服务会使用 LAB_LMCACHE_ROOT 指定的模块。环境变量仅对当前终端生效。日志打印了实际模块搜索路径。

| 本轮加载的文件 | SHA-256 |
|---|---|
| cuda_ops | cbae097474d896d0e2a085bdcd755f83ef8701615672f023b2129ed50391d1ac |
| lmcache_native | c9351671a5ada304a2b01fd3184d2e454201d70d3120357f82e621c6444f3d71 |

这些二进制指纹记录本次构建。环境、路径或构建工具变化会影响重新编译的指纹。
