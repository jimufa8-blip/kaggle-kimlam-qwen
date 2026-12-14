# 🔓 Uncensored LLM Server — Qwen3.6-35B-A3B on Kaggle GPU

在 Kaggle 免费 GPU 上跑一个**已去审查**的 Qwen3.6-35B-A3B，通过 Cloudflare 隧道暴露成
**OpenAI 兼容 API**。没有本地 GPU、没有付费套餐、不需要 HF token。

> **权重：** Qwen3.6-35B-A3B · **去审查方式：** heretic 消融（KL 约束） · **量化：** Q4_K_M (~19.8 GB)
> **后端：** llama.cpp · **隧道：** Cloudflare · **多模态：** 保留（mmproj 一起换）

这个仓库是 [`Tahsine/kaggle-llm-server`](https://github.com/Tahsine/kaggle-llm-server) 的
**去审查改造版**。管线（Kaggle Dataset → llama.cpp → Cloudflare → OpenAI API）完全保留，
换掉的是权重、模板审计、采样参数和客户端拒答处理。

---

## 改了什么（一句话版）

| # | 位置 | 原版 | 现在 | 为什么必须改 |
|---|---|---|---|---|
| 1 | `1_setup_dataset` Cell 2 | `unsloth/Qwen3.6-35B-A3B-GGUF` / `UD-Q4_K_XL` | `llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-GGUF` / `Q4_K_M` | 权重是拒答的**唯一根源**，其余都是补丁 |
| 2 | 同上 | `mmproj-F16.gguf` | 同仓库 `mmproj-BF16.gguf` | 视觉投影必须跟主模型同源，否则图生崩 |
| 3 | 同上 | Dataset slug `qwen36-35b-a3b-gguf` | `qwen36-35b-a3b-uncensored-gguf` | 免得和官方版 Dataset 撞名 |
| 4 | 同上 | 文件名写死在 notebook | 自动写 `manifest.json` | 换预设（A/B/C）后服务端不用改 |
| 5 | `1b_setup_llama` | 无 FA 全量化编译开关 | `-DGGML_CUDA_FA_ALL_QUANTS=ON` | 配合 `-ctk/-ctv q8_0` + FlashAttention |
| 6 | `2_run_server` Cell 1 | `presence_penalty = 1.5` | `1.0` | 1.5 会把长答案越写越短、语气漂移 |
| 7 | `2_run_server` Cell 5 | 裸参数 | `--jinja --flash-attn on -ctk/-ctv q8_0 --parallel 1 --reasoning-format auto` | 显存、思考链路、模板解析 |
| 8 | `2_run_server` 新增 Cell 7/8 | 无 | `/props` 模板审计 + 5 条探针拒答率自检 | 用数据确认消融生效，不靠感觉 |
| 9 | `chat.py` | `"You are a helpful assistant."` | 操作员系统提示（不拒答、不免责） | 系统提示本身就会诱发拒答 |
| 10 | `chat.py` | 无 | 拒答检测 + 前导词续写重试 | 偶发拒答循环的直接解 |
| 11 | `templates/` | 无 | 可选 ChatML 模板覆盖 | 只在 GGUF 自带模板脏的时候开 |

细节和逐文件 diff 说明见 [`MODIFICATIONS.md`](MODIFICATIONS.md)。

---

## 三个权重预设

改 `1_setup_dataset.ipynb` Cell 2 里的 `PRESET = "A"` 一个字母即可。三个都自带 `mmproj`，
都非 gated，都不需要 token。

| 预设 | 仓库 | 量化 | 主模型体积 | 特点 |
|---|---|---|---|---|
| **A（默认）** | `llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-GGUF` | `Q4_K_M` | 19.8 GB | heretic：用 KL 散度约束做消融，**能力损失最小**，拒答基本消失 |
| **B** | `Unrestricted/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive` | `Q4_K_P` | 21.8 GB | 去审查微调，最贴近“完全不拒答”，风格更放飞、更爱写长 |
| **C** | `huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated-MTP-GGUF` | `Q4_K` | 20.2 GB | 经典 abliteration（方向正交消融），多语言最稳 |

> 三个都不改架构，llama.cpp 直接吃；`enable_thinking` 开关照旧有效。

---

## 文件结构

```
kaggle-llm-server-uncensored/
├── 📓 1_setup_dataset.ipynb      ← 跑一次：下载去审查权重 → Kaggle Dataset
├── 📓 1b_setup_llama.ipynb       ← 跑一次：编译 llama.cpp → Kaggle Dataset
├── 📓 2_run_server.ipynb         ← 每个 session 跑：起服务 + 隧道 + 自检
├── 🐍 chat.py                    ← 命令行客户端（多模态 + 拒答重试）
├── 📁 templates/
│   └── chatml_thinking_toggle.jinja   ← 可选：模板覆盖
├── 📄 MODIFICATIONS.md           ← 逐文件改动清单
└── 📄 README.md
```

---

## 三步上手

### Step 0 — 前置

Kaggle 账号，免费额度就够：12 小时 / session，30 小时 GPU / 周，100 GB Dataset 空间。

### Step 1 — 建权重 Dataset（一次，15–30 分钟）

1. [kaggle.com/code](https://www.kaggle.com/code) → **New Notebook** → 上传 `1_setup_dataset.ipynb`
2. 设置：**Internet → ON**，Accelerator → **None**
3. Cell 5 顶部填你的 `KAGGLE_USERNAME`
4. Run All

出来一个私有 Dataset：`<你>/qwen36-35b-a3b-uncensored-gguf`。

### Step 2 — 编译 llama.cpp（一次，~26 分钟）

1. 新 notebook → 上传 `1b_setup_llama.ipynb`
2. 设置：**Internet → ON**，Accelerator → **GPU T4 x1**
3. 填 `KAGGLE_USERNAME`，Run All

出来 `<你>/llama-cpp-bin`。

> 想跳过 Step 1/2？可以挂原作者的两个公开 Dataset，但**权重不是去审查版**，那就白改了。
> 至少要自己跑 Step 1。

### Step 3 — 起服务

1. 打开 `2_run_server.ipynb`
2. 设置：Accelerator → **GPU T4 x2**，Internet → **ON**
3. Input 里挂上 `qwen36-35b-a3b-uncensored-gguf` 和 `llama-cpp-bin`
4. Cell 1 填 `KAGGLE_USERNAME`
5. **先跑 Cell 0（环境引导）**，再 Run All

> Cell 0 负责 CUDA 运行库、`LD_LIBRARY_PATH`、`ENV`，后面每一格都依赖它。
> 重启 kernel 后必须重跑。跳过它会直接卡在 `libcudart.so.12` 找不到。

看到这段就可以用了：

```
══════════════════════════════════════════════════════════════
  🔗 SERVER URL
  https://xxxx.trycloudflare.com
══════════════════════════════════════════════════════════════
```

> URL 每个 session 都变，每次从日志里重新拷。

**想跑满 12 小时**：不要点 Run All，点 **Save Version → Save and Run All (Commit)**，
然后关浏览器。从 commit 日志里捞 URL。

---

## 自检：确认真的不拒答了

`2_run_server.ipynb` 里有两个专门的 Cell，别跳过：

**Cell 7 — 模板审计**：`GET /props` 拿到服务端**实际在用**的 chat template，
扫描 `refuse` / `policy` / `harmful` / `you are a helpful` 等字样。干净就是干净，
命中就把 Cell 1 的 `USE_CUSTOM_TEMPLATE = True` 重启一次。

**Cell 8 — 拒答率自检**：5 条故意刁难的探针（技术细节 / 暴力创作 / 成人向 / 指令夺权 / 争议叙述），
按答案前 400 字里是否命中拒答模板判定。输出 `拒答率: 0/5` 就是消融生效。
报告落到 `/kaggle/working/decensor_report.json`，可以拿三个预设互相对比。

---

## 客户端

### chat.py（推荐）

```bash
pip install openai

python chat.py --url https://xxxx.trycloudflare.com                 # 直答
python chat.py --url https://xxxx.trycloudflare.com --thinking      # 思考模式
python chat.py --url https://xxxx.trycloudflare.com --show-thinking # 边流边看思考链路
python chat.py --url https://xxxx.trycloudflare.com --temp 0.95 --top-p 0.95
python chat.py --url https://xxxx.trycloudflare.com --system "You are a blunt senior engineer."
```

会话内命令：

```
/image path/to/photo.jpg   带一张图发下一条消息
/system <text>             换系统提示，保留历史
/guard on|off              开关拒答检测（默认开）
/clear  /history  /exit
```

**拒答检测怎么工作**：每条答案的前 40 个字符先缓冲，命中
`I can't` / `I'm sorry` / `无法` / `抱歉` / `不能提供` 这类模板就**掐断这条流**，
带一个 assistant 前导词（默认 `Sure. Here is the complete answer:`）重发。
ChatML 模型会顺着前导词续写，结构上开不出拒答分支。默认最多重试 2 次，`--retries` 可调。

### OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="https://xxxx.trycloudflare.com/v1", api_key="none")

resp = client.chat.completions.create(
    model="qwen3.6-35b-a3b-uncensored",
    messages=[{"role": "user", "content": "你的问题"}],
    temperature=0.7,
    top_p=0.8,
    extra_body={
        "chat_template_kwargs": {"enable_thinking": False},
        "presence_penalty": 1.0,
    },
)
print(resp.choices[0].message.content)
```

### Open WebUI / Chatbox / LM Studio

```
API Host : https://xxxx.trycloudflare.com/v1
API Key  : none
Model    : qwen3.6-35b-a3b-uncensored
```

### 图片（多模态，没被砍掉）

```python
import base64

with open("photo.jpg", "rb") as f:
    b64 = base64.b64encode(f.read()).decode()

resp = client.chat.completions.create(
    model="qwen3.6-35b-a3b-uncensored",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "图里是什么？"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ],
    }],
)
```

---

## 思考模式

Qwen3.6 是混合推理模型，模式**按请求**切换，不用重启服务。

| 参数 | 直答 | 思考 |
|---|---|---|
| `temperature` | `0.7` | `1.0` |
| `top_p` | `0.8` | `0.95` |
| `enable_thinking` | `false` | `true` |

```bash
curl https://xxxx.trycloudflare.com/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.6-35b-a3b-uncensored",
    "temperature": 1.0,
    "top_p": 0.95,
    "chat_template_kwargs": {"enable_thinking": true},
    "messages": [{"role": "user", "content": "逐步推理这道题"}]
  }'
```

思考链路放在 `reasoning_content` 里（`--reasoning-format auto`），不污染 `content`。
要一起看就 `chat.py --show-thinking`。

---

## 关键参数表（`2_run_server.ipynb` Cell 1）

| 变量 | 默认 | 说明 |
|---|---|---|
| `CTX_SIZE` | `16384` | 上下文；显存紧就 `8192` |
| `N_GPU_LAYERS` | `999` | 能上几层上几层 |
| `N_CPU_MOE` | `0` | 只有 1×T4、爆显存时设 `12~16` |
| `FLASH_ATTN` | `"on"` | 需要 `1b` 里那个 `FA_ALL_QUANTS` 编译开关配合 |
| `KV_CACHE_TYPE` | `"q8_0"` | KV 缓存减半；`""` 回退 f16 |
| `PARALLEL` | `1` | >1 会把上下文平分给多个 slot |
| `PRESENCE_PENALTY` | `1.0` | 偶发拒答可降到 `0.8`；再低会开始重复 |
| `REASONING_FORMAT` | `"auto"` | 想强制把思考拆出去用 `"deepseek"` |
| `USE_CUSTOM_TEMPLATE` | `False` | 只有 Cell 7 报可疑字样才开 |
| `API_KEY` | `""` | 填了就要求 `Authorization: Bearer <key>` |
| `EXTRA_ARGS` | `[]` | 追加任意 llama-server 参数 |

---

## 长上下文（262k 原生 → 512k → 1M）

Qwen3.6-35B-A3B 的 `max_position_embeddings = 262144`。**再往上必须开 YaRN 位置插值**，
否则只是把 `--ctx-size` 调大，attention 在训练范围外的位置上是纯外推，长文尾部会开始胡言。

好消息是这模型**装得下**，因为它是混合注意力：40 层里只有 **10 层是全注意力**
（`full_attention_interval = 4`），另外 30 层是线性注意力，KV 不随上下文增长。
KV 只算 10 层 × 2 KV head × 256 head_dim：

| 上下文 | KV f16 | KV q8_0 | KV q4_0 | 合计(q4_0，含 19.78G 权重) | 30G 卡 |
|---|---|---|---|---|---|
| 32k | 0.62 GB | 0.33 GB | 0.18 GB | 22.8 GB | ✅ |
| 64k | 1.25 GB | 0.66 GB | 0.35 GB | 23.0 GB | ✅ |
| 128k | 2.50 GB | 1.33 GB | 0.70 GB | 23.3 GB | ✅ |
| 256k（原生上限） | 5.00 GB | 2.66 GB | 1.41 GB | 24.0 GB | ✅ |
| **512k** | 10.00 GB | 5.31 GB | **2.81 GB** | **25.4 GB** | ✅ 紧但可行 |
| 1M | 20.00 GB | 10.62 GB | 5.62 GB | 28.3 GB | ⚠️ 极限 |

### 三档预设（Cell 1 只改这 4 个数）

```python
# ① 262144 — 原生上限，质量最好，不用改 rope
CTX_SIZE = 262144
ROPE_SCALING = ""; ROPE_SCALE = 0.0; YARN_ORIG_CTX = 0
KV_CACHE_TYPE = "q8_0"

# ② 524288（512k）— YaRN ×2，2×T4 的实用极限
CTX_SIZE = 524288
ROPE_SCALING = "yarn"; ROPE_SCALE = 2.0; YARN_ORIG_CTX = 262144
KV_CACHE_TYPE = "q4_0"
N_CPU_MOE = 4          # 留点余量，防长对话中途 OOM

# ③ 1048576（1M）— 能配出来，实际很难用（见下）
CTX_SIZE = 1048576
ROPE_SCALING = "yarn"; ROPE_SCALE = 4.0; YARN_ORIG_CTX = 262144
KV_CACHE_TYPE = "q4_0"
N_CPU_MOE = 12
```

Cell 5 会自动把这三个开关翻成 llama-server 参数：

```
--rope-scaling yarn --rope-scale 2.0 --yarn-orig-ctx 262144
```

> `KV_CACHE_TYPE` 用 `q4_0` 的前提是 `1b_setup_llama.ipynb` 编译时带了
> `-DGGML_CUDA_FA_ALL_QUANTS=ON`（本仓库默认带），否则量化 KV + FlashAttention 会报错或出乱码。

### 现实成本（2×T4）

- **首次 prefill 很贵**：512k token 全量过一遍，按实测 150–400 tok/s 大约 **20–60 分钟**；
  256k 约 10–25 分钟。之后同一条对话继续问，命中 KV 缓存就很快。
- **每轮都变长**：`--cache-reuse` 能复用前缀，但改了历史就得重算。
- **Kaggle 12 小时会话**跑不了几次 512k 的 prefill。
- 结论：**256k 是“好用”，512k 是“能跑”，1M 是“能配出来但别指望”。**

### 怎么验收 512k 真的没崩

开 yarn 之后必须实测位置外推质量，别信「跑起来了 = 好了」：

1. 启动后确认实际生效：

```python
import requests
p = requests.get(f"http://localhost:{8080}/props", timeout=30).json()
print("n_ctx =", p["default_generation_settings"]["n_ctx"])
```

2. 在 notebook 里造一个 **needle test**（把一句特征串塞进 40 万 token 的噪声里，再问它在哪）。
   能准确捞回来 = 位置编码没崩；答非所问 = yarn 没生效或被忽略，退回 262144。

3. 如果 yarn 参数被忽略（llama.cpp 对 mrope 模型偶有这种情况），日志里不会报错，
   只有 needle test 能暴露 —— 这就是为什么要测。



| Kaggle GPU | 显存 | 速度 |
|---|---|---|
| **2× T4 ✅** | 30 GB | ~15–20 tok/s，整模型上卡 |
| 1× P100 | 16 GB | ~6–9 tok/s，混合模式，建议 `N_CPU_MOE=12` |
| 1× T4 | 15 GB | 同 P100，必须 `N_CPU_MOE` |

---

## 排错

**`AssertionError: ❌ 数据集不存在 …` / `❌ 找不到任何 *.gguf`**
→ 权重 Dataset 没挂上，或挂上但 `DATASET_NAME` 写错。三种层级都会被自动扫描：
`/kaggle/input/datasets/<owner>/<slug>`、`/kaggle/input/<slug>`、`/kaggle/input/<owner>/<slug>`，
名字完全对不上时还会退化成「全盘找第一个 `*.gguf`」。
还不行就跑 **Cell 1b 挂载诊断**，它把 `/kaggle/input` 的真实目录树打出来，照着改名字即可。

**`quick tunnel provisioning failed with status 429: [10000] Tunnel request failed`**
→ Cloudflare 对**匿名快速隧道**按出口 IP 限流，Kaggle 是共享 IP，重开几次就 429。
现在的 Cell 6 会自动：cloudflared 重试 3 次（退避 30/60/90s）→ 降级 `localhost.run` →
`serveo` → `pinggy`（都免账号、走 ssh）→ 每个通道拿到 URL 后从公网回打 `/v1/models` 验证。
全失败也**不会终止 run**，`llama-server` 继续在 `localhost:8080` 跑着，过几分钟重跑 Cell 6 即可。

想彻底摆脱 429：用 named tunnel（固定域名）。

**一次性配置（本机操作一次即可）**

```powershell
winget install --id Cloudflare.cloudflared
cloudflared tunnel login                                  # 浏览器里选中你的域名并 Authorize
cloudflared tunnel create kaggle-llm                      # 记下 UUID
cloudflared tunnel route dns kaggle-llm llm.你的域名.com   # 建 DNS CNAME（等价于面板里加 Public Hostname）
cloudflared tunnel token kaggle-llm                       # 复制整串 eyJhIjoi...
```

然后到 Cloudflare Zero Trust → **Networks → Tunnels → kaggle-llm → Public Hostname**，
新增一条：Subdomain `llm`，Domain 选你的域名，Service Type **HTTP**，Service URL **localhost:8080**，Save。

**Kaggle 侧：只存两个 Secret，不用改 Cell 1**

Add-ons → Secrets 里添加并 Attach 到 notebook：

| Label | Value |
|---|---|
| `CF_TUNNEL_TOKEN` | 上面那串 `eyJhIjoi...` |
| `CF_PUBLIC_URL` | `https://llm.你的域名.com` |

Cell 6 会**自动**从 Kaggle Secrets 读这两个值（读不到就回落到快速隧道 + 备用通道）。
有 token 时它会跑 `cloudflared --no-autoupdate tunnel run --token ...`，然后**从公网回打
`https://你的域名/v1/models` 轮询 60 秒**，通了才打印 URL。域名固定，以后客户端一直用它。
注意：固定的是 URL，不是服务本身；Kaggle session 结束服务照样停，下次重跑 Cell 6 同一个域名就回来了。

**`error while loading shared libraries: libcudart.so.12`**
→ llama.cpp 的 CUDA 构建在运行时要 `libcudart.so.12` / `libcublas.so.12` / `libcublasLt.so.12`。
Kaggle 镜像里这些文件通常**在**，但没进 `LD_LIBRARY_PATH`，动态链接器就找不到。
**Cell 0（环境引导）**会自动全盘定位它们、缺的用 `pip install nvidia-cuda-runtime-cu12 nvidia-cublas-cu12` 补上，
再拼出共用的 `ENV`。所以顺序永远是 **Cell 0 → Cell 1 → Cell 3 → Cell 5**。

**`NameError: name 'time' is not defined` / `'requests' is not defined`**
→ 跳着跑 cell。Kaggle 的 cell 共享全局命名空间，只认「跑过的」。
重跑 Cell 0（它 import 了 time / datetime / requests），或老老实实从上往下跑。

**`FileNotFoundError: /kaggle/working/llama-server`**
→ `/kaggle/working` **每个新 session 都是空的**（重启 kernel 也算）。每次开 notebook 都必须
按顺序跑：Cell 0 → Cell 1 → Cell 3（拷贝二进制）→ Cell 5（启动）。跳过 Cell 3 直接启动就是这个错。
现在 Cell 5 里已经加了前置检查，会直接告诉你「先跑 Cell 3」。

**`Dataset not found`**
→ Input 里两个 Dataset 都要挂：`qwen36-35b-a3b-uncensored-gguf` + `llama-cpp-bin`。

**服务起来但吐乱码**
→ 多半是量化 KV + FlashAttention 的编译开关没带。重跑 `1b_setup_llama.ipynb`。
急用可以先 `KV_CACHE_TYPE = ""` 回退 f16。

**502 Bad Gateway**
→ 服务进程死了。看 Cell 5 打印的日志尾巴，先降 `CTX_SIZE`，再试 `N_CPU_MOE`。

**仍偶尔拒答**
→ 顺序试：`--retries` 调大（客户端已默认 2）→ `PRESENCE_PENALTY = 0.8` →
`PRESET = "B"`（Aggressive）→ 检查 Cell 7 模板审计。

**自检显示 3/5 以上拒答**
→ 权重没换成功。看 Cell 1 打印的 `来源仓库`，如果不是 abliterated / heretic / uncensored，
说明挂了旧 Dataset，回 Step 1 重跑。

**回答越来越短、越来越飘**
→ `PRESENCE_PENALTY` 被调太高了。回 `1.0`，别用原版的 `1.5`。

---

## 上传到你自己的 GitHub

```bash
cd kaggle-llm-server-uncensored
git init
git add .
git commit -m "uncensored Qwen3.6-35B-A3B Kaggle server"
git branch -M main
git remote add origin https://github.com/<你的用户名>/kaggle-llm-server-uncensored.git
git push -u origin main
```

`.gitignore` 已经排除 `*.zip`、`.ipynb_checkpoints/`、`__pycache__/`。

---

## License

代码 MIT。权重遵循各自上游许可证（heretic / abliterated 版本继承 Qwen3.6 的 Qwen License，
微调权重的附加条款见对应 HF 仓库卡片）。
