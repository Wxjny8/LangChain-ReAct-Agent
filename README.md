# LangChain ReAct Agent · 扫地机器人智能客服

**LangChain + LangGraph ReAct Agent + RAG (Chroma) + DeepSeek + BGE Embedding**

---

## 一、原生框架功能

| 模块 | 说明 |
|------|------|
| **ReAct Agent** | Thought → Action → Observation 循环，模型自主推理并调用工具 |
| **RAG 检索增强** | Chroma 向量库 + BGE Embedding (512维)，txt/pdf 混合加载，MD5 去重 |
| **多工具调用** | RAG 检索 / 天气查询 / 用户定位 / 月度数据 / 报告生成 |
| **动态提示词切换** | 普通问答 / 报告生成 两套 System Prompt 自动切换 |
| **流式对话** | Streamlit 逐字流式输出，Agent 推理过程可见 |
| **配置解耦** | `.env` 环境变量优先覆盖 YAML 默认值 |

### 项目结构

```
├── agent/                  # Agent 核心
│   ├── react_agent.py      #   StateGraph ReAct Agent（手写图编排）
│   └── tools/
│       ├── agent_tools.py  #   7 个工具函数（RAG/天气/用户/报告）
│       └── middleware.py   #   函数式中间件（工具监控/动态提示词）
├── rag/                    # RAG 检索增强
│   ├── hybrid_retriever.py #   混合检索引擎（BM25 + Chroma 双路融合）
│   ├── vector_store.py     #   Chroma 向量库 + MD5 去重 + 相似度过滤
│   └── rag_service.py      #   检索→过滤→LLM 总结
├── model/
│   └── factory.py          #   模型工厂 (ChatOpenAI + BGEEmbeddings)
├── config/                 # YAML 默认配置（可被 .env 覆盖）
├── prompts/                # System Prompt 模板（3 个场景）
├── utils/                  # 工具函数
│   ├── config_handler.py   #   统一配置加载（.env > YAML）
│   ├── chat_store.py       #   SQLite 会话持久化
│   ├── file_handler.py     #   文件处理（MD5/PDF/TXT 加载）
│   ├── logger_handler.py   #   统一分级日志
│   ├── path_tool.py        #   绝对路径工具
│   └── prompt_loader.py    #   提示词加载
├── data/                   # 知识库文档（扫地机器人 .txt/.pdf）
├── app.py                  # Streamlit 入口（侧边栏会话管理 + 参数面板）
├── rebuild_vectordb.py     # 一键重建向量库（含逐文件调试日志）
├── eval_agent.py           # 离线评测脚本（批量用例 + 指标采集 + JSON 输出）
├── requirements.txt
└── .env.example
```

---

## 二、本人二次开发优化点

### 1. 模型层替换
- **DeepSeek API 接入**：去除阿里云百炼 dashscope 依赖，改用 `langchain-openai` 对接 DeepSeek 兼容接口 (deepseek-chat)
- **本地 BGE Embedding**：DeepSeek 无 Embedding API，替换为本地 `BAAI/bge-small-zh-v1.5` (512维)，通过 `sentence-transformers` 加载，支持 `HF_ENDPOINT` 国内镜像
- **API 超时保护**：`timeout=45, max_retries=2`，防止 HTTP 请求无限挂起导致前端卡死
- **模型 bind_tools**：手动 StateGraph 必须显式 `chat_model.bind_tools(tools)`，否则模型只输出文本不调用工具

### 2. RAG 增强
- **混合检索 (Hybrid Retriever)**：`rank_bm25` 关键词检索 + Chroma 向量检索双路召回 → 分数归一化 → MD5 去重融合，`.env` 中 `HYBRID_RETRIEVE_ENABLE=true/false` 可插拔切换，不改动外部调用接口
- **相似度阈值过滤**：`RAG_SIMILARITY_THRESHOLD=0.5`，低于阈值的检索片段直接丢弃，减少无关内容缓解幻觉
- **MD5 文档哈希校验**：文件级 MD5 去重，修改文档后重建脚本提示清理缓存
- **一键重建脚本**：`python rebuild_vectordb.py`，逐文件调试日志，0 文档时红色警告
- **前端溯源面板**：Streamlit 折叠面板展示每次检索的来源文档和相似度
- **BM25 语料自动同步**：启动时从 Chroma 构建 BM25 索引，新文档入库自动重建

### 3. Agent 加固
- **最大工具调用轮次配置化**：`AGENT_MAX_ITERATIONS=5`，超过上限终止推理并提示
- **System Prompt 增强**：新增"无资料不编造"、"售后场景强约束"、"强制 RAG 优先检索"3 条规则
- **温度参数可调节**：侧边栏实时调整 LLM temperature
- **多轮对话支持**：`execute_stream` 支持 `chat_history` 参数注入历史上下文

### 4. 工程化
- **极简配置解耦**：所有参数迁移至 `.env`（22 项配置），YAML 保留默认值，`.env` 优先覆盖
- **SQLite 会话持久化**：多份会话保存在 `data/chat_history.db`，程序启动自动建表，页面刷新/重启不丢失对话
- **Streamlit 控制面板**：侧边栏顶部会话管理（新建/删除/切换）+ 参数面板（top_k / temperature / 相似度阈值 / 最大迭代轮次）+ RAG 溯源面板
- **离线评测脚本**：`python eval_agent.py`，14 条内置用例（3 类），日志拦截器采集工具调用/RAG 触发/耗时，控制台统计报告 + `eval_result.json` 输出
- **统一分级日志**：控制台 INFO + 文件 DEBUG，按天滚动

### 5. 代码整洁
- 删除全部废弃注释、冗余导入、注释掉的测试代码
- 统一 Python 类型注解
- `with` 语句管理文件句柄
- `os.path.splitext` 精确匹配文件扩展名，兼容 Windows/Linux 路径分隔符

---

## 三、踩坑记录 & Bug 修复

| # | 问题 | 根因 | 解决方案 |
|---|------|------|----------|
| 1 | `pip install` 报依赖冲突 | `langchain-openai==0.2.14` 要求 `langchain-core>=0.3.27`，但项目固定 `0.3.18` | 升级到 `langchain-core>=0.3.49,<0.4.0` |
| 2 | `chroma-hnswlib` 无 Windows cp312 wheel | chromadb 内置 C++ 扩展无预编译 wheel | 移除 `--only-binary`，允许 setuptools 源码编译 |
| 3 | `ImportError: create_agent` | langgraph 0.2.x 废弃 `langchain.agents.create_agent` 及全部 middleware 装饰器 API | 手写 `StateGraph` + `ToolNode` 替代，middleware 改为函数式调用 |
| 4 | 模型只输出文本不调用工具 | 手动 `StateGraph` 中 `chat_model` 未 `bind_tools()` | 添加 `self.model = chat_model.bind_tools(tools)` |
| 5 | Streamlit 卡死不报错 | `ChatOpenAI` 无 `timeout`，HTTP 无限挂起 | `timeout=45, max_retries=2` + `_agent_node` try/except |
| 6 | DeepSeek Embedding 返回 404 | DeepSeek 不提供 Embedding API | 替换为本地 `BAAI/bge-small-zh-v1.5` (sentence-transformers) |
| 7 | BM25 语料未初始化 | `HybridRetriever.__init__` 和 `retrieve()` 均未自动构建语料 | `VectorStoreService.__init__` 中调用 `build_corpus()` + `retrieve()` 惰性补救 |
| 8 | 向量库重建后集合为空 | 文件扫描正常但 `add_documents` 异常被 `except` 吞掉，无分步调试日志 | 逐文件 `[DEBUG rebuild]` 打印 + 汇总统计 + 0 文档红色 ❌ 警告 |
| 9 | `listdir_with_allowed_type` 目录不存在时返回允许类型元组而非空元组 | `return allowed_types` 应返回 `return ()` | 改为 `os.path.splitext` 精确匹配 + 文件存在性检查 |

---

## 四、完整知识库更新部署流程

### 环境要求
- Windows / Linux + Python 3.12
- DeepSeek API Key ([platform.deepseek.com](https://platform.deepseek.com))

### 1. 安装依赖
```bash
git clone <repo-url>
cd LangChain-ReAct-Agent
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/macOS
pip install -r requirements.txt
```

### 2. 配置环境变量
```bash
copy .env.example .env       # Windows
# cp .env.example .env       # Linux/macOS
notepad .env                 # 填入 DEEPSEEK_API_KEY
```

国内用户设置 Hugging Face 镜像（下载 BGE 模型用）：
```bash
set HF_ENDPOINT=https://hf-mirror.com       # Windows CMD
# $env:HF_ENDPOINT="https://hf-mirror.com"  # PowerShell
```

### 3. 初始化向量库
```bash
python rebuild_vectordb.py
# 或
python -c "from rag.vector_store import VectorStoreService; VectorStoreService().load_document()"
```

### 4. 启动应用
```bash
streamlit run app.py
```
浏览器打开 `http://localhost:8501`

### 5. 开发者评测
```bash
python eval_agent.py
# 输出控制台统计报告 + eval_result.json
```

### 6. 更新知识库
```bash
# 1. 向 data/ 目录添加/修改 .txt 或 .pdf 文件
# 2. 删除旧的 .txt/.pdf 文件（如有）
# 3. 运行重建脚本：
python rebuild_vectordb.py
# 4. 重启 Streamlit
```

### 7. 测试用例

| 输入 | 预期行为 |
|------|----------|
| `扫地机器人有哪些主要功能？` | 调用 rag_summarize → 混合检索 → 总结回答 |
| `机器人无法回充怎么处理？` | RAG 检索故障排查 → 给出排障步骤 |
| `给我生成我的使用报告` | 多工具调用链 → 报告生成提示词切换 |
| `你好` | 直接回复，不调用工具 |

---

## 五、配置项速查

`.env` 全部配置项及默认值：

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `DEEPSEEK_API_KEY` | - | **必填**，DeepSeek API Key |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com/v1` | API 地址 |
| `DEEPSEEK_CHAT_MODEL` | `deepseek-chat` | 对话模型名 |
| `EMBEDDING_MODEL_NAME` | `BAAI/bge-small-zh-v1.5` | 本地嵌入模型 |
| `HF_ENDPOINT` | - | HuggingFace 镜像（国内用 `https://hf-mirror.com`） |
| `CHROMA_TOP_K` | 3 | 检索返回片段数 |
| `CHROMA_CHUNK_SIZE` | 200 | 文本分块大小 |
| `CHROMA_CHUNK_OVERLAP` | 20 | 分块重叠字符数 |
| `RAG_SIMILARITY_THRESHOLD` | 0.5 | 相似度过滤阈值 |
| `HYBRID_RETRIEVE_ENABLE` | true | 混合检索开关 |
| `AGENT_MAX_ITERATIONS` | 5 | 最大工具调用轮次 |
| `LLM_TEMPERATURE` | 0.7 | 模型温度 |
| `LLM_TIMEOUT` | 45 | API 超时（秒） |
| `LLM_MAX_RETRIES` | 2 | 失败重试次数 |

---

## License

MIT
