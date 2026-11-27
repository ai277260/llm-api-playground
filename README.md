# LLM API Playground

一个基于 Python、FastAPI、Pydantic v2 和官方 OpenAI/Anthropic SDK 的多供应商 LLM Playground，支持对话、流式响应、结构化输出、工具调用、Embedding 与 SQLite 调用日志。

## 项目结构

```text
playground/
├── adapters/       # 供应商 SDK 适配与字段映射
├── api/            # FastAPI 路由
├── core/           # 工具循环、结构化输出、parsing.py
├── embeddings/     # Embedding 与余弦相似度
├── examples/       # 可运行示例
├── logging_/       # SQLite 调用日志
└── tests/          # mock 测试，包括 tests/test_api.py
docs/comparison.md  # 供应商字段映射说明
```

## 安装与运行

需要 Python 3.11+。

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

设置 `OPENAI_API_KEY` 和/或 `ANTHROPIC_API_KEY` 环境变量，从仓库根目录启动：

```sh
uvicorn playground.api.app:app --reload
```

启动时自动创建 SQLite 表。可用 `PLAYGROUND_DB` 设置数据库文件路径。

## HTTP 示例

```sh
curl http://localhost:8000/chat -H 'Content-Type: application/json' -d '{"provider":"openai","model":"gpt-4o-mini","messages":[{"role":"user","content":"Hello"}]}'
curl http://localhost:8000/chat/stream -H 'Content-Type: application/json' -d '{"provider":"openai","model":"gpt-4o-mini","messages":[{"role":"user","content":"Hello"}]}'
curl http://localhost:8000/chat/structured -H 'Content-Type: application/json' -d '{"provider":"openai","model":"gpt-4o-mini","messages":[{"role":"user","content":"Return count 2"}],"schema":{"type":"object","properties":{"count":{"type":"integer"}},"required":["count"]}}'
curl http://localhost:8000/embeddings -H 'Content-Type: application/json' -d '{"provider":"openai","model":"text-embedding-3-small","dimensions":256,"texts":["hello","world"]}'
curl http://localhost:8000/similarity -H 'Content-Type: application/json' -d '{"left":[1,0],"right":[0.8,0.2]}'
```

四个 Python 示例可用 `--mock` 运行，无需 API key，例如 `python -m playground.examples.example_chat --mock`；其他脚本为 `example_stream`、`example_tool_call` 和 `example_embedding`。不带 `--mock` 时需要设置 `OPENAI_API_KEY`。

## 术语表

| 术语 | 含义 |
|---|---|
| message | 带有内容和发言角色的一条对话记录。 |
| role | 发言方标签，如 `system`、`user`、`assistant` 或工具。 |
| tool call | 模型要求调用指定本地函数及参数。 |
| tool result | 本地函数执行结果，通过 call ID 关联原请求。 |
| stream | 模型生成时逐段异步交付文本。 |
| usage | 输入、输出及总 token 用量。 |

## 供应商差异

| 能力 | OpenAI | Anthropic |
|---|---|---|
| 工具字段 | `tool_calls[].id`、`function.name/arguments`；结果用 `tool_call_id`。 | `tool_use.id/name/input`；结果用 user 消息中的 `tool_result.tool_use_id`。 |
| 流式事件 | Chat Completions chunks，文本在 `choices[].delta.content`。 | Messages `text_stream`，完成消息含 usage。 |
| usage 字段 | `prompt_tokens`、`completion_tokens`、`total_tokens`。 | `input_tokens`、`output_tokens`，total 由两者相加。 |
| Embedding | `text-embedding-3-small`，默认 1536 维，可传 `dimensions`。 | 官方 SDK 没有 Embedding 接口。 |

详见 [docs/comparison.md](docs/comparison.md)。

## 测试

```sh
python -m pytest -q
```

所有测试均 mock，零真实网络请求。

## 已知限制

- Anthropic 官方 SDK 没有 embedding 端点，Embedding 功能使用 OpenAI。
- Anthropic Messages 没有在此实现中提供原生 JSON Schema 约束；返回值由 Pydantic 本地校验。
- 并发流式调用需要在同一 adapter 实例外部隔离 `StreamState`，每次流应传入独立状态对象。
