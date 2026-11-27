# Provider comparison and field mappings

Chat uses OpenAI Chat Completions and Anthropic Messages. Provider-specific data is converted at the adapter boundary to normalized `ToolCall(id, name, arguments)`, `ToolResult(call_id, name, content)`, and `Usage(input, output, total)` values. The core agent loop executes all calls from a response concurrently, then gives the whole result batch to the adapter for provider-specific serialization.

## Tool call mapping

| Normalized | OpenAI Chat Completions | Anthropic Messages |
|---|---|---|
| Call ID | `tool_calls[].id` | `tool_use.id` |
| Name | `tool_calls[].function.name` | `tool_use.name` |
| Arguments | JSON decode of `function.arguments` | `tool_use.input` |
| Assistant continuation | Original assistant message with tool call objects | Assistant content blocks including `tool_use` |
| Result correlation | Tool message `tool_call_id` | `tool_result.tool_use_id` |
| Result content | Tool message `content` | `tool_result.content` in following user message |

The OpenAI adapter appends one tool-role message per result. The Anthropic adapter appends assistant content blocks followed by a user message containing all `tool_result` blocks.

## Streaming and usage

OpenAI `chat.completions.create(stream=True)` yields chunks; text comes from `choices[].delta.content`. The request enables `stream_options.include_usage`, mapping `prompt_tokens` → `input`, `completion_tokens` → `output`, `total_tokens` → `total`.

Anthropic `client.messages.stream` yields text via `text_stream`; after completion, the final message maps `usage.input_tokens` → `input`, `usage.output_tokens` → `output`, and calculates `total` as their sum. The final raw provider payload is preserved for logs.

## Structured output

OpenAI receives Pydantic's JSON Schema through the Chat Completions JSON Schema response format. Anthropic Messages does not get a native schema enforcement parameter here; its text is parsed and validated locally. Both paths use Pydantic shape validation and return validation summaries to the model up to three attempts. A JSON Markdown fence is stripped before validation.

## Embeddings

OpenAI `text-embedding-3-small` defaults to 1536 dimensions and accepts the optional `dimensions` shortening parameter. Anthropic's official SDK does not provide embeddings, so this application exposes OpenAI as the embedding provider rather than asserting Anthropic support or silently routing to a different vendor. Cosine similarity is computed with NumPy.
