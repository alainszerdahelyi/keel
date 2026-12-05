# Keel

[![tests](https://github.com/alainszerdahelyi/keel/actions/workflows/test.yml/badge.svg)](https://github.com/alainszerdahelyi/keel/actions/workflows/test.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A code-first, deterministic AI agent framework for TypeScript and Node.js. Like a keel under a boat, it keeps agents on course: typed in and out, inside a hard budget, and on the record.

> **Status: MVP.** The full test suite runs offline against `MockProvider`. The Anthropic adapter has also run live against the Claude API with the bundled example (claude-opus-5-5, 5 tickets, 7 calls, cost recorded to the list price including prompt-cache reads and writes). The Ollama adapter has run live too, with gemma4:e4b on a Mac mini: in `LIVE=1 CHAOS=1` mode it served the first step of a ticket and Claude finished the same conversation. The OpenAI adapter has not yet been run against a live endpoint.

There's no visual builder and no chain-of-chains abstraction. An agent is a class with a Zod contract, a set of typed tools and a hard budget. Every call it makes is retried, can fall back to another provider, and gets cached and priced in USD. Each step lands in an audit log you can query.

```
Agent ──► LLMBridge ──► cache? ──► Anthropic ──(fail)──► OpenAI ──(fail)──► Ollama
  │           │                       ▲ retries, timeout, circuit breaker per provider
  │           └──────────────► AuditLogger ──► JSONL · SQLite · memory/JSON report
  └─ Memory (token-bounded window + long-term recall)
```

## Requirements

- Node.js 22.5 or later. The SQLite sink and cache use the built-in `node:sqlite`, which prints an `ExperimentalWarning` on Node 22.
- TypeScript 5.x or 7.x, ESM (`"type": "module"`).

Install from GitHub (not published to npm yet; the build runs on install):

```bash
npm install github:alainszerdahelyi/keel
```

Or work on the repo itself:

```bash
git clone https://github.com/alainszerdahelyi/keel.git && cd keel
npm install
npm test            # 88 unit tests
npm run typecheck   # strict tsc over src, tests, examples
npm run example     # offline demo, no API key needed, $0
npm run build       # emits dist/
```

## Quick start

```ts
import { z } from "zod";
import { Agent, AnthropicProvider, AuditLogger, defineTool, JsonlFileSink, LLMBridge, OllamaProvider } from "keelagent";

const lookupOrder = defineTool({
  name: "lookup_order",
  description: "Fetch an order by id",
  input: z.object({ orderId: z.string() }),
  handler: async ({ orderId }) => db.orders.find(orderId), // args are typed from the schema
});

const logger = new AuditLogger({ sinks: [new JsonlFileSink("audit/events.jsonl")] });

const bridge = new LLMBridge({
  providers: [
    new AnthropicProvider({ model: "claude-opus-5-5" }),   // primary
    new OllamaProvider({ model: "llama3.2" }),             // local fallback
  ],
  logger,
});

const agent = new Agent({
  name: "support",
  systemPrompt: "You are a support agent. Look the order up before answering.",
  input: z.object({ message: z.string() }),
  output: z.object({ reply: z.string(), escalate: z.boolean() }),
  tools: [lookupOrder],
  bridge,
  logger,
  budget: { maxCostUsd: 0.05, maxTokens: 50_000, maxSteps: 8 },
});

const { output, usage } = await agent.run({ message: "Where is A-1001?" });
//      ^? { reply: string; escalate: boolean }  (validated, not just typed)
console.log(output.reply, `$${usage.costUsd}`);
await logger.close(); // flush buffered audit events before exit
```

## Core concepts

### Agent (`src/core/Agent.ts`)

An agent is an explicit state machine:

```
idle → validating_input → calling_llm ⇄ executing_tools → validating_output → completed
                                    (any state) → failed
```

Each transition is checked against a fixed table, returned in `result.transitions` and logged.

- **Typed I/O.** The input is parsed with its Zod schema before anything is spent. The output schema becomes a reserved `final_answer` tool. The model's answer is validated, and a failure goes back to the model as a tool error so it can repair it (`maxOutputRepairs`, default 2). A schema that isn't an object (such as `z.array(...)`) is wrapped and unwrapped for you. If the model answers in JSON text instead of calling the tool, that's accepted too.
- **Tools.** `defineTool` infers the handler's argument types from Zod. Arguments are validated before the handler runs. Calls from one turn run in parallel, each with a timeout (`timeoutMs`, default 30s). Oversized results are truncated (`maxToolResultTokens`). Unknown tools, invalid arguments, timeouts and exceptions all come back to the model as error results, so the run keeps going.
- **Budgets** (`budget`):
  - `maxSteps` caps LLM calls per run (default 10).
  - `maxTokens` caps total input + output tokens per run.
  - `maxCostUsd` caps USD per run. Before each call, the agent estimates the input and prices it at the worst case across every configured provider. It then lowers `max_tokens` so the call can't exceed what's left. If even a minimal call won't fit, it throws `BudgetExceededError` without calling the provider. After each call it uses the real reported usage and stops if a provider over-reported.
  - With a cost budget and a model that has no registered price, it throws `UnknownPricingError` instead of guessing.
- **Errors.** Everything thrown is an `KeelError` subclass with a stable `code`: `BudgetExceededError`, `SchemaValidationError`, `AllProvidersFailedError`, `RefusalError`, `UnknownPricingError`. Errors that end a run carry `error.run`, which holds the run ID, steps and what was spent.
- **Safety with truncated output.** If a response hits the output limit, its tool calls are never executed, because they may be incomplete.

### LLMBridge (`src/core/LLMBridge.ts`)

| Feature | Behaviour |
|---|---|
| Cache | In-memory LRU with TTL by default (`InMemoryResponseCache`), or persistent `SqliteResponseCache.open(path)`. The key is a SHA-256 of the canonicalized request and doesn't depend on the provider. Hits cost $0. Refusals and truncated responses aren't cached. Disable with `cache: false`, or per call with `{ cache: false }`. |
| Retries | Only for retryable errors (408, 409, 429, 5xx, network, timeout). Backoff is exponential without jitter, so runs are reproducible, and it honors `retry-after` up to `maxDelayMs`. |
| Fallback | If a provider fails (non-retryable error, or retries used up), the next one takes over. When all of them fail, `AllProvidersFailedError` lists every attempt. |
| Timeouts | Per attempt (`timeoutMs`, default 120s). A timeout counts as retryable. |
| Circuit breaker | After `failureThreshold` failed calls in a row, a provider is skipped for `cooldownMs`. If every provider's circuit is open, all of them are tried anyway. |
| Cancellation | If the caller's `AbortSignal` fires, the bridge stops at once and doesn't fall back. |
| Cost | `response.costUsd` comes from `PricingTable`, using the model that actually answered. |

### Providers (`src/providers/`)

| Provider | Transport | Notes |
|---|---|---|
| `AnthropicProvider` | Official `@anthropic-ai/sdk` | Defaults to `claude-opus-5-5`. Credentials come from `ANTHROPIC_API_KEY` or `ant auth login`. SDK retries are off because the bridge handles them. Automatic prompt caching is on by default. Anthropic's server-side refusal fallback (`fallbacks: "default"`) is also on by default; turn it off with `serverSideFallback: false`. Native content blocks, including thinking blocks, are replayed unchanged on later turns. `effort` is optional. |
| `OpenAIProvider` | `fetch`, Chat Completions | Works with any compatible endpoint through `baseUrl`. Register a price for your model with `PricingTable`. |
| `OllamaProvider` | `fetch`, `/api/chat` | Uses `temperature: 0` and a fixed seed for reproducibility. Free in the pricing table. |
| `MockProvider` (`keelagent/testing`) | none | Scripted, deterministic responses for tests and offline development. `withFailures()` injects outages. |

To add a provider, implement `LLMProvider.complete(request, { signal })` and throw `ProviderError` with the correct `retryable` flag.

### Memory (`src/core/Memory.ts`)

- **`ShortTermMemory`** is the conversation window. When it exceeds `maxTokens`, the oldest messages are dropped first. Rules:
  - The first message, the task, stays pinned.
  - An assistant tool call is never separated from its tool results, so the trimmed history is valid for every provider.
  - Once anything has been trimmed, provider-native payloads such as Anthropic thinking blocks are removed from the window. They're only valid in the unedited conversation that produced them.
  - The agent uses it automatically (`memory.maxContextTokens`, default 100k).
- **`InMemoryLongTermStore`** ranks entries with BM25 keyword matching. There are no embeddings and no network calls, so the same query always returns the same result. `recallAsContext()` renders the hits as a block that never exceeds its token budget. Pass `memory: { longTerm: store }` to an agent and relevant entries are prepended to the task. For semantic search, implement `LongTermStore` on top of your vector database.

Token counts for budgeting and trimming use a deterministic estimate of about 4 characters per token (`heuristicCounter`). You can plug in your own `TokenCounter`. Spend is always recorded from the usage the provider reports.

### AuditLogger (`src/monitoring/AuditLogger.ts`)

Each event has a sequence number, a timestamp, the run ID, the agent, the step, the provider and model, input and output tokens, the USD cost, the latency and a `data` payload.

| Event | When |
|---|---|
| `run.start` / `run.end` | Start and end of a run, with final usage and status |
| `state.transition` | Each state machine step |
| `llm.request` / `llm.response` / `llm.error` | Each provider attempt, with the prompt and completion when `logContent` is on (the default) |
| `llm.fallback` / `circuit.open` / `cache.hit` | Resilience decisions |
| `tool.call` / `tool.result` | Tool arguments, result, latency and error flag |
| `budget.exceeded` | Which limit was hit, and by how much |

Sinks:

- `JsonlFileSink(path)` is buffered and append-only.
- `SqliteSink.open(path)` writes to the `audit_events` table, indexed by `run_id`.
- `MemorySink` is bounded, and `exportJson(path)` writes a JSON report that includes a `summary`.

`summarize(events)` gives totals per provider and model.

For compliance:

- `redact: (s) => …` masks personal data in every string before it reaches a sink.
- `logContent: false` records metadata only.
- If a sink fails, the agent isn't affected. The failure is counted in `logger.sinkErrors`.

```sql
-- e.g. cost per agent per day from the SQLite sink
SELECT agent, date(ts) AS day, round(sum(cost_usd), 4) AS usd, sum(input_tokens + output_tokens) AS tokens
FROM audit_events WHERE type = 'run.end' GROUP BY agent, day;
```

## Example

`examples/customer-support.ts` is a support agent with a mock order-database tool and a typed reply. It runs five tickets:

1. The primary (Anthropic) returns HTTP 529 twice, so the bridge falls back to Ollama for that call, and the primary handles the next step.
2. A delayed order is escalated.
3. The same ticket again is served entirely from cache at $0.
4. An unknown order: the tool error goes back to the model, which escalates.
5. A $0.005 budget stops the run before a call it can't afford.

It ends with an audit summary and writes `audit/customer-support.jsonl` and `audit/customer-support-report.json`.

```bash
npm run example                 # offline, deterministic
LIVE=1 npm run example          # real Anthropic + local Ollama (OLLAMA_MODEL, default llama3.2)
LIVE=1 CHAOS=1 npm run example  # live, with the first Anthropic calls forced to fail
```

## Project layout

```
src/
  core/        Agent, LLMBridge, Memory, cache, pricing, tokens, errors, types
  providers/   AnthropicProvider, OpenAIProvider, OllamaProvider
  monitoring/  AuditLogger + sinks
  testing/     MockProvider, withFailures, callTool/finalAnswer helpers
tests/         vitest suites (agent, bridge, memory, providers, audit, cache, pricing)
examples/      customer-support.ts
```

## Known limits of this MVP

- There's no streaming yet. Calls are non-streaming, so keep `maxOutputTokensPerCall` modest (the default is 4096).
- The OpenAI adapter is tested against recorded response shapes only, not a live endpoint.
- Default prices cover Anthropic models (standard list prices as of 2026-12), including Haiku 5.5's higher rates for prompts over 100k tokens. Batch, fast mode, US-only inference and 1-hour cache writes are not modelled; register your own prices for those and for other providers.
- Agents don't keep conversation state between `run()` calls. For memory across runs, use a `LongTermStore`.

## License

[MIT](LICENSE) © 2026 Alain Szerdahelyi
