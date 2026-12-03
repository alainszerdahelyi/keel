import Anthropic from "@anthropic-ai/sdk";
import { describe, expect, it } from "vitest";
import { ProviderError } from "../src/core/errors.js";
import type { LLMRequest } from "../src/core/types.js";
import { AnthropicProvider, type AnthropicMessagesClient } from "../src/providers/AnthropicProvider.js";
import { OllamaProvider } from "../src/providers/OllamaProvider.js";
import { OpenAIProvider } from "../src/providers/OpenAIProvider.js";

const req: LLMRequest = {
  system: "sys",
  maxOutputTokens: 500,
  tools: [{ name: "lookup", description: "d", inputSchema: { type: "object", properties: { id: { type: "string" } } } }],
  messages: [
    { role: "user", content: "hi" },
    { role: "assistant", content: "checking", toolCalls: [{ id: "t1", name: "lookup", arguments: { id: "1" } }, { id: "t2", name: "lookup", arguments: { id: "2" } }] },
    { role: "tool", toolCallId: "t1", name: "lookup", content: "r1" },
    { role: "tool", toolCallId: "t2", name: "lookup", content: "r2", isError: true },
  ],
};

function fakeClient(respond: (params: Anthropic.Beta.MessageCreateParamsNonStreaming) => Anthropic.Beta.BetaMessage | Promise<never>) {
  const calls: Anthropic.Beta.MessageCreateParamsNonStreaming[] = [];
  const client: AnthropicMessagesClient = {
    beta: { messages: { create: async (p) => { calls.push(p); return respond(p); } } },
  };
  return { client, calls };
}

const message = (over: Partial<Anthropic.Beta.BetaMessage>): Anthropic.Beta.BetaMessage =>
  ({
    id: "msg_1", type: "message", role: "assistant", model: "claude-opus-5-5", stop_reason: "end_turn",
    content: [{ type: "text", text: "hello" }],
    usage: { input_tokens: 10, output_tokens: 5, cache_read_input_tokens: 3, cache_creation_input_tokens: 2 },
    ...over,
  }) as Anthropic.Beta.BetaMessage;

describe("AnthropicProvider", () => {
  it("builds Messages API params: tool results grouped, fallback + caching on by default", async () => {
    const { client, calls } = fakeClient(() => message({}));
    await new AnthropicProvider({ client, effort: "low" }).complete(req);
    const p = calls[0]!;
    expect(p.model).toBe("claude-opus-5-5");
    expect(p.max_tokens).toBe(500);
    expect(p.system).toBe("sys");
    expect(p.betas).toEqual(["server-side-fallback-2026-07-01"]);
    expect(p.fallbacks).toBe("default");
    expect(p.cache_control).toEqual({ type: "ephemeral" });
    expect(p.output_config).toEqual({ effort: "low" });
    expect(p.tools?.[0]).toMatchObject({ name: "lookup", input_schema: { type: "object" } });
    expect(p.messages).toEqual([
      { role: "user", content: "hi" },
      { role: "assistant", content: [
        { type: "text", text: "checking" },
        { type: "tool_use", id: "t1", name: "lookup", input: { id: "1" } },
        { type: "tool_use", id: "t2", name: "lookup", input: { id: "2" } },
      ] },
      { role: "user", content: [
        { type: "tool_result", tool_use_id: "t1", content: "r1" },
        { type: "tool_result", tool_use_id: "t2", content: "r2", is_error: true },
      ] },
    ]);
  });

  it("can disable server-side fallback and prompt caching", () => {
    const { client } = fakeClient(() => message({}));
    const p = new AnthropicProvider({ client, serverSideFallback: false, promptCaching: false }).buildParams(req);
    expect(p).not.toHaveProperty("betas");
    expect(p).not.toHaveProperty("fallbacks");
    expect(p).not.toHaveProperty("cache_control");
  });

  it("replays its own native content blocks unchanged", () => {
    const raw = [{ type: "thinking", thinking: "", signature: "sig" }, { type: "text", text: "a" }];
    const { client } = fakeClient(() => message({}));
    const p = new AnthropicProvider({ client }).buildParams({
      maxOutputTokens: 1,
      messages: [{ role: "user", content: "q" }, { role: "assistant", content: "a", providerData: { provider: "anthropic", raw } }],
    });
    expect(p.messages[1]).toEqual({ role: "assistant", content: raw });
  });

  it("maps the response: text, tool calls, usage, stop reason, actual model", async () => {
    const { client } = fakeClient(() =>
      message({
        model: "claude-opus-4-8",
        stop_reason: "tool_use",
        content: [
          { type: "thinking", thinking: "", signature: "s" },
          { type: "text", text: "let me check" },
          { type: "tool_use", id: "tu1", name: "lookup", input: { id: "9" } },
        ] as Anthropic.Beta.BetaContentBlock[],
      }),
    );
    const res = await new AnthropicProvider({ client }).complete(req);
    expect(res).toMatchObject({
      text: "let me check",
      toolCalls: [{ id: "tu1", name: "lookup", arguments: { id: "9" } }],
      stopReason: "tool_use",
      model: "claude-opus-4-8",
      usage: { inputTokens: 10, outputTokens: 5, cacheReadTokens: 3, cacheWriteTokens: 2 },
    });
    expect(res.providerData?.provider).toBe("anthropic");
  });

  it.each([
    ["refusal", "refusal"],
    ["max_tokens", "max_tokens"],
    ["model_context_window_exceeded", "max_tokens"],
    ["stop_sequence", "end_turn"],
    ["pause_turn", "other"],
  ] as const)("maps stop_reason %s -> %s", async (from, to) => {
    const { client } = fakeClient(() => message({ stop_reason: from }));
    expect((await new AnthropicProvider({ client }).complete(req)).stopReason).toBe(to);
  });

  it("maps SDK errors to ProviderError with the right retryable flag", async () => {
    const headers = new Headers({ "retry-after": "3" });
    const cases: [unknown, boolean, number | undefined][] = [
      [new Anthropic.RateLimitError(429, { type: "error" }, "rate limited", headers), true, 429],
      [new Anthropic.InternalServerError(529, { type: "error" }, "overloaded", new Headers()), true, 529],
      [new Anthropic.AuthenticationError(401, { type: "error" }, "bad key", new Headers()), false, 401],
      [new Anthropic.BadRequestError(400, { type: "error" }, "bad", new Headers()), false, 400],
      [new Anthropic.APIConnectionError({ message: "socket hang up" }), true, undefined],
    ];
    for (const [error, retryable, status] of cases) {
      const { client } = fakeClient(() => Promise.reject(error));
      const err = await new AnthropicProvider({ client }).complete(req).catch((e: unknown) => e);
      expect(err).toBeInstanceOf(ProviderError);
      expect((err as ProviderError).retryable).toBe(retryable);
      expect((err as ProviderError).status).toBe(status);
    }
    const { client } = fakeClient(() => Promise.reject(new Anthropic.RateLimitError(429, { type: "error" }, "x", headers)));
    expect(((await new AnthropicProvider({ client }).complete(req).catch((e: unknown) => e)) as ProviderError).retryAfterMs).toBe(3000);
  });

  it("passes user aborts through untouched", async () => {
    const abort = new Anthropic.APIUserAbortError();
    const { client } = fakeClient(() => Promise.reject(abort));
    await expect(new AnthropicProvider({ client }).complete(req)).rejects.toBe(abort);
  });
});

function fakeFetch(status: number, body: unknown, headers: Record<string, string> = {}) {
  const calls: { url: string; body: Record<string, unknown>; headers: Record<string, string> }[] = [];
  const fn = async (url: string, init: RequestInit): Promise<Response> => {
    calls.push({ url, body: JSON.parse(init.body as string) as Record<string, unknown>, headers: init.headers as Record<string, string> });
    return new Response(JSON.stringify(body), { status, headers });
  };
  return { fn, calls };
}

describe("OpenAIProvider", () => {
  it("maps request and response", async () => {
    const { fn, calls } = fakeFetch(200, {
      model: "gpt-x",
      choices: [{ finish_reason: "tool_calls", message: { content: null, tool_calls: [{ id: "c1", type: "function", function: { name: "lookup", arguments: '{"id":"7"}' } }] } }],
      usage: { prompt_tokens: 100, completion_tokens: 9, prompt_tokens_details: { cached_tokens: 40 } },
    });
    const res = await new OpenAIProvider({ model: "gpt-x", apiKey: "k", fetch: fn }).complete(req);
    expect(calls[0]!.url).toBe("https://api.openai.com/v1/chat/completions");
    expect(calls[0]!.headers.authorization).toBe("Bearer k");
    const msgs = calls[0]!.body.messages as Record<string, unknown>[];
    expect(msgs[0]).toEqual({ role: "system", content: "sys" });
    expect(msgs[2]).toMatchObject({ role: "assistant", tool_calls: [{ id: "t1", function: { name: "lookup", arguments: '{"id":"1"}' } }, { id: "t2" }] });
    expect(msgs[3]).toEqual({ role: "tool", tool_call_id: "t1", content: "r1" });
    expect(res).toMatchObject({
      toolCalls: [{ id: "c1", name: "lookup", arguments: { id: "7" } }],
      stopReason: "tool_use",
      usage: { inputTokens: 60, outputTokens: 9, cacheReadTokens: 40 },
    });
  });

  it("classifies HTTP errors and requires an API key", async () => {
    const r429 = fakeFetch(429, { error: "slow down" }, { "retry-after": "2" });
    const e1 = (await new OpenAIProvider({ model: "m", apiKey: "k", fetch: r429.fn }).complete(req).catch((e: unknown) => e)) as ProviderError;
    expect([e1.retryable, e1.status, e1.retryAfterMs]).toEqual([true, 429, 2000]);
    const r400 = fakeFetch(400, { error: "bad" });
    const e2 = (await new OpenAIProvider({ model: "m", apiKey: "k", fetch: r400.fn }).complete(req).catch((e: unknown) => e)) as ProviderError;
    expect(e2.retryable).toBe(false);
    const saved = process.env.OPENAI_API_KEY;
    delete process.env.OPENAI_API_KEY;
    await expect(new OpenAIProvider({ model: "m", fetch: r400.fn }).complete(req)).rejects.toThrow(/missing API key/);
    if (saved !== undefined) process.env.OPENAI_API_KEY = saved;
  });

  it("treats network failures as retryable", async () => {
    const fn = async (): Promise<Response> => { throw new TypeError("fetch failed"); };
    const err = (await new OpenAIProvider({ model: "m", apiKey: "k", fetch: fn }).complete(req).catch((e: unknown) => e)) as ProviderError;
    expect(err.retryable).toBe(true);
  });
});

describe("OllamaProvider", () => {
  it("maps request and response with deterministic options and generated tool ids", async () => {
    const { fn, calls } = fakeFetch(200, {
      model: "llama3.2",
      message: { content: "", tool_calls: [{ function: { name: "lookup", arguments: { id: "3" } } }] },
      prompt_eval_count: 50, eval_count: 7,
    });
    const p = new OllamaProvider({ model: "llama3.2", baseUrl: "http://gpu-box:11434/", fetch: fn });
    const res = await p.complete(req);
    expect(calls[0]!.url).toBe("http://gpu-box:11434/api/chat");
    expect(calls[0]!.body).toMatchObject({ stream: false, options: { num_predict: 500, temperature: 0, seed: 42 } });
    expect((calls[0]!.body.messages as unknown[])[3]).toEqual({ role: "tool", content: "r1", tool_name: "lookup" });
    expect(res).toMatchObject({
      toolCalls: [{ id: "ollama_1_0", name: "lookup", arguments: { id: "3" } }],
      stopReason: "tool_use",
      usage: { inputTokens: 50, outputTokens: 7 },
    });
  });
});
