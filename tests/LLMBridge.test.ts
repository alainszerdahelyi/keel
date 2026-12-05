import { describe, expect, it } from "vitest";
import { AllProvidersFailedError, ProviderError } from "../src/core/errors.js";
import { LLMBridge } from "../src/core/LLMBridge.js";
import { InMemoryResponseCache } from "../src/core/cache.js";
import type { LLMRequest } from "../src/core/types.js";
import { MockProvider, outage } from "../src/testing/index.js";
import { makeBridge, makeLogger } from "./helpers.js";

const req: LLMRequest = { system: "sys", messages: [{ role: "user", content: "hi" }], maxOutputTokens: 100 };
const ok = (text: string) => ({ text, usage: { inputTokens: 1000, outputTokens: 100 } });

describe("LLMBridge", () => {
  it("returns the primary provider's response with cost and latency", async () => {
    const primary = new MockProvider({ name: "anthropic", model: "claude-opus-5-5", script: [ok("hello")] });
    const bridge = makeBridge({ providers: [primary] });
    const res = await bridge.complete(req);
    expect(res.text).toBe("hello");
    expect(res.provider).toBe("anthropic");
    expect(res.cached).toBe(false);
    expect(res.costUsd).toBeCloseTo(1000 * 4e-6 + 100 * 20e-6, 10);
    expect(res.latencyMs).toBeGreaterThanOrEqual(0);
  });

  it("serves identical requests from cache without calling the provider", async () => {
    const p = new MockProvider({ script: [ok("first"), ok("second")] });
    const bridge = new LLMBridge({ providers: [p], cache: new InMemoryResponseCache() });
    const a = await bridge.complete(req);
    const b = await bridge.complete(structuredClone(req));
    expect(p.calls).toBe(1);
    expect(b.text).toBe("first");
    expect(b.cached).toBe(true);
    expect(b.costUsd).toBe(0);
    expect(a.cached).toBe(false);
    await bridge.complete(req, { cache: false });
    expect(p.calls).toBe(2);
  });

  it("does not cache refusals or truncated responses", async () => {
    const p = new MockProvider({ script: [{ stopReason: "refusal" }, { stopReason: "max_tokens" }, ok("fine")] });
    const bridge = new LLMBridge({ providers: [p] });
    await bridge.complete(req);
    await bridge.complete(req);
    const third = await bridge.complete(req);
    expect(third.text).toBe("fine");
    expect(p.calls).toBe(3);
  });

  it("retries retryable errors on the same provider before falling back", async () => {
    const delays: number[] = [];
    const p = new MockProvider({ script: [outage("mock", 503), ok("recovered")] });
    const bridge = makeBridge({ providers: [p], retry: { maxRetries: 2, baseDelayMs: 100 }, sleep: async (ms) => void delays.push(ms) });
    const res = await bridge.complete(req);
    expect(res.text).toBe("recovered");
    expect(res.failedAttempts).toHaveLength(1);
    expect(delays).toEqual([100]);
  });

  it("honours retry-after, capped at maxDelayMs", async () => {
    const delays: number[] = [];
    const err = new ProviderError("mock", "429", { retryable: true, status: 429, retryAfterMs: 60_000 });
    const p = new MockProvider({ script: [err, ok("ok")] });
    const bridge = makeBridge({ providers: [p], retry: { maxRetries: 1, maxDelayMs: 2000 }, sleep: async (ms) => void delays.push(ms) });
    await bridge.complete(req);
    expect(delays).toEqual([2000]);
  });

  it("falls back immediately on a non-retryable error", async () => {
    const primary = new MockProvider({ name: "anthropic", model: "claude-opus-5-5", script: [new ProviderError("anthropic", "401", { retryable: false, status: 401 })] });
    const backup = new MockProvider({ name: "ollama", model: "llama3.2", script: [ok("from backup")] });
    const { logger, sink } = makeLogger();
    const bridge = makeBridge({ providers: [primary, backup], retry: { maxRetries: 3 }, logger });
    const res = await bridge.complete(req, { runId: "r1" });
    expect(primary.calls).toBe(1);
    expect(res.provider).toBe("ollama");
    expect(res.costUsd).toBe(0);
    expect(sink.events.map((e) => e.type)).toEqual(["llm.request", "llm.error", "llm.fallback", "llm.request", "llm.response"]);
    expect(sink.events.every((e) => e.runId === "r1")).toBe(true);
  });

  it("falls back after exhausting retries, then throws AllProvidersFailedError with every attempt", async () => {
    const a = new MockProvider({ name: "a", script: [outage("a")] });
    const b = new MockProvider({ name: "b", script: [outage("b")] });
    const bridge = makeBridge({ providers: [a, b], retry: { maxRetries: 1 } });
    const err = await bridge.complete(req).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(AllProvidersFailedError);
    expect((err as AllProvidersFailedError).attempts.map((x) => `${x.provider}#${x.attempt}`)).toEqual([
      "a/mock-model#0", "a/mock-model#1", "b/mock-model#0", "b/mock-model#1",
    ]);
  });

  it("treats unknown thrown errors as non-retryable and still falls back", async () => {
    const a = new MockProvider({ name: "a", script: [new TypeError("adapter bug")] });
    const b = new MockProvider({ name: "b", script: [ok("b")] });
    const res = await makeBridge({ providers: [a, b], retry: { maxRetries: 3 } }).complete(req);
    expect(a.calls).toBe(1);
    expect(res.provider).toBe("b");
  });

  it("times out a hanging provider and falls back", async () => {
    const slow = new MockProvider({ name: "slow", script: [ok("late")], delayMs: 1000 });
    const fast = new MockProvider({ name: "fast", script: [ok("fast")] });
    const bridge = makeBridge({ providers: [slow, fast], timeoutMs: 20, retry: { maxRetries: 0 } });
    const res = await bridge.complete(req);
    expect(res.provider).toBe("fast");
    expect(res.failedAttempts[0]?.error).toMatch(/timed out/);
  });

  it("stops without fallback when the caller aborts", async () => {
    const slow = new MockProvider({ name: "slow", script: [ok("late")], delayMs: 1000 });
    const backup = new MockProvider({ name: "backup", script: [ok("backup")] });
    const bridge = makeBridge({ providers: [slow, backup] });
    const ac = new AbortController();
    setTimeout(() => ac.abort(new Error("user cancelled")), 10);
    await expect(bridge.complete(req, { signal: ac.signal })).rejects.toThrow("user cancelled");
    expect(backup.calls).toBe(0);
  });

  it("opens the circuit after repeated failures and skips the provider during cooldown", async () => {
    let t = 0;
    const flaky = new MockProvider({ name: "flaky", script: [outage("flaky")] });
    const backup = new MockProvider({ name: "backup", script: [ok("b")] });
    const { logger, sink } = makeLogger();
    const bridge = makeBridge({
      providers: [flaky, backup], retry: { maxRetries: 0 }, circuitBreaker: { failureThreshold: 2, cooldownMs: 1000 },
      now: () => t, logger,
    });
    await bridge.complete(req);
    await bridge.complete(req);
    expect(flaky.calls).toBe(2);
    expect(sink.events.some((e) => e.type === "circuit.open" && e.provider === "flaky")).toBe(true);
    await bridge.complete(req);
    expect(flaky.calls).toBe(2); // skipped while open
    t = 1001;
    await bridge.complete(req);
    expect(flaky.calls).toBe(3); // half-open retry after cooldown
  });

  it("still tries providers when every circuit is open", async () => {
    const only = new MockProvider({ name: "only", script: [outage("only"), outage("only"), ok("back")] });
    const bridge = makeBridge({ providers: [only], retry: { maxRetries: 0 }, circuitBreaker: { failureThreshold: 1, cooldownMs: 1e9 } });
    await expect(bridge.complete(req)).rejects.toBeInstanceOf(AllProvidersFailedError);
    await expect(bridge.complete(req)).rejects.toBeInstanceOf(AllProvidersFailedError);
    expect((await bridge.complete(req)).text).toBe("back");
  });

  it("cache key ignores providerData and key order but not content", () => {
    const base: LLMRequest = { messages: [{ role: "assistant", content: "x", providerData: { provider: "a", raw: [1] } }], maxOutputTokens: 1 };
    const same: LLMRequest = { maxOutputTokens: 1, messages: [{ content: "x", role: "assistant", providerData: { provider: "a", raw: [2] } }] };
    expect(LLMBridge.cacheKey(base)).toBe(LLMBridge.cacheKey(same));
    expect(LLMBridge.cacheKey(base)).not.toBe(LLMBridge.cacheKey({ ...base, maxOutputTokens: 2 }));
  });

  it("reports worst-case price across providers, or undefined if one is unpriced", () => {
    const a = new MockProvider({ name: "anthropic", model: "claude-opus-5-5", script: [ok("")] });
    const b = new MockProvider({ name: "ollama", model: "llama3.2", script: [ok("")] });
    expect(makeBridge({ providers: [a, b] }).worstCasePrice()).toEqual({ inputPerToken: 5e-6, outputPerToken: 20e-6 });
    const c = new MockProvider({ name: "openai", model: "unknown", script: [ok("")] });
    expect(makeBridge({ providers: [a, c] }).worstCasePrice()).toBeUndefined();
  });

  it("uses long-context rates in the worst case only when the prompt could cross the threshold", () => {
    const h = new MockProvider({ name: "anthropic", model: "claude-haiku-5-5", script: [ok("")] });
    const bridge = makeBridge({ providers: [h] });
    // short prompt: base rates ($0.10 in, 5m cache write $0.125, $0.50 out)
    expect(bridge.worstCasePrice(1_000)).toEqual({ inputPerToken: 0.125e-6, outputPerToken: 0.5e-6 });
    // 70k estimated tokens x 1.5 margin > 100k: long-context rates ($0.50 in, $0.625 write, $2.50 out)
    expect(bridge.worstCasePrice(70_000)).toEqual({ inputPerToken: 0.625e-6, outputPerToken: 2.5e-6 });
    // no estimate: assume the worst
    expect(bridge.worstCasePrice()).toEqual({ inputPerToken: 0.625e-6, outputPerToken: 2.5e-6 });
  });

  it("omits prompts from logs when logContent is false", async () => {
    const { AuditLogger, MemorySink } = await import("../src/monitoring/AuditLogger.js");
    const sink = new MemorySink();
    const bridge = makeBridge({ providers: [new MockProvider({ script: [ok("secret answer")] })], logger: new AuditLogger({ sinks: [sink], logContent: false }) });
    await bridge.complete(req);
    expect(JSON.stringify(sink.events)).not.toContain("secret answer");
    expect(JSON.stringify(sink.events)).not.toContain('"hi"');
  });

  it("rejects an empty or duplicate provider list", () => {
    expect(() => new LLMBridge({ providers: [] })).toThrow();
    const p = new MockProvider({ script: [ok("")] });
    expect(() => new LLMBridge({ providers: [p, p] })).toThrow(/Duplicate/);
  });
});
