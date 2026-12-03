import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { AuditLogger, JsonlFileSink, MemorySink, SqliteSink, summarize, type AuditEvent } from "../src/monitoring/AuditLogger.js";

const tmp = () => mkdtempSync(join(tmpdir(), "af-audit-"));
const fixedNow = () => new Date("2026-12-01T00:00:00.000Z");

describe("AuditLogger", () => {
  it("stamps events with a sequence number and timestamp", () => {
    const sink = new MemorySink();
    const log = new AuditLogger({ sinks: [sink], now: fixedNow });
    log.log({ type: "run.start", runId: "r" });
    log.log({ type: "run.end", runId: "r" });
    expect(sink.events.map((e) => [e.seq, e.ts])).toEqual([[1, "2026-12-01T00:00:00.000Z"], [2, "2026-12-01T00:00:00.000Z"]]);
  });

  it("redacts every string inside data", () => {
    const sink = new MemorySink();
    const log = new AuditLogger({ sinks: [sink], redact: (s) => s.replace(/[\w.]+@[\w.]+/g, "[email]") });
    log.log({ type: "llm.request", data: { messages: [{ content: "mail me at a.b@example.com" }], n: 3 } });
    expect(sink.events[0]!.data).toEqual({ messages: [{ content: "mail me at [email]" }], n: 3 });
  });

  it("isolates sink failures from the caller", async () => {
    const errors: unknown[] = [];
    const bad = { write: () => { throw new Error("disk full"); } };
    const badAsync = { write: () => Promise.reject(new Error("net down")) };
    const good = new MemorySink();
    const log = new AuditLogger({ sinks: [bad, badAsync, good] });
    log.onSinkError = (e) => errors.push(e);
    expect(() => log.log({ type: "run.start" })).not.toThrow();
    await log.flush();
    expect(good.events).toHaveLength(1);
    expect(log.sinkErrors).toBe(2);
    expect(errors).toHaveLength(2);
  });

  it("writes JSONL that round-trips, in order", async () => {
    const path = join(tmp(), "nested", "audit.jsonl");
    const log = new AuditLogger({ sinks: [new JsonlFileSink(path, 2)] });
    for (let i = 0; i < 5; i++) log.log({ type: "tool.call", step: i });
    await log.close();
    const lines = readFileSync(path, "utf8").trim().split("\n").map((l) => JSON.parse(l) as AuditEvent);
    expect(lines.map((e) => e.step)).toEqual([0, 1, 2, 3, 4]);
  });

  it("writes to SQLite with queryable columns", async () => {
    const path = join(tmp(), "audit.db");
    const sink = await SqliteSink.open(path);
    const log = new AuditLogger({ sinks: [sink] });
    log.log({ type: "llm.response", runId: "r1", provider: "anthropic", model: "m", inputTokens: 10, outputTokens: 5, costUsd: 0.001, latencyMs: 12, data: { x: 1 } });
    await log.close();
    const { DatabaseSync } = await import("node:sqlite");
    const db = new DatabaseSync(path);
    const row = db.prepare("SELECT run_id, provider, input_tokens, cost_usd, data FROM audit_events").get() as Record<string, unknown>;
    db.close();
    expect(row).toEqual({ run_id: "r1", provider: "anthropic", input_tokens: 10, cost_usd: 0.001, data: '{"x":1}' });
  });

  it("exports a JSON report with a summary", async () => {
    const sink = new MemorySink();
    const log = new AuditLogger({ sinks: [sink] });
    log.log({ type: "run.start", runId: "r" });
    log.log({ type: "llm.response", provider: "a", model: "m", inputTokens: 100, outputTokens: 10, costUsd: 0.5, latencyMs: 20 });
    const path = join(tmp(), "report.json");
    await sink.exportJson(path);
    const report = JSON.parse(readFileSync(path, "utf8")) as { summary: { costUsd: number }; events: unknown[] };
    expect(report.summary.costUsd).toBe(0.5);
    expect(report.events).toHaveLength(2);
  });

  it("MemorySink is bounded", () => {
    const sink = new MemorySink(3);
    const log = new AuditLogger({ sinks: [sink] });
    for (let i = 0; i < 5; i++) log.log({ type: "tool.call" });
    expect(sink.events.map((e) => e.seq)).toEqual([3, 4, 5]);
  });
});

describe("summarize", () => {
  it("aggregates calls, tokens, cost and latency per provider", () => {
    const ev = (e: Partial<AuditEvent>): AuditEvent => ({ seq: 0, ts: "", type: "run.start", ...e });
    const s = summarize([
      ev({ type: "run.start" }),
      ev({ type: "llm.error" }),
      ev({ type: "llm.fallback" }),
      ev({ type: "llm.response", provider: "a", model: "x", inputTokens: 10, outputTokens: 1, costUsd: 0.1, latencyMs: 10 }),
      ev({ type: "llm.response", provider: "a", model: "x", inputTokens: 20, outputTokens: 2, costUsd: 0.2, latencyMs: 30 }),
      ev({ type: "cache.hit" }),
      ev({ type: "tool.call" }),
    ]);
    expect(s).toMatchObject({ runs: 1, llmCalls: 2, cacheHits: 1, errors: 1, fallbacks: 1, toolCalls: 1, inputTokens: 30, outputTokens: 3, avgLlmLatencyMs: 20 });
    expect(s.costUsd).toBeCloseTo(0.3, 10);
    expect(s.byProvider["a/x"]).toMatchObject({ calls: 2, inputTokens: 30 });
  });
});
