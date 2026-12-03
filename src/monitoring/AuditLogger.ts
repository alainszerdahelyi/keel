import { appendFile, mkdir, writeFile } from "node:fs/promises";
import { dirname } from "node:path";

export type AuditEventType =
  | "run.start"
  | "run.end"
  | "state.transition"
  | "llm.request"
  | "llm.response"
  | "llm.error"
  | "llm.fallback"
  | "cache.hit"
  | "circuit.open"
  | "tool.call"
  | "tool.result"
  | "budget.exceeded";

export interface AuditEvent {
  /** Monotonic sequence number within this logger. */
  seq: number;
  /** ISO-8601 timestamp. */
  ts: string;
  type: AuditEventType;
  runId?: string;
  agent?: string;
  step?: number;
  provider?: string;
  model?: string;
  inputTokens?: number;
  outputTokens?: number;
  costUsd?: number;
  latencyMs?: number;
  data?: Record<string, unknown>;
}

export type AuditEventInput = Omit<AuditEvent, "seq" | "ts">;

export interface AuditSink {
  write(event: AuditEvent): void | Promise<void>;
  flush?(): void | Promise<void>;
  close?(): void | Promise<void>;
}

export interface AuditLoggerOptions {
  sinks: AuditSink[];
  /** Log full prompts and model output. Default true. Set false to log only metadata. */
  logContent?: boolean;
  /** Applied to every string inside `data` before it reaches a sink (PII masking). */
  redact?: (text: string) => string;
  now?: () => Date;
}

/**
 * Structured audit trail: every step, prompt, token count, latency and USD cost.
 * Sink writes never throw into the agent: failures are counted and reported via onSinkError.
 */
export class AuditLogger {
  private seq = 0;
  private readonly sinks: AuditSink[];
  private readonly logContent: boolean;
  private readonly redact: ((text: string) => string) | undefined;
  private readonly now: () => Date;
  private readonly pending = new Set<Promise<void>>();
  sinkErrors = 0;
  onSinkError: (err: unknown) => void = () => {};

  constructor(opts: AuditLoggerOptions) {
    this.sinks = opts.sinks;
    this.logContent = opts.logContent ?? true;
    this.redact = opts.redact;
    this.now = opts.now ?? (() => new Date());
  }

  /** Whether prompts and completions are recorded. */
  get recordsContent(): boolean {
    return this.logContent;
  }

  log(input: AuditEventInput): AuditEvent {
    const event: AuditEvent = { seq: ++this.seq, ts: this.now().toISOString(), ...input };
    if (event.data) {
      event.data = this.redact ? (deepRedact(event.data, this.redact) as Record<string, unknown>) : event.data;
    }
    for (const sink of this.sinks) {
      try {
        const r = sink.write(event);
        if (r instanceof Promise) this.track(r);
      } catch (err) {
        this.fail(err);
      }
    }
    return event;
  }

  /** Waits for pending async writes and flushes every sink. */
  async flush(): Promise<void> {
    await Promise.all([...this.pending]);
    for (const sink of this.sinks) {
      try {
        await sink.flush?.();
      } catch (err) {
        this.fail(err);
      }
    }
  }

  async close(): Promise<void> {
    await this.flush();
    for (const sink of this.sinks) await sink.close?.();
  }

  private track(p: Promise<void>): void {
    const tracked = p.catch((err: unknown) => this.fail(err)).finally(() => this.pending.delete(tracked));
    this.pending.add(tracked);
  }

  private fail(err: unknown): void {
    this.sinkErrors++;
    this.onSinkError(err);
  }
}

function deepRedact(value: unknown, redact: (s: string) => string): unknown {
  if (typeof value === "string") return redact(value);
  if (Array.isArray(value)) return value.map((v) => deepRedact(v, redact));
  if (value && typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value)) out[k] = deepRedact(v, redact);
    return out;
  }
  return value;
}

// ---------------------------------------------------------------- summaries

export interface UsageSummary {
  runs: number;
  llmCalls: number;
  cacheHits: number;
  errors: number;
  fallbacks: number;
  toolCalls: number;
  inputTokens: number;
  outputTokens: number;
  costUsd: number;
  avgLlmLatencyMs: number;
  byProvider: Record<string, { calls: number; inputTokens: number; outputTokens: number; costUsd: number }>;
}

export function summarize(events: readonly AuditEvent[]): UsageSummary {
  const s: UsageSummary = {
    runs: 0, llmCalls: 0, cacheHits: 0, errors: 0, fallbacks: 0, toolCalls: 0,
    inputTokens: 0, outputTokens: 0, costUsd: 0, avgLlmLatencyMs: 0, byProvider: {},
  };
  let latency = 0;
  for (const e of events) {
    switch (e.type) {
      case "run.start": s.runs++; break;
      case "cache.hit": s.cacheHits++; break;
      case "llm.error": s.errors++; break;
      case "llm.fallback": s.fallbacks++; break;
      case "tool.call": s.toolCalls++; break;
      case "llm.response": {
        s.llmCalls++;
        latency += e.latencyMs ?? 0;
        const inT = e.inputTokens ?? 0, outT = e.outputTokens ?? 0, cost = e.costUsd ?? 0;
        s.inputTokens += inT; s.outputTokens += outT; s.costUsd += cost;
        const key = `${e.provider ?? "unknown"}/${e.model ?? "unknown"}`;
        const p = (s.byProvider[key] ??= { calls: 0, inputTokens: 0, outputTokens: 0, costUsd: 0 });
        p.calls++; p.inputTokens += inT; p.outputTokens += outT; p.costUsd += cost;
        break;
      }
      default: break;
    }
  }
  s.avgLlmLatencyMs = s.llmCalls ? latency / s.llmCalls : 0;
  s.costUsd = Math.round(s.costUsd * 1e10) / 1e10;
  return s;
}

// ---------------------------------------------------------------- sinks

/** Keeps events in memory (bounded). Useful for tests, dashboards and exportJson(). */
export class MemorySink implements AuditSink {
  readonly events: AuditEvent[] = [];
  constructor(private readonly maxEvents = 100_000) {}
  write(event: AuditEvent): void {
    this.events.push(event);
    if (this.events.length > this.maxEvents) this.events.shift();
  }
  /** Writes `{ exportedAt, summary, events }` as pretty JSON. */
  async exportJson(path: string): Promise<void> {
    await mkdir(dirname(path), { recursive: true });
    await writeFile(
      path,
      JSON.stringify({ exportedAt: new Date().toISOString(), summary: summarize(this.events), events: this.events }, null, 2),
    );
  }
}

/** Appends one JSON object per line. Buffered; call AuditLogger.flush()/close() before exit. */
export class JsonlFileSink implements AuditSink {
  private buffer: string[] = [];
  private chain: Promise<void> = Promise.resolve();
  private dirReady: Promise<unknown> | undefined;

  constructor(private readonly path: string, private readonly flushEvery = 50) {}

  write(event: AuditEvent): Promise<void> | void {
    this.buffer.push(JSON.stringify(event));
    if (this.buffer.length >= this.flushEvery) return this.flush();
  }

  flush(): Promise<void> {
    if (this.buffer.length === 0) return this.chain;
    const lines = this.buffer.join("\n") + "\n";
    this.buffer = [];
    this.dirReady ??= mkdir(dirname(this.path), { recursive: true });
    const dir = this.dirReady;
    // Serialise appends so lines never interleave out of order.
    this.chain = this.chain.then(async () => {
      await dir;
      await appendFile(this.path, lines);
    });
    return this.chain;
  }
}

/** Writes events to a local SQLite database via node:sqlite. Query it with any SQLite client. */
export class SqliteSink implements AuditSink {
  private constructor(
    private readonly db: import("node:sqlite").DatabaseSync,
    private readonly insert: import("node:sqlite").StatementSync,
  ) {}

  static async open(path: string): Promise<SqliteSink> {
    const { DatabaseSync } = await import("node:sqlite");
    const db = new DatabaseSync(path);
    db.exec("PRAGMA journal_mode = WAL");
    db.exec(`CREATE TABLE IF NOT EXISTS audit_events (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      seq INTEGER NOT NULL, ts TEXT NOT NULL, type TEXT NOT NULL,
      run_id TEXT, agent TEXT, step INTEGER, provider TEXT, model TEXT,
      input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL, latency_ms REAL,
      data TEXT)`);
    db.exec("CREATE INDEX IF NOT EXISTS idx_audit_run ON audit_events(run_id)");
    const insert = db.prepare(`INSERT INTO audit_events
      (seq, ts, type, run_id, agent, step, provider, model, input_tokens, output_tokens, cost_usd, latency_ms, data)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`);
    return new SqliteSink(db, insert);
  }

  write(e: AuditEvent): void {
    this.insert.run(
      e.seq, e.ts, e.type, e.runId ?? null, e.agent ?? null, e.step ?? null, e.provider ?? null,
      e.model ?? null, e.inputTokens ?? null, e.outputTokens ?? null, e.costUsd ?? null,
      e.latencyMs ?? null, e.data ? JSON.stringify(e.data) : null,
    );
  }

  close(): void {
    this.db.close();
  }
}
