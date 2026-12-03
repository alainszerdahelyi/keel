import { randomUUID } from "node:crypto";
import { z } from "zod";
import type { AuditLogger } from "../monitoring/AuditLogger.js";
import {
  AgenticFlowError,
  BudgetExceededError,
  InvalidTransitionError,
  RefusalError,
  SchemaValidationError,
  UnknownPricingError,
  type BudgetKind,
} from "./errors.js";
import type { BridgeResponse, LLMBridge } from "./LLMBridge.js";
import { recallAsContext, ShortTermMemory, type LongTermStore } from "./Memory.js";
import { heuristicCounter, requestTokens, type TokenCounter } from "./tokens.js";
import type { ChatMessage, LLMRequest, ToolCall, ToolDefinition } from "./types.js";

// ------------------------------------------------------------ tools

export interface ToolContext {
  runId: string;
  agent: string;
  step: number;
  signal?: AbortSignal;
}

export interface Tool<S extends z.ZodType = z.ZodType, R = unknown> {
  name: string;
  description: string;
  input: S;
  handler(args: z.output<S>, ctx: ToolContext): R | Promise<R>;
  /** Per-call timeout. Default 30s. */
  timeoutMs?: number;
}

/** Identity helper that infers handler argument types from the Zod schema. */
export function defineTool<S extends z.ZodType, R>(tool: Tool<S, R>): Tool<S, R> {
  return tool;
}

const FINAL_ANSWER = "final_answer";
const TOOL_NAME = /^[a-zA-Z0-9_-]{1,64}$/;

// ------------------------------------------------------------ state machine

export type AgentState =
  | "idle"
  | "validating_input"
  | "calling_llm"
  | "executing_tools"
  | "validating_output"
  | "completed"
  | "failed";

const TRANSITIONS: Readonly<Record<AgentState, readonly AgentState[]>> = {
  idle: ["validating_input", "failed"],
  validating_input: ["calling_llm", "failed"],
  calling_llm: ["executing_tools", "validating_output", "calling_llm", "failed"],
  executing_tools: ["calling_llm", "validating_output", "failed"],
  validating_output: ["completed", "calling_llm", "failed"],
  completed: [],
  failed: [],
};

export interface Transition {
  from: AgentState;
  to: AgentState;
  step: number;
  at: number;
}

// ------------------------------------------------------------ config & result

export interface AgentBudget {
  /** Total tokens (input + output, cache hits excluded) across the run. */
  maxTokens?: number;
  /** Total USD across the run. Enforced before each call using worst-case provider prices. */
  maxCostUsd?: number;
  /** LLM calls per run. Default 10. */
  maxSteps?: number;
  /** Output cap per LLM call. Default 4096. */
  maxOutputTokensPerCall?: number;
}

export interface AgentConfig<I extends z.ZodType, O extends z.ZodType> {
  name: string;
  systemPrompt: string;
  input: I;
  output: O;
  bridge: LLMBridge;
  tools?: Tool[];
  budget?: AgentBudget;
  memory?: {
    /** Context window ceiling for the conversation sent each step. Default 100k. */
    maxContextTokens?: number;
    longTerm?: LongTermStore;
    recallLimit?: number;
    recallMaxTokens?: number;
  };
  logger?: AuditLogger;
  /** Attempts the model gets to fix an output that fails the schema. Default 2. */
  maxOutputRepairs?: number;
  /** Tool results longer than this many tokens are truncated. Default 4000. */
  maxToolResultTokens?: number;
  /** Renders validated input as the first user message. Default: strings as-is, else JSON. */
  formatInput?: (input: z.output<I>) => string;
  tokenCounter?: TokenCounter;
  idGenerator?: () => string;
  now?: () => number;
}

export interface RunUsage {
  inputTokens: number;
  outputTokens: number;
  costUsd: number;
  llmCalls: number;
  cachedCalls: number;
  /** Calls whose model had no registered price (counted as $0). */
  unpricedCalls: number;
}

export interface AgentRunResult<O> {
  runId: string;
  output: O;
  steps: number;
  usage: RunUsage;
  /** provider/model for each LLM call, in order. */
  providers: string[];
  transitions: Transition[];
  durationMs: number;
  messages: ChatMessage[];
}

export interface RunOptions {
  signal?: AbortSignal;
  runId?: string;
}

const MIN_OUTPUT_TOKENS = 64;

// ------------------------------------------------------------ agent

export class Agent<I extends z.ZodType, O extends z.ZodType> {
  readonly name: string;
  private readonly cfg: AgentConfig<I, O>;
  private readonly tools: Map<string, Tool>;
  private readonly toolDefs: ToolDefinition[];
  private readonly system: string;
  private readonly outputWrapped: boolean;
  private readonly counter: TokenCounter;

  constructor(cfg: AgentConfig<I, O>) {
    this.cfg = cfg;
    this.name = cfg.name;
    this.counter = cfg.tokenCounter ?? heuristicCounter;
    this.tools = new Map();
    for (const t of cfg.tools ?? []) {
      if (!TOOL_NAME.test(t.name)) throw new Error(`Invalid tool name "${t.name}"`);
      if (t.name === FINAL_ANSWER) throw new Error(`"${FINAL_ANSWER}" is reserved`);
      if (this.tools.has(t.name)) throw new Error(`Duplicate tool "${t.name}"`);
      this.tools.set(t.name, t);
    }

    const outSchema = toObjectSchema(cfg.output);
    this.outputWrapped = outSchema.wrapped;
    // Tool list and system prompt are frozen per agent so provider prompt caches stay warm.
    this.toolDefs = [
      ...[...this.tools.values()].map((t) => ({
        name: t.name,
        description: t.description,
        inputSchema: toObjectSchema(t.input).schema,
      })),
      {
        name: FINAL_ANSWER,
        description: "Submit the final result of the task. Call exactly once, when the task is complete.",
        inputSchema: outSchema.schema,
      },
    ];
    this.system =
      `${cfg.systemPrompt.trim()}\n\n` +
      `When the task is complete, call the \`${FINAL_ANSWER}\` tool with the result. ` +
      `Do not put the final result in plain text.`;
  }

  async run(rawInput: z.input<I>, opts: RunOptions = {}): Promise<AgentRunResult<z.output<O>>> {
    const cfg = this.cfg;
    const now = cfg.now ?? Date.now;
    const runId = opts.runId ?? cfg.idGenerator?.() ?? randomUUID();
    const started = now();
    const log = cfg.logger;
    const maxSteps = cfg.budget?.maxSteps ?? 10;
    const perCall = cfg.budget?.maxOutputTokensPerCall ?? 4096;
    const maxRepairs = cfg.maxOutputRepairs ?? 2;

    let state = "idle" as AgentState;
    let step = 0;
    let repairs = 0;
    const transitions: Transition[] = [];
    const providers: string[] = [];
    const usage: RunUsage = { inputTokens: 0, outputTokens: 0, costUsd: 0, llmCalls: 0, cachedCalls: 0, unpricedCalls: 0 };
    const memory = new ShortTermMemory({ maxTokens: cfg.memory?.maxContextTokens ?? 100_000, counter: this.counter });

    const go = (to: AgentState): void => {
      if (!TRANSITIONS[state].includes(to)) throw new InvalidTransitionError(state, to);
      transitions.push({ from: state, to, step, at: now() });
      log?.log({ type: "state.transition", runId, agent: this.name, step, data: { from: state, to } });
      state = to;
    };
    const tokensUsed = (): number => usage.inputTokens + usage.outputTokens;
    const overBudget = (kind: BudgetKind, limit: number, used: number, detail?: string): BudgetExceededError => {
      log?.log({ type: "budget.exceeded", runId, agent: this.name, step, data: { kind, limit, used, detail } });
      return new BudgetExceededError(kind, limit, used, detail);
    };

    log?.log({ type: "run.start", runId, agent: this.name, data: { budget: cfg.budget ?? {}, tools: [...this.tools.keys()] } });

    try {
      // ---- validate input
      go("validating_input");
      const parsedIn = cfg.input.safeParse(rawInput);
      if (!parsedIn.success) {
        throw new SchemaValidationError("INPUT_INVALID", `Invalid input for agent "${this.name}"`, parsedIn.error.issues);
      }
      const input = parsedIn.data as z.output<I>;
      let first = cfg.formatInput
        ? cfg.formatInput(input)
        : typeof input === "string"
          ? input
          : `Input:\n\`\`\`json\n${JSON.stringify(input, null, 2)}\n\`\`\``;
      if (cfg.memory?.longTerm) {
        const recalled = await recallAsContext(cfg.memory.longTerm, first, {
          limit: cfg.memory.recallLimit ?? 5,
          maxTokens: cfg.memory.recallMaxTokens ?? 1000,
          counter: this.counter,
        });
        if (recalled) first = `${recalled}\n\n${first}`;
      }
      memory.add({ role: "user", content: first });
      go("calling_llm");

      // ---- main loop
      for (;;) {
        if (step >= maxSteps) throw overBudget("steps", maxSteps, step);
        step++;

        const messages = memory.view();
        const draft: LLMRequest = { system: this.system, messages, tools: this.toolDefs, maxOutputTokens: perCall };
        const estIn = requestTokens(draft, this.counter);
        let maxOut = perCall;

        if (cfg.budget?.maxTokens !== undefined) {
          const left = cfg.budget.maxTokens - tokensUsed() - estIn;
          if (left < MIN_OUTPUT_TOKENS) {
            throw overBudget("tokens", cfg.budget.maxTokens, tokensUsed(), `next call needs ~${estIn} input tokens`);
          }
          maxOut = Math.min(maxOut, left);
        }
        if (cfg.budget?.maxCostUsd !== undefined) {
          const price = cfg.bridge.worstCasePrice();
          if (!price) {
            const p = cfg.bridge.providers.find((x) => !cfg.bridge.pricing.get(x.name, x.model))!;
            throw new UnknownPricingError(p.name, p.model);
          }
          const leftUsd = cfg.budget.maxCostUsd - usage.costUsd - estIn * price.inputPerToken;
          const affordable = price.outputPerToken === 0 ? Infinity : Math.floor(leftUsd / price.outputPerToken);
          if (affordable < MIN_OUTPUT_TOKENS) {
            throw overBudget("cost", cfg.budget.maxCostUsd, usage.costUsd, `next call could cost more than the $${Math.max(0, cfg.budget.maxCostUsd - usage.costUsd).toFixed(6)} left`);
          }
          maxOut = Math.min(maxOut, affordable);
        }

        const res: BridgeResponse = await cfg.bridge.complete(
          { ...draft, maxOutputTokens: maxOut },
          { runId, agent: this.name, step, ...(opts.signal ? { signal: opts.signal } : {}) },
        );

        // ---- account
        usage.llmCalls++;
        providers.push(`${res.provider}/${res.model}`);
        if (res.cached) {
          usage.cachedCalls++;
        } else {
          usage.inputTokens += res.usage.inputTokens + (res.usage.cacheReadTokens ?? 0) + (res.usage.cacheWriteTokens ?? 0);
          usage.outputTokens += res.usage.outputTokens;
          if (res.costUsd === undefined) {
            if (cfg.budget?.maxCostUsd !== undefined) throw new UnknownPricingError(res.provider, res.model);
            usage.unpricedCalls++;
          } else {
            usage.costUsd = Math.round((usage.costUsd + res.costUsd) * 1e10) / 1e10;
          }
        }
        if (cfg.budget?.maxTokens !== undefined && tokensUsed() > cfg.budget.maxTokens) {
          throw overBudget("tokens", cfg.budget.maxTokens, tokensUsed());
        }
        if (cfg.budget?.maxCostUsd !== undefined && usage.costUsd > cfg.budget.maxCostUsd) {
          throw overBudget("cost", cfg.budget.maxCostUsd, usage.costUsd);
        }

        if (res.stopReason === "refusal") throw new RefusalError(res.provider, res.model);

        // ---- truncated output: tool calls may be incomplete, so never execute them
        if (res.stopReason === "max_tokens") {
          if (res.text) memory.add({ role: "assistant", content: res.text });
          if (++repairs > maxRepairs) {
            throw new SchemaValidationError("OUTPUT_INVALID", "Model kept hitting the output token limit", []);
          }
          memory.add({ role: "user", content: `Your last response hit the output limit and was discarded. Be concise and call \`${FINAL_ANSWER}\`.` });
          go("calling_llm");
          continue;
        }

        memory.add({
          role: "assistant",
          content: res.text,
          ...(res.toolCalls.length ? { toolCalls: res.toolCalls } : {}),
          ...(res.providerData ? { providerData: res.providerData } : {}),
        });

        // ---- no tool call: accept JSON text as a last resort, otherwise nudge
        if (res.toolCalls.length === 0) {
          go("validating_output");
          const fromText = this.validateOutput(extractJson(res.text));
          if (fromText.ok) return finish(fromText.value);
          if (++repairs > maxRepairs) {
            throw new SchemaValidationError("OUTPUT_INVALID", "Model did not produce a valid final answer", fromText.issues);
          }
          memory.add({ role: "user", content: `Call the \`${FINAL_ANSWER}\` tool with your result.` });
          go("calling_llm");
          continue;
        }

        // ---- tools
        go("executing_tools");
        const finalCall = res.toolCalls.find((c) => c.name === FINAL_ANSWER);
        const others = res.toolCalls.filter((c) => c.name !== FINAL_ANSWER);
        const results = await Promise.all(
          others.map((c) => this.executeTool(c, { runId, agent: this.name, step, ...(opts.signal ? { signal: opts.signal } : {}) })),
        );

        if (finalCall) {
          go("validating_output");
          const out = this.validateOutput(finalCall.arguments);
          if (out.ok) return finish(out.value);
          if (++repairs > maxRepairs) {
            throw new SchemaValidationError("OUTPUT_INVALID", "Final answer failed output schema validation", out.issues);
          }
          results.push({
            role: "tool", toolCallId: finalCall.id, name: FINAL_ANSWER, isError: true,
            content: `Invalid final answer: ${formatIssues(out.issues)}. Call ${FINAL_ANSWER} again with corrected arguments.`,
          });
        }
        // Results for every call, in call order, as one batch.
        const order = new Map(res.toolCalls.map((c, i) => [c.id, i]));
        results.sort((a, b) => (order.get(a.toolCallId) ?? 0) - (order.get(b.toolCallId) ?? 0));
        memory.add(...results);
        go("calling_llm");
      }
    } catch (err) {
      if (state !== "failed" && state !== "completed") {
        transitions.push({ from: state, to: "failed", step, at: now() });
        state = "failed";
      }
      const error = err instanceof Error ? err : new Error(String(err));
      if (error instanceof AgenticFlowError) {
        error.run = { runId, agent: this.name, state: "failed", steps: step, usage: { ...usage } };
      }
      log?.log({
        type: "run.end", runId, agent: this.name, step,
        inputTokens: usage.inputTokens, outputTokens: usage.outputTokens, costUsd: usage.costUsd,
        latencyMs: now() - started,
        data: { status: "failed", error: error.message, code: (error as Partial<AgenticFlowError>).code },
      });
      throw error;
    }

    function finish(output: z.output<O>): AgentRunResult<z.output<O>> {
      go("completed");
      const durationMs = now() - started;
      log?.log({
        type: "run.end", runId, agent: cfg.name, step,
        inputTokens: usage.inputTokens, outputTokens: usage.outputTokens, costUsd: usage.costUsd,
        latencyMs: durationMs, data: { status: "completed", usage },
      });
      return { runId, output, steps: step, usage, providers, transitions, durationMs, messages: [...memory.all()] };
    }
  }

  private validateOutput(raw: unknown): { ok: true; value: z.output<O> } | { ok: false; issues: unknown } {
    if (raw === undefined) return { ok: false, issues: [{ message: "no JSON found" }] };
    const candidate = this.outputWrapped && raw && typeof raw === "object" && "result" in raw
      ? (raw as { result: unknown }).result
      : raw;
    const parsed = this.cfg.output.safeParse(candidate);
    return parsed.success ? { ok: true, value: parsed.data as z.output<O> } : { ok: false, issues: parsed.error.issues };
  }

  private async executeTool(call: ToolCall, ctx: ToolContext): Promise<Extract<ChatMessage, { role: "tool" }>> {
    const log = this.cfg.logger;
    const base = { runId: ctx.runId, agent: ctx.agent, step: ctx.step };
    const reply = (content: string, isError: boolean): Extract<ChatMessage, { role: "tool" }> => ({
      role: "tool", toolCallId: call.id, name: call.name, content, ...(isError ? { isError } : {}),
    });

    log?.log({ ...base, type: "tool.call", data: { tool: call.name, id: call.id, args: call.arguments } });
    const started = (this.cfg.now ?? Date.now)();
    const done = (content: string, isError: boolean): Extract<ChatMessage, { role: "tool" }> => {
      log?.log({
        ...base, type: "tool.result", latencyMs: (this.cfg.now ?? Date.now)() - started,
        data: { tool: call.name, id: call.id, isError, result: content },
      });
      return reply(content, isError);
    };

    const tool = this.tools.get(call.name);
    if (!tool) return done(`Unknown tool "${call.name}". Available: ${[...this.tools.keys()].join(", ") || "none"}.`, true);

    const args = tool.input.safeParse(call.arguments);
    if (!args.success) return done(`Invalid arguments for ${call.name}: ${formatIssues(args.error.issues)}`, true);

    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      const timeoutMs = tool.timeoutMs ?? 30_000;
      const result = await Promise.race([
        Promise.resolve().then(() => tool.handler(args.data, ctx)),
        new Promise<never>((_, reject) => {
          timer = setTimeout(() => reject(new Error(`Tool ${call.name} timed out after ${timeoutMs}ms`)), timeoutMs);
        }),
      ]);
      return done(this.truncate(typeof result === "string" ? result : JSON.stringify(result ?? null)), false);
    } catch (err) {
      ctx.signal?.throwIfAborted();
      return done(`Tool ${call.name} failed: ${err instanceof Error ? err.message : String(err)}`, true);
    } finally {
      clearTimeout(timer);
    }
  }

  private truncate(text: string): string {
    const max = this.cfg.maxToolResultTokens ?? 4000;
    if (this.counter.count(text) <= max) return text;
    const keep = max * 4;
    return `${text.slice(0, keep)}\n…[truncated ${text.length - keep} characters]`;
  }
}

// ------------------------------------------------------------ helpers

function toObjectSchema(schema: z.ZodType): { schema: Record<string, unknown>; wrapped: boolean } {
  const json = z.toJSONSchema(schema, { io: "input", unrepresentable: "any" }) as Record<string, unknown>;
  delete json.$schema;
  if (json.type === "object") return { schema: json, wrapped: false };
  return {
    schema: { type: "object", properties: { result: json }, required: ["result"], additionalProperties: false },
    wrapped: true,
  };
}

/** Pulls a JSON value out of model text: whole text, a fenced block, or the outermost {...}. */
export function extractJson(text: string): unknown {
  const tries = [text.trim()];
  const fence = /```(?:json)?\s*([\s\S]*?)```/i.exec(text);
  if (fence?.[1]) tries.push(fence[1].trim());
  const open = text.indexOf("{");
  const close = text.lastIndexOf("}");
  if (open !== -1 && close > open) tries.push(text.slice(open, close + 1));
  for (const t of tries) {
    if (!t) continue;
    try {
      return JSON.parse(t) as unknown;
    } catch {
      /* next */
    }
  }
  return undefined;
}

function formatIssues(issues: unknown): string {
  if (!Array.isArray(issues)) return String(issues);
  return issues
    .map((i: { path?: PropertyKey[]; message?: string }) => `${i.path?.length ? i.path.map(String).join(".") : "(root)"}: ${i.message ?? "invalid"}`)
    .join("; ");
}
