import { describe, expect, it, vi } from "vitest";
import { z } from "zod";
import { Agent, defineTool, extractJson, type AgentConfig } from "../src/core/Agent.js";
import {
  AgenticFlowError, AllProvidersFailedError, BudgetExceededError, RefusalError, SchemaValidationError, UnknownPricingError,
} from "../src/core/errors.js";
import { InMemoryLongTermStore } from "../src/core/Memory.js";
import { callTool, finalAnswer, MockProvider, outage } from "../src/testing/index.js";
import { makeBridge, makeLogger } from "./helpers.js";

const Input = z.object({ question: z.string() });
const Output = z.object({ answer: z.string(), confidence: z.number().min(0).max(1) });
const lookup = defineTool({
  name: "lookup",
  description: "Look up a record by id",
  input: z.object({ id: z.string() }),
  handler: ({ id }) => ({ id, status: "shipped" }),
});

function agentWith(script: ConstructorParameters<typeof MockProvider>[0]["script"], extra: Partial<AgentConfig<typeof Input, typeof Output>> = {}) {
  const provider = new MockProvider({ name: "anthropic", model: "claude-opus-5-5", script });
  const { logger, sink } = makeLogger();
  const agent = new Agent<typeof Input, typeof Output>({
    name: "test-agent",
    systemPrompt: "You are a test agent.",
    input: Input,
    output: Output,
    tools: [lookup],
    bridge: makeBridge({ providers: [provider] }),
    logger,
    idGenerator: () => "run-1",
    ...extra,
  });
  return { agent, provider, sink };
}

describe("Agent", () => {
  it("runs tool -> final answer and returns typed, validated output", async () => {
    const { agent, provider, sink } = agentWith([
      callTool("lookup", { id: "A1" }, "t1"),
      finalAnswer({ answer: "Order A1 shipped", confidence: 0.9 }),
    ]);
    const res = await agent.run({ question: "Where is A1?" });

    expect(res.output).toEqual({ answer: "Order A1 shipped", confidence: 0.9 });
    expect(res.steps).toBe(2);
    expect(res.runId).toBe("run-1");
    expect(res.usage.llmCalls).toBe(2);
    expect(res.usage.costUsd).toBeCloseTo(2 * (100 * 4e-6 + 20 * 20e-6), 10);
    expect(res.providers).toEqual(["anthropic/claude-opus-5-5", "anthropic/claude-opus-5-5"]);
    expect(res.transitions.map((t) => t.to)).toEqual([
      "validating_input", "calling_llm", "executing_tools", "calling_llm", "executing_tools", "validating_output", "completed",
    ]);

    // The second request carried the tool result back to the model.
    const second = provider.requests[1]!;
    expect(second.messages.at(-1)).toEqual({ role: "tool", toolCallId: "t1", name: "lookup", content: '{"id":"A1","status":"shipped"}' });
    expect(second.tools?.map((t) => t.name)).toEqual(["lookup", "final_answer"]);
    expect(second.system).toContain("final_answer");

    const types = sink.events.map((e) => e.type);
    expect(types[0]).toBe("run.start");
    expect(types.at(-1)).toBe("run.end");
    expect(types).toContain("tool.call");
    expect(types).toContain("tool.result");
  });

  it("sends a stable system prompt and tool list on every step (prompt-cache friendly)", async () => {
    const { agent, provider } = agentWith([callTool("lookup", { id: "1" }), finalAnswer({ answer: "x", confidence: 1 })]);
    await agent.run({ question: "q" });
    expect(provider.requests[0]!.system).toBe(provider.requests[1]!.system);
    expect(provider.requests[0]!.tools).toEqual(provider.requests[1]!.tools);
  });

  it("rejects invalid input before spending anything", async () => {
    const { agent, provider } = agentWith([finalAnswer({ answer: "x", confidence: 1 })]);
    const err = await agent.run({ question: 42 } as never).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(SchemaValidationError);
    expect((err as SchemaValidationError).code).toBe("INPUT_INVALID");
    expect(provider.calls).toBe(0);
  });

  it("feeds schema errors back and lets the model repair its final answer", async () => {
    const { agent, provider } = agentWith([
      finalAnswer({ answer: "x", confidence: 7 }, "f1"),
      finalAnswer({ answer: "x", confidence: 0.7 }, "f2"),
    ]);
    const res = await agent.run({ question: "q" });
    expect(res.output.confidence).toBe(0.7);
    const feedback = provider.requests[1]!.messages.at(-1)!;
    expect(feedback).toMatchObject({ role: "tool", toolCallId: "f1", isError: true });
    expect(feedback.content).toMatch(/confidence/);
  });

  it("fails with OUTPUT_INVALID after maxOutputRepairs", async () => {
    const { agent } = agentWith([finalAnswer({ answer: 1 })], { maxOutputRepairs: 1 });
    const err = await agent.run({ question: "q" }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(SchemaValidationError);
    expect((err as SchemaValidationError).code).toBe("OUTPUT_INVALID");
    expect((err as AgenticFlowError).run).toMatchObject({ runId: "run-1", state: "failed", steps: 2 });
  });

  it("accepts a JSON text answer when the model skips the tool", async () => {
    const { agent } = agentWith([{ text: 'Sure:\n```json\n{"answer":"ok","confidence":0.5}\n```' }]);
    expect((await agent.run({ question: "q" })).output).toEqual({ answer: "ok", confidence: 0.5 });
  });

  it("nudges the model when it answers in prose", async () => {
    const { agent, provider } = agentWith([{ text: "I think it shipped." }, finalAnswer({ answer: "shipped", confidence: 0.8 })]);
    const res = await agent.run({ question: "q" });
    expect(res.output.answer).toBe("shipped");
    expect(provider.requests[1]!.messages.at(-1)).toMatchObject({ role: "user" });
  });

  it("wraps non-object output schemas and unwraps the result", async () => {
    const provider = new MockProvider({ script: [finalAnswer({ result: ["a", "b"] })] });
    const agent = new Agent({
      name: "list", systemPrompt: "s", input: z.string(), output: z.array(z.string()),
      bridge: makeBridge({ providers: [provider] }),
    });
    const res = await agent.run("go");
    expect(res.output).toEqual(["a", "b"]);
    const schema = provider.requests[0]!.tools![0]!.inputSchema;
    expect(schema).toMatchObject({ type: "object", required: ["result"] });
    expect(provider.requests[0]!.messages[0]).toEqual({ role: "user", content: "go" });
  });

  it("turns tool failures into error results instead of crashing the run", async () => {
    const boom = defineTool({ name: "boom", description: "fails", input: z.object({}), handler: () => { throw new Error("db down"); } });
    const { agent, provider } = agentWith(
      [
        { toolCalls: [
          { id: "a", name: "boom", arguments: {} },
          { id: "b", name: "nope", arguments: {} },
          { id: "c", name: "lookup", arguments: { id: 5 } },
        ] },
        finalAnswer({ answer: "degraded", confidence: 0.1 }),
      ],
      { tools: [lookup, boom] },
    );
    const res = await agent.run({ question: "q" });
    expect(res.output.answer).toBe("degraded");
    const results = provider.requests[1]!.messages.filter((m) => m.role === "tool");
    expect(results.map((r) => r.role === "tool" && r.toolCallId)).toEqual(["a", "b", "c"]);
    expect(results.every((r) => r.role === "tool" && r.isError)).toBe(true);
    expect(results[0]!.content).toMatch(/db down/);
    expect(results[1]!.content).toMatch(/Unknown tool/);
    expect(results[2]!.content).toMatch(/Invalid arguments/);
  });

  it("times out slow tools", async () => {
    const slow = defineTool({
      name: "slow", description: "slow", input: z.object({}), timeoutMs: 10,
      handler: () => new Promise((r) => setTimeout(() => r("late"), 500)),
    });
    const { agent, provider } = agentWith([callTool("slow", {}), finalAnswer({ answer: "x", confidence: 0 })], { tools: [slow] });
    await agent.run({ question: "q" });
    expect(provider.requests[1]!.messages.at(-1)!.content).toMatch(/timed out/);
  });

  it("truncates oversized tool results", async () => {
    const huge = defineTool({ name: "huge", description: "big", input: z.object({}), handler: () => "y".repeat(10_000) });
    const { agent, provider } = agentWith([callTool("huge", {}), finalAnswer({ answer: "x", confidence: 0 })], { tools: [huge], maxToolResultTokens: 100 });
    await agent.run({ question: "q" });
    const content = provider.requests[1]!.messages.at(-1)!.content;
    expect(content.length).toBeLessThan(500);
    expect(content).toMatch(/truncated/);
  });

  it("enforces maxSteps", async () => {
    const { agent, sink } = agentWith([callTool("lookup", { id: "1" })], { budget: { maxSteps: 3 } });
    const err = await agent.run({ question: "q" }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(BudgetExceededError);
    expect((err as BudgetExceededError).kind).toBe("steps");
    expect(sink.events.some((e) => e.type === "budget.exceeded")).toBe(true);
    expect(sink.events.at(-1)).toMatchObject({ type: "run.end", data: { status: "failed" } });
  });

  it("refuses a call it cannot afford in tokens, before calling the provider", async () => {
    const { agent, provider } = agentWith([finalAnswer({ answer: "x", confidence: 1 })], { budget: { maxTokens: 100 } });
    const err = await agent.run({ question: "q" }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(BudgetExceededError);
    expect((err as BudgetExceededError).kind).toBe("tokens");
    expect(provider.calls).toBe(0);
  });

  it("caps max output tokens to what the remaining budget allows", async () => {
    const { agent, provider } = agentWith([finalAnswer({ answer: "x", confidence: 1 })], {
      budget: { maxCostUsd: 0.01, maxOutputTokensPerCall: 4096 },
    });
    await agent.run({ question: "q" });
    const maxOut = provider.requests[0]!.maxOutputTokens;
    // $0.01 at $20/MTok output (minus the input estimate) is < 500 tokens.
    expect(maxOut).toBeLessThan(500);
    expect(maxOut).toBeGreaterThan(64);
  });

  it("refuses the next call when the remaining cost budget cannot cover it", async () => {
    const pricey = { usage: { inputTokens: 1000, outputTokens: 1000 } }; // $0.024 per call on opus-5-5
    const { agent, provider } = agentWith(
      [{ ...callTool("lookup", { id: "1" }), ...pricey }, finalAnswer({ answer: "x", confidence: 1 })],
      { budget: { maxCostUsd: 0.025 } },
    );
    const err = await agent.run({ question: "q" }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(BudgetExceededError);
    expect((err as BudgetExceededError).kind).toBe("cost");
    expect(provider.calls).toBe(1); // second call never made
    expect((err as AgenticFlowError).run!.usage.costUsd).toBeCloseTo(0.024, 6);
  });

  it("detects overspend when a provider reports more usage than the cap allowed", async () => {
    // A provider reporting 1000 output tokens despite a ~250 token cap.
    const pricey = { usage: { inputTokens: 1000, outputTokens: 1000 } };
    const { agent } = agentWith(
      [{ ...callTool("lookup", { id: "1" }), ...pricey }, { ...callTool("lookup", { id: "2" }), ...pricey }],
      { budget: { maxCostUsd: 0.03 } },
    );
    const err = await agent.run({ question: "q" }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(BudgetExceededError);
    expect((err as BudgetExceededError).used).toBeCloseTo(0.048, 6);
  });

  it("refuses to run a cost budget against unpriced models", async () => {
    const provider = new MockProvider({ name: "openai", model: "mystery", script: [finalAnswer({ answer: "x", confidence: 1 })] });
    const agent = new Agent({
      name: "a", systemPrompt: "s", input: z.string(), output: Output,
      bridge: makeBridge({ providers: [provider] }), budget: { maxCostUsd: 1 },
    });
    await expect(agent.run("q")).rejects.toBeInstanceOf(UnknownPricingError);
    expect(provider.calls).toBe(0);
  });

  it("raises RefusalError on a refusal stop", async () => {
    const { agent } = agentWith([{ stopReason: "refusal" }]);
    await expect(agent.run({ question: "q" })).rejects.toBeInstanceOf(RefusalError);
  });

  it("never executes tool calls from a truncated response", async () => {
    const handler = vi.fn(() => "x");
    const spy = defineTool({ name: "spy", description: "d", input: z.object({}), handler });
    const { agent } = agentWith(
      [{ ...callTool("spy", {}), stopReason: "max_tokens" }, finalAnswer({ answer: "ok", confidence: 1 })],
      { tools: [spy] },
    );
    await agent.run({ question: "q" });
    expect(handler).not.toHaveBeenCalled();
  });

  it("continues on the fallback provider when the primary is down", async () => {
    const primary = new MockProvider({ name: "anthropic", model: "claude-opus-5-5", script: [outage("anthropic")] });
    const backup = new MockProvider({ name: "ollama", model: "llama3.2", script: [finalAnswer({ answer: "local", confidence: 0.6 })] });
    const agent = new Agent({
      name: "a", systemPrompt: "s", input: z.string(), output: Output,
      bridge: makeBridge({ providers: [primary, backup], retry: { maxRetries: 0 } }),
    });
    const res = await agent.run("q");
    expect(res.output.answer).toBe("local");
    expect(res.providers).toEqual(["ollama/llama3.2"]);
  });

  it("propagates AllProvidersFailedError with a run snapshot", async () => {
    const { agent } = agentWith([outage("anthropic")]);
    const err = await agent.run({ question: "q" }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(AllProvidersFailedError);
    expect((err as AgenticFlowError).run?.state).toBe("failed");
  });

  it("injects relevant long-term memory into the first message", async () => {
    const store = new InMemoryLongTermStore();
    await store.add({ text: "Customer 42 is a VIP: always offer express shipping" });
    await store.add({ text: "Unrelated note about invoices" });
    const { agent, provider } = agentWith([finalAnswer({ answer: "x", confidence: 1 })], { memory: { longTerm: store } });
    await agent.run({ question: "Is customer 42 a VIP?" });
    const first = provider.requests[0]!.messages[0]!.content;
    expect(first).toMatch(/Relevant long-term memory:\n- Customer 42 is a VIP/);
    expect(first).not.toMatch(/invoices/);
  });

  it("trims context to maxContextTokens during long runs", async () => {
    const chatty = defineTool({ name: "chatty", description: "d", input: z.object({}), handler: () => "z".repeat(2000) });
    const script = [...Array.from({ length: 6 }, (_, i) => callTool("chatty", {}, `c${i}`)), finalAnswer({ answer: "x", confidence: 1 })];
    const { agent, provider } = agentWith(script, { tools: [chatty], memory: { maxContextTokens: 1500 } });
    await agent.run({ question: "q" });
    const last = provider.requests.at(-1)!;
    expect(last.messages.length).toBeLessThan(13);
    expect(last.messages[0]!.role).toBe("user");
  });

  it("validates tool definitions at construction", () => {
    const bridge = makeBridge({ providers: [new MockProvider({ script: [{}] })] });
    const base = { name: "a", systemPrompt: "s", input: z.string(), output: Output, bridge };
    const t = (name: string) => defineTool({ name, description: "d", input: z.object({}), handler: () => 1 });
    expect(() => new Agent({ ...base, tools: [t("final_answer")] })).toThrow(/reserved/);
    expect(() => new Agent({ ...base, tools: [t("bad name")] })).toThrow(/Invalid tool name/);
    expect(() => new Agent({ ...base, tools: [t("x"), t("x")] })).toThrow(/Duplicate/);
  });

  it("is deterministic: same script, same result and transitions", async () => {
    const run = async () => {
      const { agent } = agentWith([callTool("lookup", { id: "1" }), finalAnswer({ answer: "x", confidence: 1 })], { now: () => 0 });
      const r = await agent.run({ question: "q" });
      return { output: r.output, transitions: r.transitions, usage: r.usage, messages: r.messages };
    };
    expect(await run()).toEqual(await run());
  });
});

describe("extractJson", () => {
  it("handles plain, fenced and embedded JSON", () => {
    expect(extractJson('{"a":1}')).toEqual({ a: 1 });
    expect(extractJson('text ```json\n{"a":2}\n``` more')).toEqual({ a: 2 });
    expect(extractJson('Result: {"a":3} done')).toEqual({ a: 3 });
    expect(extractJson("no json here")).toBeUndefined();
  });
});
