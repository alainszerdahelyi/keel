/**
 * Customer-support agent: looks up an order with a tool, answers with a typed
 * result, stays inside a cost budget, and survives a primary-provider outage.
 *
 *   npm run example                         # offline, deterministic, $0
 *   LIVE=1 npm run example                  # Anthropic (claude-opus-5-5) + local Ollama fallback
 *   LIVE=1 CHAOS=1 npm run example          # ...and force the Anthropic call to fail first
 */
import { z } from "zod";
import {
  Agent,
  KeelError,
  AnthropicProvider,
  AuditLogger,
  BudgetExceededError,
  defineTool,
  JsonlFileSink,
  LLMBridge,
  MemorySink,
  OllamaProvider,
  summarize,
  type LLMProvider,
  type LLMRequest,
} from "../src/index.js";
import { MockProvider, outage, withFailures } from "../src/testing/index.js";

// ------------------------------------------------------------ mock database

const ORDERS: Record<string, { customer: string; status: string; carrier: string; eta: string; total: number }> = {
  "A-1001": { customer: "Dana Keller", status: "shipped", carrier: "DHL", eta: "2026-12-05", total: 129.0 },
  "A-1002": { customer: "Luca Moretti", status: "delayed", carrier: "UPS", eta: "2026-12-11", total: 54.5 },
};

const lookupOrder = defineTool({
  name: "lookup_order",
  description: "Fetch an order by its id (format A-1234). Returns status, carrier, ETA and total.",
  input: z.object({ orderId: z.string().regex(/^A-\d{4}$/) }),
  handler: async ({ orderId }) => {
    await new Promise((resolve) => setTimeout(resolve, 5)); // simulated DB latency
    const order = ORDERS[orderId];
    if (!order) throw new Error(`Order ${orderId} not found`);
    return { orderId, ...order };
  },
});

// ------------------------------------------------------------ agent contract

const Ticket = z.object({
  customerMessage: z.string().min(1),
  orderId: z.string().optional(),
});

const Reply = z.object({
  reply: z.string().describe("The message to send to the customer"),
  orderStatus: z.enum(["shipped", "delayed", "delivered", "unknown"]),
  escalate: z.boolean().describe("True if a human agent must follow up"),
});

// ------------------------------------------------------------ providers

/**
 * Offline stand-in for a model: deterministic and driven by the conversation,
 * so the example runs without API keys.
 */
function simulatedModel(req: LLMRequest) {
  const last = req.messages.at(-1)!;
  if (last.role === "user") {
    const id = /A-\d{4}/.exec(last.content)?.[0] ?? "A-0000";
    return {
      text: "Let me look that up.",
      toolCalls: [{ id: "call_lookup", name: "lookup_order", arguments: { orderId: id } }],
      usage: { inputTokens: 620, outputTokens: 45 },
    };
  }
  if (last.role === "tool" && last.isError) {
    return {
      toolCalls: [{
        id: "call_final", name: "final_answer",
        arguments: { reply: "I couldn't find that order. A colleague will contact you shortly.", orderStatus: "unknown", escalate: true },
      }],
      usage: { inputTokens: 700, outputTokens: 60 },
    };
  }
  const order = JSON.parse(last.content) as { orderId: string; status: "shipped" | "delayed"; carrier: string; eta: string };
  const reply =
    order.status === "delayed"
      ? `Sorry, order ${order.orderId} is delayed with ${order.carrier}; the new ETA is ${order.eta}. We've flagged it for a follow-up.`
      : `Good news: order ${order.orderId} has shipped with ${order.carrier} and should arrive by ${order.eta}.`;
  return {
    toolCalls: [{
      id: "call_final", name: "final_answer",
      arguments: { reply, orderStatus: order.status, escalate: order.status === "delayed" },
    }],
    usage: { inputTokens: 760, outputTokens: 80 },
  };
}

const live = process.env.LIVE === "1";
const chaos = live ? process.env.CHAOS === "1" : true;

function buildProviders(): LLMProvider[] {

  let primary: LLMProvider = live
    ? new AnthropicProvider({ model: "claude-opus-5-5", effort: "low" })
    : new MockProvider({ name: "anthropic", model: "claude-opus-5-5", script: [simulatedModel] });
  const fallback: LLMProvider = live
    ? new OllamaProvider({ model: process.env.OLLAMA_MODEL ?? "llama3.2" })
    : new MockProvider({ name: "ollama", model: "llama3.2", script: [simulatedModel] });

  // Chaos: the primary's first two calls fail with HTTP 529 (overloaded).
  // With maxRetries=1 that exhausts the primary for step 1, so the bridge falls back.
  if (chaos) primary = withFailures(primary, 2, () => outage("anthropic", 529));
  return [primary, fallback];
}

// ------------------------------------------------------------ wiring

const memorySink = new MemorySink();
const logger = new AuditLogger({
  sinks: [memorySink, new JsonlFileSink("audit/customer-support.jsonl")],
  // Mask e-mail addresses before anything reaches disk.
  redact: (s) => s.replace(/[\w.+-]+@[\w-]+\.[\w.]+/g, "[email]"),
});

const bridge = new LLMBridge({
  providers: buildProviders(),
  retry: { maxRetries: 1, baseDelayMs: 50 },
  timeoutMs: 60_000,
  logger,
});

const supportAgent = new Agent({
  name: "customer-support",
  systemPrompt:
    "You are a customer support agent for an online shop. Always look the order up before answering. " +
    "Be brief and friendly. Escalate when an order is delayed or cannot be found.",
  input: Ticket,
  output: Reply,
  tools: [lookupOrder],
  bridge,
  logger,
  budget: { maxCostUsd: 0.05, maxSteps: 6, maxOutputTokensPerCall: 1024 },
});

const usd = (n: number) => `$${n.toFixed(6)}`;

async function handle(label: string, agent: typeof supportAgent, ticket: z.input<typeof Ticket>) {
  console.log(`\n▶ ${label}`);
  try {
    const res = await agent.run(ticket);
    console.log("  reply:    ", res.output.reply);
    console.log("  status:   ", res.output.orderStatus, res.output.escalate ? "(escalated)" : "");
    console.log("  served by ", res.providers.join(" → "));
    console.log(
      `  ${res.steps} steps · ${res.usage.inputTokens + res.usage.outputTokens} tokens · ` +
        `${usd(res.usage.costUsd)} · ${res.usage.cachedCalls} cached · ${res.durationMs}ms`,
    );
  } catch (err) {
    if (err instanceof BudgetExceededError) {
      console.log(`  ✋ stopped by ${err.kind} budget: ${err.message}`);
      console.log(`  spent before stopping: ${usd(err.run?.usage.costUsd ?? 0)}`);
    } else if (err instanceof KeelError) {
      console.log(`  ✖ ${err.code}: ${err.message}`);
    } else {
      throw err;
    }
  }
}

await handle(
  chaos
    ? "Ticket 1: primary is down (HTTP 529); the fallback serves step 1, the primary resumes for step 2"
    : "Ticket 1: order lookup, the primary answers directly",
  supportAgent,
  { customerMessage: "Hi, where is my order A-1001? (reach me at dana@example.com)" },
);
await handle(chaos ? "Ticket 2: delayed order, the primary has recovered" : "Ticket 2: delayed order", supportAgent, {
  customerMessage: "My order A-1002 still hasn't arrived.",
});
await handle("Ticket 3: the same question again, answered from cache", supportAgent, {
  customerMessage: "My order A-1002 still hasn't arrived.",
});
await handle("Ticket 4: unknown order, the tool error is handled", supportAgent, {
  customerMessage: "What about order A-9999?",
});

const tightAgent = new Agent({
  name: "customer-support-tight",
  systemPrompt: "You are a customer support agent. Always look the order up before answering.",
  input: Ticket,
  output: Reply,
  tools: [lookupOrder],
  bridge,
  logger,
  budget: { maxCostUsd: 0.005 },
});
await handle("Ticket 5: a second agent under a $0.005 budget", tightAgent, {
  customerMessage: "Where is A-1001? Please answer in detail.",
});

await logger.close();
await memorySink.exportJson("audit/customer-support-report.json");

const s = summarize(memorySink.events);
console.log("\n── Audit summary ─────────────────────────────");
console.log(
  `  runs ${s.runs} · LLM calls ${s.llmCalls} · cache hits ${s.cacheHits} · errors ${s.errors} · ` +
    `fallbacks ${s.fallbacks} · tool calls ${s.toolCalls}`,
);
console.log(
  `  tokens in ${s.inputTokens} / out ${s.outputTokens} · total ${usd(s.costUsd)} · ` +
    `avg LLM latency ${s.avgLlmLatencyMs.toFixed(1)}ms`,
);
for (const [k, v] of Object.entries(s.byProvider)) console.log(`  ${k}: ${v.calls} calls, ${usd(v.costUsd)}`);
console.log("  events → audit/customer-support.jsonl, report → audit/customer-support-report.json");
