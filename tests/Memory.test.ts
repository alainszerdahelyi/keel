import { describe, expect, it } from "vitest";
import { InMemoryLongTermStore, recallAsContext, ShortTermMemory, tokenize } from "../src/core/Memory.js";
import type { ChatMessage } from "../src/core/types.js";

const user = (content: string): ChatMessage => ({ role: "user", content });
const said = (content: string): ChatMessage => ({ role: "assistant", content });
const big = "x".repeat(400); // ~100 tokens + overhead

describe("ShortTermMemory", () => {
  it("returns everything when under budget", () => {
    const m = new ShortTermMemory({ maxTokens: 10_000 }).add(user("a"), said("b"), user("c"));
    expect(m.view()).toHaveLength(3);
    expect(m.trimmedCount).toBe(0);
  });

  it("drops the oldest messages first and pins the first message", () => {
    // TASK = 5 tokens, each big message = 105 tokens: 250 fits TASK + the two newest.
    const m = new ShortTermMemory({ maxTokens: 250 });
    m.add(user("TASK"), said(big + "1"), user(big + "2"), said(big + "3"), user(big + "4"));
    const v = m.view();
    expect(v[0]).toEqual(user("TASK"));
    expect(v.at(-1)).toEqual(user(big + "4"));
    expect(m.tokenCount(v)).toBeLessThanOrEqual(250);
    expect(v.map((x) => x.content.slice(-1))).toEqual(["K", "3", "4"]);
    expect(m.trimmedCount).toBe(2);
    expect(m.all()).toHaveLength(5); // full log retained
  });

  it("never separates an assistant tool call from its tool results", () => {
    const m = new ShortTermMemory({ maxTokens: 260 });
    m.add(
      user("TASK"),
      { role: "assistant", content: "", toolCalls: [{ id: "1", name: "t", arguments: {} }, { id: "2", name: "t", arguments: {} }] },
      { role: "tool", toolCallId: "1", name: "t", content: big },
      { role: "tool", toolCallId: "2", name: "t", content: big },
      { role: "assistant", content: "", toolCalls: [{ id: "3", name: "t", arguments: {} }] },
      { role: "tool", toolCallId: "3", name: "t", content: big },
    );
    const v = m.view();
    // The first group (~215 tokens) no longer fits next to the second; it goes whole.
    expect(v.map((x) => (x.role === "tool" ? `tool:${x.toolCallId}` : x.role))).toEqual(["user", "assistant", "tool:3"]);
  });

  it("without pinning, the window starts with a user message", () => {
    const m = new ShortTermMemory({ maxTokens: 50, pinFirst: false });
    m.add(user(big), said("short"), user("q"));
    const v = m.view();
    expect(v[0]?.role).toBe("user");
    expect(v.map((x) => x.content)).toEqual(["q"]);
  });

  it("strips provider-native payloads once history has been trimmed", () => {
    const m = new ShortTermMemory({ maxTokens: 150 });
    const withRaw: ChatMessage = { role: "assistant", content: "keep", providerData: { provider: "anthropic", raw: ["thinking"] } };
    m.add(user("TASK"), said(big), user(big), withRaw);
    expect(m.view().find((x) => x.content === "keep")).not.toHaveProperty("providerData");

    const untrimmed = new ShortTermMemory({ maxTokens: 10_000 }).add(user("TASK"), withRaw);
    expect(untrimmed.view()[1]).toHaveProperty("providerData");
  });

  it("is deterministic", () => {
    const build = () => new ShortTermMemory({ maxTokens: 300 }).add(user("T"), said(big), user(big), said(big)).view();
    expect(build()).toEqual(build());
  });

  it("rejects a non-positive budget", () => {
    expect(() => new ShortTermMemory({ maxTokens: 0 })).toThrow(RangeError);
  });
});

describe("InMemoryLongTermStore", () => {
  it("ranks by relevance with a stable tie-break", async () => {
    const s = new InMemoryLongTermStore(() => new Date(0));
    await s.add({ text: "Customer prefers email over phone", tags: ["cust:42"] });
    await s.add({ text: "Refund policy: refunds within 30 days of delivery", tags: ["policy"] });
    await s.add({ text: "Shipping to Switzerland takes 3-5 days", tags: ["policy"] });
    await s.add({ text: "Refunds for damaged items are always approved", tags: ["policy"] });

    const hits = await s.search("refund for a damaged order");
    expect(hits[0]?.text).toMatch(/damaged/);
    expect(hits.map((h) => h.id)).toEqual((await s.search("refund for a damaged order")).map((h) => h.id));
    expect(await s.search("refund", { tags: ["cust:42"] })).toEqual([]);
    expect((await s.search("email", { tags: ["cust:42"] }))[0]?.id).toBe("mem_1");
  });

  it("returns nothing for empty or stopword-only queries and supports delete", async () => {
    const s = new InMemoryLongTermStore();
    const e = await s.add({ text: "alpha beta" });
    expect(await s.search("the and of")).toEqual([]);
    expect(await s.delete(e.id)).toBe(true);
    expect(await s.search("alpha")).toEqual([]);
  });

  it("recallAsContext respects its token budget", async () => {
    const s = new InMemoryLongTermStore();
    for (let i = 0; i < 20; i++) await s.add({ text: `invoice note ${i} ${"detail ".repeat(20)}` });
    const ctx = await recallAsContext(s, "invoice", { maxTokens: 120, limit: 20 });
    expect(ctx.startsWith("Relevant long-term memory:")).toBe(true);
    expect(Math.ceil(ctx.length / 4)).toBeLessThanOrEqual(125);
    expect(await recallAsContext(s, "unrelated", { maxTokens: 100 })).toBe("");
  });

  it("tokenize lowercases, splits on non-letters and drops stopwords", () => {
    expect(tokenize("The Order #A-1234 is LATE!")).toEqual(["order", "1234", "late"]);
  });
});
