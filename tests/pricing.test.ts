import { describe, expect, it } from "vitest";
import { PricingTable } from "../src/core/pricing.js";

describe("PricingTable", () => {
  it("computes exact cost for a known Anthropic model", () => {
    const p = new PricingTable();
    // claude-opus-5-5: $4 in / $20 out / $0.20 cache read per MTok
    expect(p.cost("anthropic", "claude-opus-5-5", { inputTokens: 1_000_000, outputTokens: 0 })).toBe(4);
    expect(p.cost("anthropic", "claude-opus-5-5", { inputTokens: 1000, outputTokens: 500, cacheReadTokens: 10_000 })).toBeCloseTo(
      0.004 + 0.01 + 0.002, 10,
    );
  });

  it("defaults cache write to 1.25x input and cache read to 0.1x input", () => {
    const p = new PricingTable({ "x/m": { inputPerMTok: 10, outputPerMTok: 0 } });
    expect(p.cost("x", "m", { inputTokens: 0, outputTokens: 0, cacheWriteTokens: 1_000_000 })).toBe(12.5);
    expect(p.cost("x", "m", { inputTokens: 0, outputTokens: 0, cacheReadTokens: 1_000_000 })).toBe(1);
  });

  it("resolves exact, bare-model and wildcard keys in that order", () => {
    const p = new PricingTable({
      "acme/*": { inputPerMTok: 1, outputPerMTok: 1 },
      "big": { inputPerMTok: 2, outputPerMTok: 2 },
      "acme/big": { inputPerMTok: 3, outputPerMTok: 3 },
    });
    expect(p.get("acme", "big")?.inputPerMTok).toBe(3);
    expect(p.get("other", "big")?.inputPerMTok).toBe(2);
    expect(p.get("acme", "small")?.inputPerMTok).toBe(1);
  });

  it("returns undefined for unknown models and treats ollama as free", () => {
    const p = new PricingTable();
    expect(p.cost("openai", "some-model", { inputTokens: 10, outputTokens: 10 })).toBeUndefined();
    expect(p.cost("ollama", "llama3.2", { inputTokens: 1e6, outputTokens: 1e6 })).toBe(0);
  });

  it("rejects negative prices", () => {
    expect(() => new PricingTable({}).register("x", { inputPerMTok: -1, outputPerMTok: 0 })).toThrow(RangeError);
  });
});
