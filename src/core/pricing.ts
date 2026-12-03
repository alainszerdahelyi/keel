import type { TokenUsage } from "./types.js";

/** Prices in USD per million tokens. */
export interface ModelPrice {
  inputPerMTok: number;
  outputPerMTok: number;
  /** Defaults to 10% of the input price. */
  cacheReadPerMTok?: number;
  /** Defaults to 125% of the input price (5-minute cache write). */
  cacheWritePerMTok?: number;
}

/**
 * Anthropic first-party list prices (USD / MTok) as of 2026-11.
 * Override or extend at any time with PricingTable.register().
 */
export const DEFAULT_PRICES: Record<string, ModelPrice> = {
  "anthropic/claude-fable-5-2": { inputPerMTok: 8, outputPerMTok: 40, cacheReadPerMTok: 0.2 },
  "anthropic/claude-fable-5-1": { inputPerMTok: 10, outputPerMTok: 50 },
  "anthropic/claude-opus-5-5": { inputPerMTok: 4, outputPerMTok: 20, cacheReadPerMTok: 0.2 },
  "anthropic/claude-opus-5": { inputPerMTok: 5, outputPerMTok: 25 },
  "anthropic/claude-opus-4-8": { inputPerMTok: 5, outputPerMTok: 25 },
  "anthropic/claude-sonnet-5-5": { inputPerMTok: 2, outputPerMTok: 10, cacheReadPerMTok: 0.1 },
  "anthropic/claude-sonnet-5": { inputPerMTok: 2, outputPerMTok: 10 },
  "anthropic/claude-haiku-5-5": { inputPerMTok: 0.1, outputPerMTok: 0.5 },
  "anthropic/claude-haiku-4-5": { inputPerMTok: 1, outputPerMTok: 5 },
  // Local inference has no per-token bill.
  "ollama/*": { inputPerMTok: 0, outputPerMTok: 0 },
  "mock/*": { inputPerMTok: 0, outputPerMTok: 0 },
};

const round = (usd: number): number => Math.round(usd * 1e10) / 1e10;

/**
 * Lookup order: exact "provider/model", then bare "model", then "provider/*".
 */
export class PricingTable {
  private readonly prices = new Map<string, ModelPrice>();

  constructor(initial: Record<string, ModelPrice> = DEFAULT_PRICES) {
    for (const [key, price] of Object.entries(initial)) this.register(key, price);
  }

  register(key: string, price: ModelPrice): this {
    if (price.inputPerMTok < 0 || price.outputPerMTok < 0) {
      throw new RangeError(`Negative price for ${key}`);
    }
    this.prices.set(key, price);
    return this;
  }

  get(provider: string, model: string): ModelPrice | undefined {
    return (
      this.prices.get(`${provider}/${model}`) ??
      this.prices.get(model) ??
      this.prices.get(`${provider}/*`)
    );
  }

  /** Exact cost of a call, or undefined when the model has no registered price. */
  cost(provider: string, model: string, usage: TokenUsage): number | undefined {
    const p = this.get(provider, model);
    if (!p) return undefined;
    const cacheRead = p.cacheReadPerMTok ?? p.inputPerMTok * 0.1;
    const cacheWrite = p.cacheWritePerMTok ?? p.inputPerMTok * 1.25;
    return round(
      (usage.inputTokens * p.inputPerMTok +
        usage.outputTokens * p.outputPerMTok +
        (usage.cacheReadTokens ?? 0) * cacheRead +
        (usage.cacheWriteTokens ?? 0) * cacheWrite) /
        1_000_000,
    );
  }
}
