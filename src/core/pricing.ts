import type { TokenUsage } from "./types.js";

/** Prices in USD per million tokens. */
export interface TokenPrices {
  inputPerMTok: number;
  outputPerMTok: number;
  /** Defaults to 10% of the input price. */
  cacheReadPerMTok?: number;
  /** Defaults to 125% of the input price (5-minute cache write). */
  cacheWritePerMTok?: number;
}

export interface ModelPrice extends TokenPrices {
  /**
   * Higher prices for long prompts. A call whose prompt (input + cache read +
   * cache write tokens) exceeds `thresholdTokens` is billed entirely at these rates.
   */
  longContext?: TokenPrices & { thresholdTokens: number };
}

/**
 * Anthropic first-party list prices (USD / MTok) as of 2026-11.
 * Override or extend at any time with PricingTable.register().
 */
export const DEFAULT_PRICES: Record<string, ModelPrice> = {
  "anthropic/claude-fable-5-2": { inputPerMTok: 8, outputPerMTok: 40, cacheReadPerMTok: 0.2 },
  "anthropic/claude-fable-5-1": { inputPerMTok: 10, outputPerMTok: 50, cacheReadPerMTok: 0.25 },
  "anthropic/claude-opus-5-5": { inputPerMTok: 4, outputPerMTok: 20, cacheReadPerMTok: 0.2 },
  "anthropic/claude-opus-5": { inputPerMTok: 5, outputPerMTok: 25 },
  "anthropic/claude-opus-4-8": { inputPerMTok: 5, outputPerMTok: 25 },
  "anthropic/claude-sonnet-5-5": { inputPerMTok: 2, outputPerMTok: 10, cacheReadPerMTok: 0.1 },
  "anthropic/claude-sonnet-5": { inputPerMTok: 2, outputPerMTok: 10 },
  "anthropic/claude-haiku-5-5": {
    inputPerMTok: 0.1,
    outputPerMTok: 0.5,
    longContext: { thresholdTokens: 100_000, inputPerMTok: 0.5, outputPerMTok: 2.5 },
  },
  "anthropic/claude-haiku-4-5": { inputPerMTok: 1, outputPerMTok: 5 },
  // Local inference has no per-token bill.
  "ollama/*": { inputPerMTok: 0, outputPerMTok: 0 },
  "mock/*": { inputPerMTok: 0, outputPerMTok: 0 },
};

/**
 * Safety factor on heuristic prompt estimates when checking long-context
 * thresholds in budget checks (newer tokenizers produce ~30% more tokens).
 */
export const LONG_CONTEXT_MARGIN = 1.5;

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
    const tiers: TokenPrices[] = price.longContext ? [price, price.longContext] : [price];
    for (const t of tiers) {
      if ([t.inputPerMTok, t.outputPerMTok, t.cacheReadPerMTok ?? 0, t.cacheWritePerMTok ?? 0].some((v) => v < 0)) {
        throw new RangeError(`Negative price for ${key}`);
      }
    }
    if (price.longContext && !(price.longContext.thresholdTokens > 0)) {
      throw new RangeError(`Invalid long-context threshold for ${key}`);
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
    const price = this.get(provider, model);
    if (!price) return undefined;
    const prompt = usage.inputTokens + (usage.cacheReadTokens ?? 0) + (usage.cacheWriteTokens ?? 0);
    const p: TokenPrices =
      price.longContext && prompt > price.longContext.thresholdTokens ? price.longContext : price;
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
