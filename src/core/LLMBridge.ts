import type { AuditLogger } from "../monitoring/AuditLogger.js";
import { InMemoryResponseCache, type ResponseCache } from "./cache.js";
import { AllProvidersFailedError, ProviderError, type FailedAttempt } from "./errors.js";
import { sha256, stableStringify } from "./hash.js";
import { LONG_CONTEXT_MARGIN, PricingTable } from "./pricing.js";
import type { LLMProvider, LLMRequest, LLMResponse } from "./types.js";

export interface RetryPolicy {
  /** Retries per provider for retryable errors (429, 5xx, network). Default 1. */
  maxRetries: number;
  /** Exponential backoff: base * 2^attempt, capped at maxDelayMs. No jitter, so runs are reproducible. */
  baseDelayMs: number;
  maxDelayMs: number;
}

export interface CircuitBreakerPolicy {
  /** Consecutive failed calls before a provider is skipped. Default 3. */
  failureThreshold: number;
  /** How long a tripped provider is skipped. Default 30s. */
  cooldownMs: number;
}

export interface LLMBridgeOptions {
  /** Providers in priority order. The first healthy one serves each call. */
  providers: LLMProvider[];
  /** Response cache. Default: in-memory LRU. Pass false to disable. */
  cache?: ResponseCache | false;
  retry?: Partial<RetryPolicy>;
  circuitBreaker?: Partial<CircuitBreakerPolicy>;
  /** Per-attempt timeout. Default 120s. */
  timeoutMs?: number;
  pricing?: PricingTable;
  logger?: AuditLogger;
  now?: () => number;
  sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
}

export interface BridgeCallContext {
  signal?: AbortSignal;
  runId?: string;
  agent?: string;
  step?: number;
  /** Set false to bypass the cache for this call. Default true. */
  cache?: boolean;
}

export interface BridgeResponse extends LLMResponse {
  provider: string;
  cached: boolean;
  latencyMs: number;
  /** USD cost of this call: 0 on a cache hit, undefined if the model has no registered price. */
  costUsd: number | undefined;
  /** Failed attempts before the one that succeeded. */
  failedAttempts: FailedAttempt[];
}

interface CircuitState {
  failures: number;
  openUntil: number;
}

const defaultSleep = (ms: number, signal?: AbortSignal): Promise<void> =>
  new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(signal.reason);
    const t = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = (): void => {
      clearTimeout(t);
      reject(signal?.reason);
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });

/**
 * Resilient front door to one or more LLM providers:
 * cache lookup -> provider 1 (with retries + timeout) -> provider 2 -> ... -> AllProvidersFailedError.
 */
export class LLMBridge {
  readonly providers: readonly LLMProvider[];
  readonly pricing: PricingTable;
  private readonly cache: ResponseCache | undefined;
  private readonly retry: RetryPolicy;
  private readonly breaker: CircuitBreakerPolicy;
  private readonly timeoutMs: number;
  private readonly logger: AuditLogger | undefined;
  private readonly now: () => number;
  private readonly sleep: (ms: number, signal?: AbortSignal) => Promise<void>;
  private readonly circuits = new Map<string, CircuitState>();

  constructor(opts: LLMBridgeOptions) {
    if (opts.providers.length === 0) throw new Error("LLMBridge needs at least one provider");
    const names = new Set(opts.providers.map((p) => `${p.name}/${p.model}`));
    if (names.size !== opts.providers.length) throw new Error("Duplicate provider/model in LLMBridge");
    this.providers = opts.providers;
    this.cache = opts.cache === false ? undefined : (opts.cache ?? new InMemoryResponseCache());
    this.retry = { maxRetries: 1, baseDelayMs: 200, maxDelayMs: 4000, ...opts.retry };
    this.breaker = { failureThreshold: 3, cooldownMs: 30_000, ...opts.circuitBreaker };
    this.timeoutMs = opts.timeoutMs ?? 120_000;
    this.pricing = opts.pricing ?? new PricingTable();
    this.logger = opts.logger;
    this.now = opts.now ?? Date.now;
    this.sleep = opts.sleep ?? defaultSleep;
  }

  /** Deterministic cache key over everything that shapes the answer. Provider-agnostic on purpose. */
  static cacheKey(req: LLMRequest): string {
    return sha256(
      stableStringify({
        system: req.system ?? "",
        messages: req.messages.map((m) => (m.role === "assistant" ? { ...m, providerData: undefined } : m)),
        tools: req.tools ?? [],
        maxOutputTokens: req.maxOutputTokens,
      }),
    );
  }

  /**
   * Worst-case USD price per token across all configured providers.
   * Undefined if any provider is unpriced.
   *
   * Long-context rates count whenever the estimated prompt could cross a
   * model's threshold. The estimate is heuristic and newer tokenizers produce
   * more tokens for the same text, so it is scaled by LONG_CONTEXT_MARGIN first.
   * Without an estimate, long-context rates always count.
   */
  worstCasePrice(estInputTokens?: number): { inputPerToken: number; outputPerToken: number } | undefined {
    let input = 0;
    let output = 0;
    for (const p of this.providers) {
      const price = this.pricing.get(p.name, p.model);
      if (!price) return undefined;
      const lc = price.longContext;
      const tiers =
        lc && (estInputTokens === undefined || estInputTokens * LONG_CONTEXT_MARGIN > lc.thresholdTokens)
          ? [price, lc]
          : [price];
      for (const t of tiers) {
        input = Math.max(input, t.inputPerMTok / 1e6, (t.cacheWritePerMTok ?? t.inputPerMTok * 1.25) / 1e6);
        output = Math.max(output, t.outputPerMTok / 1e6);
      }
    }
    return { inputPerToken: input, outputPerToken: output };
  }

  async complete(req: LLMRequest, ctx: BridgeCallContext = {}): Promise<BridgeResponse> {
    const base = { runId: ctx.runId, agent: ctx.agent, step: ctx.step };
    const useCache = this.cache !== undefined && ctx.cache !== false;
    const key = useCache ? LLMBridge.cacheKey(req) : "";

    if (useCache) {
      const started = this.now();
      const hit = await this.cache!.get(key);
      if (hit) {
        const latencyMs = this.now() - started;
        this.logger?.log({
          ...base, type: "cache.hit", provider: hit.provider, model: hit.response.model,
          latencyMs, costUsd: 0, data: { key },
        });
        return { ...hit.response, provider: hit.provider, cached: true, latencyMs, costUsd: 0, failedAttempts: [] };
      }
    }

    const failed: FailedAttempt[] = [];
    const candidates = this.orderedCandidates();

    for (let i = 0; i < candidates.length; i++) {
      const provider = candidates[i]!;
      if (i > 0) {
        this.logger?.log({
          ...base, type: "llm.fallback", provider: provider.name, model: provider.model,
          data: { from: `${candidates[i - 1]!.name}/${candidates[i - 1]!.model}`, reason: failed.at(-1)?.error },
        });
      }

      for (let attempt = 0; attempt <= this.retry.maxRetries; attempt++) {
        ctx.signal?.throwIfAborted();
        const started = this.now();
        this.logger?.log({
          ...base, type: "llm.request", provider: provider.name, model: provider.model,
          data: {
            attempt,
            maxOutputTokens: req.maxOutputTokens,
            tools: (req.tools ?? []).map((t) => t.name),
            ...(this.logger.recordsContent ? { system: req.system, messages: req.messages } : {}),
          },
        });

        try {
          const res = await this.callWithTimeout(provider, req, ctx.signal);
          const latencyMs = this.now() - started;
          this.recordSuccess(provider);
          const costUsd = this.pricing.cost(provider.name, res.model, res.usage);
          this.logger?.log({
            ...base, type: "llm.response", provider: provider.name, model: res.model,
            inputTokens: res.usage.inputTokens + (res.usage.cacheReadTokens ?? 0) + (res.usage.cacheWriteTokens ?? 0),
            outputTokens: res.usage.outputTokens, latencyMs,
            ...(costUsd !== undefined ? { costUsd } : {}),
            data: {
              attempt, stopReason: res.stopReason, usage: res.usage, priced: costUsd !== undefined,
              toolCalls: res.toolCalls.map((c) => c.name),
              ...(this.logger.recordsContent ? { text: res.text, toolCallArgs: res.toolCalls } : {}),
            },
          });
          if (useCache && res.stopReason !== "refusal" && res.stopReason !== "max_tokens") {
            await this.cache!.set(key, { provider: provider.name, response: res });
          }
          return { ...res, provider: provider.name, cached: false, latencyMs, costUsd, failedAttempts: failed };
        } catch (err) {
          // Caller cancellation is not a provider fault: stop immediately, no fallback.
          if (ctx.signal?.aborted) throw ctx.signal.reason ?? err;
          const latencyMs = this.now() - started;
          const pe = toProviderError(provider.name, err);
          failed.push({ provider: `${provider.name}/${provider.model}`, attempt, error: pe.message, retryable: pe.retryable, latencyMs });
          this.logger?.log({
            ...base, type: "llm.error", provider: provider.name, model: provider.model, latencyMs,
            data: { attempt, error: pe.message, status: pe.status, retryable: pe.retryable },
          });
          if (!pe.retryable || attempt === this.retry.maxRetries) break;
          const backoff = Math.min(this.retry.baseDelayMs * 2 ** attempt, this.retry.maxDelayMs);
          await this.sleep(Math.min(Math.max(backoff, pe.retryAfterMs ?? 0), this.retry.maxDelayMs), ctx.signal);
        }
      }
      this.recordFailure(provider, base);
    }
    throw new AllProvidersFailedError(failed);
  }

  /** Healthy providers in priority order; if every circuit is open, try them all anyway. */
  private orderedCandidates(): LLMProvider[] {
    const t = this.now();
    const healthy = this.providers.filter((p) => (this.circuits.get(circuitKey(p))?.openUntil ?? 0) <= t);
    return healthy.length > 0 ? healthy : [...this.providers];
  }

  private recordSuccess(p: LLMProvider): void {
    this.circuits.delete(circuitKey(p));
  }

  private recordFailure(p: LLMProvider, base: { runId?: string | undefined; agent?: string | undefined }): void {
    const state = this.circuits.get(circuitKey(p)) ?? { failures: 0, openUntil: 0 };
    state.failures++;
    if (state.failures >= this.breaker.failureThreshold) {
      state.openUntil = this.now() + this.breaker.cooldownMs;
      state.failures = 0;
      this.logger?.log({
        ...base, type: "circuit.open", provider: p.name, model: p.model,
        data: { cooldownMs: this.breaker.cooldownMs },
      });
    }
    this.circuits.set(circuitKey(p), state);
  }

  private async callWithTimeout(provider: LLMProvider, req: LLMRequest, outer?: AbortSignal): Promise<LLMResponse> {
    const controller = new AbortController();
    const onOuterAbort = (): void => controller.abort(outer?.reason);
    outer?.addEventListener("abort", onOuterAbort, { once: true });
    let timer: ReturnType<typeof setTimeout> | undefined;
    const timeout = new Promise<never>((_, reject) => {
      timer = setTimeout(() => {
        const err = new ProviderError(provider.name, `timed out after ${this.timeoutMs}ms`, { retryable: true });
        controller.abort(err);
        reject(err);
      }, this.timeoutMs);
    });
    try {
      return await Promise.race([provider.complete(req, { signal: controller.signal }), timeout]);
    } finally {
      clearTimeout(timer);
      outer?.removeEventListener("abort", onOuterAbort);
    }
  }
}

const circuitKey = (p: LLMProvider): string => `${p.name}/${p.model}`;

function toProviderError(provider: string, err: unknown): ProviderError {
  if (err instanceof ProviderError) return err;
  const message = err instanceof Error ? err.message : String(err);
  // Unknown failures (bugs in an adapter, unexpected throws) are not retried on the same provider,
  // but the bridge still falls back to the next one.
  return new ProviderError(provider, message, { retryable: false, cause: err });
}
