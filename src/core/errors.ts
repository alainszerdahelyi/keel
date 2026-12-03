import type { TokenUsage } from "./types.js";

export interface RunSnapshot {
  runId: string;
  agent: string;
  state: string;
  steps: number;
  usage: TokenUsage & { costUsd: number };
}

export class AgenticFlowError extends Error {
  readonly code: string;
  /** Set by Agent.run when the error ends a run: what was spent before it failed. */
  run?: RunSnapshot;

  constructor(code: string, message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = new.target.name;
    this.code = code;
  }
}

/** A single provider call failed. `retryable` says whether the same provider may succeed on retry. */
export class ProviderError extends AgenticFlowError {
  readonly provider: string;
  readonly retryable: boolean;
  readonly status: number | undefined;
  readonly retryAfterMs: number | undefined;

  constructor(
    provider: string,
    message: string,
    opts: { retryable: boolean; status?: number; retryAfterMs?: number; cause?: unknown },
  ) {
    super("PROVIDER_ERROR", `[${provider}] ${message}`, { cause: opts.cause });
    this.provider = provider;
    this.retryable = opts.retryable;
    this.status = opts.status;
    this.retryAfterMs = opts.retryAfterMs;
  }
}

export interface FailedAttempt {
  provider: string;
  attempt: number;
  error: string;
  retryable: boolean;
  latencyMs: number;
}

export class AllProvidersFailedError extends AgenticFlowError {
  readonly attempts: FailedAttempt[];
  constructor(attempts: FailedAttempt[]) {
    super(
      "ALL_PROVIDERS_FAILED",
      `All providers failed: ${attempts.map((a) => `${a.provider}#${a.attempt}: ${a.error}`).join("; ")}`,
    );
    this.attempts = attempts;
  }
}

export type BudgetKind = "tokens" | "cost" | "steps";

export class BudgetExceededError extends AgenticFlowError {
  readonly kind: BudgetKind;
  readonly limit: number;
  readonly used: number;
  constructor(kind: BudgetKind, limit: number, used: number, detail?: string) {
    super(
      "BUDGET_EXCEEDED",
      `${kind} budget exceeded: used ${used}, limit ${limit}${detail ? ` (${detail})` : ""}`,
    );
    this.kind = kind;
    this.limit = limit;
    this.used = used;
  }
}

export class SchemaValidationError extends AgenticFlowError {
  readonly issues: unknown;
  constructor(code: "INPUT_INVALID" | "OUTPUT_INVALID", message: string, issues: unknown) {
    super(code, message);
    this.issues = issues;
  }
}

export class UnknownPricingError extends AgenticFlowError {
  constructor(provider: string, model: string) {
    super(
      "UNKNOWN_PRICING",
      `No price registered for ${provider}/${model}; a cost budget cannot be enforced. Register one with PricingTable.register().`,
    );
  }
}

export class RefusalError extends AgenticFlowError {
  constructor(provider: string, model: string) {
    super("REFUSAL", `Model ${provider}/${model} declined the request`);
  }
}

export class InvalidTransitionError extends AgenticFlowError {
  constructor(from: string, to: string) {
    super("INVALID_TRANSITION", `Illegal agent state transition ${from} -> ${to}`);
  }
}
