import { ProviderError } from "../core/errors.js";
import type { CompleteOptions, LLMProvider, LLMRequest, LLMResponse, ToolCall } from "../core/types.js";

export type ScriptStep =
  | Partial<LLMResponse>
  | Error
  | ((req: LLMRequest, callIndex: number) => Partial<LLMResponse> | Error | Promise<Partial<LLMResponse> | Error>);

export interface MockProviderOptions {
  name?: string;
  model?: string;
  /** Responses served in order. When exhausted, the last one repeats. */
  script: ScriptStep[];
  /** Artificial latency per call. */
  delayMs?: number;
}

/** Deterministic scripted provider for tests, examples and offline development. */
export class MockProvider implements LLMProvider {
  readonly name: string;
  readonly model: string;
  readonly requests: LLMRequest[] = [];
  private readonly script: ScriptStep[];
  private readonly delayMs: number;

  constructor(opts: MockProviderOptions) {
    if (opts.script.length === 0) throw new Error("MockProvider needs at least one script step");
    this.name = opts.name ?? "mock";
    this.model = opts.model ?? "mock-model";
    this.script = opts.script;
    this.delayMs = opts.delayMs ?? 0;
  }

  get calls(): number {
    return this.requests.length;
  }

  async complete(req: LLMRequest, options: CompleteOptions = {}): Promise<LLMResponse> {
    const index = this.requests.length;
    this.requests.push(structuredClone(req));
    if (this.delayMs > 0) {
      await new Promise<void>((resolve, reject) => {
        const t = setTimeout(resolve, this.delayMs);
        options.signal?.addEventListener("abort", () => { clearTimeout(t); reject(options.signal?.reason); }, { once: true });
      });
    }
    const raw = this.script[Math.min(index, this.script.length - 1)]!;
    const step = typeof raw === "function" ? await raw(req, index) : raw;
    if (step instanceof Error) throw step;
    const toolCalls = step.toolCalls ?? [];
    return {
      text: step.text ?? "",
      toolCalls,
      stopReason: step.stopReason ?? (toolCalls.length ? "tool_use" : "end_turn"),
      model: step.model ?? this.model,
      usage: step.usage ?? { inputTokens: 100, outputTokens: 20 },
      ...(step.providerData ? { providerData: step.providerData } : {}),
    };
  }
}

/** Builds a tool call response. */
export const callTool = (name: string, args: Record<string, unknown>, id = `call_${name}`): Partial<LLMResponse> => ({
  toolCalls: [{ id, name, arguments: args } satisfies ToolCall],
});

/** Builds a final_answer response. */
export const finalAnswer = (output: unknown, id = "call_final"): Partial<LLMResponse> =>
  callTool("final_answer", output as Record<string, unknown>, id);

/** A provider error as a real outage would produce it (e.g. 529 overloaded). */
export const outage = (provider: string, status = 529): ProviderError =>
  new ProviderError(provider, `HTTP ${status}: overloaded`, { status, retryable: status === 429 || status >= 500 });

/** Wraps a provider so its first `failures` calls throw, then it behaves normally (chaos testing). */
export function withFailures(provider: LLMProvider, failures: number, error: () => Error = () => outage(provider.name)): LLMProvider {
  let remaining = failures;
  return {
    name: provider.name,
    model: provider.model,
    complete(req, opts) {
      if (remaining > 0) {
        remaining--;
        return Promise.reject(error());
      }
      return provider.complete(req, opts);
    },
  };
}
