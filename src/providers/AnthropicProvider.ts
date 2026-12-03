import Anthropic from "@anthropic-ai/sdk";
import { ProviderError } from "../core/errors.js";
import type { ChatMessage, CompleteOptions, LLMProvider, LLMRequest, LLMResponse, StopReason } from "../core/types.js";

type Effort = "low" | "medium" | "high" | "xhigh" | "max";

/** The slice of the SDK client this adapter uses; lets tests inject a fake. */
export interface AnthropicMessagesClient {
  beta: {
    messages: {
      create(
        params: Anthropic.Beta.MessageCreateParamsNonStreaming,
        options?: { signal?: AbortSignal | undefined },
      ): PromiseLike<Anthropic.Beta.BetaMessage>;
    };
  };
}

export interface AnthropicProviderOptions {
  /** Default "claude-opus-5-5". */
  model?: string;
  /** Uses ANTHROPIC_API_KEY / `ant auth login` credentials when omitted. */
  apiKey?: string;
  client?: AnthropicMessagesClient;
  /** output_config.effort. Omit to use the model's default. */
  effort?: Effort;
  /**
   * Anthropic server-side refusal fallback: if the model declines, the API
   * re-runs the request on a fallback model within the same call. Default true.
   */
  serverSideFallback?: boolean;
  /** Top-level automatic prompt caching (system + tools + history prefix). Default true. */
  promptCaching?: boolean;
}

/**
 * Anthropic Messages API adapter (official @anthropic-ai/sdk).
 * SDK-level retries are disabled: LLMBridge owns retry and fallback policy.
 */
export class AnthropicProvider implements LLMProvider {
  readonly name = "anthropic";
  readonly model: string;
  private readonly client: AnthropicMessagesClient;
  private readonly opts: AnthropicProviderOptions;

  constructor(opts: AnthropicProviderOptions = {}) {
    this.opts = opts;
    this.model = opts.model ?? "claude-opus-5-5";
    this.client =
      opts.client ?? new Anthropic({ maxRetries: 0, ...(opts.apiKey ? { apiKey: opts.apiKey } : {}) });
  }

  buildParams(req: LLMRequest): Anthropic.Beta.MessageCreateParamsNonStreaming {
    const ssf = this.opts.serverSideFallback ?? true;
    return {
      model: this.model,
      max_tokens: req.maxOutputTokens,
      messages: this.toAnthropicMessages(req.messages),
      ...(req.system ? { system: req.system } : {}),
      ...(req.tools?.length
        ? {
            tools: req.tools.map((t) => ({
              name: t.name,
              description: t.description,
              input_schema: t.inputSchema as Anthropic.Beta.BetaTool.InputSchema,
            })),
          }
        : {}),
      ...(this.opts.effort ? { output_config: { effort: this.opts.effort } } : {}),
      ...((this.opts.promptCaching ?? true) ? { cache_control: { type: "ephemeral" as const } } : {}),
      ...(ssf ? { betas: ["server-side-fallback-2026-07-01"], fallbacks: "default" as const } : {}),
    };
  }

  async complete(req: LLMRequest, options: CompleteOptions = {}): Promise<LLMResponse> {
    let msg: Anthropic.Beta.BetaMessage;
    try {
      msg = await this.client.beta.messages.create(this.buildParams(req), { signal: options.signal });
    } catch (err) {
      throw this.mapError(err);
    }

    let text = "";
    const toolCalls: LLMResponse["toolCalls"] = [];
    for (const block of msg.content) {
      if (block.type === "text") text += block.text;
      else if (block.type === "tool_use") {
        toolCalls.push({ id: block.id, name: block.name, arguments: (block.input ?? {}) as Record<string, unknown> });
      }
    }
    return {
      text,
      toolCalls,
      stopReason: mapStop(msg.stop_reason),
      model: msg.model,
      usage: {
        inputTokens: msg.usage.input_tokens,
        outputTokens: msg.usage.output_tokens,
        cacheReadTokens: msg.usage.cache_read_input_tokens ?? 0,
        cacheWriteTokens: msg.usage.cache_creation_input_tokens ?? 0,
      },
      // Keep native blocks (thinking etc.) so the next turn can replay them unchanged.
      providerData: { provider: this.name, raw: msg.content },
    };
  }

  private toAnthropicMessages(messages: ChatMessage[]): Anthropic.Beta.BetaMessageParam[] {
    const out: Anthropic.Beta.BetaMessageParam[] = [];
    let pendingResults: Anthropic.Beta.BetaToolResultBlockParam[] = [];
    const flush = (): void => {
      if (pendingResults.length) out.push({ role: "user", content: pendingResults });
      pendingResults = [];
    };

    for (const m of messages) {
      if (m.role === "tool") {
        pendingResults.push({
          type: "tool_result",
          tool_use_id: m.toolCallId,
          content: m.content,
          ...(m.isError ? { is_error: true } : {}),
        });
        continue;
      }
      flush();
      if (m.role === "user") {
        out.push({ role: "user", content: m.content });
      } else if (m.providerData?.provider === this.name && Array.isArray(m.providerData.raw)) {
        out.push({ role: "assistant", content: m.providerData.raw as Anthropic.Beta.BetaContentBlockParam[] });
      } else {
        const content: Anthropic.Beta.BetaContentBlockParam[] = [];
        if (m.content) content.push({ type: "text", text: m.content });
        for (const c of m.toolCalls ?? []) content.push({ type: "tool_use", id: c.id, name: c.name, input: c.arguments });
        if (content.length) out.push({ role: "assistant", content });
      }
    }
    flush();
    return out;
  }

  private mapError(err: unknown): unknown {
    if (err instanceof Anthropic.APIUserAbortError) return err;
    if (err instanceof Anthropic.APIConnectionError) {
      return new ProviderError(this.name, `connection error: ${err.message}`, { retryable: true, cause: err });
    }
    if (err instanceof Anthropic.APIError) {
      const status = err.status;
      const retryable = status === 408 || status === 409 || status === 429 || (status !== undefined && status >= 500);
      const ra = Number(err.headers?.get("retry-after"));
      return new ProviderError(this.name, err.message, {
        retryable,
        ...(status !== undefined ? { status } : {}),
        ...(Number.isFinite(ra) && ra > 0 ? { retryAfterMs: ra * 1000 } : {}),
        cause: err,
      });
    }
    return err;
  }
}

function mapStop(reason: Anthropic.Beta.BetaStopReason | null): StopReason {
  switch (reason) {
    case "end_turn":
    case "stop_sequence":
      return "end_turn";
    case "tool_use":
      return "tool_use";
    case "max_tokens":
    case "model_context_window_exceeded":
      return "max_tokens";
    case "refusal":
      return "refusal";
    default:
      return "other";
  }
}
