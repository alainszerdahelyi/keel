import { ProviderError } from "../core/errors.js";
import type { ChatMessage, CompleteOptions, LLMProvider, LLMRequest, LLMResponse, StopReason } from "../core/types.js";
import { postJson, type FetchLike } from "./http.js";

export interface OpenAIProviderOptions {
  model: string;
  /** Default: process.env.OPENAI_API_KEY. */
  apiKey?: string;
  /** Default https://api.openai.com/v1. Any Chat Completions-compatible endpoint works. */
  baseUrl?: string;
  /** Provider name used for pricing and logs. Default "openai". */
  name?: string;
  fetch?: FetchLike;
}

interface OAIToolCall { id: string; type: "function"; function: { name: string; arguments: string } }
interface OAIResponse {
  model: string;
  choices: { message: { content: string | null; tool_calls?: OAIToolCall[] }; finish_reason: string }[];
  usage?: { prompt_tokens: number; completion_tokens: number; prompt_tokens_details?: { cached_tokens?: number } };
}

/** OpenAI Chat Completions adapter over fetch (no extra dependency). Register a price for your model. */
export class OpenAIProvider implements LLMProvider {
  readonly name: string;
  readonly model: string;
  private readonly apiKey: string | undefined;
  private readonly baseUrl: string;
  private readonly fetchImpl: FetchLike;

  constructor(opts: OpenAIProviderOptions) {
    this.name = opts.name ?? "openai";
    this.model = opts.model;
    this.apiKey = opts.apiKey ?? process.env.OPENAI_API_KEY;
    this.baseUrl = (opts.baseUrl ?? "https://api.openai.com/v1").replace(/\/$/, "");
    this.fetchImpl = opts.fetch ?? ((url, init) => fetch(url, init));
  }

  async complete(req: LLMRequest, options: CompleteOptions = {}): Promise<LLMResponse> {
    if (!this.apiKey) throw new ProviderError(this.name, "missing API key", { retryable: false });
    const body = {
      model: this.model,
      max_completion_tokens: req.maxOutputTokens,
      messages: [...(req.system ? [{ role: "system", content: req.system }] : []), ...req.messages.map(toOpenAI)],
      ...(req.tools?.length
        ? { tools: req.tools.map((t) => ({ type: "function", function: { name: t.name, description: t.description, parameters: t.inputSchema } })) }
        : {}),
    };
    const data = await postJson<OAIResponse>(
      this.name, this.fetchImpl, `${this.baseUrl}/chat/completions`, body,
      { authorization: `Bearer ${this.apiKey}` }, options.signal,
    );
    const choice = data.choices[0];
    if (!choice) throw new ProviderError(this.name, "response had no choices", { retryable: true });

    const toolCalls = (choice.message.tool_calls ?? []).map((c) => {
      let args: Record<string, unknown>;
      try {
        args = JSON.parse(c.function.arguments || "{}") as Record<string, unknown>;
      } catch {
        args = { __invalid_json: c.function.arguments };
      }
      return { id: c.id, name: c.function.name, arguments: args };
    });
    const cached = data.usage?.prompt_tokens_details?.cached_tokens ?? 0;
    return {
      text: choice.message.content ?? "",
      toolCalls,
      stopReason: mapFinish(choice.finish_reason),
      model: data.model ?? this.model,
      usage: {
        inputTokens: (data.usage?.prompt_tokens ?? 0) - cached,
        outputTokens: data.usage?.completion_tokens ?? 0,
        cacheReadTokens: cached,
      },
    };
  }
}

function toOpenAI(m: ChatMessage): Record<string, unknown> {
  switch (m.role) {
    case "user":
      return { role: "user", content: m.content };
    case "tool":
      return { role: "tool", tool_call_id: m.toolCallId, content: m.content };
    case "assistant":
      return {
        role: "assistant",
        content: m.content || null,
        ...(m.toolCalls?.length
          ? { tool_calls: m.toolCalls.map((c) => ({ id: c.id, type: "function", function: { name: c.name, arguments: JSON.stringify(c.arguments) } })) }
          : {}),
      };
  }
}

function mapFinish(r: string): StopReason {
  if (r === "stop") return "end_turn";
  if (r === "tool_calls" || r === "function_call") return "tool_use";
  if (r === "length") return "max_tokens";
  if (r === "content_filter") return "refusal";
  return "other";
}
