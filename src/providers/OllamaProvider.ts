import type { ChatMessage, CompleteOptions, LLMProvider, LLMRequest, LLMResponse } from "../core/types.js";
import { postJson, type FetchLike } from "./http.js";

export interface OllamaProviderOptions {
  /** e.g. "llama3.2", "qwen3". Must support tool calling for agents with tools. */
  model: string;
  /** Default http://localhost:11434 (or OLLAMA_HOST). */
  baseUrl?: string;
  fetch?: FetchLike;
}

interface OllamaResponse {
  model: string;
  message: { content: string; tool_calls?: { function: { name: string; arguments: Record<string, unknown> } }[] };
  done_reason?: string;
  prompt_eval_count?: number;
  eval_count?: number;
}

/** Local Ollama /api/chat adapter. Temperature 0 and a fixed seed for reproducible output. */
export class OllamaProvider implements LLMProvider {
  readonly name = "ollama";
  readonly model: string;
  private readonly baseUrl: string;
  private readonly fetchImpl: FetchLike;
  private callSeq = 0;

  constructor(opts: OllamaProviderOptions) {
    this.model = opts.model;
    this.baseUrl = (opts.baseUrl ?? process.env.OLLAMA_HOST ?? "http://localhost:11434").replace(/\/$/, "");
    this.fetchImpl = opts.fetch ?? ((url, init) => fetch(url, init));
  }

  async complete(req: LLMRequest, options: CompleteOptions = {}): Promise<LLMResponse> {
    const body = {
      model: this.model,
      stream: false,
      options: { num_predict: req.maxOutputTokens, temperature: 0, seed: 42 },
      messages: [...(req.system ? [{ role: "system", content: req.system }] : []), ...req.messages.map(toOllama)],
      ...(req.tools?.length
        ? { tools: req.tools.map((t) => ({ type: "function", function: { name: t.name, description: t.description, parameters: t.inputSchema } })) }
        : {}),
    };
    const data = await postJson<OllamaResponse>(this.name, this.fetchImpl, `${this.baseUrl}/api/chat`, body, {}, options.signal);
    const seq = ++this.callSeq;
    // Ollama does not return tool call ids; generate stable ones.
    const toolCalls = (data.message.tool_calls ?? []).map((c, i) => ({
      id: `ollama_${seq}_${i}`,
      name: c.function.name,
      arguments: c.function.arguments ?? {},
    }));
    return {
      text: data.message.content ?? "",
      toolCalls,
      stopReason: toolCalls.length ? "tool_use" : data.done_reason === "length" ? "max_tokens" : "end_turn",
      model: data.model ?? this.model,
      usage: { inputTokens: data.prompt_eval_count ?? 0, outputTokens: data.eval_count ?? 0 },
    };
  }
}

function toOllama(m: ChatMessage): Record<string, unknown> {
  switch (m.role) {
    case "user":
      return { role: "user", content: m.content };
    case "tool":
      return { role: "tool", content: m.content, tool_name: m.name };
    case "assistant":
      return {
        role: "assistant",
        content: m.content,
        ...(m.toolCalls?.length ? { tool_calls: m.toolCalls.map((c) => ({ function: { name: c.name, arguments: c.arguments } })) } : {}),
      };
  }
}
