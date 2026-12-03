/**
 * Provider-neutral message and request types. Every provider adapter maps
 * to and from these, so agents never depend on a vendor SDK's shapes.
 */

export interface ToolCall {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
}

/**
 * Opaque provider payload kept on assistant messages so a provider can replay
 * its own native content (for example Anthropic thinking blocks) unchanged.
 * Other providers ignore it and use the neutral fields.
 */
export interface ProviderData {
  provider: string;
  raw: unknown;
}

export type ChatMessage =
  | { role: "user"; content: string }
  | {
      role: "assistant";
      content: string;
      toolCalls?: ToolCall[];
      providerData?: ProviderData;
    }
  | {
      role: "tool";
      toolCallId: string;
      name: string;
      content: string;
      isError?: boolean;
    };

/** A tool as the model sees it: name, description and a JSON Schema object. */
export interface ToolDefinition {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
}

export interface LLMRequest {
  system?: string;
  messages: ChatMessage[];
  tools?: ToolDefinition[];
  /** Hard cap on generated tokens for this call. */
  maxOutputTokens: number;
}

export interface TokenUsage {
  /** Uncached input tokens billed at the full input rate. */
  inputTokens: number;
  outputTokens: number;
  cacheReadTokens?: number;
  cacheWriteTokens?: number;
}

export type StopReason = "end_turn" | "tool_use" | "max_tokens" | "refusal" | "other";

export interface LLMResponse {
  text: string;
  toolCalls: ToolCall[];
  usage: TokenUsage;
  stopReason: StopReason;
  /** The model that actually produced the response (may differ after a server-side fallback). */
  model: string;
  providerData?: ProviderData;
}

export interface CompleteOptions {
  signal?: AbortSignal;
}

export interface LLMProvider {
  /** Stable identifier, e.g. "anthropic", "openai", "ollama". Used for pricing and logs. */
  readonly name: string;
  /** Default model this provider calls. */
  readonly model: string;
  complete(request: LLMRequest, options?: CompleteOptions): Promise<LLMResponse>;
}
