import type { ChatMessage, LLMRequest } from "./types.js";

/**
 * Token estimation used for budgets and context trimming. It is deterministic
 * and dependency-free; it is an estimate, not the provider's tokenizer. Budget
 * accounting after each call always uses the usage the provider reports.
 */
export interface TokenCounter {
  count(text: string): number;
}

/** ~4 characters per token, rounded up. Errs slightly high for English prose. */
export const heuristicCounter: TokenCounter = {
  count: (text) => (text.length === 0 ? 0 : Math.ceil(text.length / 4)),
};

const MESSAGE_OVERHEAD = 4;

export function messageTokens(msg: ChatMessage, counter: TokenCounter = heuristicCounter): number {
  let n = MESSAGE_OVERHEAD + counter.count(msg.content);
  if (msg.role === "assistant" && msg.toolCalls) {
    for (const call of msg.toolCalls) {
      n += counter.count(call.name) + counter.count(JSON.stringify(call.arguments)) + MESSAGE_OVERHEAD;
    }
  }
  return n;
}

export function requestTokens(req: LLMRequest, counter: TokenCounter = heuristicCounter): number {
  let n = req.system ? counter.count(req.system) : 0;
  for (const m of req.messages) n += messageTokens(m, counter);
  for (const t of req.tools ?? []) {
    n += counter.count(t.name) + counter.count(t.description) + counter.count(JSON.stringify(t.inputSchema));
  }
  return n;
}
