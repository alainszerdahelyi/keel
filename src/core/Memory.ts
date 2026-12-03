import { heuristicCounter, messageTokens, type TokenCounter } from "./tokens.js";
import type { ChatMessage } from "./types.js";

// ------------------------------------------------------------ short-term

export interface ShortTermMemoryOptions {
  /** Token ceiling for the window returned by view(). */
  maxTokens: number;
  /** Never trim the first message (usually the task). Default true. */
  pinFirst?: boolean;
  counter?: TokenCounter;
}

/**
 * Conversation window with automatic, deterministic trimming.
 *
 * Messages are grouped into units that must stay together: a user message, or
 * an assistant message plus the tool results that answer its tool calls. When
 * the window exceeds maxTokens the oldest units are dropped (never a half of a
 * tool call / tool result pair), so the trimmed history is always valid for
 * every provider.
 *
 * Once anything is trimmed, provider-native payloads (e.g. Anthropic thinking
 * blocks) are stripped from the view: they are only valid in the unedited
 * conversation that produced them.
 */
export class ShortTermMemory {
  private readonly log: ChatMessage[] = [];
  private readonly maxTokens: number;
  private readonly pinFirst: boolean;
  private readonly counter: TokenCounter;
  private lastTrimmed = 0;

  constructor(opts: ShortTermMemoryOptions) {
    if (opts.maxTokens <= 0) throw new RangeError("maxTokens must be > 0");
    this.maxTokens = opts.maxTokens;
    this.pinFirst = opts.pinFirst ?? true;
    this.counter = opts.counter ?? heuristicCounter;
  }

  add(...messages: ChatMessage[]): this {
    this.log.push(...messages);
    return this;
  }

  /** Every message ever added, untrimmed. */
  all(): readonly ChatMessage[] {
    return this.log;
  }

  /** Messages dropped by the most recent view(). */
  get trimmedCount(): number {
    return this.lastTrimmed;
  }

  clear(): void {
    this.log.length = 0;
    this.lastTrimmed = 0;
  }

  tokenCount(messages: readonly ChatMessage[] = this.log): number {
    return messages.reduce((n, m) => n + messageTokens(m, this.counter), 0);
  }

  /** The window to send to the model: newest messages that fit in maxTokens. */
  view(): ChatMessage[] {
    const units = groupUnits(this.log);
    if (units.length === 0) {
      this.lastTrimmed = 0;
      return [];
    }
    const pinned = this.pinFirst ? units[0]! : [];
    const rest = this.pinFirst ? units.slice(1) : units;
    let budget = this.maxTokens - this.tokenCount(pinned);

    const kept: ChatMessage[][] = [];
    for (let i = rest.length - 1; i >= 0; i--) {
      const cost = this.tokenCount(rest[i]!);
      if (cost > budget) break; // stop at the first unit that does not fit: keeps the window contiguous
      budget -= cost;
      kept.unshift(rest[i]!);
    }
    // Without a pinned user turn, the window must open with a user message.
    if (!this.pinFirst) while (kept.length > 0 && kept[0]![0]!.role !== "user") kept.shift();

    const window = [...pinned, ...kept.flat()];
    this.lastTrimmed = this.log.length - window.length;
    return this.lastTrimmed > 0 ? window.map(stripProviderData) : [...window];
  }
}

function stripProviderData(m: ChatMessage): ChatMessage {
  if (m.role !== "assistant" || !m.providerData) return m;
  const { providerData: _drop, ...rest } = m;
  return rest;
}

/** Splits a log into atomic units: [user] | [assistant, ...its tool results] | [orphan tool result]. */
function groupUnits(log: readonly ChatMessage[]): ChatMessage[][] {
  const units: ChatMessage[][] = [];
  for (const m of log) {
    const last = units.at(-1);
    if (m.role === "tool" && last && last[0]!.role === "assistant") last.push(m);
    else units.push([m]);
  }
  return units;
}

// ------------------------------------------------------------ long-term

export interface MemoryEntry {
  id: string;
  text: string;
  tags: string[];
  metadata?: Record<string, unknown>;
  createdAt: string;
}

export interface RecallOptions {
  limit?: number;
  /** Only entries carrying every one of these tags. */
  tags?: string[];
}

export interface LongTermStore {
  add(entry: { text: string; tags?: string[]; metadata?: Record<string, unknown> }): Promise<MemoryEntry>;
  search(query: string, opts?: RecallOptions): Promise<MemoryEntry[]>;
  delete(id: string): Promise<boolean>;
}

const STOPWORDS = new Set(
  "a an and are as at be by for from has have i in is it of on or that the this to was were will with you your my me we our".split(" "),
);

export function tokenize(text: string): string[] {
  return text.toLowerCase().split(/[^\p{L}\p{N}]+/u).filter((t) => t.length > 1 && !STOPWORDS.has(t));
}

/**
 * In-process long-term store with deterministic BM25 keyword ranking.
 * No embeddings, no network: same query, same store, same answer, every time.
 * Swap in a vector store by implementing LongTermStore.
 */
export class InMemoryLongTermStore implements LongTermStore {
  private readonly entries = new Map<string, { entry: MemoryEntry; terms: string[] }>();
  private nextId = 1;

  constructor(private readonly now: () => Date = () => new Date()) {}

  get size(): number {
    return this.entries.size;
  }

  async add(input: { text: string; tags?: string[]; metadata?: Record<string, unknown> }): Promise<MemoryEntry> {
    const entry: MemoryEntry = {
      id: `mem_${this.nextId++}`,
      text: input.text,
      tags: [...(input.tags ?? [])].sort(),
      ...(input.metadata ? { metadata: input.metadata } : {}),
      createdAt: this.now().toISOString(),
    };
    this.entries.set(entry.id, { entry, terms: tokenize(input.text) });
    return entry;
  }

  async delete(id: string): Promise<boolean> {
    return this.entries.delete(id);
  }

  async search(query: string, opts: RecallOptions = {}): Promise<MemoryEntry[]> {
    const q = [...new Set(tokenize(query))];
    const docs = [...this.entries.values()].filter(
      ({ entry }) => !opts.tags || opts.tags.every((t) => entry.tags.includes(t)),
    );
    if (q.length === 0 || docs.length === 0) return [];

    const k1 = 1.2, b = 0.75;
    const avgLen = docs.reduce((n, d) => n + d.terms.length, 0) / docs.length || 1;
    const df = new Map<string, number>();
    for (const term of q) df.set(term, docs.filter((d) => d.terms.includes(term)).length);

    const scored = docs.map((d, order) => {
      let score = 0;
      for (const term of q) {
        const tf = d.terms.filter((t) => t === term).length;
        if (tf === 0) continue;
        const n = df.get(term)!;
        const idf = Math.log(1 + (docs.length - n + 0.5) / (n + 0.5));
        score += idf * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + (b * d.terms.length) / avgLen)));
      }
      return { entry: d.entry, score, order };
    });
    return scored
      .filter((s) => s.score > 0)
      .sort((x, y) => y.score - x.score || x.order - y.order) // stable tie-break: insertion order
      .slice(0, opts.limit ?? 5)
      .map((s) => s.entry);
  }
}

/**
 * Recalls entries relevant to `query` and renders them as a context block that
 * never exceeds `maxTokens`. Returns "" when nothing relevant is found.
 */
export async function recallAsContext(
  store: LongTermStore,
  query: string,
  opts: RecallOptions & { maxTokens: number; counter?: TokenCounter },
): Promise<string> {
  const counter = opts.counter ?? heuristicCounter;
  const hits = await store.search(query, opts);
  const header = "Relevant long-term memory:";
  let used = counter.count(header);
  const lines: string[] = [];
  for (const h of hits) {
    const line = `- ${h.text}`;
    const cost = counter.count(line) + 1;
    if (used + cost > opts.maxTokens) break;
    used += cost;
    lines.push(line);
  }
  return lines.length ? `${header}\n${lines.join("\n")}` : "";
}
