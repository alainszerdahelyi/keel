import type { LLMResponse } from "./types.js";

export interface CachedEntry {
  provider: string;
  response: LLMResponse;
}

/** Storage for LLMBridge response caching. Implementations may be sync or async. */
export interface ResponseCache {
  get(key: string): CachedEntry | undefined | Promise<CachedEntry | undefined>;
  set(key: string, entry: CachedEntry): void | Promise<void>;
  clear(): void | Promise<void>;
}

export interface MemoryCacheOptions {
  maxEntries?: number;
  ttlMs?: number;
  now?: () => number;
}

/** In-process LRU cache with TTL. O(1) get/set via Map insertion order. */
export class InMemoryResponseCache implements ResponseCache {
  private readonly map = new Map<string, { entry: CachedEntry; expiresAt: number }>();
  private readonly maxEntries: number;
  private readonly ttlMs: number;
  private readonly now: () => number;

  constructor(opts: MemoryCacheOptions = {}) {
    this.maxEntries = opts.maxEntries ?? 1000;
    this.ttlMs = opts.ttlMs ?? 60 * 60 * 1000;
    this.now = opts.now ?? Date.now;
    if (this.maxEntries < 1) throw new RangeError("maxEntries must be >= 1");
  }

  get size(): number {
    return this.map.size;
  }

  get(key: string): CachedEntry | undefined {
    const hit = this.map.get(key);
    if (!hit) return undefined;
    if (hit.expiresAt <= this.now()) {
      this.map.delete(key);
      return undefined;
    }
    // Refresh recency.
    this.map.delete(key);
    this.map.set(key, hit);
    return hit.entry;
  }

  set(key: string, entry: CachedEntry): void {
    this.map.delete(key);
    this.map.set(key, { entry, expiresAt: this.now() + this.ttlMs });
    while (this.map.size > this.maxEntries) {
      const oldest = this.map.keys().next().value;
      if (oldest === undefined) break;
      this.map.delete(oldest);
    }
  }

  clear(): void {
    this.map.clear();
  }
}

/**
 * Persistent cache in a local SQLite file, using Node's built-in node:sqlite
 * (Node >= 22.5). Survives restarts; shared by processes on one machine.
 */
export class SqliteResponseCache implements ResponseCache {
  private constructor(
    private readonly db: import("node:sqlite").DatabaseSync,
    private readonly ttlMs: number,
    private readonly now: () => number,
  ) {}

  static async open(path: string, opts: { ttlMs?: number; now?: () => number } = {}): Promise<SqliteResponseCache> {
    const { DatabaseSync } = await import("node:sqlite");
    const db = new DatabaseSync(path);
    db.exec("PRAGMA journal_mode = WAL");
    db.exec(
      "CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, value TEXT NOT NULL, expires_at INTEGER NOT NULL)",
    );
    return new SqliteResponseCache(db, opts.ttlMs ?? 24 * 60 * 60 * 1000, opts.now ?? Date.now);
  }

  get(key: string): CachedEntry | undefined {
    const row = this.db.prepare("SELECT value, expires_at FROM llm_cache WHERE key = ?").get(key) as
      | { value: string; expires_at: number }
      | undefined;
    if (!row) return undefined;
    if (row.expires_at <= this.now()) {
      this.db.prepare("DELETE FROM llm_cache WHERE key = ?").run(key);
      return undefined;
    }
    return JSON.parse(row.value) as CachedEntry;
  }

  set(key: string, entry: CachedEntry): void {
    this.db
      .prepare("INSERT OR REPLACE INTO llm_cache (key, value, expires_at) VALUES (?, ?, ?)")
      .run(key, JSON.stringify(entry), this.now() + this.ttlMs);
  }

  clear(): void {
    this.db.exec("DELETE FROM llm_cache");
  }

  close(): void {
    this.db.close();
  }
}
