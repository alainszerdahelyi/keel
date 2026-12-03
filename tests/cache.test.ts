import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { InMemoryResponseCache, SqliteResponseCache, type CachedEntry } from "../src/core/cache.js";
import { stableStringify } from "../src/core/hash.js";

const entry = (text: string): CachedEntry => ({
  provider: "mock",
  response: { text, toolCalls: [], usage: { inputTokens: 1, outputTokens: 1 }, stopReason: "end_turn", model: "m" },
});

describe("InMemoryResponseCache", () => {
  it("evicts the least recently used entry", () => {
    const c = new InMemoryResponseCache({ maxEntries: 2 });
    c.set("a", entry("a"));
    c.set("b", entry("b"));
    c.get("a"); // a is now most recent
    c.set("c", entry("c"));
    expect(c.get("b")).toBeUndefined();
    expect(c.get("a")?.response.text).toBe("a");
    expect(c.get("c")?.response.text).toBe("c");
    expect(c.size).toBe(2);
  });

  it("expires entries after ttl", () => {
    let t = 0;
    const c = new InMemoryResponseCache({ ttlMs: 100, now: () => t });
    c.set("a", entry("a"));
    t = 99;
    expect(c.get("a")).toBeDefined();
    t = 250;
    expect(c.get("a")).toBeUndefined();
  });
});

describe("SqliteResponseCache", () => {
  it("persists entries across instances and honours ttl", async () => {
    const path = join(mkdtempSync(join(tmpdir(), "af-cache-")), "cache.db");
    let t = 1000;
    const c1 = await SqliteResponseCache.open(path, { ttlMs: 50, now: () => t });
    c1.set("k", entry("persisted"));
    c1.close();
    const c2 = await SqliteResponseCache.open(path, { ttlMs: 50, now: () => t });
    expect(c2.get("k")?.response.text).toBe("persisted");
    t = 2000;
    expect(c2.get("k")).toBeUndefined();
    c2.close();
  });
});

describe("stableStringify", () => {
  it("is independent of key order", () => {
    expect(stableStringify({ b: 1, a: { d: 2, c: [3, { f: 1, e: 2 }] } })).toBe(
      stableStringify({ a: { c: [3, { e: 2, f: 1 }], d: 2 }, b: 1 }),
    );
  });
});
