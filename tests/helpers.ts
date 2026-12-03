import { LLMBridge, type LLMBridgeOptions } from "../src/core/LLMBridge.js";
import { AuditLogger, MemorySink } from "../src/monitoring/AuditLogger.js";

export function makeLogger(): { logger: AuditLogger; sink: MemorySink } {
  const sink = new MemorySink();
  return { logger: new AuditLogger({ sinks: [sink] }), sink };
}

/** Bridge with no cache and no real sleeping, so tests are fast and isolated. */
export function makeBridge(opts: LLMBridgeOptions): LLMBridge {
  return new LLMBridge({ cache: false, sleep: async () => {}, ...opts });
}
