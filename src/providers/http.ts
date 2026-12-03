import { ProviderError } from "../core/errors.js";

export type FetchLike = (url: string, init: RequestInit) => Promise<Response>;

/** POST JSON and map transport/HTTP failures to ProviderError with a retryable flag. */
export async function postJson<T>(
  provider: string,
  fetchImpl: FetchLike,
  url: string,
  body: unknown,
  headers: Record<string, string>,
  signal?: AbortSignal,
): Promise<T> {
  let res: Response;
  try {
    res = await fetchImpl(url, {
      method: "POST",
      headers: { "content-type": "application/json", ...headers },
      body: JSON.stringify(body),
      ...(signal ? { signal } : {}),
    });
  } catch (err) {
    if (signal?.aborted) throw signal.reason ?? err;
    throw new ProviderError(provider, `network error: ${err instanceof Error ? err.message : String(err)}`, {
      retryable: true,
      cause: err,
    });
  }
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    const ra = Number(res.headers.get("retry-after"));
    throw new ProviderError(provider, `HTTP ${res.status}: ${text.slice(0, 500)}`, {
      status: res.status,
      retryable: res.status === 408 || res.status === 429 || res.status >= 500,
      ...(Number.isFinite(ra) && ra > 0 ? { retryAfterMs: ra * 1000 } : {}),
    });
  }
  return (await res.json()) as T;
}
