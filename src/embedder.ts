import type { QueryEmbedder } from "./types.js";
export function HttpQueryEmbedder(
  url: string,
  timeoutMs = 30000,
): QueryEmbedder {
  const endpoint = new URL("/embed", url);
  if (endpoint.hostname !== "127.0.0.1" || endpoint.protocol !== "http:")
    throw Error("expected loopback HTTP");
  return async (texts) => {
    const res = await fetch(endpoint, {
      method: "POST",
      redirect: "error",
      signal: AbortSignal.timeout(timeoutMs),
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ texts }),
    });
    if (!res.ok) throw Error("embed HTTP " + res.status);
    return ((await res.json()) as { vectors: number[][] }).vectors;
  };
}
