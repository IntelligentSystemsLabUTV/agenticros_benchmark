/**
 * Structured per-run log (NEBIUS_RUN_LOG=<file>.jsonl): one JSON object per line with the
 * event name, seconds since start and the event's data (observations, the full decision
 * context sent to the reasoning model, raw replies, validation outcomes, actions, Nav2
 * results, model calls with latency and tokens). Used to score trials and to replay
 * decisions offline. Never contains the API key. Logging never breaks the run.
 */

import { appendFileSync } from "node:fs";

const path = process.env["NEBIUS_RUN_LOG"]?.trim();
const startedAt = Date.now();

export function runLog(event: string, data: Record<string, unknown> = {}): void {
  if (!path) return;
  try {
    appendFileSync(path, `${JSON.stringify({ t: (Date.now() - startedAt) / 1000, event, ...data })}\n`);
  } catch {
    // diagnostics only
  }
}

/** Token usage of an OpenAI-compatible reply, as [prompt, completion, reasoning]. */
export function usageOf(response: unknown): [number, number, number] | null {
  const u = (response as { usage?: Record<string, unknown> } | null)?.usage;
  if (!u) return null;
  const details = u["completion_tokens_details"] as Record<string, unknown> | undefined;
  return [Number(u["prompt_tokens"] ?? 0), Number(u["completion_tokens"] ?? 0), Number(details?.["reasoning_tokens"] ?? 0)];
}
