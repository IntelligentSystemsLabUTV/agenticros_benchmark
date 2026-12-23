// Validate replayed intents with the agent's own controller (policy.ts planIntent, from dist/).
// stdin: JSON lines {id, obs, limits, search, intent}; stdout: JSON lines {id, ok, reason, action}.
import { createInterface } from "node:readline";
import { planIntent } from "../../tools/agenticros/packages/agenticros-nebius/dist/policy.js";

const rl = createInterface({ input: process.stdin });
for await (const line of rl) {
  if (!line.trim()) continue;
  const { id, obs, limits, search, intent } = JSON.parse(line);
  try {
    const plan = planIntent(intent, obs, limits, structuredClone(search));
    process.stdout.write(JSON.stringify({ id, ok: plan.ok, reason: plan.ok ? null : plan.reason, action: plan.ok ? plan.action : null }) + "\n");
  } catch (e) {
    process.stdout.write(JSON.stringify({ id, ok: false, reason: `error: ${e.message}`, action: null }) + "\n");
  }
}
