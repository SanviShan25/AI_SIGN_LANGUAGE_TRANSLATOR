// Runs web/selftest.js on the cases in a JSON file (argv[2]); prints [{enabled, fetched}] as JSON.
// Each case: {"href": "...", "response": {"ok": bool, "body": any} | "throw" | null}
import { readFileSync } from "node:fs";
import { selftestEnabled } from "../selftest.js";

const cases = JSON.parse(readFileSync(process.argv[2], "utf8"));
const out = [];
for (const c of cases) {
  const loc = new URL(c.href);
  let fetched = 0;
  const fetchFn = async () => {
    fetched++;
    if (c.response === "throw") throw new Error("network");
    if (c.response === "badjson") return { ok: true, json: async () => { throw new SyntaxError("bad"); } };
    return { ok: c.response.ok, json: async () => c.response.body };
  };
  out.push({ enabled: await selftestEnabled(loc, fetchFn), fetched });
}
console.log(JSON.stringify(out));
