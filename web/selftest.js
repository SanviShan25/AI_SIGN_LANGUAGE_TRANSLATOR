// Gate for the automated self-test (fake camera, auto-answers option 1). It must never switch on
// in front of a patient, so ALL of these are required, otherwise the page ignores ?selftest:
//   1. the URL has ?selftest
//   2. the page is served over http(s) from a loopback host (exactly localhost / 127.0.0.1 / [::1])
//   3. the local server says so: GET selftest.json -> {"selftest": true}. scripts/serve_web.py only
//      answers that when the test runner started it with SIGN_WEB_SELFTEST=1 (else 404).
// Any failure (other host, 404, network error, malformed answer) = off, silently.

export const SELFTEST_FLAG_URL = "selftest.json";
const LOOPBACK_HOSTS = new Set(["localhost", "127.0.0.1", "[::1]"]);

export function isLoopbackHost(hostname) {
  return LOOPBACK_HOSTS.has(String(hostname).toLowerCase());
}

export async function selftestEnabled(loc, fetchFn) {
  try {
    if (!new URLSearchParams(loc.search).has("selftest")) return false;
    if (!["http:", "https:"].includes(loc.protocol) || !isLoopbackHost(loc.hostname)) return false;
    const r = await fetchFn(SELFTEST_FLAG_URL, { cache: "no-store" });
    if (!r || !r.ok) return false;
    const body = await r.json();
    return body !== null && typeof body === "object" && body.selftest === true;
  } catch {
    return false;
  }
}
