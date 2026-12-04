// Static demo: replay recorded live /query responses instead of calling the FastAPI server.
// Loaded before core.js. Every endpoint the UI calls is served from data/*.json (recorded by demo/record.py).
(function () {
  window.ARCHGRAPH_DEMO = true;
  const realFetch = window.fetch.bind(window);
  const norm = (s) => String(s || "").toLowerCase().replace(/\s+/g, " ").trim();
  let index = null;   // normalised question -> recording id
  const json = (obj, status = 200) => new Response(JSON.stringify(obj), { status, headers: { "Content-Type": "application/json" } });
  // A replay costs nothing and takes no time: zero every token, request, cost and latency figure in the recording.
  const ZERO_KEY = /(tokens?|tokens_est)$|_ms$|latency|wait_s$|requests(_used)?$|cache_hits$|cost|usd/i;
  function zeroUsage(o) {
    if (Array.isArray(o)) return o.map(zeroUsage);
    if (o && typeof o === "object") {
      for (const k of Object.keys(o)) {
        if (typeof o[k] === "number" && ZERO_KEY.test(k)) o[k] = 0;
        else o[k] = zeroUsage(o[k]);
      }
      if (o.usage_telemetry) o.usage_telemetry.note = "Instant: recorded demo replay (0 API calls).";
    }
    return o;
  }

  async function loadIndex() {
    if (!index) {
      const ex = await realFetch("data/examples.json").then((r) => r.json());
      index = new Map(ex.map((e) => [norm(e.question), e.id]));
    }
    return index;
  }

  window.fetch = async function (input, init = {}) {
    const url = new URL(typeof input === "string" ? input : input.url, window.location.href);
    const path = url.pathname.replace(/^.*\/(ui-config|examples|corpus|graph\/full|query|health)$/, "/$1");
    if (path === "/ui-config") return realFetch("data/ui-config.json");
    if (path === "/examples") return realFetch("data/examples.json");
    if (path === "/corpus") return realFetch("data/corpus.json");
    if (path === "/graph/full") return realFetch(`data/graph_full_${url.searchParams.get("include_chunks") === "true" ? "true" : "false"}.json`);
    if (path === "/health") return json({ status: "ok", backend: "static-demo" });
    if (path === "/query") {
      const body = JSON.parse((init && init.body) || "{}");
      const id = (await loadIndex()).get(norm(body.question));
      if (!id) {
        return json({ detail: "This demo replays 15 recorded live runs. Pick one of the example questions to see its answer, retrieval flow and graph." }, 404);
      }
      const rec = await realFetch(`data/${id}.json`).then((r) => r.json());
      return json(zeroUsage(rec));
    }
    return realFetch(input, init);
  };
})();
