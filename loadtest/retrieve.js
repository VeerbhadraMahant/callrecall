// k6 load test for POST /retrieve. Env: TARGET, SCENARIO (cached|uncached), RATE, DURATION, OUT.
import http from 'k6/http';
import { SharedArray } from 'k6/data';
import { check } from 'k6';

const queries = new SharedArray('queries', () => {
  const out = [];
  for (const line of open('/data/scenarios.jsonl').split('\n')) {
    if (!line.trim()) continue;
    for (const t of JSON.parse(line).turns) {
      if (t.standalone) out.push(t.standalone);
      if (t.question) out.push(t.question);
    }
  }
  return out;
});

const scenario = __ENV.SCENARIO || 'cached';
const cached = scenario === 'cached';
// cached: a small repeated set with the in-process cache on; uncached: whole set, cache bypassed
const pool = cached ? queries.slice(0, 20) : queries;
const rate = parseInt(__ENV.RATE || '50');

export const options = {
  scenarios: {
    [scenario]: {
      executor: 'constant-arrival-rate',
      rate, timeUnit: '1s', duration: __ENV.DURATION || '20s',
      preAllocatedVUs: Math.min(rate, 500), maxVUs: Math.max(rate * 2, 100),
    },
  },
  summaryTrendStats: ['avg', 'med', 'p(95)', 'p(99)', 'max'],
};

export default function () {
  const q = pool[Math.floor(Math.random() * pool.length)];
  const res = http.post(__ENV.TARGET || 'http://localhost:8080/retrieve',
    JSON.stringify({ query: q, k: 5, cache: cached }),
    { headers: { 'Content-Type': 'application/json' } });
  check(res, { ok: (r) => r.status === 200 });
}

export function handleSummary(data) {
  const m = data.metrics;
  const d = m.http_req_duration.values;
  const summary = {
    scenario, target_rps: rate,
    achieved_rps: m.http_reqs.values.rate,
    requests: m.http_reqs.values.count,
    dropped: m.dropped_iterations ? m.dropped_iterations.values.count : 0,
    p50_ms: d.med, p95_ms: d['p(95)'], p99_ms: d['p(99)'], max_ms: d.max,
    error_rate: m.http_req_failed.values.rate,
  };
  return { [__ENV.OUT || '/out/k6.json']: JSON.stringify(summary, null, 2) };
}
