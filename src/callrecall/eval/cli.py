"""`callrecall eval ...` subcommands (generate, run, check, baseline, table)."""

import asyncio
import glob
import json
import sys
from pathlib import Path

from callrecall.eval import metrics, runner, scenarios


def add_parser(sub) -> None:
    ev = sub.add_parser("eval").add_subparsers(dest="eval_cmd", required=True)
    g = ev.add_parser("generate")
    g.add_argument("--facts", default="data/corpus/facts.jsonl")
    g.add_argument("--out", default="data/eval/scenarios.jsonl")
    g.add_argument("--seed", type=int, default=7)
    r = ev.add_parser("run")
    r.add_argument("--scenarios", default="data/eval/scenarios.jsonl")
    r.add_argument("--mode", choices=sorted(runner.MODES), default="hybrid")
    r.add_argument("--field", choices=["question", "standalone"], default="question")
    r.add_argument("--noise-wer", type=float, default=0.0)
    r.add_argument("--noise-seed", type=int, default=1)
    r.add_argument("--transcripts")
    r.add_argument("--answers", action="store_true")
    r.add_argument("--database-url")
    r.add_argument("--out", required=True)
    c = ev.add_parser("check")
    c.add_argument("--report", required=True)
    c.add_argument("--baseline", default="data/eval/baseline.json")
    c.add_argument("--tolerance", type=float, default=0.02)
    b = ev.add_parser("baseline")
    b.add_argument("--report", required=True)
    b.add_argument("--out", default="data/eval/baseline.json")
    t = ev.add_parser("table")
    t.add_argument("reports", nargs="+")


def _read(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check(report: dict, baseline: dict, tolerance: float) -> list[str]:
    overall = report["aggregates"]["overall"]
    return [f"{k}: {overall[k]:.4f} < baseline {v:.4f} - {tolerance}"
            for k, v in baseline.items() if overall[k] < v - tolerance]


def table(paths: list[str]) -> str:
    reports = [(Path(p).stem, _read(p)) for p in paths]
    ans = [k for k in runner.ANSWER_KEYS
           if any(k in (r["aggregates"].get("answers") or {}) for _, r in reports)]
    head = ["name", "mode", "field", "noise", "recall@1", "recall@5", "recall@10", "mrr@10", *ans]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    f = lambda v: "-" if v is None else f"{v:.3f}"
    for name, r in reports:
        c, o = r["config"], r["aggregates"]["overall"]
        noise = "transcripts" if c.get("transcripts") else (c.get("noise_wer") or "-")
        a = r["aggregates"].get("answers") or {}
        cells = [name, c["mode"], c["field"], str(noise), f(o["recall@1"]), f(o["recall@5"]),
                 f(o["recall@10"]), f(o["mrr@10"]), *(f(a.get(k)) for k in ans)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


async def _run(args) -> dict:
    from callrecall.config import Settings
    from callrecall.db import create_pool
    from callrecall.retrieval.embed import BgeEmbedder, CrossEncoderReranker

    s = Settings()
    transform = answers = transcripts = None
    if args.transcripts:
        if args.noise_wer > 0:
            sys.exit("--transcripts and --noise-wer are mutually exclusive")
        transcripts = runner.load_transcripts(args.transcripts)
    elif args.noise_wer > 0:
        from callrecall.noise import inject

        def transform(text, turn_id):
            return inject(text, wer=args.noise_wer, seed=runner.turn_seed(args.noise_seed, turn_id))
    if args.answers:
        from callrecall.answer import answer_question, score_answer

        async def answer_fn(question, hits):
            return await answer_question(question, hits, settings=s)

        answers = (answer_fn, score_answer)
    pool = await create_pool(args.database_url)
    try:
        await pool.wait(timeout=15)
        return await runner.run_eval(
            pool, scenarios.load(args.scenarios), mode=args.mode, field=args.field,
            embedder=BgeEmbedder(s.embed_model, s.embed_batch_size),
            reranker=CrossEncoderReranker(s.rerank_model), settings=s, transform=transform,
            transcripts=transcripts, answers=answers,
            config_extra={"noise_wer": args.noise_wer, "noise_seed": args.noise_seed,
                          "transcripts": args.transcripts, "scenarios": args.scenarios})
    finally:
        await pool.close()


def dispatch(args) -> int:
    cmd = args.eval_cmd
    if cmd == "generate":
        data = scenarios.generate(args.facts, args.seed)
        scenarios.write(data, args.out)
        print(f"wrote {len(data)} scenarios, {sum(len(s['turns']) for s in data)} turns "
              f"to {args.out}")
    elif cmd == "run":
        from callrecall.loop import loop_factory

        report = asyncio.run(_run(args), loop_factory=loop_factory)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
        o = report["aggregates"]["overall"]
        print(f"{args.mode}/{args.field} n={o['n']} " + " ".join(
            f"{k}={o[k]:.3f}" for k in metrics.GATED) + " latency_ms median/p95="
              f"{report['aggregates']['latency_ms']['median']:.1f}/"
              f"{report['aggregates']['latency_ms']['p95']:.1f}")
    elif cmd == "baseline":
        o = _read(args.report)["aggregates"]["overall"]
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps({k: o[k] for k in metrics.GATED}, indent=1), encoding="utf-8")
    elif cmd == "check":
        bad = check(_read(args.report), _read(args.baseline), args.tolerance)
        for line in bad:
            print("REGRESSION " + line)
        return 1 if bad else 0
    else:
        print(table([p for pat in args.reports for p in sorted(glob.glob(pat)) or [pat]]))
    return 0
