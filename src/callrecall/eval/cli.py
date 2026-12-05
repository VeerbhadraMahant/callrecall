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
    r.add_argument("--noise-style", choices=["uniform", "table"], default="uniform")
    r.add_argument("--noise-table", help="confusion table JSON for injection (default: shipped)")
    r.add_argument("--transcripts")
    r.add_argument("--fix", action="append", choices=sorted(runner.FIXES), default=[],
                   help="query fix to apply before search; repeat to chain, in order")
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


CONFIG_KEYS = ("mode", "field", "noise_wer", "noise_seed", "transcripts", "fixes", "noise_style",
               "noise_table")


def run_config(config: dict) -> dict:
    """The part of a report's config that must match for two reports to be comparable."""
    c = {k: config.get(k) for k in CONFIG_KEYS}
    c["fixes"] = list(c["fixes"] or [])
    c["noise_wer"] = c["noise_wer"] or 0.0
    c["noise_style"] = c["noise_style"] or "uniform"  # reports from before the flag are uniform
    if not c["noise_wer"]:
        c["noise_seed"] = None  # the seed and style are irrelevant without noise
        c["noise_style"] = "uniform"
        c["noise_table"] = None
    return c


def config_mismatch(report: dict, baseline: dict) -> list[str]:
    if "config" not in baseline:
        return []
    want, got = run_config(baseline["config"]), run_config(report["config"])
    return [f"{k}: report {got[k]!r}, baseline {want[k]!r}" for k in CONFIG_KEYS if got[k] != want[k]]


def check(report: dict, baseline: dict, tolerance: float) -> list[str]:
    overall = report["aggregates"]["overall"]
    bad = []
    for k, v in baseline.get("metrics", baseline).items():
        if k == "config":
            continue
        got = overall.get(k)
        if got is None:
            bad.append(f"{k}: missing or None in report (baseline {v:.4f})")
        elif got < v - tolerance - 1e-9:
            bad.append(f"{k}: {got:.4f} < baseline {v:.4f} - {tolerance}")
    return bad


def table(paths: list[str]) -> str:
    reports = [(Path(p).stem, _read(p)) for p in paths]
    ans = [k for k in (*runner.ANSWER_KEYS, "correct_answered")
           if any(r["aggregates"].get("answers") for _, r in reports)]
    head = ["name", "mode", "field", "noise", "fixes", "recall@1", "recall@5", "recall@10", "mrr@10", *ans]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def f(v):
        return "-" if v is None else f"{v:.3f}"

    for name, r in reports:
        c, o = r["config"], r["aggregates"]["overall"]
        noise = c.get("noise_wer") or "-"
        a = r["aggregates"].get("answers") or {}
        got = {**a.get("metrics", {}), "correct_answered": a.get("correct_answered")}
        cells = [name, c["mode"], c["field"], str(noise), "+".join(c.get("fixes") or []) or "-",
                 f(o["recall@1"]), f(o["recall@5"]),
                 f(o["recall@10"]), f(o["mrr@10"]),
                 *(f((got.get(k) or {}).get("mean")) for k in ans)]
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
        from callrecall.noise.confusions import ConfusionTable

        noise_table = ConfusionTable.load(args.noise_table) if args.noise_table else None

        def transform(text, turn_id):
            return inject(text, wer=args.noise_wer, seed=runner.turn_seed(args.noise_seed, turn_id),
                          table=noise_table, style=args.noise_style)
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
            transcripts=transcripts, answers=answers, fixes=runner.load_fixes(args.fix, s),
            config_extra={"fixes": args.fix, "noise_wer": args.noise_wer,
                          "noise_seed": args.noise_seed, "noise_style": args.noise_style,
                          "noise_table": args.noise_table,
                          "transcripts": args.transcripts, "scenarios": args.scenarios})
    finally:
        await pool.close()


def dispatch(args) -> int:
    cmd = args.eval_cmd
    if cmd == "generate":
        data = scenarios.generate(args.facts, args.seed)
        scenarios.write(data, args.out)
        sm = scenarios.summary(data)
        alt = sm["turns_with_alternates"]
        print(f"wrote {sm['scenarios']} scenarios, {sm['turns']} turns to {args.out}; "
              f"{sm['distinct_facts']} distinct facts, {sm['distinct_sections']} distinct "
              f"gold sections; {sum(alt.values())} turns gained alternate golds: {alt}")
    elif cmd == "run":
        from callrecall.loop import loop_factory

        report = asyncio.run(_run(args), loop_factory=loop_factory)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
        o = report["aggregates"]["overall"]
        lat = report["aggregates"]["latency"]
        print(f"{args.mode}/{report['config']['field']} n={o['n']} " + " ".join(
            f"{k}={o[k]:.3f}" for k in metrics.GATED)
              + " total_ms median/p95={median:.1f}/{p95:.1f}".format(**lat["total_ms"])
              + f" model_load_s={lat['model_load_s']:.1f}")
    elif cmd == "baseline":
        rep = _read(args.report)
        o = rep["aggregates"]["overall"]
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"config": run_config(rep["config"]), "metrics": {k: o[k] for k in metrics.GATED}},
            indent=1), encoding="utf-8")
    elif cmd == "check":
        report, baseline = _read(args.report), _read(args.baseline)
        diff = config_mismatch(report, baseline)
        if diff:
            print("report and baseline are not comparable: " + "; ".join(diff), file=sys.stderr)
            return 2
        bad = check(report, baseline, args.tolerance)
        for line in bad:
            print("REGRESSION " + line)
        return 1 if bad else 0
    else:
        print(table([p for pat in args.reports for p in sorted(glob.glob(pat)) or [pat]]))
    return 0
