"""`callrecall noise ...` subcommands."""

import json
import sys
from collections import Counter
from pathlib import Path

from callrecall.noise.confusions import DEFAULT_TABLE, ConfusionTable
from callrecall.noise.lexicon import DEFAULT_FACTS, DEFAULT_LEXICON, build_lexicon


def add_parsers(sub) -> None:
    noise = sub.add_parser("noise", help="speech-noise pipeline")
    n = noise.add_subparsers(dest="noise_cmd", required=True)
    sp = n.add_parser("speak", help="text -> TTS -> STT -> transcript + WER")
    sp.add_argument("--input", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--id-field", default="id")
    sp.add_argument("--text-field", default="text")
    sp.add_argument("--turns", action="store_true",
                    help="each input line has a `turns` list; items are the turns")
    sp.add_argument("--engine", default="auto", choices=["auto", "elevenlabs", "piper"])
    sp.add_argument("--max-chars", type=int, default=None)
    sp.add_argument("--stt-model", default=None)
    bt = n.add_parser("build-table", help="build the confusion table from `speak` output")
    bt.add_argument("--pairs", required=True)
    bt.add_argument("--out", default=str(DEFAULT_TABLE))
    inj = n.add_parser("inject", help="inject synthetic STT errors into text")
    inj.add_argument("--text", required=True)
    inj.add_argument("--wer", type=float, required=True)
    inj.add_argument("--seed", type=int, default=1)
    lex = n.add_parser("lexicon", help="write the medical lexicon from facts.jsonl")
    lex.add_argument("--facts", default=str(DEFAULT_FACTS))
    lex.add_argument("--out", default=str(DEFAULT_LEXICON))
    dv = n.add_parser("download-voices", help="download Piper voices into models/piper")
    dv.add_argument("voices", nargs="*")


def _get(obj, path: str):
    for part in path.split("."):
        obj = obj[part]
    return obj


def _items(path: str, id_field: str, text_field: str, turns: bool):
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        for it in (obj["turns"] if turns else [obj]):
            yield str(_get(it, id_field)), str(_get(it, text_field))


def _speak(args) -> None:
    from callrecall.config import Settings
    from callrecall.noise import stt, tts
    from callrecall.noise.wer import corpus_wer, word_error_rate

    s = Settings()
    if args.max_chars is not None:
        s = s.model_copy(update={"tts_max_chars": args.max_chars})
    model = args.stt_model or s.whisper_model
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines() if x.strip()] \
        if out.exists() else []
    done = {r["id"] for r in rows}
    billed: Counter = Counter()
    tts.reset_run()
    with out.open("a", encoding="utf-8") as f:
        for id_, text in _items(args.input, args.id_field, args.text_field, args.turns):
            if id_ in done:
                continue
            res = tts.synthesize(text, engine=args.engine, settings=s)
            transcript = stt.transcribe(res.path, model)
            row = {"id": id_, "text": text, "transcript": transcript,
                   "wer": round(word_error_rate(text, transcript), 4),
                   "tts_engine": res.engine, "voice": res.voice, "stt_model": model}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            rows.append(row)
            done.add(id_)
            if not res.cached:
                billed[res.engine] += res.chars
    wer = corpus_wer((r["text"], r["transcript"]) for r in rows)
    print(f"items: {len(rows)}; corpus WER: {wer:.4f}; chars synthesized this run: "
          f"{dict(billed) or 'none'}; whisper device: {stt.device_used(model) if rows else '-'}")


def run(args) -> None:
    c = args.noise_cmd
    try:
        if c == "speak":
            _speak(args)
        elif c == "build-table":
            rows = [json.loads(x) for x in Path(args.pairs).read_text(encoding="utf-8")
                    .splitlines() if x.strip()]
            t = ConfusionTable.from_pairs((r["text"], r["transcript"]) for r in rows)
            t.save(args.out)
            print(f"table from {len(rows)} pairs -> {args.out}; ratios {t.ratios()}")
        elif c == "inject":
            from callrecall.noise import inject

            print(inject(args.text, wer=args.wer, seed=args.seed))
        elif c == "lexicon":
            print(f"wrote {build_lexicon(args.facts, args.out)} entries to {args.out}")
        else:
            from callrecall.noise.tts import download_piper_voices

            for p in download_piper_voices(args.voices or None):
                print(f"ready: {p}")
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        sys.exit(f"noise {c} failed: {exc}")
