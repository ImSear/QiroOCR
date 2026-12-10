"""Run without arguments for the GUI, or pass a video and options for the console."""
import argparse
import json
import sys
from pathlib import Path


def _secs(v):
    if not v:
        return None
    parts = [float(p) for p in v.replace(",", ".").split(":")]
    out = 0.0
    for p in parts:
        out = out * 60 + p
    return out


def _hms(v):
    s = _secs(v)
    return None if s is None else f"{int(s // 3600)}:{int(s // 60 % 60):02d}:{s % 60:05.2f}"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        from .gui import main as gui
        return gui()
    ap = argparse.ArgumentParser(prog="qiroocr_fast", description="Extraction with OneJev + Google Lens only")
    ap.add_argument("video")
    ap.add_argument("--rect", default="auto", help="x,y,w,h of the dialogue zone or auto")
    ap.add_argument("--start", default="")
    ap.add_argument("--end", default="")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--decider", default="onejev-q8", help="onejev-q8, onejev-q6, laya-modernvbert, laya-smolvlm")
    ap.add_argument("--lens-workers", type=int, default=3)
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--lens-votes", type=int, default=1)
    ap.add_argument("--no-cache", action="store_true", help="do not reuse responses (measure actual time)")
    ap.add_argument("--ref", default=None, help="reference ASS for evaluation when finished")
    a = ap.parse_args(argv)
    from .pipeline import Options, run
    rect = None if a.rect == "auto" else tuple(int(v) for v in a.rect.split(","))
    opt = Options(a.video, rect, _secs(a.start) or 0.0, _secs(a.end), a.out_dir, decider=a.decider,
                  lens_votes=a.lens_votes, lens_workers=a.lens_workers, refine=not a.no_refine,
                  use_cache=not a.no_cache)
    rep = run(opt, log=lambda m: print(m, flush=True))
    if a.ref:
        from .evaluate import evaluate
        res = evaluate(rep["ass"], a.ref, _hms(a.start), _hms(a.end))
        (Path(rep["report"]).with_suffix(".eval.json")).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in res.items() if k != "details"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
