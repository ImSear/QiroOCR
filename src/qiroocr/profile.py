"""Optional CLI instrumentation with cumulative wall-clock counters."""
import functools
import json
import time
from collections import Counter
from pathlib import Path


class Profile:
    def __init__(self):
        self.started = time.perf_counter()
        self.rows = {
            name: {"seconds": 0.0, "count": 0}
            for name in (
                "prefetch_wait",
                "change_detection",
                "paddle",
                "onejev",
                "lens",
                "group_merge",
                "session_save",
                "write_outputs",
            )
        }
        self.cache_hits = 0
        self.requests = 0
        self.paddle_executed = 0
        self.paddle_by_stage = {}
        self.question_counts = Counter()
        self.decision_effects = Counter()

    def wrap(self, owner, name, phase, count=None):
        original = getattr(owner, name)

        @functools.wraps(original)
        def measured(*args, **kwargs):
            t = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                row = self.rows[phase]
                row["seconds"] += time.perf_counter() - t
                row["count"] += count(*args, **kwargs) if count else 1

        setattr(owner, name, measured)

    def install(self):
        from qiroocr.extraction import pipeline, paddle_runner, runner, grouping
        from qiroocr.validation.client import OneJevClient
        from qiroocr.session import Session
        from qiroocr.lens.client import LensClient

        self.wrap(pipeline, "_prepare_zone_frame", "change_detection")
        self.wrap(pipeline, "_partial", "group_merge")
        self.wrap(runner, "merge_similar", "group_merge")
        self.wrap(grouping, "group_all", "group_merge")
        self.wrap(paddle_runner.OcrPool, "batch", "paddle", lambda self_, lang, images: len(images))
        original_batch = paddle_runner.OcrPool._batch_uncached

        def count_batch(pool, lang, images):
            self.paddle_executed += len(images)
            return original_batch(pool, lang, images)

        paddle_runner.OcrPool._batch_uncached = count_batch
        from qiroocr.validation import runner as validation_runner

        def stage(owner, name, label):
            original = getattr(owner, name)

            @functools.wraps(original)
            def measured(*args, **kwargs):
                before = self.paddle_executed
                try:
                    return original(*args, **kwargs)
                finally:
                    self.paddle_by_stage[label] = (
                        self.paddle_by_stage.get(label, 0) + self.paddle_executed - before
                    )

            setattr(owner, name, measured)

        stage(runner, "extract", "ocr")
        stage(validation_runner, "refine_boundaries", "boundaries")
        apply = validation_runner.apply_decisions

        def measured_apply(sub, decisions, cfg):
            old = (sub.text, sub.deleted, sub.event_kind, sub.validation_status)
            try:
                return apply(sub, decisions, cfg)
            finally:
                self.decision_effects["events"] += 1
                for label, before, after in zip(
                    ("text", "deleted", "kind", "status"),
                    old,
                    (sub.text, sub.deleted, sub.event_kind, sub.validation_status),
                ):
                    self.decision_effects[label + "_changed"] += before != after

        validation_runner.apply_decisions = measured_apply
        self.wrap(Session, "save", "session_save")
        self.wrap(LensClient, "ocr", "lens")
        original = pipeline.decoded_frames
        profile = self

        def frames(*args, **kwargs):
            iterator = original(*args, **kwargs)
            try:
                while True:
                    t = time.perf_counter()
                    try:
                        value = next(iterator)
                    except StopIteration:
                        return
                    finally:
                        profile.rows["prefetch_wait"]["seconds"] += time.perf_counter() - t
                    profile.rows["prefetch_wait"]["count"] += 1
                    yield value
            finally:
                iterator.close()

        pipeline.decoded_frames = frames
        inspect = OneJevClient.inspect
        fetch = OneJevClient._fetch_retry

        def request(client, *args, **kwargs):
            profile.requests += 1
            body = json.loads(args[0].data)
            profile.question_counts.update(body.get("questions", {}).keys())
            return fetch(client, *args, **kwargs)

        def measured_inspect(client, *args, **kwargs):
            before = profile.requests
            t = time.perf_counter()
            try:
                result = inspect(client, *args, **kwargs)
                if profile.requests == before:
                    profile.cache_hits += 1
                return result
            finally:
                profile.rows["onejev"]["seconds"] += time.perf_counter() - t
                profile.rows["onejev"]["count"] += 1

        OneJevClient.inspect = measured_inspect
        OneJevClient._fetch_retry = request

    def save(self, label, status):
        result = {
            "status": status,
            "total_seconds": time.perf_counter() - self.started,
            "phases": self.rows,
            "onejev_cache_hits": self.cache_hits,
            "onejev_requests": self.requests,
            "paddle_executed": self.paddle_executed,
            "paddle_by_stage": self.paddle_by_stage,
            "onejev_question_counts": dict(self.question_counts),
            "validation_effects_before_later_phases": dict(self.decision_effects),
            "note": "Cumulative call times, not exhaustive phases; prefetch overlaps with processing.",
        }
        path = Path("bench") / ("profile-" + label + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
