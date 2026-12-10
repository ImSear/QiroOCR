"""Bounded sequential decoding; the decoder thread exclusively owns the capture."""
import queue
import threading


def frames(capture, first, last, is_cancelled=None, capacity=4, raw_view=False):
    messages=queue.Queue(maxsize=max(1,capacity))
    stopped=threading.Event()
    use_view = bool(raw_view and hasattr(capture, "read_view"))
    def send(value):
        while not stopped.is_set():
            try:
                messages.put(value,timeout=.1)
                return
            except queue.Full: pass
    def decode():
        try:
            capture.set(1,first)
            for index in range(first,last+1):
                if stopped.is_set(): break
                ok,image = capture.read_view() if use_view else capture.read()
                if not ok: raise IOError(f"Could not decode frame {index}; extraction incomplete")
                send((index,image))
        except BaseException as exc: send(exc)
        finally: send(None)
    thread=threading.Thread(target=decode,daemon=True)
    thread.start()
    try:
        while True:
            if is_cancelled and is_cancelled():
                from qiroocr.extraction.pipeline import ExtractionCancelled
                raise ExtractionCancelled()
            try: value=messages.get(timeout=.1)
            except queue.Empty: continue
            if value is None: break
            if isinstance(value,BaseException): raise value
            yield value
    finally:
        stopped.set()
        thread.join(timeout=10)
        if thread.is_alive(): raise RuntimeError("The decoder did not respond to the shutdown request")
