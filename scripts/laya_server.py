"""OneJev-compatible Laya HTTP adapter. No existing application files are changed."""
from __future__ import annotations

import argparse
import base64
import binascii
import io
import json
import math
import os
from pathlib import Path
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parents[1]
os.environ['HF_HOME'] = str(ROOT / '.cache' / 'huggingface')


def prepare(body):
    from PIL import Image, UnidentifiedImageError
    if not isinstance(body, dict) or not isinstance(body.get('state', {}), dict):
        raise ValueError('body and state must be objects')
    media = body.get('media', [])
    if not isinstance(media, list) or not 1 <= len(media) <= 8:
        raise ValueError('media must contain 1 to 8 images')
    images = []
    for item in media:
        if not isinstance(item, dict) or item.get('type') != 'image':
            raise ValueError('only image media are supported')
        data = item.get('data', '')
        if not isinstance(data, str) or not data.startswith('data:image/') or ';base64,' not in data:
            raise ValueError('image must be a base64 image data URL')
        try:
            raw = base64.b64decode(data.split(',', 1)[1], validate=True)
            with Image.open(io.BytesIO(raw)) as im:
                images.append(im.convert('RGB'))
        except (binascii.Error, OSError, UnidentifiedImageError) as exc:
            raise ValueError('invalid encoded image') from exc
    questions = body.get('questions')
    if not isinstance(questions, dict) or not questions:
        raise ValueError('questions must be a nonempty object')
    adapted, maps = {}, {}
    for qid, q in questions.items():
        if not isinstance(q, dict) or q.get('type') not in ('noul', 'choice') or not isinstance(q.get('instructions'), str):
            raise ValueError('each question needs type noul/choice and string instructions')
        adapted[qid] = dict(q)
        if q['type'] == 'choice':
            criteria = q.get('criteria')
            if not isinstance(criteria, dict) or len(criteria) < 2 or not all(isinstance(v, str) for v in criteria.values()):
                raise ValueError('choice criteria must map at least two keys to descriptions')
            # Laya list entries become probability labels. Prefix with unique indices
            # so duplicate descriptions remain distinct, then map back to caller keys.
            labels = [f'Option {i + 1}: {v}' for i, v in enumerate(criteria.values())]
            adapted[qid]['criteria'] = labels
            maps[qid] = dict(zip(criteria, labels))
    # OneJev state.images is a reference string; Laya reserves images for PILs.
    state = {'images': images, 'note': json.dumps(body.get('state', {}), ensure_ascii=False)}
    return state, adapted, maps


def adapt_answers(result, questions, maps):
    answers = {}
    for qid, q in questions.items():
        answer = result['answers'][qid]
        if q['type'] == 'noul':
            p = float(answer['noul'])
            if not math.isfinite(p) or not 0 <= p <= 1:
                raise RuntimeError('invalid noul probability')
            answers[qid] = {'noul': p}
        else:
            probs = {key: float(answer['probabilities'][label]) for key, label in maps[qid].items()}
            if any(not math.isfinite(p) or p < 0 for p in probs.values()) or sum(probs.values()) <= 0:
                raise RuntimeError('invalid choice probabilities')
            total = sum(probs.values())
            probs = {key: p / total for key, p in probs.items()}
            answers[qid] = {'probabilities': probs, 'choice': max(probs, key=probs.get)}
    return {'answers': answers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='thaitea/laya-vision-smolvlm-256m')
    parser.add_argument('--port', type=int, default=8011)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--dtype', choices=['bf16', 'fp32'], default='bf16')
    args = parser.parse_args()
    import laya
    import torch
    if args.device == 'cuda':
        if not torch.cuda.is_available():
            parser.error('CUDA is unavailable')
        if not torch.version.cuda or tuple(map(int, torch.version.cuda.split('.')[:2])) < (12, 8):
            parser.error('CUDA 12.8+ torch is required for RTX 5070')
    name = 'Laya-Vision-' + args.model.rsplit('/', 1)[-1].removeprefix('laya-vision-')
    print(f'Loading {args.model} on {args.device} ({args.dtype})', flush=True)
    agent = laya.load_vlm(args.model, device=args.device, dtype=args.dtype)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body):
            payload = json.dumps(body, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == '/v1/models':
                self.reply(200, {'data': [{'id': name}]})
            elif self.path == '/health':
                self.reply(200, {'status': 'ok', 'model': name, 'device': args.device, 'dtype': args.dtype})
            else:
                self.reply(404, {'error': 'not found'})

        def do_POST(self):
            if self.path != '/v1/systemone':
                self.reply(404, {'error': 'not found'})
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 32 * 1024 * 1024:
                    raise ValueError('request must be between 1 byte and 32 MiB')
                body = json.loads(self.rfile.read(size))
                if body.get('model') not in (None, '', name, args.model):
                    raise ValueError('requested model is not loaded')
                state, questions, maps = prepare(body)
            except (ValueError, TypeError, AttributeError) as exc:
                self.reply(400, {'error': str(exc)})
                return
            try:
                with lock, torch.inference_mode():
                    result = agent.predict(state, questions)
                self.reply(200, adapt_answers(result, questions, maps))
            except Exception as exc:
                traceback.print_exc()
                self.reply(500, {'error': str(exc)})

    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        print(f'Ready: http://{args.host}:{args.port} ({name})', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
