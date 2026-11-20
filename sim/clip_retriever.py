#!/usr/bin/env python3
"""Local OpenCLIP embedding service used for HMSG fast-to-slow retrieval."""
from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import logging
import os
import threading
from typing import Any


DEFAULT_MODEL = 'xlm-roberta-base-ViT-B-32'
DEFAULT_PRETRAINED = 'laion5b_s13b_b90k'
MAX_REQUEST_BYTES = 24 * 1024 * 1024


class ClipEncoder:
    def __init__(self, model_name: str, pretrained: str, device: str = 'auto'):
        import open_clip
        import torch

        if device == 'auto':
            device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.model_id = f'{model_name}:{pretrained}'
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device)
        self.model.eval()
        tokenizer_path = os.getenv('CLIP_TOKENIZER_PATH', '').strip()
        if tokenizer_path:
            from open_clip.tokenizer import HFTokenizer
            config = open_clip.get_model_config(model_name) or {}
            text_config = config.get('text_cfg', {})
            self.tokenizer = HFTokenizer(
                tokenizer_path,
                context_length=text_config.get('context_length', 77),
                tokenizer_mode=text_config.get('tokenizer_mode'),
                **text_config.get('tokenizer_kwargs', {}))
        else:
            self.tokenizer = open_clip.get_tokenizer(model_name)
        self.torch = torch
        self.lock = threading.Lock()

        sample = self.encode_texts(['object'])
        self.embedding_dim = len(sample[0])

    def encode_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        tokens = self.tokenizer(texts).to(self.device)
        with self.torch.inference_mode(), self.lock:
            features = self.model.encode_text(tokens).float()
            features = self.torch.nn.functional.normalize(features, dim=-1)
        return features.cpu().tolist()

    def encode_images(self, images: list[bytes]) -> list[list[float]]:
        if not images:
            return []
        from PIL import Image

        tensors = []
        for data in images:
            with Image.open(io.BytesIO(data)) as image:
                tensors.append(self.preprocess(image.convert('RGB')))
        batch = self.torch.stack(tensors).to(self.device)
        with self.torch.inference_mode(), self.lock:
            features = self.model.encode_image(batch).float()
            features = self.torch.nn.functional.normalize(features, dim=-1)
        return features.cpu().tolist()


class Handler(BaseHTTPRequestHandler):
    encoder: ClipEncoder

    def _write(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != '/health':
            self._write(404, {'detail': 'not found'})
            return
        self._write(200, {
            'status': 'ok', 'model_id': self.encoder.model_id,
            'embedding_dim': self.encoder.embedding_dim,
            'device': str(self.encoder.device),
        })

    def do_POST(self):
        if self.path != '/embed':
            self._write(404, {'detail': 'not found'})
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length <= 0 or length > MAX_REQUEST_BYTES:
                raise ValueError('request body size is invalid')
            payload = json.loads(self.rfile.read(length))
            texts = payload.get('texts', [])
            encoded_images = payload.get('images', [])
            if (not isinstance(texts, list) or len(texts) > 16
                    or not all(isinstance(item, str) and len(item) <= 2000 for item in texts)):
                raise ValueError('texts must be a list of at most 16 short strings')
            if not isinstance(encoded_images, list) or len(encoded_images) > 8:
                raise ValueError('images must be a list of at most 8 base64 images')
            image_bytes = []
            for encoded in encoded_images:
                if not isinstance(encoded, str) or len(encoded) > 12 * 1024 * 1024:
                    raise ValueError('image input is invalid')
                if encoded.startswith('data:'):
                    encoded = encoded.split(',', 1)[-1]
                image_bytes.append(base64.b64decode(encoded, validate=True))
            result = {
                'model_id': self.encoder.model_id,
                'text_embeddings': self.encoder.encode_texts(texts),
                'image_embeddings': self.encoder.encode_images(image_bytes),
            }
            self._write(200, result)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._write(422, {'detail': str(exc)})
        except Exception as exc:
            logging.exception('OpenCLIP embedding request failed')
            self._write(500, {'detail': f'embedding failed: {type(exc).__name__}'})

    def log_message(self, fmt, *args):
        logging.info('%s - %s', self.address_string(), fmt % args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18042)
    parser.add_argument('--model', default=os.getenv('CLIP_MODEL', DEFAULT_MODEL))
    parser.add_argument('--pretrained', default=os.getenv('CLIP_PRETRAINED', DEFAULT_PRETRAINED))
    parser.add_argument('--device', default=os.getenv('CLIP_DEVICE', 'auto'))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    encoder = ClipEncoder(args.model, args.pretrained, args.device)
    Handler.encoder = encoder
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    logging.info('OpenCLIP ready model=%s dim=%d device=%s url=http://%s:%d',
                 encoder.model_id, encoder.embedding_dim, encoder.device,
                 args.host, args.port)
    server.serve_forever()


if __name__ == '__main__':
    main()
