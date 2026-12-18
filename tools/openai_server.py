#!/usr/bin/env python3
"""Minimal OpenAI-compatible chat endpoint backed by a persistent C++ worker."""
import argparse
import hmac
import itertools
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

MODEL_ID = 'tinyllama'
MAX_BODY = 256 * 1024


class APIError(Exception):
    def __init__(self, message, status=400, code='invalid_request_error'):
        super().__init__(message)
        self.status = status
        self.code = code


class Backend:
    def __init__(self, model, engine, max_output):
        from transformers import AutoTokenizer
        self.config = json.loads((model / 'config.json').read_text())
        self.tokenizer = AutoTokenizer.from_pretrained(model / 'tokenizer', local_files_only=True)
        self.max_output = max_output
        self.process = subprocess.Popen([str(engine), '--model', str(model), '--server'],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True, bufsize=1)
        try:
            if self.process.stdout.readline().strip() != 'READY':
                raise RuntimeError('C++ worker did not start; check the model and engine')
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.process.stdin:
            self.process.stdin.close()
        if self.process.stdout:
            self.process.stdout.close()

    def prepare(self, body):
        if not isinstance(body, dict):
            raise APIError('Request body must be a JSON object')
        allowed = {
            'model', 'messages', 'max_tokens', 'max_completion_tokens',
            'temperature', 'top_p', 'n', 'stream', 'stream_options',
        }
        unsupported = set(body) - allowed
        if unsupported:
            raise APIError('Unsupported parameters: ' + ', '.join(sorted(unsupported)))
        if body.get('model') != MODEL_ID:
            raise APIError(f'model must be {MODEL_ID!r}', 404, 'model_not_found')
        if not isinstance(body.get('stream', False), bool):
            raise APIError('stream must be a boolean')
        options = body.get('stream_options')
        if options is not None:
            valid_options = (
                body.get('stream', False) and isinstance(options, dict) and
                not (set(options) - {'include_usage'}) and
                isinstance(options.get('include_usage', False), bool)
            )
            if not valid_options:
                raise APIError('stream_options supports only include_usage with streaming enabled')
        if body.get('n', 1) != 1 or isinstance(body.get('n', 1), bool):
            raise APIError('Only n=1 is supported')
        if body.get('temperature', 0) != 0 or isinstance(body.get('temperature', 0), bool):
            raise APIError('Only greedy decoding (temperature=0) is supported')
        if body.get('top_p', 1) != 1 or isinstance(body.get('top_p', 1), bool):
            raise APIError('Only top_p=1 is supported')
        if 'max_tokens' in body and 'max_completion_tokens' in body:
            raise APIError('Specify only one of max_tokens and max_completion_tokens')
        limit = body.get('max_completion_tokens', body.get('max_tokens', min(128, self.max_output)))
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= self.max_output:
            raise APIError(f'max_tokens must be an integer between 1 and {self.max_output}')
        messages = body.get('messages')
        if not isinstance(messages, list) or not messages or len(messages) > 100:
            raise APIError('messages must be a nonempty array of at most 100 messages')
        for message in messages:
            if (not isinstance(message, dict) or set(message) != {'role', 'content'} or
                    message['role'] not in ('system', 'user', 'assistant') or not isinstance(message['content'], str)):
                raise APIError('Each message must contain only a supported role and text content')
        try:
            tokens = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        except Exception as exc:
            raise APIError('Messages cannot be formatted by this model') from exc
        if not tokens or len(tokens) + limit > self.config['max_seq_len']:
            raise APIError('Prompt plus max_tokens exceeds the model context window', code='context_length_exceeded')
        if self.process.poll() is not None:
            raise APIError('Inference worker is unavailable', 503, 'server_error')
        return tokens, limit

    def complete(self, body):
        tokens, limit = self.prepare(body)
        try:
            self.process.stdin.write(str(limit) + ' ' + ' '.join(map(str, tokens)) + '\n')
            self.process.stdin.flush()
            response = self.process.stdout.readline().split()
            if not response or response[0] not in ('stop', 'length'):
                raise ValueError('invalid worker response')
            generated = [int(t) for t in response[1:]]
            if len(generated) > limit or any(t < 0 or t >= self.config['vocab_size'] for t in generated):
                raise ValueError('invalid generated tokens')
            content = self.tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        except (OSError, ValueError) as exc:
            raise APIError('Inference worker failed', 503, 'server_error') from exc
        # A stop result includes one sampled EOS token not returned in generated.
        completion_tokens = len(generated) + (1 if response[0] == 'stop' else 0)
        return {'id': 'chatcmpl-' + uuid.uuid4().hex, 'object': 'chat.completion',
                'created': int(time.time()), 'model': MODEL_ID,
                'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': content},
                             'finish_reason': response[0]}],
                'usage': {'prompt_tokens': len(tokens), 'completion_tokens': completion_tokens,
                          'total_tokens': len(tokens) + completion_tokens}}


    def start_stream(self, tokens, limit):
        try:
            self.process.stdin.write('stream ' + str(limit) + ' ' + ' '.join(map(str, tokens)) + '\n')
            self.process.stdin.flush()
        except (OSError, ValueError) as exc:
            raise APIError('Inference worker failed', 503, 'server_error') from exc

    def stream_events(self, limit):
        # Always consume through the terminal marker, including after a client
        # disconnect, so the next request cannot receive stale token lines.
        finished = False
        count = 0
        try:
            while True:
                parts = self.process.stdout.readline().split()
                if len(parts) == 2 and parts[0] == 'token':
                    token = int(parts[1])
                    count += 1
                    if count > limit or not 0 <= token < self.config['vocab_size']:
                        raise ValueError('invalid worker token')
                    yield ('token', token)
                elif len(parts) == 2 and parts[0] == 'done' and parts[1] in ('stop', 'length'):
                    finished = True
                    yield ('done', parts[1])
                    return
                else:
                    raise ValueError('invalid worker response')
        except (OSError, ValueError) as exc:
            self.close()
            raise APIError('Inference worker failed', 503, 'server_error') from exc
        finally:
            if not finished and self.process.poll() is None:
                # A disconnected client must not leave unread output in the pipe.
                try:
                    while True:
                        line = self.process.stdout.readline()
                        if not line:
                            break
                        if line.startswith('done ') or line.strip() == 'error':
                            break
                except OSError:
                    self.close()


class StreamDecoder:
    """Decode cumulative token prefixes while buffering unstable UTF-8."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.tokens = []
        self.previous = ''
        self.emitted = ''

    def push(self, token=None, final=False):
        if token is not None:
            self.tokens.append(token)
        text = self.tokenizer.decode(self.tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if not text.startswith(self.emitted):
            raise APIError('Tokenizer changed previously streamed text', 503, 'server_error')
        if final:
            end = len(text)
        else:
            # Emit only text that survived another cumulative decode. This
            # keeps incomplete multibyte characters from leaking as U+FFFD,
            # while allowing ordinary subword pieces to stream immediately.
            stable = 0
            while stable < min(len(self.previous), len(text)) and self.previous[stable] == text[stable]:
                stable += 1
            replacement = text.find('\ufffd', len(self.emitted), stable)
            if replacement >= 0:
                stable = replacement
            end = stable
        end = max(end, len(self.emitted))
        piece = text[len(self.emitted):end]
        self.emitted = text[:end]
        self.previous = text
        return piece


class Handler(BaseHTTPRequestHandler):
    server_version = 'cpu-inference'
    sys_version = ''

    def log_message(self, format, *args):
        # Do not log message bodies or authentication headers.
        sys.stderr.write('%s - %s\n' % (self.address_string(), format % args))

    def respond(self, status, value):
        data = json.dumps(value, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def authorized(self):
        key = self.server.api_key
        supplied = self.headers.get('Authorization', '')
        if key and not hmac.compare_digest(supplied.encode('utf-8'), ('Bearer ' + key).encode('utf-8')):
            raise APIError('Invalid API key', 401, 'invalid_api_key')

    def do_GET(self):
        try:
            self.authorized()
            if self.path == '/health':
                self.respond(200, {'status': 'ok' if self.server.backend.process.poll() is None else 'unavailable'})
            elif self.path == '/v1/models':
                self.respond(200, {'object': 'list', 'data': [{'id': MODEL_ID, 'object': 'model', 'created': 0, 'owned_by': 'local'}]})
            else:
                raise APIError('Not found', 404, 'not_found')
        except APIError as exc:
            self.respond(exc.status, {'error': {'message': str(exc), 'type': exc.code, 'code': exc.code}})

    def do_POST(self):
        try:
            self.authorized()
            if self.path != '/v1/chat/completions':
                raise APIError('Not found', 404, 'not_found')
            if self.headers.get('Transfer-Encoding'):
                raise APIError('Transfer-Encoding is not supported')
            length = self.headers.get('Content-Length', '')
            if not length.isascii() or not length.isdigit() or len(length) > 8 or not 0 < int(length) <= MAX_BODY:
                raise APIError('Valid Content-Length required (maximum 256 KiB)')
            try:
                data = json.loads(self.rfile.read(int(length)))
            except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
                raise APIError('Invalid JSON body') from exc
            if isinstance(data, dict) and data.get('stream') is True:
                self.stream_chat(data)
            else:
                self.respond(200, self.server.backend.complete(data))
        except APIError as exc:
            self.respond(exc.status, {'error': {'message': str(exc), 'type': exc.code, 'code': exc.code}})
        except (BrokenPipeError, ConnectionResetError):
            pass


    def stream_chat(self, body):
        backend = self.server.backend
        tokens, limit = backend.prepare(body)
        backend.start_stream(tokens, limit)
        events = backend.stream_events(limit)
        # Start the generator before headers so cleanup can drain it even if
        # the client disconnects before the first chunk is written.
        first = next(events)
        request_id, created = 'chatcmpl-' + uuid.uuid4().hex, int(time.time())
        decoder = StreamDecoder(backend.tokenizer)
        generated = 0
        self.close_connection = True
        try:
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Connection', 'close')
            self.send_header('X-Accel-Buffering', 'no')
            self.end_headers()

            def send(chunk):
                self.wfile.write(('data: ' + json.dumps(chunk, ensure_ascii=False) + '\n\n').encode('utf-8'))
                self.wfile.flush()

            def chunk(delta, reason=None):
                return {'id': request_id, 'object': 'chat.completion.chunk', 'created': created,
                        'model': MODEL_ID, 'choices': [{'index': 0, 'delta': delta, 'finish_reason': reason}]}

            send(chunk({'role': 'assistant'}))
            for kind, value in itertools.chain([first], events):
                if kind == 'token':
                    generated += 1
                    text = decoder.push(value)
                    if text:
                        send(chunk({'content': text}))
                else:
                    text = decoder.push(final=True)
                    if text:
                        send(chunk({'content': text}))
                    send(chunk({}, value))
                    if (body.get('stream_options') or {}).get('include_usage', False):
                        count = generated + (1 if value == 'stop' else 0)
                        send({'id': request_id, 'object': 'chat.completion.chunk', 'created': created,
                              'model': MODEL_ID, 'choices': [],
                              'usage': {'prompt_tokens': len(tokens), 'completion_tokens': count,
                                        'total_tokens': len(tokens) + count}})
                    self.wfile.write(b'data: [DONE]\n\n')
                    self.wfile.flush()
        except APIError as exc:
            # Headers have already been sent; signal failure in-band and close.
            try:
                self.wfile.write(('data: ' + json.dumps({'error': {'message': str(exc), 'type': exc.code, 'code': exc.code}}) + '\n\n').encode())
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
        finally:
            events.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', required=True, type=Path)
    ap.add_argument('--engine', required=True, type=Path)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--max-output', type=int, default=256)
    args = ap.parse_args()
    if not 1 <= args.port <= 65535 or args.max_output < 1:
        ap.error('invalid port or max-output')
    backend = None
    server = None
    # Ensure the child worker is reaped on container shutdown as well as Ctrl-C.
    def stop_server(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop_server)
    try:
        backend = Backend(args.model.resolve(), args.engine.resolve(), args.max_output)
        server = HTTPServer((args.host, args.port), Handler)
        server.backend = backend
        server.api_key = os.environ.get('OPENAI_API_KEY', '')
        if args.host not in ('127.0.0.1', 'localhost', '::1') and not server.api_key:
            print('WARNING: API is exposed without authentication. Set OPENAI_API_KEY.', file=sys.stderr)
        print(f'OpenAI-compatible endpoint: http://{args.host}:{args.port}/v1', flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        print(f'Server startup failed: {exc}', file=sys.stderr)
        return 1
    finally:
        if server:
            server.server_close()
        if backend:
            backend.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
