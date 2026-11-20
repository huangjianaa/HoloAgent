"""Opt-in unified-model semantic navigation check against a live PLY simulation.

One local OpenAI-compatible fixture serves both DAG planning and visual
grounding. Navigation, RGB-D projection, AgentOS, Nav2 and HMSG are real; the
model responses are deterministic test data and are not VLM accuracy evidence.
Restart the workbench afterwards to clear the fixture model settings.
"""
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
import urllib.request


BASE = 'http://127.0.0.1:8080'
MODEL_BASE = 'http://127.0.0.1:18993/v1'
TARGET_LABEL = f'验证盆栽_{int(time.time())}'
HELPER_LABEL = TARGET_LABEL + '_预定位辅助'
response_label = HELPER_LABEL
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
counts = Counter()


class UnifiedModelFixture(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path == '/v1/responses':
            counts['planning'] += 1
            assert body['model'] == 'shared-planning-vision-fixture'
            nodes = [{
                'id': 'nav_find_verification_plant', 'robot_id': 11,
                'skill': 'navigation', 'target': 'one_point_1', 'depends_on': [],
            }]
            payload = {
                'id': 'resp_semantic_fixture', 'object': 'response',
                'created_at': int(time.time()), 'status': 'completed',
                'model': body['model'],
                'output': [{
                    'type': 'message', 'id': 'msg_semantic_fixture',
                    'status': 'completed', 'role': 'assistant',
                    'content': [{
                        'type': 'output_text',
                        'text': json.dumps({'description': '语义目标闭环测试', 'nodes': nodes}),
                        'annotations': [],
                    }],
                }],
            }
        elif self.path == '/v1/chat/completions':
            counts['vision'] += 1
            assert body['model'] == 'shared-planning-vision-fixture'
            assert any(part.get('type') == 'image_url'
                       for message in body['messages'] for part in message.get('content', [])
                       if isinstance(part, dict))
            payload = {'choices': [{'message': {'content': json.dumps({
                'detections': [{
                    'label': response_label, 'bbox': [.35, .72, .65, .92],
                    'confidence': .92,
                }],
            }, ensure_ascii=False)}}]}
        else:
            self.send_error(404)
            return
        encoded = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


def request(path, data=None, method=None):
    body = None if data is None else json.dumps(data, ensure_ascii=False).encode()
    req = urllib.request.Request(
        BASE + path, data=body, headers={'Content-Type': 'application/json'}, method=method)
    with http.open(req, timeout=30) as response:
        return json.load(response)


def main():
    global response_label
    response_label = HELPER_LABEL
    state = request('/api/sim/state')
    assert state['connected'] and state['nav_ready'] and not state['target'], 'Navigation must be ready and idle'
    assert not any(task['state'] == 'active' for task in request('/api/agent/tasks')), 'A user task is running'
    server = ThreadingHTTPServer(('127.0.0.1', 18993), UnifiedModelFixture)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    task = None
    try:
        config = request('/api/agent/config', {
            'provider': 'openai', 'model': 'shared-planning-vision-fixture',
            'base_url': MODEL_BASE, 'api_key': 'fixture-only',
        }, 'PUT')
        assert config['configured'] and config['model'] == 'shared-planning-vision-fixture'

        # Pre-position at the fixture object's approach pose. A fixed bbox is a
        # valid same-surface fixture only when the before/after cameras are near
        # the same physical location; this keeps the production 0.35 m instance
        # verification threshold unchanged.
        initial = request('/api/scene-graph/ground', {'query': '找' + HELPER_LABEL})
        assert len(initial['matches']) == 1, initial
        target = initial['matches'][0]
        navigation = request('/api/semantic-nav', {
            'object_id': target['object_id'], 'target_id': target['target_id'],
        })
        assert navigation['accepted'], navigation
        nav_deadline = time.monotonic() + 120
        while time.monotonic() < nav_deadline:
            state = request('/api/sim/state')
            result = state.get('last_result') or {}
            if result.get('target') == target['target_id']:
                assert result['status'] == 4, result
                break
            time.sleep(.5)
        else:
            raise AssertionError('Pre-position navigation timed out')
        print('PASS semantic target pre-positioned through real Nav2', flush=True)
        response_label = TARGET_LABEL
        final = request('/api/scene-graph/ground', {'query': '找' + TARGET_LABEL})
        assert len(final['matches']) == 1, final

        task = request('/api/agent/tasks', {'instruction': '[验证] 找' + TARGET_LABEL})
        deadline = time.monotonic() + 240
        while time.monotonic() < deadline:
            current = next(item for item in request('/api/agent/tasks') if item['id'] == task['id'])
            if current['state'] != 'active':
                break
            time.sleep(.5)
        else:
            raise AssertionError('Semantic task timed out: ' + json.dumps(current, ensure_ascii=False)[:3000])
        assert current['state'] == 'completed', json.dumps(current, ensure_ascii=False)[:5000]
        assert counts['planning'] == 1 and counts['vision'] >= 2, counts
        nodes = current['progress']['nodes']
        assert len(nodes) == 1 and nodes[0]['status'] == 'passed', nodes
        assert nodes[0]['target'].startswith('scene_object__'), nodes
        events = current['progress']['events']
        verified = [event for event in events if event['event_type'] == 'semantic_arrival_verified']
        assert verified and verified[-1]['payload']['verified'] is True, events
        memory = request('/api/scene-graph/search', {'query': TARGET_LABEL})
        assert len(memory['matches']) == 1, memory
        assert memory['matches'][0]['verification']['status'] == 'verified', memory
        print('PASS unified model fixture served both planning and visual grounding', flush=True)
        print('PASS detection → RGB-D projection → AgentOS → real Nav2 → fresh-view verification', flush=True)
        print(json.dumps({
            'model_calls': dict(counts), 'object_id': memory['matches'][0]['object_id'],
            'center_map': memory['matches'][0]['center_map'],
            'verification': memory['matches'][0]['verification']['status'],
            'navigation_goal': nodes[0]['target'],
        }, ensure_ascii=False), flush=True)
    except BaseException:
        if task and any(item['id'] == task['id'] and item['state'] == 'active'
                        for item in request('/api/agent/tasks')):
            request('/api/agent/stop', {})
        raise
    finally:
        server.shutdown()


if __name__ == '__main__':
    main()
