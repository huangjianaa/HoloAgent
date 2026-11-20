"""Opt-in browser + live simulation check. Uses a local model fixture, never a real LLM.
Run against a disposable simulation, then restart to clear fixture model settings.
"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import time
import urllib.request
from playwright.sync_api import sync_playwright

BASE = 'http://127.0.0.1:8080'


class ModelFixture(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        instruction = body['input'][-1]['content']
        # Verify that the live worker exposes the PLY scan's navigation targets.
        assert all(f'one_point_{index}' in str(body['input']) for index in range(1, 5))
        if '非法' in instruction:
            nodes = [{'id':'wrong_robot','robot_id':12,'skill':'navigation','target':'one_point_1','depends_on':[]}]
        else:
            targets = ['one_point_3','one_point_1'] if '取消测试' in instruction else ['one_point_1','one_point_4']
            nodes = [{'id':f'nav_{i}','robot_id':11,'skill':'navigation','target':target,'depends_on':[] if i==0 else [f'nav_{i-1}']} for i,target in enumerate(targets)]
        payload = {'id':'resp_fixture','object':'response','created_at':int(time.time()),'status':'completed','model':'fixture','output':[{'type':'message','id':'msg_fixture','status':'completed','role':'assistant','content':[{'type':'output_text','text':json.dumps({'description':'测试计划','nodes':nodes}),'annotations':[]}]}]}
        encoded = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


def tasks():
    return json.load(urllib.request.urlopen(BASE + '/api/agent/tasks'))


def wait_for(page, predicate, timeout=180):
    deadline = time.monotonic()+timeout
    while time.monotonic()<deadline:
        current=tasks()
        if current and predicate(current[0]):
            return current[0]
        page.wait_for_timeout(500)
    raise AssertionError('Task timeout: '+json.dumps(tasks(),ensure_ascii=False)[:2000])


server=ThreadingHTTPServer(('127.0.0.1',18991),ModelFixture)
threading.Thread(target=server.serve_forever,daemon=True).start()
try:
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,args=['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader'])
        page=browser.new_page(viewport={'width':1440,'height':1080},device_scale_factor=1)
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(BASE)
        page.get_by_text('导航已就绪',exact=True).wait_for()
        assert page.locator('#send').is_disabled()
        page.locator('#scene[data-rendered="true"][data-pose-source="gazebo"]').wait_for()
        assert page.locator('#scene-error').is_hidden()
        for view in ['top', 'follow', 'overview']:
            page.locator('[data-view='+view+']').click()
            assert page.locator('#scene').get_attribute('data-view') == view
        page.locator('#show-scan').check()
        page.locator('[data-waypoint="one_point_2"]').click()
        assert page.locator('#instruction').input_value() == '去区域 2'
        page.screenshot(path='/tmp/holoagent-ui-initial.png',full_page=True)
        print('PASS 3D scene, Gazebo pose, camera controls, landmark selection, model-required state',flush=True)
        page.locator('#settings-open').click()
        page.locator('#provider').select_option('openai')
        page.locator('#base-url').fill('http://127.0.0.1:18991/v1')
        page.locator('#model').fill('local-test-fixture')
        page.locator('#api-key').fill('fixture-key')
        page.get_by_role('button',name='保存设置',exact=True).click()
        page.locator('#settings').wait_for(state='hidden')
        page.locator('#instruction').fill('[验证] 先去区域 1，再回到区域 4')
        with page.expect_response(lambda response: response.url.endswith('/api/agent/tasks') and response.request.method=='POST'):
            page.locator('#send').click()
        result=wait_for(page,lambda t:t['state']!='active')
        assert result['state']=='completed',result
        assert len(result['progress']['nodes'])==2
        assert all(n['status']=='passed' for n in result['progress']['nodes'])
        page.wait_for_timeout(1200)
        page.screenshot(path='/tmp/holoagent-ui-completed.png',full_page=True)
        print('PASS fixture LLM → real AgentOS → two real Nav2 goals → completed UI',flush=True)
        page.locator('#instruction').fill('[验证] 取消测试，去点位3然后去点位1')
        page.locator('#send').click()
        wait_for(page,lambda t:any(n.get('status')=='running' for n in t.get('progress',{}).get('nodes',[])),20)
        page.locator('#stop').click()
        result=wait_for(page,lambda t:t['state']!='active',20)
        assert result['state']=='cancelled',result
        page.wait_for_timeout(3000)
        assert not any(n.get('target')=='one_point_1' and n.get('status') in {'running','passed'} for n in tasks()[0]['progress']['nodes'])
        print('PASS stop cancels executor and prevents next step',flush=True)
        page.locator('#instruction').fill('[验证] 非法机器人12')
        page.locator('#send').click()
        result=wait_for(page,lambda t:t['state']!='active',20)
        assert result['state']=='failed',result
        print('PASS unsupported robot plan rejected',flush=True)
        page.set_viewport_size({'width':390,'height':844})
        page.wait_for_timeout(1000)
        assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
        page.screenshot(path='/tmp/holoagent-ui-mobile.png',full_page=True)
        assert not errors,errors
        print('PASS mobile layout, no browser JavaScript errors',flush=True)
        browser.close()
finally:
    server.shutdown()
