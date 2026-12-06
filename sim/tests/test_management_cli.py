"""Run the actual Bash CLI against a fake Docker daemon and local HTTP endpoints."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parents[2]
FAKE_DOCKER = r'''#!/usr/bin/env python3
import json,os,sys
from pathlib import Path
args=sys.argv[1:]
root=Path(os.environ['FAKE_DOCKER_DIR'])
state=root/'state.json'
with (root/'calls.jsonl').open('a') as f:f.write(json.dumps(args)+'\n')
if args[0]=='info':sys.exit(1 if os.environ.get('FAKE_DOCKER_OFF') else 0)
if args[:2]==['image','inspect']:sys.exit(1 if os.environ.get('FAKE_IMAGE_MISSING') else 0)
if args[:2]==['container','inspect']:
 if not state.exists():sys.exit(1)
 print(json.dumps([json.loads(state.read_text())]));sys.exit(0)
if args[0]=='run':
 if state.exists():sys.exit(1)
 state.write_text(json.dumps({'State':{'Status':'running'},'Config':{'Cmd':['/opt/holoagent/agentic_simulation.sh'],'Env':['CONTROL_CENTER_PORT='+os.environ['CONTROL_CENTER_PORT'],'ROBOT_BRIDGE_PORT='+os.environ['ROBOT_BRIDGE_PORT']]}}))
 print('fake-container-id');sys.exit(0)
if args[0]=='logs':print('saved simulation log');sys.exit(0)
if args[0]=='stop' or args[:2]==['container','rm']:
 state.unlink(missing_ok=True);sys.exit(0)
if args[0]=='unpause':sys.exit(0)
sys.exit('Unexpected Docker call: '+repr(args))
'''


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        self.server.seen.append(self.path)
        payloads={'/health':{'status':'ok'},'/api/sim/state':{'connected':True,'nav_ready':self.server.ready,'camera':{'connected':self.server.camera_ready}},'/api/agent/config':{'configured':False},'/api/agent/tasks':[]}
        payload=json.dumps(payloads.get(self.path,{})).encode()
        self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(payload)
    def do_POST(self):
        self.server.seen.append(self.path)
        self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers()
        self.wfile.write(json.dumps({'status':'cancelled','message':'task stopped'}).encode())


class ManagementCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        cls.server.ready=True
        cls.server.seen=[]
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True)
        cls.thread.start()
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.thread.join()
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='holoagent cli ')
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        (self.root/'sim').mkdir();(self.root/'bin').mkdir()
        shutil.copy(ROOT/'holoagent.sh',self.root/'holoagent.sh')
        shutil.copy(ROOT/'sim/run_agentic.sh',self.root/'sim/run_agentic.sh')
        shutil.copy(ROOT/'sim/gsplat_container.sh',self.root/'sim/gsplat_container.sh')
        docker=self.root/'bin/docker';docker.write_text(FAKE_DOCKER);docker.chmod(0o755)
        self.env={**os.environ,'PATH':str(self.root/'bin')+':'+os.environ['PATH'],'FAKE_DOCKER_DIR':str(self.root),'ROS_DOMAIN_ID':'42','CONTROL_CENTER_PORT':str(self.server.server_port),'ROBOT_BRIDGE_PORT':str(self.server.server_port),'HOLOAGENT_START_TIMEOUT':'1'}
        self.server.ready=True;self.server.camera_ready=True;self.server.seen=[]
    def run_cli(self,*args,input=None,**env):
        return subprocess.run(['bash',str(self.root/'holoagent.sh'),*args],cwd='/tmp',env={**self.env,**env},input=input,capture_output=True,text=True,timeout=15)
    def calls(self):
        path=self.root/'calls.jsonl'
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    def test_detached_start_from_other_directory_and_duplicate_start(self):
        first=self.run_cli('start');self.assertEqual(first.returncode,0,first.stderr)
        second=self.run_cli('start');self.assertEqual(second.returncode,0,second.stderr)
        runs=[args for args in self.calls() if args[0]=='run']
        self.assertEqual(len(runs),1);self.assertIn('--detach',runs[0])
        self.assertIn('HoloAgent 已就绪',first.stdout)
        self.assertIn('不会重复创建',second.stdout)
    def test_start_waits_for_registered_camera(self):
        self.server.camera_ready = False
        self.assertNotEqual(self.run_cli('start').returncode, 0)

    def test_status_uses_existing_container_ports(self):
        self.assertEqual(self.run_cli('start').returncode,0)
        result=self.run_cli('status',CONTROL_CENTER_PORT='1',ROBOT_BRIDGE_PORT='2')
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn(f'http://127.0.0.1:{self.server.server_port}/',result.stdout)
        self.assertIn('导航：已就绪',result.stdout);self.assertIn('模型：未配置',result.stdout)
    def test_stop_saves_logs_and_is_idempotent(self):
        self.assertEqual(self.run_cli('start').returncode,0)
        self.assertEqual(self.run_cli('stop').returncode,0)
        self.assertFalse((self.root/'state.json').exists())
        self.assertIn('saved simulation log',(self.root/'sim/runtime/42/container.log').read_text())
        self.assertEqual(self.run_cli('stop').returncode,0)
        result=self.run_cli('logs');self.assertIn('saved simulation log',result.stdout)
    def test_stop_reuses_read_only_lock_and_replaces_saved_log(self):
        self.assertEqual(self.run_cli('start').returncode, 0)
        runtime = self.root / 'sim/runtime/42'
        lock = runtime / '.control.lock'
        lock.chmod(0o444)
        log = runtime / 'container.log'
        log.write_text('previous log')
        log.chmod(0o444)
        result = self.run_cli('stop')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('saved simulation log', log.read_text())

    def test_restart_stops_before_second_start(self):
        self.run_cli('start');result=self.run_cli('restart')
        self.assertEqual(result.returncode,0,result.stderr)
        operations=[a[0] for a in self.calls() if a[0] in {'run','stop'}]
        self.assertEqual(operations,['run','stop','run'])
    def test_unrelated_named_container_is_never_stopped(self):
        (self.root/'state.json').write_text(json.dumps({'State':{'Status':'running'},'Config':{'Cmd':['other-service'],'Env':[]}}))
        result=self.run_cli('stop');self.assertNotEqual(result.returncode,0)
        self.assertIn('拒绝操作',result.stderr)
        self.assertFalse(any(a[0] in {'stop','run'} or a[:2]==['container','rm'] for a in self.calls()))
    def test_missing_image_does_not_launch(self):
        result=self.run_cli('start',FAKE_IMAGE_MISSING='1')
        self.assertNotEqual(result.returncode,0);self.assertIn('未找到镜像',result.stderr)
        self.assertFalse(any(a[0]=='run' for a in self.calls()))
    def test_timeout_does_not_claim_success_or_destroy_container(self):
        self.server.ready=False
        result=self.run_cli('start')
        self.assertNotEqual(result.returncode,0);self.assertIn('等待超时',result.stderr)
        self.assertNotIn('HoloAgent 已就绪',result.stdout)
        self.assertTrue((self.root/'state.json').exists())
    def test_stop_task_keeps_container(self):
        self.run_cli('start');result=self.run_cli('stop-task')
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('/api/agent/stop',self.server.seen)
        self.assertTrue((self.root/'state.json').exists())
    def test_menu_eof_and_unknown_command(self):
        result=self.run_cli(input='4\n0\n')
        self.assertEqual(result.returncode,0);self.assertIn('已停止',result.stdout)
        self.assertEqual(self.run_cli(input='').returncode,0)
        self.assertEqual(self.run_cli('unknown').returncode,2)
    def test_docker_unavailable_is_not_reported_as_stopped(self):
        result=self.run_cli('status',FAKE_DOCKER_OFF='1')
        self.assertNotEqual(result.returncode,0);self.assertIn('无法连接 Docker',result.stderr)
        self.assertNotIn('已停止',result.stdout)


if __name__=='__main__':unittest.main()
