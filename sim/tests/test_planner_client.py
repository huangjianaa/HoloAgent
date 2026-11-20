"""Compatibility contract for AgentOS planning against Responses and Chat APIs."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from planner_client import PlannerClient


class HTTPFailure(Exception):
    def __init__(self, status_code):
        super().__init__('HTTP '+str(status_code))
        self.status_code=status_code


class PlannerClientTests(unittest.TestCase):
    def setUp(self):
        self.sdk=Mock()
        self.events=[]
        self.client=PlannerClient(self.sdk,lambda kind,payload:self.events.append((kind,payload)))
        self.messages=[{'role':'system','content':'Return JSON'},{'role':'user','content':'去点位1'}]

    def test_responses_success_does_not_call_chat(self):
        expected=SimpleNamespace(output_text='{"nodes":[]}')
        self.sdk.responses.create.return_value=expected
        self.assertIs(self.client.responses.create(model='qwen',input=self.messages),expected)
        self.sdk.chat.completions.create.assert_not_called()

    def test_missing_responses_route_falls_back_with_same_messages(self):
        self.sdk.responses.create.side_effect=HTTPFailure(404)
        self.sdk.chat.completions.create.return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='```json\n{"nodes": []}\n```'))])
        result=self.client.responses.create(model='qwen',input=self.messages)
        self.assertEqual(result.output_text,'{"nodes": []}')
        self.sdk.chat.completions.create.assert_called_once_with(model='qwen',messages=self.messages)
        self.assertEqual(self.events[0][0],'model_api_fallback')

    def test_auth_rate_limit_and_server_errors_do_not_trigger_fallback(self):
        for status in [400,401,403,429,500]:
            with self.subTest(status=status):
                self.sdk.responses.create.side_effect=HTTPFailure(status)
                with self.assertRaises(HTTPFailure):
                    self.client.responses.create(model='qwen',input=self.messages)
        self.sdk.chat.completions.create.assert_not_called()

    def test_chat_auth_error_is_not_hidden(self):
        self.sdk.responses.create.side_effect=HTTPFailure(404)
        self.sdk.chat.completions.create.side_effect=HTTPFailure(401)
        with self.assertRaises(HTTPFailure) as caught:
            self.client.responses.create(model='qwen',input=self.messages)
        self.assertEqual(caught.exception.status_code,401)
        self.sdk.models.list.assert_not_called()

    def test_wrong_model_reports_catalog_without_switching_models(self):
        self.sdk.responses.create.side_effect=HTTPFailure(404)
        self.sdk.chat.completions.create.side_effect=HTTPFailure(404)
        self.sdk.models.list.return_value=SimpleNamespace(data=[SimpleNamespace(id='served-qwen')])
        with self.assertRaisesRegex(RuntimeError,'served-qwen'):
            self.client.responses.create(model='display-name',input=self.messages)
        self.assertEqual(self.sdk.chat.completions.create.call_count,1)

    def test_empty_chat_content_does_not_become_a_plan(self):
        self.sdk.responses.create.side_effect=HTTPFailure(404)
        self.sdk.chat.completions.create.return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None))])
        with self.assertRaisesRegex(RuntimeError,'JSON'):
            self.client.responses.create(model='qwen',input=self.messages)


if __name__=='__main__':unittest.main()
