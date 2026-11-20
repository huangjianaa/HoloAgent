"""Text-only planner compatibility for OpenAI-compatible model servers.

AgentOS consumes Responses-style output. Preserve that path when available;
translate its text messages to Chat Completions only for unsupported routes.
"""
import re
from types import SimpleNamespace


class PlannerClient:
    def __init__(self, client, record_event):
        self.responses = PlannerResponses(client, record_event)


class PlannerResponses:
    def __init__(self, client, record_event):
        self.client = client
        self.record_event = record_event

    def create(self, *, model, input):
        try:
            return self.client.responses.create(model=model, input=input)
        except Exception as exc:
            if getattr(exc, 'status_code', None) not in {404, 405, 501}:
                raise
            self.record_event('model_api_fallback', {
                'from': 'responses', 'to': 'chat/completions',
                'reason': f'Responses API returned HTTP {exc.status_code}',
            })

        try:
            response = self.client.chat.completions.create(model=model, messages=input)
        except Exception as exc:
            if getattr(exc, 'status_code', None) == 404:
                try:
                    available = [entry.id for entry in self.client.models.list().data]
                except Exception:
                    available = []
                if available and model not in available:
                    raise RuntimeError(
                        f'服务未提供模型 {model}。请在模型设置中填写实际模型 ID：' + ', '.join(available)
                    ) from exc
            raise

        content = response.choices[0].message.content if response.choices else None
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError('模型未返回任务 JSON，请检查模型是否支持文本对话和 JSON 规划。')
        content = content.strip()
        # Some compatible models wrap an otherwise valid JSON object in a fence.
        fenced = re.fullmatch(r'```(?:json)?\s*\n?(.*?)\n?```', content, flags=re.DOTALL | re.IGNORECASE)
        if fenced:
            content = fenced.group(1).strip()
        return SimpleNamespace(output_text=content)
