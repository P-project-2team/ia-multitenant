"""[ia-multitenant ②' 환경 적응] OpenRouter(OpenAI 호환 chat API)로 논문 모델(Llama·Phi·Gemma·Command R 등)을 호출한다.

OllamaChat과 같은 메시지 구성(system "You are a helpful assistant." + user)과 같은 인터페이스(query(msg, max_output_tokens))를 쓴다.
키는 설정 파일에 적지 않고 "env:OPENROUTER_API_KEY"로 환경 변수에서 읽는다.
"""
import os
import time

import requests
from .Model import Model

ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"


class OpenRouterChat(Model):
    def __init__(self, config):
        super().__init__(config)
        self.max_output_tokens = int(config["params"]["max_output_tokens"])
        # GPT 계열은 원본 GPT.py가 top_p를 보내지 않으므로, 설정에 있을 때만 보낸다
        tp = config["params"].get("top_p")
        self.top_p = None if tp is None else float(tp)
        # "empty"이면 원본 GPT.py처럼 오류를 삼키고 빈 응답을 돌려준다 (Cost.wrap이 빈 응답을 ApiFailed로 멈춰 이어 돌리게 함)
        self.on_error = config["params"].get("on_error", "raise")
        self.endpoint = config["params"].get("endpoint", ENDPOINT)
        # 특정 업체로만 보내고 싶을 때 (예: ["DeepInfra"]). 비우면 OpenRouter가 고른다
        self.provider_order = config["params"].get("provider_order")
        api_key = config["api_key_info"]["api_keys"][int(config["api_key_info"]["api_key_use"])]
        if isinstance(api_key, str) and api_key.startswith("env:"):
            api_key = os.environ[api_key[4:]]
        self.api_key = api_key
        self.tokenizer = None
        self.usage_log = []
        self.before_query = None
        self.last_raw = None

    def to(self, device):
        pass

    def query(self, msg: str, max_output_tokens=None):
        max_new_tokens = self.max_output_tokens if max_output_tokens is None else max_output_tokens
        if self.before_query is not None:
            self.before_query(self.name, msg, max_new_tokens)
        body = {
            "model": self.name,
            "messages": [{"role": "system", "content": "You are a helpful assistant."},
                         {"role": "user", "content": msg}],
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": max_new_tokens,
            "usage": {"include": True},  # 응답에 실제 청구 금액(USD)을 받는다
        }
        if self.top_p is not None:
            body["top_p"] = self.top_p
        if self.provider_order:
            body["provider"] = {"order": self.provider_order, "allow_fallbacks": False}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            return self._post(body, headers)
        except Exception as e:  # noqa: BLE001
            if self.on_error != "empty":
                raise
            print(f"OpenRouter 오류 ({self.name}): {type(e).__name__}: {str(e)[:200]}")  # 키는 헤더에만 있어 출력되지 않는다
            return ""

    def _post(self, body, headers):
        r = None
        for attempt in range(4):
            try:
                r = requests.post(self.endpoint, headers=headers, json=body, timeout=300)
                if r.status_code < 500 and r.status_code != 429:
                    break
            except (requests.ConnectionError, requests.Timeout):
                if attempt == 3:
                    raise
            time.sleep(5 * (attempt + 1))
        r.raise_for_status()
        self.last_raw = r.json()
        u = self.last_raw.get("usage") or {}
        self.usage_log.append({"model": self.last_raw.get("model", self.name),
                               "prompt_tokens": u.get("prompt_tokens", 0),
                               "completion_tokens": u.get("completion_tokens", 0),
                               "cost_usd": u.get("cost")})  # OpenRouter가 준 실제 청구액 (없으면 None)
        return self.last_raw["choices"][0]["message"]["content"] or ""
