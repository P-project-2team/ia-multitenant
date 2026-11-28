"""[ia-multitenant ②' 환경 적응] Llama3.py를 Ollama로 대신한다.

원본 Llama3.py: meta-llama/Llama-3.1-8B-Instruct, bf16, chat template(system "You are a helpful assistant."),
max_new_tokens = 요청 토큰 + 4(템플릿 보정). 원본은 generate()에 do_sample을 주지 않으므로 모델의
generation_config를 따른다: do_sample=True, temperature 0.6, top_p 0.9 (Llama-3.1-8B-Instruct 기본값). 16GB 맥미니에는 bf16(약 16GB)이 올라가지 않으므로
Ollama의 q8_0 가중치로 같은 메시지 구성과 디코딩을 재현한다 (docs/undocumented.md 2·3번).
"""
import time

import requests
from .Model import Model


class OllamaChat(Model):
    def __init__(self, config):
        super().__init__(config)
        self.max_output_tokens = int(config["params"]["max_output_tokens"])
        self.host = config["params"].get("host", "http://127.0.0.1:11434")
        self.chat_template_extra_tokens = int(config["params"].get("chat_template_extra_tokens", 4))
        self.tokenizer = None  # 원본 query_target_llm이 llm.tokenizer를 넘기지만 MIA의 prompt_len은 쓰지 않는다
        self.top_p = float(config["params"].get("top_p", 0.9))
        self.last_raw = None

    def to(self, device):
        pass

    def query(self, msg: str, max_output_tokens=None):
        max_new_tokens = self.max_output_tokens if max_output_tokens is None else max_output_tokens
        max_new_tokens += self.chat_template_extra_tokens  # 원본 Llama3.py와 같은 보정
        body = {
            "model": self.name,
            "messages": [{"role": "system", "content": "You are a helpful assistant."},
                         {"role": "user", "content": msg}],
            "stream": False,
            "options": {"temperature": self.temperature, "top_p": self.top_p, "seed": self.seed,
                        "num_predict": max_new_tokens, "num_ctx": 8192},
        }
        # Ollama가 가끔 일시적인 500을 낸다(11/28, 1,642번째). seed가 고정이라 다시 보내도 같은 요청이다.
        for attempt in range(4):
            try:
                r = requests.post(f"{self.host}/api/chat", timeout=600, json=body)
                if r.status_code < 500:
                    break
            except requests.ConnectionError:
                if attempt == 3:
                    raise
            time.sleep(5 * (attempt + 1))
        r.raise_for_status()
        self.last_raw = r.json()
        return self.last_raw["message"]["content"]
