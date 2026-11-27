from openai import OpenAI
from .Model import Model


class GPT(Model):
    def __init__(self, config):
        super().__init__(config)
        api_keys = config["api_key_info"]["api_keys"]
        api_pos = int(config["api_key_info"]["api_key_use"])
        assert (0 <= api_pos < len(api_keys)), "Please enter a valid API key to use"
        self.max_output_tokens = int(config["params"]["max_output_tokens"])
        api_key = api_keys[api_pos]
        # [ia-multitenant ②' 환경 적응] 키를 설정 파일에 적지 않고 "env:VAR"로 환경 변수에서 읽는다
        if isinstance(api_key, str) and api_key.startswith("env:"):
            import os
            api_key = os.environ[api_key[4:]]
        self.client = OpenAI(api_key=api_key)
        # [ia-multitenant ②' 환경 적응] 비용 상한 확인용 토큰 사용량과 실제 모델 ID 기록
        self.usage_log = []
        self.before_query = None  # 호출 전 비용 상한 검사 함수 (없으면 검사 안 함)

    def to(self, device):
        pass

    def query(self, msg):
        if self.before_query is not None:
            self.before_query(self.name, msg, self.max_output_tokens)
        try:
            completion = self.client.chat.completions.create(
                model=self.name,
                temperature=self.temperature,
                max_tokens=self.max_output_tokens,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": msg}
                ],
            )
            response = completion.choices[0].message.content
            u = completion.usage
            self.usage_log.append({"model": completion.model, "prompt_tokens": u.prompt_tokens,
                                   "completion_tokens": u.completion_tokens})
           
        except Exception as e:
            print(e)
            response = ""

        return response