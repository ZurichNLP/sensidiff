import os
import random
import threading
import time
from pathlib import Path
from typing import Optional

import diskcache
import openai
from dotenv import load_dotenv

from llm.utils import is_pass

load_dotenv()

PROMPTS_DIR = Path(__file__).parent / "prompts"
CACHE_DIR = Path(__file__).parent / ".llm_cache"
MAX_RETRIES = 8

PROVIDERS = {
    "azure": {
        "base_url": os.environ.get("AZURE_BASE_URL"),
        "api_key": os.environ.get("AZURE_API_KEY"),
        "reasoning_effort": "none",
    },
    "google": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key": os.environ.get("GEMINI_API_KEY"),
        "reasoning_effort": "minimal",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "api_key": os.environ.get("DEEPSEEK_API_KEY"),
        "reasoning_effort": "high",
        "extra_body": {"thinking": {"type": "enabled"}},
    },
    "local": {  # Any server with an OpenAI-compatible API
        "base_url": os.environ.get("LOCAL_BASE_URL"),
        "api_key": os.environ.get("LOCAL_API_KEY", "-"),
        "reasoning_effort": "minimal",
    },
}


class LLMClient:

    def __init__(self,
                 provider: str,
                 model: str,
                 prompt: str,
                 reasoning_effort: Optional[str] = None,
                 requests_per_minute: Optional[int] = None,
                 use_cache: bool = True,
                 ):
        """
        :param prompt: Name of a prompt template in llm/prompts
        :param reasoning_effort: Defaults to the lowest effort supported by the provider
        """
        config = PROVIDERS[provider]
        self.model = model
        self.prompt = prompt
        self.prompt_template = (PROMPTS_DIR / f"{prompt}.txt").read_text()
        self.reasoning_effort = reasoning_effort or config["reasoning_effort"]
        self.extra_body = config.get("extra_body")
        self.client = openai.Client(api_key=config["api_key"], base_url=config["base_url"])
        self.cache = diskcache.Cache(CACHE_DIR / self.name) if use_cache else None
        self.seconds_per_request = 60 / requests_per_minute if requests_per_minute else 0
        self.next_request_time = 0
        self.lock = threading.Lock()

    @property
    def name(self) -> str:
        return f"{self.model}_{self.reasoning_effort}".replace("/", "__")

    def mark(self, text_a: str, text_b: str) -> Optional[str]:
        """
        :return: A copy of text A where the spans that are dissimilar to text B are marked with {{ }}
        """
        cache_key = (self.prompt, text_a, text_b)
        if self.cache is not None and cache_key in self.cache:
            response = self.cache[cache_key]
        else:
            response = self._request(text_a, text_b)
            if self.cache is not None:
                self.cache[cache_key] = response
        if response is None:
            return None
        response = response.strip()
        if is_pass(response):
            return text_a
        if len(response) >= 2 and response[0] == response[-1] and response[0] in "\"'":
            response = response[1:-1].strip()
        return response

    def _request(self, text_a: str, text_b: str) -> Optional[str]:
        prompt = self.prompt_template.replace("{text_a}", text_a).replace("{text_b}", text_b)
        for attempt in range(MAX_RETRIES + 1):
            self._wait_for_rate_limit()
            try:
                completion = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    reasoning_effort=self.reasoning_effort,
                    extra_body=self.extra_body,
                )
                return completion.choices[0].message.content
            except (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError):
                if attempt == MAX_RETRIES:
                    raise
                time.sleep(min(60, 2 ** attempt + random.random()))

    def _wait_for_rate_limit(self):
        with self.lock:
            wait_seconds = self.next_request_time - time.monotonic()
            self.next_request_time = max(self.next_request_time, time.monotonic()) + self.seconds_per_request
        if wait_seconds > 0:
            time.sleep(wait_seconds)
