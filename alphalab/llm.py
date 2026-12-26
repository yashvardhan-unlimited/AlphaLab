"""Talk to the local language model (Ollama). One request at a time, and careful with a shared GPU.

- Never downloads, deletes or unloads a model, and never switches to another one.
- If somebody else has a DIFFERENT model loaded, we don't load ours: that could push theirs out.
- Every answer must match a pydantic model. One retry, then LLMError (the agent then holds).
"""
import json
import time
from dataclasses import dataclass, field
from datetime import datetime

import httpx
from pydantic import BaseModel, ValidationError

from alphalab.config import LLMSettings
from alphalab.store import utc_now


class LLMError(Exception):
    """No usable answer. The message is shown in the panel."""


@dataclass
class Call:
    """One request, saved to the llm_calls table whatever happened."""
    role: str
    started_at: datetime
    prompt: str
    ms: int = 0
    answer: str = ""
    error: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0


@dataclass
class Chat:
    """The model as ONE agent uses it during ONE decision; `calls` keeps the full conversation."""
    cfg: LLMSettings
    calls: list[Call] = field(default_factory=list)
    post: object = None          # tests put a fake model here

    def note(self, role: str, content: dict) -> None:
        """Save what a member of a team found out by calculating, so the panel can show it next to the model's answers."""
        self.calls.append(Call(role, utc_now(), prompt="", answer=json.dumps(content)))      # no prompt = not a model call

    def ask(self, role: str, system: str, user: str, shape: type[BaseModel]):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        problem = ""
        for _ in range(2):
            call = Call(role, utc_now(), f"{system}\n\n---\n\n{messages[1]['content']}")
            self.calls.append(call)
            began = time.monotonic()
            try:
                call.answer, call.tokens_in, call.tokens_out = (self.post or self._ollama)(messages, shape)
                return shape.model_validate_json(call.answer)
            except ValidationError as e:
                problem = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:4])
                messages = messages[:2] + [{"role": "assistant", "content": call.answer[:2000]},
                                           {"role": "user", "content": f"That was not valid ({problem}). Answer again."}]
            except (httpx.HTTPError, LLMError, KeyError, json.JSONDecodeError) as e:
                problem = str(e) or type(e).__name__
            finally:
                call.ms = int((time.monotonic() - began) * 1000)
            call.error = problem
        raise LLMError(f"{role}: {problem}")

    def _ollama(self, messages: list[dict], shape) -> tuple[str, int, int]:
        with httpx.Client(base_url=self.cfg.base_url, timeout=self.cfg.timeout_seconds) as http:
            loaded = http.get("/api/ps", timeout=10).raise_for_status().json()["models"]
            ours = [m for m in loaded if m["name"] == self.cfg.model]
            if loaded and not ours:
                raise LLMError(f"the shared GPU is in use by {loaded[0]['name']}")
            size = self.cfg.context_tokens
            if ours:                         # another size would reload the model under someone else's feet
                size = ours[0].get("context_length") or size
                if size < self.cfg.context_tokens:
                    raise LLMError(f"someone is using the model with a smaller context ({size})")
            r = http.post("/api/chat", json={
                "model": self.cfg.model, "messages": messages, "stream": False, "think": False,
                "format": shape.model_json_schema(),
                "options": {"temperature": 0, "seed": self.cfg.seed, "num_ctx": size, "num_predict": 1500}})
            data = r.json()
            if r.status_code != 200:
                raise LLMError(f"model server: {data.get('error', r.status_code)}")
            return data["message"]["content"], data.get("prompt_eval_count", 0), data.get("eval_count", 0)
