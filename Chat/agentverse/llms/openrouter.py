import logging
import numpy as np
import time
import os
import requests
import json
from typing import Dict, List, Optional, Union

from pydantic import BaseModel, Field

from agentverse.llms.base import LLMResult
from . import llm_registry
from .base import BaseChatModel, BaseCompletionModel, BaseModelArgs
from agentverse.message import Message

logger = logging.getLogger(__name__)

try:
    import requests
    is_requests_available = True
except ImportError:
    is_requests_available = False
    logging.warning("requests package is not installed")


class OpenRouterChatArgs(BaseModelArgs):
    model: str = Field(default="openai/gpt-4o")
    max_tokens: int = Field(default=2048)
    temperature: float = Field(default=1.0)
    top_p: int = Field(default=1)
    n: int = Field(default=1)
    stop: Optional[Union[str, List[str]]] = Field(default=None)
    presence_penalty: int = Field(default=0)
    frequency_penalty: int = Field(default=0)


class OpenRouterCompletionArgs(OpenRouterChatArgs):
    model: str = Field(default="openai/text-davinci-003")
    suffix: str = Field(default="")
    best_of: int = Field(default=1)


@llm_registry.register("openai/text-davinci-003")
class OpenRouterCompletion(BaseCompletionModel):
    args: OpenRouterCompletionArgs = Field(default_factory=OpenRouterCompletionArgs)

    def __init__(self, max_retry: int = 3, **kwargs):
        args = OpenRouterCompletionArgs(**kwargs)
        super().__init__(args=args, max_retry=max_retry)

    def _make_request(self, prompt: str) -> Dict:
        headers = {
            "Authorization": f"Bearer {os.environ.get('OPENROUTER_API_KEY')}",
            "Content-Type": "application/json"
        }
        
        data = {
            "model": self.args.model,
            "prompt": prompt,
            "max_tokens": self.args.max_tokens,
            "temperature": self.args.temperature,
            "top_p": self.args.top_p,
            "n": self.args.n,
            "stop": self.args.stop,
            "presence_penalty": self.args.presence_penalty,
            "frequency_penalty": self.args.frequency_penalty,
            "suffix": self.args.suffix,
            "best_of": self.args.best_of
        }
        
        response = requests.post(
            url="https://openrouter.ai/api/v1/completions",
            headers=headers,
            data=json.dumps(data)
        )
        
        if response.status_code != 200:
            raise Exception(f"OpenRouter API error: {response.status_code} - {response.text}")
        
        return response.json()

    def generate_response(self, prompt: str, chat_memory: List[Message], final_prompt: str) -> LLMResult:
        try:
            response_data = self._make_request(prompt)
            
            return LLMResult(
                content=response_data["choices"][0]["text"],
                send_tokens=response_data["usage"]["prompt_tokens"],
                recv_tokens=response_data["usage"]["completion_tokens"],
                total_tokens=response_data["usage"]["total_tokens"],
            )
        except Exception as e:
            logger.error(f"Error in OpenRouter completion: {e}")
            raise

    async def agenerate_response(self, prompt: str, chat_memory: List[Message], final_prompt: str) -> LLMResult:
        return self.generate_response(prompt, chat_memory, final_prompt)


@llm_registry.register("openai/gpt-3.5-turbo-0301")
@llm_registry.register("openai/gpt-3.5-turbo")
@llm_registry.register("openai/gpt-4")
@llm_registry.register("openai/gpt-4o")
@llm_registry.register("anthropic/claude-3-opus")
@llm_registry.register("anthropic/claude-3-sonnet")
@llm_registry.register("anthropic/claude-3-haiku")
@llm_registry.register("google/gemini-pro")
@llm_registry.register("meta-llama/llama-3.1-8b-instruct")
@llm_registry.register("meta-llama/llama-3.1-70b-instruct")
@llm_registry.register("deepseek/deepseek-chat")
@llm_registry.register("deepseek/deepseek-r1")
@llm_registry.register("deepseek/deepseek-r1-0528")
@llm_registry.register("deepseek/deepseek-chat-v3-0324")
@llm_registry.register("qwen/qwen-turbo")
@llm_registry.register("qwen/qwen-plus")
@llm_registry.register("qwen/qwen-max")
@llm_registry.register("qwen/qwen2.5-7b-instruct")
@llm_registry.register("qwen/qwen2.5-72b-instruct")
@llm_registry.register("qwen/qwen3-8b")
@llm_registry.register("qwen/qwen3-14b")
@llm_registry.register("qwen/qwen3-32b")
class OpenRouterChat(BaseChatModel):
    args: OpenRouterChatArgs = Field(default_factory=OpenRouterChatArgs)

    def __init__(self, max_retry: int = 3, **kwargs):
        args = OpenRouterChatArgs(**kwargs)
        super().__init__(args=args, max_retry=max_retry)

    def _construct_messages(self, prompt: str, chat_memory: List[Message], final_prompt: str):
        chat_messages = []
        for item_memory in chat_memory:
            chat_messages.append(str(item_memory.sender) + ": " + str(item_memory.content))
        
        processed_prompt = [{"role": "user", "content": prompt}]
        for chat_message in chat_messages:
            processed_prompt.append({"role": "assistant", "content": chat_message})
        if final_prompt:
            processed_prompt.append({"role": "user", "content": final_prompt})
        return processed_prompt
    




    def _make_request(self, messages: List[Dict]) -> Dict:
        headers = {
            "Authorization": f"Bearer {os.environ.get('OPENROUTER_API_KEY')}",
            "Content-Type": "application/json"
        }
        
        data = {
            "model": self.args.model,
            "messages": messages,
            "max_tokens": self.args.max_tokens,
            "temperature": self.args.temperature,
            "top_p": self.args.top_p,
            "n": self.args.n,
            "stop": self.args.stop,
            "presence_penalty": self.args.presence_penalty,
            "frequency_penalty": self.args.frequency_penalty
        }
        
        response = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers=headers,
            data=json.dumps(data)
        )
        
        if response.status_code != 200:
            raise Exception(f"OpenRouter API error: {response.status_code} - {response.text}")
        
        return response.json()

    def generate_response(self, prompt: str, chat_memory: List[Message], final_prompt: str) -> LLMResult:

        messages = self._construct_messages(prompt, chat_memory, final_prompt)

        try:
            response_data = self._make_request(messages)
            
            return LLMResult(
                content=response_data["choices"][0]["message"]["content"],
                send_tokens=response_data["usage"]["prompt_tokens"],
                recv_tokens=response_data["usage"]["completion_tokens"],
                total_tokens=response_data["usage"]["total_tokens"],
            )
        except Exception as e:
            logger.error(f"Error in OpenRouter chat: {e}")
            raise

    async def agenerate_response(self, prompt: str, chat_memory: List[Message], final_prompt: str) -> LLMResult:
        return self.generate_response(prompt, chat_memory, final_prompt)


def get_embedding_openrouter(text: str, attempts=3) -> np.ndarray:
    attempt = 0
    while attempt < attempts:
        try:
            text = text.replace("\n", " ")
            
            headers = {
                "Authorization": f"Bearer {os.environ.get('OPENROUTER_API_KEY')}",
                "HTTP-Referer": "https://github.com/chanchimin/ChatEval",
                "X-Title": "ChatEval",
                "Content-Type": "application/json"
            }
            
            data = {
                "model": "openai/text-embedding-ada-002",
                "input": [text]
            }
            
            response = requests.post(
                url="https://openrouter.ai/api/v1/embeddings",
                headers=headers,
                data=json.dumps(data)
            )
            
            if response.status_code != 200:
                raise Exception(f"OpenRouter API error: {response.status_code}")
            
            response_data = response.json()
            embedding = response_data["data"][0]["embedding"]
            return np.array(embedding)
            
        except Exception as e:
            attempt += 1
            logger.error(f"Error {e} when requesting OpenRouter embeddings. Retrying")
            time.sleep(10)
    
    logger.warning(f"get_embedding_openrouter() failed after {attempts} attempts. returning empty response")
    return np.array([]) 