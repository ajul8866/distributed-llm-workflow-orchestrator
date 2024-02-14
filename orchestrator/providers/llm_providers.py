import asyncio
import json
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, AsyncGenerator, Union
from datetime import datetime
import logging
from concurrent.futures import ThreadPoolExecutor
import time
import hashlib
from functools import wraps

from .config import ProviderConfig

logger = logging.getLogger(__name__)

class RateLimiter:
    def __init__(self, requests_per_second: float = 1.0):
        self.rate_limit = requests_per_second
        self.min_interval = 1.0 / requests_per_second
        self.last_request = 0
        self._lock = asyncio.Lock()
    
    async def acquire(self):
        async with self._lock:
            now = time.time()
            time_since_last = now - self.last_request
            if time_since_last < self.min_interval:
                await asyncio.sleep(self.min_interval - time_since_last)
            self.last_request = time.time()
    
    def wait_time(self) -> float:
        now = time.time()
        time_since_last = now - self.last_request
        if time_since_last < self.min_interval:
            return self.min_interval - time_since_last
        return 0

class LLMProvider(ABC):
    def __init__(self, config: ProviderConfig):
        self.config = config
        self.rate_limiter = RateLimiter(config.rate_limit)
        self._executor = ThreadPoolExecutor(max_workers=2)
        logger.debug(f"Initialized {self.__class__.__name__} with rate limit {config.rate_limit}")
    
    @abstractmethod
    async def generate(
        self,
        prompt: str,
        model: str = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
        **kwargs
    ) -> str:
        pass
    
    @abstractmethod
    async def generate_stream(
        self,
        prompt: str,
        model: str = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
        **kwargs
    ) -> AsyncGenerator[str, None]:
        pass
    
    @abstractmethod
    def validate_model(self, model: str) -> bool:
        pass
    
    async def __aenter__(self):
        await self.rate_limiter.acquire()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass
    
    def __call__(self, *args, **kwargs):
        return self.generate(*args, **kwargs)

class OpenAIProvider(LLMProvider):
    def __init__(self, config: ProviderConfig):
        if not config.api_key:
            raise ValueError("OpenAI provider requires API key")
        super().__init__(config)
        try:
            import openai
            self.openai = openai
            self.client = openai.AsyncOpenAI(api_key=config.api_key)
        except ImportError:
            raise ImportError("OpenAI dependencies not installed. Run: pip install openai")
    
    async def generate(self, prompt: str, model: str = None, **kwargs) -> str:
        async with self:
            model = model or self.config.default_model or "gpt-3.5-turbo"
            if not self.validate_model(model):
                raise ValueError(f"Invalid model: {model}")
            
            try:
                logger.debug(f"Generating with OpenAI model: {model}")
                response = await self.client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=kwargs.get('max_tokens', 512),
                    temperature=kwargs.get('temperature', 0.7),
                    **{k: v for k, v in kwargs.items() if k not in ['max_tokens', 'temperature']}
                )
                return response.choices[0].message.content
            except Exception as e:
                logger.error(f"OpenAI generation failed: {e}")
                raise
    
    async def generate_stream(self, prompt: str, model: str = None, **kwargs) -> AsyncGenerator[str, None]:
        async with self:
            model = model or self.config.default_model or "gpt-3.5-turbo"
            if not self.validate_model(model):
                raise ValueError(f"Invalid model: {model}")
            
            try:
                full_response = ""
                async for chunk in self.client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=kwargs.get('max_tokens', 512),
                    temperature=kwargs.get('temperature', 0.7),
                    stream=True
                ):
                    delta = chunk.choices[0].delta.content or ""
                    full_response += delta
                    yield delta
            except Exception as e:
                logger.error(f"OpenAI stream generation failed: {e}")
                raise
    
    def validate_model(self, model: str) -> bool:
        valid_models = {
            "gpt-4", "gpt-4-turbo", "gpt-4o", "gpt-4o-mini",
            "gpt-3.5-turbo", "gpt-3.5-turbo-16k"
        }
        return model in valid_models

class AnthropicProvider(LLMProvider):
    def __init__(self, config: ProviderConfig):
        if not config.api_key:
            raise ValueError("Anthropic provider requires API key")
        super().__init__(config)
        try:
            import anthropic
            self.anthropic = anthropic
            self.client = anthropic.AsyncAnthropic(api_key=config.api_key)
        except ImportError:
            raise ImportError("Anthropic dependencies not installed. Run: pip install anthropic")
    
    async def generate(self, prompt: str, model: str = None, **kwargs) -> str:
        async with self:
            model = model or self.config.default_model or "claude-3-sonnet"
            if not self.validate_model(model):
                raise ValueError(f"Invalid model: {model}")
            
            try:
                logger.debug(f"Generating with Anthropic model: {model}")
                response = await self.client.messages.create(
                    model=model,
                    max_tokens=kwargs.get('max_tokens', 512),
                    temperature=kwargs.get('temperature', 0.7),
                    messages=[{"role": "user", "content": prompt}]
                )
                return response.content[0].text
            except Exception as e:
                logger.error(f"Anthropic generation failed: {e}")
                raise
    
    async def generate_stream(self, prompt: str, model: str = None, **kwargs) -> AsyncGenerator[str, None]:
        async with self:
            model = model or self.config.default_model or "claude-3-sonnet"
            if not self.validate_model(model):
                raise ValueError(f"Invalid model: {model}")
            
            try:
                async with self.client.messages.stream(
                    model=model,
                    max_tokens=kwargs.get('max_tokens', 512),
                    temperature=kwargs.get('temperature', 0.7),
                    messages=[{"role": "user", "content": prompt}]
                ) as stream:
                    async for text in stream.text_stream:
                        yield text
            except Exception as e:
                logger.error(f"Anthropic stream generation failed: {e}")
                raise
    
    def validate_model(self, model: str) -> bool:
        valid_models = {
            "claude-3-opus-20240229", "claude-3-sonnet-20240229",
            "claude-3-haiku-20240307"
        }
        return model in valid_models

class HuggingFaceProvider(LLMProvider):
    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from transformers.generation.utils import GenerationConfig
            self.transformers = transformers
            self.tokenizer = None
            self.model = None
            self._load_model()
        except ImportError:
            raise ImportError("Transformers dependencies not installed. Run: pip install transformers")
    
    def _load_model(self):
        try:
            model_name = self.config.model_name or "microsoft/DialoGPT-medium"
            self.tokenizer = self.transformers.AutoTokenizer.from_pretrained(model_name)
            self.model = self.transformers.AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto" if hasattr(self.transformers, 'AutoModelForCausalLM') else None
            )
            logger.info(f"Loaded HuggingFace model: {model_name}")
        except Exception as e:
            logger.error(f"Failed to load HuggingFace model: {e}")
            raise
    
    async def generate(self, prompt: str, model: str = None, **kwargs) -> str:
        model_name = model or self.config.model_name or "microsoft/DialoGPT-medium"
        if not self.validate_model(model_name):
            raise ValueError(f"Invalid model: {model_name}")
        
        try:
            inputs = self.tokenizer.encode(prompt, return_tensors="pt")
            generation_config = GenerationConfig(
                max_new_tokens=kwargs.get('max_tokens', 512),
                temperature=kwargs.get('temperature', 0.7),
                do_sample=True,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    generation_config=generation_config,
                    return_dict_in_generate=True,
                    output_scores=True
                )
            
            response = self.tokenizer.decode(outputs.sequences[0], skip_special_tokens=True)
            return response[len(prompt):].strip()
        except Exception as e:
            logger.error(f"HuggingFace generation failed: {e}")
            raise
    
    async def generate_stream(self, prompt: str, model: str = None, **kwargs) -> AsyncGenerator[str, None]:
        model_name = model or self.config.model_name or "microsoft/DialoGPT-medium"
        if not self.validate_model(model_name):
            raise ValueError(f"Invalid model: {model_name}")
        
        try:
            inputs = self.tokenizer.encode(prompt, return_tensors="pt")
            generation_config = GenerationConfig(
                max_new_tokens=kwargs.get('max_tokens', 512),
                temperature=kwargs.get('temperature', 0.7),
                do_sample=True,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    generation_config=generation_config,
                    return_dict_in_generate=True,
                    output_scores=True
                )
            
            response = self.tokenizer.decode(outputs.sequences[0], skip_special_tokens=True)
            for word in response[len(prompt):].strip().split():
                yield word + " "
                await asyncio.sleep(0.01)
        except Exception as e:
            logger.error(f"HuggingFace stream generation failed: {e}")
            raise
    
    def validate_model(self, model: str) -> bool:
        return True

class VertexAIProvider(LLMProvider):
    def __init__(self, config: ProviderConfig):
        if not config.api_key:
            raise ValueError("Vertex AI provider requires API key")
        super().__init__(config)
        try:
            from google.cloud import aiplatform
            from google.generativeai import genai
            self.genai = genai
            self.aiplatform = aiplatform
            self.client = None
            self._initialize_client()
        except ImportError:
            raise ImportError("Google Cloud dependencies not installed")
    
    def _initialize_client(self):
        try:
            project_id = self.config.project_id or "your-project-id"
            location = self.config.location or "us-central1"
            endpoint = self.config.endpoint or "v1"
            
            self.aiplatform.init(project=project_id, location=location)
            
            self.client = self.genai.Client(
                project=project_id,
                location=location,
                api_endpoint=f"https://{location}-aiplatform.googleapis.com"
            )
            
            logger.info(f"Initialized Vertex AI client for project {project_id}")
        except Exception as e:
            logger.error(f"Failed to initialize Vertex AI client: {e}")
            raise
    
    async def generate(self, prompt: str, model: str = None, **kwargs) -> str:
        model_name = model or self.config.default_model or "gemini-1.5-pro"
        if not self.validate_model(model_name):
            raise ValueError(f"Invalid model: {model_name}")
        
        try:
            logger.debug(f"Generating with Vertex AI model: {model_name}")
            
            model_instance = self.client.get_model(model_name)
            response = model_instance.predict(prompt)
            
            return response.text
        except Exception as e:
            logger.error(f"Vertex AI generation failed: {e}")
            raise
    
    async def generate_stream(self, prompt: str, model: str = None, **kwargs) -> AsyncGenerator[str, None]:
        model_name = model or self.config.default_model or "gemini-1.5-pro"
        if not self.validate_model(model_name):
            raise ValueError(f"Invalid model: {model_name}")
        
        try:
            model_instance = self.client.get_model(model_name)
            
            streaming_responses = model_instance.predict_streaming(prompt)
            
            for response in streaming_responses:
                yield response.text
        except Exception as e:
            logger.error(f"Vertex AI stream generation failed: {e}")
            raise
    
    def validate_model(self, model: str) -> bool:
        valid_models = {
            "gemini-1.5-pro", "gemini-1.5-flash", "gemini-1.0-pro"
        }
        return model in valid_models

providers = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "huggingface": HuggingFaceProvider,
    "vertex-ai": VertexAIProvider
}

class LLMProviderFactory:
    @staticmethod
    def create_provider(name: str, config: ProviderConfig) -> LLMProvider:
        if name not in providers:
            available = ", ".join(providers.keys())
            raise ValueError(f"Unknown provider: {name}. Available: {available}")
        
        return providers[name](config)
    
    @staticmethod
    def list_providers() -> List[str]:
        return list(providers.keys())
    
    @staticmethod
    def register_provider(name: str, provider_class: type):
        if not issubclass(provider_class, LLMProvider):
            raise ValueError("Provider class must extend LLMProvider")
        
        providers[name] = provider_class
        logger.info(f"Registered new provider: {name}")