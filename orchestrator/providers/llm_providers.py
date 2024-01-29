import asyncio
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, AsyncGenerator, Union
from dataclasses import dataclass, field
import logging
import time
from enum import Enum

from orchestrator.core.workflow import WorkflowContext

logger = logging.getLogger(__name__)


class ProviderStatus(Enum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    DEGRADED = "degraded"


@dataclass
class LLMResponse:
    content: str
    provider: str
    response_time: float
    tokens_used: Optional[int] = None
    performance_metrics: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class LLMProvider(ABC):
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.provider_name = self.__class__.__name__
        self.status = ProviderStatus.AVAILABLE
        self.last_error = None
        self.latency_stats = []
        
    @abstractmethod
    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        pass
    
    @abstractmethod
    async def generate_stream(self, prompt: str, **kwargs) -> AsyncGenerator[str, None]:
        pass
    
    @abstractmethod
    async def validate_config(self) -> bool:
        pass
    
    async def get_status(self) -> ProviderStatus:
        try:
            if await self.validate_config():
                return ProviderStatus.AVAILABLE
            else:
                return ProviderStatus.UNAVAILABLE
        except Exception as e:
            logger.error(f"Status check failed for {self.provider_name}: {e}")
            self.last_error = str(e)
            return ProviderStatus.UNAVAILABLE
    
    def record_latency(self, latency: float):
        self.latency_stats.append(latency)
        if len(self.latency_stats) > 100:
            self.latency_stats.pop(0)
    
    @property
    def average_latency(self) -> float:
        if not self.latency_stats:
            return 0.0
        return sum(self.latency_stats) / len(self.latency_stats)


class OpenAIProvider(LLMProvider):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.model = config.get('model', 'gpt-3.5-turbo')
        self.api_key = config.get('api_key', '')
        self.base_url = config.get('base_url', 'https://api.openai.com/v1')
        self.max_tokens = config.get('max_tokens', 2048)
        self.temperature = config.get('temperature', 0.7)
        
    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        start_time = time.time()
        
        try:
            if self.api_key == '':
                raise ValueError("OpenAI API key is required")
                
            import openai
            client = openai.AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url
            )
            
            stream = await client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=kwargs.get('max_tokens', self.max_tokens),
                temperature=self.temperature,
                stream=False,
                **kwargs
            )
            
            response_time = time.time() - start_time
            
            if stream:
                content = ""
                async for chunk in await self.generate_stream(prompt):
                    content += chunk
            else:
                content = stream.choices[0].message.content
                
            response = LLMResponse(
                content=content,
                provider=self.provider_name,
                response_time=response_time,
                tokens_used=getattr(stream.usage, 'total_tokens', None) if hasattr(stream, 'usage') else None,
                metadata={"model": self.model}
            )
            
            self.record_latency(response_time)
            return response
            
        except Exception as e:
            logger.error(f"OpenAI generate error: {e}")
            self.status = ProviderStatus.UNAVAILABLE
            self.last_error = str(e)
            raise
    
    async def generate_stream(self, prompt: str, **kwargs) -> AsyncGenerator[str, None]:
        start_time = time.time()
        
        try:
            if self.api_key == '':
                raise ValueError("OpenAI API key is required")
                
            import openai
            client = openai.AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url
            )
            
            stream = await client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=kwargs.get('max_tokens', self.max_tokens),
                temperature=self.temperature,
                stream=True,
                **kwargs
            )
            
            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
                    
            response_time = time.time() - start_time
            self.record_latency(response_time)
            
        except Exception as e:
            logger.error(f"OpenAI stream error: {e}")
            self.status = ProviderStatus.UNAVAILABLE
            self.last_error = str(e)
            raise
    
    async def validate_config(self) -> bool:
        if not self.api_key:
            logger.warning("OpenAI API key not configured")
            return False
        return True
    
    def get_model_info(self) -> Dict[str, Any]:
        return {
            "provider": self.provider_name,
            "model": self.model,
            "status": self.status.value,
            "average_latency": self.average_latency,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature
        }


class AnthropicProvider(LLMProvider):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.model = config.get('model', 'claude-3-sonnet-20240229')
        self.api_key = config.get('api_key', '')
        self.base_url = config.get('base_url', 'https://api.anthropic.com')
        self.max_tokens = config.get('max_tokens', 4096)
        self.temperature = config.get('temperature', 0.7)
        
    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        start_time = time.time()
        
        try:
            if self.api_key == '':
                raise ValueError("Anthropic API key is required")
                
            async with await self._create_client(**kwargs) as client:
                response = await client.messages.create(
                    model=self.model,
                    max_tokens=kwargs.get('max_tokens', self.max_tokens),
                    temperature=self.temperature,
                    messages=[{"role": "user", "content": prompt}]
                )
                
                response_time = time.time() - start_time
                content = response.content[0].text
                
                llm_response = LLMResponse(
                    content=content,
                    provider=self.provider_name,
                    response_time=response_time,
                    tokens_used=response.usage.input_tokens + response.usage.output_tokens,
                    metadata={"model": self.model}
                )
                
                self.record_latency(response_time)
                return llm_response
                
        except Exception as e:
            logger.error(f"Anthropic generate error: {e}")
            self.status = ProviderStatus.UNAVAILABLE
            self.last_error = str(e)
            raise
    
    async def generate_stream(self, prompt: str, **kwargs) -> AsyncGenerator[str, None]:
        start_time = time.time()
        
        try:
            if self.api_key == '':
                raise ValueError("Anthropic API key is required")
                
            async with await self._create_client(**kwargs) as client:
                async with client.messages.stream(
                    model=self.model,
                    max_tokens=kwargs.get('max_tokens', self.max_tokens),
                    temperature=self.temperature,
                    messages=[{"role": "user", "content": prompt}]
                ) as stream:
                    async for text in stream.text_stream:
                        yield text
                        
            response_time = time.time() - start_time
            self.record_latency(response_time)
            
        except Exception as e:
            logger.error(f"Anthropic stream error: {e}")
            self.status = ProviderStatus.UNAVAILABLE
            self.last_error = str(e)
            raise
    
    async def _create_client(self, **kwargs):
        import anthropic
        return anthropic.AsyncAnthropic(
            api_key=self.api_key,
            base_url=self.base_url
        )
    
    async def validate_config(self) -> bool:
        return bool(self.api_key)
    
    def get_model_info(self) -> Dict[str, Any]:
        return {
            "provider": self.provider_name,
            "model": self.model,
            "status": self.status.value,
            "average_latency": self.average_latency,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature
        }


class HuggingFaceProvider(LLMProvider):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.model_name = config.get('model_name', 'microsoft/DialoGPT-medium')
        self.api_key = config.get('api_key', '')
        self.base_url = config.get('base_url', 'https://api-inference.huggingface.co')
        self.max_new_tokens = config.get('max_new_tokens', 512)
        self.device_map = config.get('device_map', 'auto')
        self.token = config.get('token', '')
        
    async def generate(self, prompt: str, **kwargs) -> LLMResponse:
        start_time = time.time()
        
        try:
            import httpx
            headers = {}
            if self.token:
                headers["Authorization"] = f"Bearer {self.token}"
                
            payload = {
                "inputs": prompt,
                "parameters": {
                    "max_new_tokens": kwargs.get('max_new_tokens', self.max_new_tokens),
                    "temperature": kwargs.get('temperature', 0.7),
                    **{k: v for k, v in kwargs.items() if k not in ['max_new_tokens', 'temperature', 'max_tokens']}
                }
            }
            
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{self.base_url}/models/{self.model_name}",
                    json=payload,
                    headers=headers,
                    timeout=60.0
                )
                
                if response.status_code != 200:
                    raise ValueError(f"HuggingFace API error: {response.status_code} - {response.text}")
                
                result = response.json()
                
                if isinstance(result, list) and len(result) > 0:
                    content = result[0].get('generated_text', result[0].get('text', ''))
                elif isinstance(result, dict) and 'generated_text' in result:
                    content = result['generated_text']
                else:
                    raise ValueError(f"Unexpected response format: {result}")
                
                response_time = time.time() - start_time
                
                llm_response = LLMResponse(
                    content=content,
                    provider=self.provider_name,
                    response_time=response_time,
                    tokens_used=payload['parameters'].get('max_new_tokens'),
                    metadata={"model": self.model_name}
                )
                
                self.record_latency(response_time)
                return llm_response
                
        except Exception as e:
            logger.error(f"HuggingFace generate error: {e}")
            self.status = ProviderStatus.UNAVAILABLE
            self.last_error = str(e)
            raise
    
    async def generate_stream(self, prompt: str, **kwargs) -> AsyncGenerator[str, None]:
        start_time = time.time()
        
        try:
            import httpx
            headers = {}
            if self.token:
                headers["Authorization"] = f"Bearer {self.token}"
                
            payload = {
                "inputs": prompt,
                "parameters": {
                    "max_new_tokens": kwargs.get('max_new_tokens', self.max_new_tokens),
                    "temperature": kwargs.get('temperature', 0.7),
                    **{k: v for k, v in kwargs.items() if k not in ['max_new_tokens', 'temperature', 'max_tokens']}
                }
            }
            
            async with httpx.AsyncClient() as client:
                async with client.stream(
                    'POST',
                    f"{self.base_url}/models/{self.model_name}",
                    json=payload,
                    headers=headers,
                    timeout=60.0
                ) as response:
                    async for chunk in response.aiter_text():
                        yield chunk
                        
            response_time = time.time() - start_time
            self.record_latency(response_time)
            
        except Exception as e:
            logger.error(f"HuggingFace stream error: {e}")
            self.status = ProviderStatus.UNAVAILABLE
            self.last_error = str(e)
            raise
    
    async def validate_config(self) -> bool:
        required_fields = ['model_name']
        for field in required_fields:
            if not getattr(self, field):
                logger.warning(f"HuggingFace {field} not configured")
                return False
        return True
    
    def get_model_info(self) -> Dict[str, Any]:
        return {
            "provider": self.provider_name,
            "model": self.model_name,
            "status": self.status.value,
            "average_latency": self.average_latency,
            "max_tokens": self.max_new_tokens,
            "device_map": self.device_map
        }


class LLMProviderRegistry:
    def __init__(self):
        self.providers: Dict[str, LLMProvider] = {}
        self.default_provider: Optional[str] = None
        
    def register_provider(self, provider: LLMProvider) -> None:
        self.providers[provider.provider_name] = provider
        logger.info(f"Registered LLM provider: {provider.provider_name}")
    
    def get_provider(self, provider_name: str) -> Optional[LLMProvider]:
        return self.providers.get(provider_name)
    
    def list_providers(self) -> List[str]:
        return list(self.providers.keys())
    
    async def get_available_providers(self) -> List[LLMProvider]:
        available = []
        for name, provider in self.providers.items():
            status = await provider.get_status()
            if status == ProviderStatus.AVAILABLE:
                available.append(provider)
        return available
    
    def set_default_provider(self, provider_name: str) -> bool:
        if provider_name in self.providers:
            self.default_provider = provider_name
            return True
        return False
    
    async def generate_from_provider(
        self,
        provider_name: str,
        prompt: str,
        **kwargs
    ) -> LLMResponse:
        provider = self.get_provider(provider_name)
        if not provider:
            raise ValueError(f"Provider {provider_name} not found")
        return await provider.generate(prompt, **kwargs)
    
    async def generate_stream_from_provider(
        self,
        provider_name: str,
        prompt: str,
        **kwargs
    ) -> AsyncGenerator[str, None]:
        provider = self.get_provider(provider_name)
        if not provider:
            raise ValueError(f"Provider {provider_name} not found")
        async for chunk in provider.generate_stream(prompt, **kwargs):
            yield chunk


_provider_registry = None

def get_provider_registry() -> LLMProviderRegistry:
    global _provider_registry
    if _provider_registry is None:
        _provider_registry = LLMProviderRegistry()
        _initialize_default_providers(_provider_registry)
    return _provider_registry

def _initialize_default_providers(registry: LLMProviderRegistry) -> None:
    """Initialize default providers from environment or config"""
    providers_config = {
        'openai': {
            'model': 'gpt-3.5-turbo',
            'max_tokens': 2048,
            'temperature': 0.7
        },
        'anthropic': {
            'model': 'claude-3-sonnet-20240229',
            'max_tokens': 4096,
            'temperature': 0.7
        },
        'huggingface': {
            'model_name': 'microsoft/DialoGPT-medium',
            'max_new_tokens': 512,
            'temperature': 0.7
        }
    }
    
    for provider_name, config in providers_config.items():
        import os
        if provider_name == 'openai' and os.getenv('OPENAI_API_KEY'):
            registry.register_provider(OpenAIProvider(config))
        elif provider_name == 'anthropic' and os.getenv('ANTHROPIC_API_KEY'):
            registry.register_provider(AnthropicProvider(config))
        elif provider_name == 'huggingface' and os.getenv('HUGGINGFACE_API_TOKEN'):
            registry.register_provider(HuggingFaceProvider(config))