from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Union
import logging
from datetime import datetime, timedelta
from dataclasses import dataclass, field
import json
from pathlib import Path

from orchestrator.core.performance_monitor import PerformanceMonitor
from orchestrator.providers.config import LLMProviderConfig

logger = logging.getLogger(__name__)

@dataclass
class LLMResponse:
    """Represents a response from an LLM provider."""
    content: str
    model: str
    usage: Dict[str, int]
    provider: str
    request_id: str
    timestamp: datetime = field(default_factory=datetime.now)
    latency_ms: float = 0.0

@dataclass
class LLMRequest:
    """Represents a request to an LLM provider."""
    model_name: str
    prompt: str
    max_tokens: Optional[int] = 1000
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 1.0
    frequency_penalty: Optional[float] = 0.0
    presence_penalty: Optional[float] = 0.0
    stop_sequences: Optional[List[str]] = None
    stream: bool = False
    custom_params: Dict[str, Any] = field(default_factory=dict)

@dataclass
class LLMMessage:
    """Represents a message in an LLM conversation."""
    role: str  # 'system', 'user', 'assistant'
    content: str
    function_call: Optional[Dict[str, Any]] = None
    name: Optional[str] = None

class LLMProvider(ABC):
    """Abstract base class for LLM providers with failover capabilities."""
    
    def __init__(self, config: LLMProviderConfig, provider_name: str):
        self.config = config
        self.provider_name = provider_name
        self.performance_monitor = PerformanceMonitor()
        self._health_check_interval = config.health_check_interval or 300
        self._last_health_check = datetime.now()
        self.model_capabilities = config.model_capabilities or {}
        
    @abstractmethod
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a response from the LLM."""
        pass
    
    @abstractmethod
    async def generate_stream(self, request: LLMRequest) -> AsyncIterator[LLMResponse]:
        """Generate a streaming response from the LLM."""
        pass
    
    @abstractmethod
    def get_available_models(self) -> List[str]:
        """Get the list of available models for this provider."""
        pass
    
    @abstractmethod
    async def health_check(self) -> bool:
        """Check if the provider is healthy and ready to serve requests."""
        pass
    
    async def validate_config(self) -> bool:
        """Validate the provider configuration."""
        try:
            await self.health_check()
            return True
        except Exception as e:
            logger.error(f"Provider {self.provider_name} validation failed: {e}")
            return False
    
    async def should_failover(self) -> bool:
        """Check if failover is needed based on monitoring."""
        if datetime.now() - self._last_health_check > timedelta(seconds=self._health_check_interval):
            self._last_health_check = datetime.now()
            return not await self.health_check()
        return False
    
    def estimate_cost(self, request: LLMRequest) -> float:
        """Estimate the cost of a request based on model and input/output tokens."""
        model_name = request.model_name
        pricing = self.config.pricing.get(model_name, {})
        
        if not pricing:
            logger.warning(f"No pricing info for model {model_name} on provider {self.provider_name}")
            return 0.0
        
        input_tokens = len(request.prompt.split()) / 1000  # Rough approximation
        output_tokens = request.max_tokens
        
        return (pricing.get('input', 0) * input_tokens + 
                pricing.get('output', 0) * output_tokens) * 1000  # Convert to cents for display
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get provider-specific metrics."""
        return {
            'provider': self.provider_name,
            'model_capabilities': self.model_capabilities,
            'estimated_monthly_cost': self.config.get_estimated_monthly_cost()
        }

class OpenAIProvider(LLMProvider):
    """OpenAI provider implementation with failover support."""
    
    def __init__(self, config: LLMProviderConfig, provider_name: str = "openai"):
        super().__init__(config, provider_name)
        self.client = None
        self._models = config.get('models', ['gpt-3.5-turbo', 'gpt-4'])
        
        try:
            import openai
            self.client = openai.AsyncOpenAI(
                api_key=config.get('api_key'),
                base_url=config.get('base_url')
            )
        except ImportError:
            logger.error("OpenAI library not found. Install with: pip install openai")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize OpenAI client: {e}")
            raise
    
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a response using OpenAI."""
        start_time = datetime.now()
        
        messages = []
        if request.prompt:
            messages.append({"role": "user", "content": request.prompt})
        
        try:
            if request.stream:
                response_list = []
                async for chunk in self._generate_stream(messages):
                    response_list.append(chunk)
                final_chunk = response_list[-1]
                return final_chunk
            else:
                response = await self.client.chat.completions.create(
                    model=request.model_name,
                    messages=messages,
                    max_tokens=request.max_tokens,
                    temperature=request.temperature,
                    top_p=request.top_p,
                    stop=request.stop_sequences
                )
                
                latency = (datetime.now() - start_time).total_seconds() * 1000
                
                return LLMResponse(
                    content=response.choices[0].message.content,
                    model=request.model_name,
                    usage=response.usage.model_dump() if response.usage else {},
                    provider=self.provider_name,
                    request_id=response.id,
                    latency_ms=latency
                )
                
        except Exception as e:
            logger.error(f"OpenAI generation failed: {e}")
            raise
    
    async def generate_stream(self, request: LLMRequest):
        """Generate a streaming response using OpenAI."""
        start_time = datetime.now()
        messages = []
        
        if request.prompt:
            messages.append({"role": "user", "content": request.prompt})
        
        try:
            async with self.client.chat.completions.stream(
                model=request.model_name,
                messages=messages,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                stop=request.stop_sequences
            ) as stream:
                chunk_counter = 0
                async for chunk_data in stream:
                    latency = (datetime.now() - start_time).total_seconds() * 1000
                    
                    # Create a response for each chunk
                    response = LLMResponse(
                        content=chunk_data.choices[0].delta.content or '',
                        model=request.model_name,
                        usage={},
                        provider=self.provider_name,
                        request_id=f"{chunk_data.id}-{chunk_counter}",
                        timestamp=datetime.now(),
                        latency_ms=latency
                    )
                    yield response
                    chunk_counter += 1
                    
        except Exception as e:
            logger.error(f"OpenAI streaming generation failed: {e}")
            raise
    
    async def _generate_stream(self, messages: List[Dict]) -> LLMResponse:
        """Internal streaming generation method (used in generate for simplicity)."""
        response = await self.generate_stream(LLMRequest(
            model_name=messages[0]['content'].split(':')[0] if ':' in messages[0]['content'] else 'gpt-3.5-turbo',
            prompt=messages[0]['content'][len('Model:')+1:] if ':' in messages[0]['content'] else messages[0]['content']
        ))
        async for chunk in response:
            return chunk
        return LLMResponse(content="", model="", usage={}, provider=self.provider_name, request_id="", latency_ms=0)
    
    def get_available_models(self) -> List[str]:
        """Get available models for OpenAI."""
        return self._models
    
    async def health_check(self) -> bool:
        """Check OpenAI API health."""
        try:
            if self.client:
                response = await self.client.chat.completions.create(
                    model=self._models[0],
                    messages=[{"role": "user", "content": "Hello"}],
                    max_tokens=1
                )
                return bool(response)
        except Exception as e:
            logger.warning(f"OpenAI health check failed: {e}")
            return False
        return False
    
    async def estimate_cost(self, request: LLMRequest) -> float:
        """Estimate cost for OpenAI request."""
        model_name = request.model_name
        pricing = self.config.get(model_name, [
            {'input': 0.01, 'output': 0.03},  # gpt-3.5-turbo
            {'input': 0.03, 'output': 0.06},  # gpt-4
        ])
        
        # Find best match for model
        best_model_config = pricing[0]
        for config in pricing:
            if model_name in str(config) or hasattr(config, 'get'):
                best_model_config = config
                break
        
        return super().estimate_cost(request)

class AzureOpenAIProvider(OpenAIProvider):
    """Azure OpenAI provider implementation with Azure AD authentication."""
    
    def __init__(self, config: LLMProviderConfig, provider_name: str = "azure-openai"):
        super().__init__(config, provider_name)
        self.api_version = config.get('api_version', '2023-05-15')
        self.resource_name = config.get('resource_name')
        self.deployment_name = config.get('deployment_name')
        
        try:
            import openai
            base_url = f"https://{self.resource_name}.openai.azure.com/openai/deployments/{self.deployment_name}"
            api_key = config.get('api_key')
            
            self.client = openai.AsyncAzureOpenAI(
                api_key=api_key,
                api_version=self.api_version,
                azure_endpoint=base_url
            )
        except ImportError:
            logger.error("OpenAI library not found. Install with: pip install openai")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize Azure OpenAI client: {e}")
            raise
    
    def get_available_models(self) -> List[str]:
        """Get available models for Azure OpenAI."""
        return self._models
    
    async def health_check(self) -> bool:
        """Check Azure OpenAI API health."""
        try:
            if self.client:
                response = await self.client.chat.completions.create(
                    model=self._models[0],
                    messages=[{"role": "user", "content": "Hello from Azure OpenAI"}],
                    max_tokens=1
                )
                return bool(response)
        except Exception as e:
            logger.warning(f"Azure OpenAI health check failed: {e}")
            return False
        return False
    
    async def estimate_cost(self, request: LLMRequest) -> float:
        """Estimate cost for Azure OpenAI request."""
        # Azure OpenAI pricing is similar to OpenAI with Azure-specific multipliers
        return super().estimate_cost(request)
    
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Override to add Azure-specific headers."""
        start_time = datetime.now()
        
        messages = []
        if request.prompt:
            messages.append({"role": "user", "content": request.prompt})
        
        try:
            headers = {
                "azure-openai-resource": self.resource_name,
                "azure-openai-deployment": self.deployment_name,
                "azure-openai-model": request.model_name
            }
            
            response = await self.client.chat.completions.create(
                model=request.model_name,
                messages=messages,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                stream=request.stream
            )
            
            # Parse response based on whether it's streaming or not
            if request.stream:
                return await self._handle_streaming_response(response, request, start_time)
            else:
                latency = (datetime.now() - start_time).total_seconds() * 1000
                return LLMResponse(
                    content=response.choices[0].message.content,
                    model=request.model_name,
                    usage=response.usage.model_dump() if response.usage else {},
                    provider=self.provider_name,
                    request_id=response.id,
                    timestamp=datetime.now(),
                    latency_ms=latency
                )
                
        except Exception as e:
            logger.error(f"Azure OpenAI generation failed: {e}")
            raise
    
    async def _handle_streaming_response(self, response, request: LLMRequest, start_time: datetime) -> LLMResponse:
        """Handle streaming response with Azure headers."""
        chunk_counter = 0
        full_content = ""
        
        async for chunk_data in response:
            chunk_counter += 1
            full_content += chunk_data.choices[0].delta.content or ""
            latency = (datetime.now() - start_time).total_seconds() * 1000
            
            # Create response object for each chunk
            final_response = LLMResponse(
                content=chunk_data.choices[0].delta.content or '',
                model=request.model_name,
                usage={},
                provider=self.provider_name,
                request_id=f"{chunk_data.id}-{chunk_counter}",
                timestamp=datetime.now(),
                latency_ms=latency
            )
            yield final_response
        
        # Create final summary response
        final_response = await self._create_summary_response(full_content, request, start_time)
        yield final_response
    
    async def _create_summary_response(self, full_content: str, request: LLMRequest, start_time: datetime) -> LLMResponse:
        """Create a summary response object from streaming data."""
        latency = (datetime.now() - start_time).total_seconds() * 1000
        
        return LLMResponse(
            content=full_content,
            model=request.model_name,
            usage={},
            provider=self.provider_name,
            request_id=f"final-{chunk_counter}",
            timestamp=datetime.now(),
            latency_ms=latency
        )