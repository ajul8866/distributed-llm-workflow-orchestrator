import asyncio
import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import time
from threading import Lock

from .workflow import Workflow
from .workflow_status import WorkflowStatus
from ..providers.llm_providers import LLMProvider, ProviderStatus
from .performance_monitor import PerformanceMonitor

logger = logging.getLogger(__name__)

class SchedulingStrategy(Enum):
    ROUND_ROBIN = "round_robin"
    LEAST_LOAD = "least_load"
    FASTEST_RESPONSE = "fastest_response"
    COST_OPTIMIZED = "cost_optimized"

@dataclass
class ProviderCapability:
    provider_name: str
    supported_models: List[str]
    max_concurrent_requests: int
    average_latency: float
    cost_per_request: float
    reliability_score: float
    available: bool = True

class WorkflowScheduler:
    def __init__(self, performance_monitor: PerformanceMonitor):
        self.performance_monitor = performance_monitor
        self.providers: Dict[str, LLMProvider] = {}
        self.scheduling_strategy = SchedulingStrategy.ROUND_ROBIN
        self.provider_capabilities: Dict[str, ProviderCapability] = {}
        self._lock = Lock()
        self._round_robin_index = 0
        
    def register_provider(self, provider: LLMProvider) -> None:
        with self._lock:
            self.providers[provider.provider_name] = provider
            self._update_provider_capability(provider)
            logger.info(f"Registered provider: {provider.provider_name}")
    
    def _update_provider_capability(self, provider: LLMProvider) -> None:
        capability = ProviderCapability(
            provider_name=provider.provider_name,
            supported_models=provider.get_supported_models(),
            max_concurrent_requests=provider.get_maxConcurrentRequests(),
            average_latency=provider.get_averageLatency(),
            cost_per_request=provider.get_cost(),
            reliability_score=provider.get_reliabilityScore()
        )
        self.provider_capabilities[provider.provider_name] = capability
    
    def set_scheduling_strategy(self, strategy: SchedulingStrategy) -> None:
        self.scheduling_strategy = strategy
        logger.info(f"Scheduling strategy changed to: {strategy.value}")
    
    async def schedule_workflow(self, workflow: Workflow, 
                               available_providers: Optional[List[str]] = None) -> str:
        if not available_providers:
            available_providers = self._get_available_providers()
        
        if not available_providers:
            raise RuntimeError("No available providers for scheduling")
        
        start_time = time.time()
        selected_provider = self._select_provider(workflow, available_providers)
        
        execution_id = await self._execute_workflow_on_provider(
            workflow, selected_provider
        )
        
        scheduling_duration = time.time() - start_time
        self.performance_monitor.record_scheduling_duration(scheduling_duration)
        
        logger.info(f"Scheduled workflow {workflow.id} to provider {selected_provider}")
        return execution_id
    
    def _get_available_providers(self) -> List[str]:
        available = []
        for provider_name, capability in self.provider_capabilities.items():
            if capability.available and capability.supported_models:
                available.append(provider_name)
        return available
    
    def _select_provider(self, workflow: Workflow, 
                        available_providers: List[str]) -> str:
        strategy = self.scheduling_strategy
        
        if strategy == SchedulingStrategy.ROUND_ROBIN:
            return self._round_robin_selection(available_providers)
        elif strategy == SchedulingStrategy.LEAST_LOAD:
            return self._least_load_selection(available_providers)
        elif strategy == SchedulingStrategy.FASTEST_RESPONSE:
            return self._fastest_response_selection(available_providers)
        elif strategy == SchedulingStrategy.COST_OPTIMIZED:
            return self._cost_optimized_selection(available_providers)
        else:
            return available_providers[0]
    
    def _round_robin_selection(self, available_providers: List[str]) -> str:
        with self._lock:
            provider = available_providers[self._round_robin_index]
            self._round_robin_index = (self._round_robin_index + 1) % len(available_providers)
            return provider
    
    def _least_load_selection(self, available_providers: List[str]) -> str:
        best_provider = None
        min_current_load = float('inf')
        
        for provider_name in available_providers:
            current_load = self.performance_monitor.get_provider_load(provider_name)
            if current_load < min_current_load:
                min_current_load = current_load
                best_provider = provider_name
        
        return best_provider or available_providers[0]
    
    def _fastest_response_selection(self, available_providers: List[str]) -> str:
        best_provider = None
        min_latency = float('inf')
        
        for provider_name in available_providers:
            avg_latency = self.provider_capabilities[provider_name].average_latency
            if avg_latency < min_latency:
                min_latency = avg_latency
                best_provider = provider_name
        
        return best_provider or available_providers[0]
    
    def _cost_optimized_selection(self, available_providers: List[str]) -> str:
        best_provider = None
        min_cost = float('inf')
        
        for provider_name in available_providers:
            cost = self.provider_capabilities[provider_name].cost_per_request
            if cost < min_cost:
                min_cost = cost
                best_provider = provider_name
        
        return best_provider or available_providers[0]
    
    async def _execute_workflow_on_provider(self, workflow: Workflow, 
                                           provider_name: str) -> str:
        provider = self.providers[provider_name]
        
        current_workflows = self.performance_monitor.get_provider_current_workflows(provider_name)
        if len(current_workflows) >= provider.get_maxConcurrentRequests():
            await self._wait_for_capacity(provider_name)
        
        execution_id = f"exec_{workflow.id}_{int(time.time() * 1000)}"
        
        try:
            await provider.execute_workflow(workflow)
            self.performance_monitor.record_workflow_execution(execution_id, provider_name)
            logger.info(f"Started workflow execution {execution_id} on provider {provider_name}")
        except Exception as e:
            logger.error(f"Failed to execute workflow on provider {provider_name}: {e}")
            self.performance_monitor.record_provider_failure(provider_name)
            raise
        
        return execution_id
    
    async def _wait_for_capacity(self, provider_name: str, timeout: float = 30.0) -> None:
        start_time = time.time()
        while time.time() - start_time < timeout:
            if len(self.performance_monitor.get_provider_current_workflows(provider_name)) < \
               self.providers[provider_name].get_maxConcurrentRequests():
                await asyncio.sleep(0.1)
                return
        
        raise RuntimeError(f"Timeout waiting for capacity on provider {provider_name}")
    
    def get_scheduling_metrics(self) -> Dict[str, Any]:
        return {
            "current_strategy": self.scheduling_strategy.value,
            "available_providers": len(self._get_available_providers()),
            "registered_providers": len(self.providers),
            "provider_capabilities": {
                name: {
                    "max_concurrent": cap.max_concurrent_requests,
                    "avg_latency": cap.average_latency,
                    "cost_per_request": cap.cost_per_request,
                    "reliability_score": cap.reliability_score,
                    "available": cap.available
                }
                for name, cap in self.provider_capabilities.items()
            }
        }