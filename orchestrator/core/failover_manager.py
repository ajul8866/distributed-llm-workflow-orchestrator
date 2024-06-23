import asyncio
import logging
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from enum import Enum
import time

from .workflow import Workflow
from .workflow_status import WorkflowStatus
from .workflow_scheduler import WorkflowScheduler
from ..providers.llm_providers import LLMProvider, ProviderStatus
from .performance_monitor import PerformanceMonitor

logger = logging.getLogger(__name__)

class FailoverLevel(Enum):
    NONE = "none"
    SILENT_RETRY = "silent_retry"
    EXPLICIT_SWITCH = "explicit_switch"
    FULL_RECOVERY = "full_recovery"

@dataclass
class FailoverRule:
    provider_name: str
    trigger_condition: str
    action: str
    retry_count: int = 3
    retry_delay: float = 1.0
    escalation_provider: Optional[str] = None

@dataclass
class FailoverState:
    provider_name: str
    failure_count: int = 0
    last_failure_time: float = field(default_factory=time.time)
    is_available: bool = True
    switching_in_progress: bool = False

class FailoverManager:
    def __init__(self, scheduler: WorkflowScheduler, 
                 performance_monitor: PerformanceMonitor,
                 failover_level: FailoverLevel = FailoverLevel.EXPLICIT_SWITCH):
        self.scheduler = scheduler
        self.performance_monitor = performance_monitor
        self.failover_level = failover_level
        self.failover_rules: Dict[str, FailoverRule] = {}
        self.failover_states: Dict[str, FailoverState] = {}
        self.active_failovers: Dict[str, str] = {}  # workflow_id -> provider_name
        self._lock = asyncio.Lock()
        
    def add_failover_rule(self, rule: FailoverRule) -> None:
        self.failover_rules[rule.provider_name] = rule
        self.failover_states[rule.provider_name] = FailoverState(provider_name=rule.provider_name)
        logger.info(f"Added failover rule for provider: {rule.provider_name}")
    
    def remove_failover_rule(self, provider_name: str) -> None:
        if provider_name in self.failover_rules:
            del self.failover_rules[provider_name]
        if provider_name in self.failover_states:
            del self.failover_states[provider_name]
        logger.info(f"Removed failover rule for provider: {provider_name}")
    
    async def monitor_provider_health(self, provider_name: str) -> None:
        while True:
            try:
                await self._check_provider_health(provider_name)
                await asyncio.sleep(30)  # Check every 30 seconds
            except Exception as e:
                logger.error(f"Error monitoring provider {provider_name}: {e}")
                await asyncio.sleep(60)  # Back off on error
    
    async def _check_provider_health(self, provider_name: str) -> None:
        try:
            provider = self.scheduler.providers[provider_name]
            
            if provider.get_status() != ProviderStatus.AVAILABLE:
                await self._handle_provider_unavailable(provider_name)
            else:
                await self._handle_provider_available(provider_name)
                
        except Exception as e:
            logger.warning(f"Failed to check health of provider {provider_name}: {e}")
            await self._handle_provider_unavailable(provider_name)
    
    async def _handle_provider_unavailable(self, provider_name: str) -> None:
        state = self.failover_states[provider_name]
        state.failure_count += 1
        state.last_failure_time = time.time()
        state.is_available = False
        
        if self.failover_level == FailoverLevel.SILENT_RETRY:
            await self._perform_silent_retry(provider_name)
        elif self.failover_level == FailoverLevel.EXPLICIT_SWITCH:
            await self._perform_explicit_switch(provider_name)
        elif self.failover_level == FailoverLevel.FULL_RECOVERY:
            await self._perform_full_recovery(provider_name)
        
        logger.warning(f"Provider {provider_name} marked as unavailable (failures: {state.failure_count})")
    
    async def _handle_provider_available(self, provider_name: str) -> None:
        if provider_name in self.failover_states:
            state = self.failover_states[provider_name]
            state.is_available = True
            state.failure_count = 0
            
            if provider_name in self.active_failovers:
                workflow_id = self.active_failovers[provider_name]
                await self._restore_workflow(workflow_id, provider_name)
    
    async def _perform_silent_retry(self, provider_name: str) -> None:
        state = self.failover_states[provider_name]
        
        if state.failure_count <= self.failover_rules[provider_name].retry_count:
            delay = state.failure_count * self.failover_rules[provider_name].retry_delay
            await asyncio.sleep(delay)
            
            try:
                await self._check_provider_health(provider_name)
            except Exception:
                pass
    
    async def _perform_explicit_switch(self, provider_name: str) -> None:
        state = self.failover_states[provider_name]
        
        if state.failure_count <= self.failover_rules[provider_name].retry_count and not state.switching_in_progress:
            state.switching_in_progress = True
            
            source_provider = provider_name
            target_provider = self.failover_rules[provider_name].escalation_provider
            
            if target_provider and target_provider != source_provider:
                logger.info(f"Switching workflows from {source_provider} to {target_provider}")
                
                workflows_to_move = []
                for workflow_id, assigned_provider in self.active_failovers.items():
                    if assigned_provider == source_provider:
                        workflows_to_move.append(workflow_id)
                
                for workflow_id in workflows_to_move:
                    await self._switch_workflow(workflow_id, target_provider)
            
            state.is_available = False
            state.switching_in_progress = False
    
    async def _perform_full_recovery(self, provider_name: str) -> None:
        state = self.failover_states[provider_name]
        
        delay = self.failover_rules[provider_name].retry_delay * state.failure_count
        await asyncio.sleep(delay)
        
        await self._check_provider_health(provider_name)
        
        if self.scheduler.providers[provider_name].get_status() == ProviderStatus.AVAILABLE:
            logger.info(f"Provider {provider_name} recovered from failure")
            state.is_available = True
            state.failure_count = 0
    
    async def _switch_workflow(self, workflow_id: str, target_provider: str) -> None:
        workflow = self.performance_monitor.get_workflow(workflow_id)
        if not workflow:
            return
        
        try:
            old_provider = self.active_failovers.get(workflow_id)
            if old_provider:
                self.active_failovers.pop(workflow_id)
                
                await self.scheduler._execute_workflow_on_provider(workflow, target_provider)
                logger.info(f"Switched workflow {workflow_id} from {old_provider} to {target_provider}")
            
        except Exception as e:
            logger.error(f"Failed to switch workflow {workflow_id} to {target_provider}: {e}")
    
    async def _restore_workflow(self, workflow_id: str, original_provider: str) -> None:
        workflow = self.performance_monitor.get_workflow(workflow_id)
        if not workflow:
            return
        
        try:
            await self.scheduler._execute_workflow_on_provider(workflow, original_provider)
            logger.info(f"Restored workflow {workflow_id} to original provider {original_provider}")
        except Exception as e:
            logger.error(f"Failed to restore workflow {workflow_id} to {original_provider}: {e}")
        
        self.active_failovers.pop(workflow_id, None)
    
    def get_failover_status(self) -> Dict[str, Any]:
        return {
            "failover_level": self.failover_level.value,
            "active_failovers": len(self.active_failovers),
            "provider_states": {
                name: {
                    "failure_count": state.failure_count,
                    "is_available": state.is_available,
                    "switching_in_progress": state.switching_in_progress,
                    "last_failure_time": state.last_failure_time
                }
                for name, state in self.failover_states.items()
            }
        }
    
    async def run_emergency_failover(self, affected_provider: str, 
                                   emergency_provider: str) -> None:
        with await self._lock:
            workflows_to_failover = []
            for workflow_id, provider in self.active_failovers.items():
                if provider == affected_provider:
                    workflows_to_failover.append(workflow_id)
            
            for workflow_id in workflows_to_failover:
                await self._switch_workflow(workflow_id, emergency_provider)
            
            logger.critical(f"Emergency failover executed: {len(workflows_to_failover)} workflows moved from {affected_provider} to {emergency_provider}")