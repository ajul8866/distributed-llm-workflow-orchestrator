import logging
import time
import threading
from typing import Dict, List, Optional, Any, Callable
from enum import Enum
import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from .workflow_status import WorkflowStatus, WorkflowExecutionError
from .workflow_metrics import WorkflowMetrics
from ..providers.llm_providers import LLMProvider, ProviderNotAvailableError

logger = logging.getLogger(__name__)

class FailoverReason(Enum):
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    REQUEST_TIMEOUT = "request_timeout"
    RESPONSE_ERROR = "response_error"
    RESOURCE_EXHAUSTION = "resource_exhaustion"
    NETWORK_ERROR = "network_error"
    UNKNOWN_ERROR = "unknown_error"

@dataclass
class FailoverCandidate:
    provider_id: str
    provider_class: type
    priority: int = 0
    last_successful_call: float = 0.0
    consecutive_failures: int = 0
    available: bool = True
    current_load: float = 0.0

class FailoverManager:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.providers: Dict[str, FailoverCandidate] = {}
        self.active_failover_strategies: Dict[str, str] = {}
        self.failover_lock = threading.RLock()
        self._recovery_thread: Optional[threading.Thread] = None
        self._stop_recovery = threading.Event()
        self._recovery_interval = config.get('recovery_interval', 30)
        self._max_consecutive_failures = config.get('max_consecutive_failures', 3)
        self._provider_timeout = config.get('provider_timeout', 30)
        
        self._initialize_providers()
        self._start_recovery_thread()
    
    def _initialize_providers(self):
        provider_configs = self.config.get('provider_configs', {})
        for provider_id, provider_config in provider_configs.items():
            provider_class = provider_config.get('class', 'BaseLLMProvider')
            priority = provider_config.get('priority', 1)
            self.providers[provider_id] = FailoverCandidate(
                provider_id=provider_id,
                provider_class=provider_class,
                priority=priority
            )
    
    def register_provider(self, provider_id: str, provider_class: type, priority: int = 1):
        with self.failover_lock:
            self.providers[provider_id] = FailoverCandidate(
                provider_id=provider_id,
                provider_class=provider_class,
                priority=priority
            )
        logger.info(f"Registered provider {provider_id} with priority {priority}")
    
    def get_available_provider(self, required_capabilities: List[str], current_load: Dict[str, float]) -> Optional[str]:
        with self.failover_lock:
            candidates = []
            current_time = time.time()
            
            for provider_id, candidate in self.providers.items():
                if not candidate.available:
                    continue
                    
                if candidate.consecutive_failures >= self._max_consecutive_failures:
                    continue
                
                if provider_id in current_load and current_load[provider_id] > 0.8:
                    continue
                
                provider_ready = current_time - candidate.last_successful_call < 300
                if not provider_ready:
                    continue
                
                score = candidate.priority
                for capability in required_capabilities:
                    if capability not in candidate.provider_class.capabilities:
                        score -= 10
                
                candidates.append((score, provider_id))
            
            if not candidates:
                return None
            
            candidates.sort(reverse=True)
            return candidates[0][1]
    
    def record_failure(self, provider_id: str, reason: FailoverReason, error_details: Dict[str, Any] = None):
        with self.failover_lock:
            if provider_id in self.providers:
                candidate = self.providers[provider_id]
                candidate.consecutive_failures += 1
                candidate.available = False
                candidate.last_successful_call = 0.0
                
                logger.warning(f"Recording failure for provider {provider_id}: {reason.value}")
                
                if error_details:
                    logger.debug(f"Error details: {error_details}")
                
                self.active_failover_strategies[provider_id] = reason.value
    
    def record_success(self, provider_id: str):
        with self.failover_lock:
            if provider_id in self.providers:
                candidate = self.providers[provider_id]
                candidate.consecutive_failures = 0
                candidate.available = True
                candidate.last_successful_call = time.time()
                
                if provider_id in self.active_failover_strategies:
                    del self.active_failover_strategies[provider_id]
                
                logger.info(f"Provider {provider_id} recovered successfully")
    
    def get_current_failover_strategy(self, provider_id: str) -> str:
        with self.failover_lock:
            return self.active_failover_strategies.get(provider_id, "none")
    
    def get_provider_status(self) -> Dict[str, Any]:
        with self.failover_lock:
            status = {}
            for provider_id, candidate in self.providers.items():
                status[provider_id] = {
                    'available': candidate.available,
                    'priority': candidate.priority,
                    'consecutive_failures': candidate.consecutive_failures,
                    'last_successful_call': candidate.last_successful_call,
                    'current_failover_strategy': self.get_current_failover_strategy(provider_id)
                }
            return status
    
    def get_quorum_status(self) -> Dict[str, Any]:
        with self.failover_lock:
            total_providers = len(self.providers)
            available_providers = sum(1 for p in self.providers.values() if p.available)
            failed_providers = total_providers - available_providers
            
            return {
                'total_providers': total_providers,
                'available_providers': available_providers,
                'failed_providers': failed_providers,
                'quorum_percentage': (available_providers / total_providers * 100) if total_providers > 0 else 0,
                'is_quorum_available': available_providers > total_providers // 2,
                'is_degraded': available_providers <= total_providers * 0.75
            }
    
    def _start_recovery_thread(self):
        self._recovery_thread = threading.Thread(
            target=self._recovery_loop,
            daemon=True,
            name="FailoverRecoveryThread"
        )
        self._recovery_thread.start()
    
    def _recovery_loop(self):
        while not self._stop_recovery.is_set():
            try:
                self._attempt_recovery()
                self._stop_recovery.wait(self._recovery_interval)
            except Exception as e:
                logger.error(f"Error in recovery loop: {e}")
                self._stop_recovery.wait(10)
    
    def _attempt_recovery(self):
        failed_providers_ids = []
        
        for provider_id in self.providers:
            if not self.providers[provider_id].available:
                failed_providers_ids.append(provider_id)
        
        if not failed_providers_ids:
            return
        
        logger.info(f"Attempting recovery for providers: {failed_providers_ids}")
        
        for provider_id in failed_providers_ids:
            try:
                provider = self.providers[provider_id]
                if provider.provider_class.is_available():
                    self.record_success(provider_id)
            except Exception as e:
                logger.debug(f"Recovery check for {provider_id} failed: {e}")
    
    def stop(self):
        self._stop_recovery.set()
        if self._recovery_thread and self._recovery_thread.is_alive():
            self._recovery_thread.join(timeout=5)

class FailoverOrchestrator:
    def __init__(self, config: Dict[str, Any], orchestrator_name: str):
        self.config = config
        self.orchestrator_name = orchestrator_name
        self.failover_manager = FailoverManager(config)
        self.experiment_id: Optional[str] = None
        self.workflow_id: Optional[str] = None
        self._workflow_start_time: Optional[float] = None
        self._metrics_buffer: List[Dict[str, Any]] = []
        self._metrics_lock = threading.Lock()
        self._setup_metrics_collection()
    
    def _setup_metrics_collection(self):
        if self.config.get('enable_metrics_collection', True):
            from ..monitoring.workflow_metrics_collector import WorkflowMetricsCollector
            self.metrics_collector = WorkflowMetricsCollector(
                orchestrator_name=self.orchestrator_name,
                experiment_id=self.experiment_id
            )
        else:
            self.metrics_collector = None
    
    def set_experiment(self, experiment_id: str):
        self.experiment_id = experiment_id
        if self.metrics_collector:
            self.metrics_collector.set_experiment_id(experiment_id)
        logger.info(f"Set experiment ID for {self.orchestrator_name}: {experiment_id}")
    
    def execute_workflow_with_failover(self, workflow_id: str, flow_definition: Dict[str, Any], 
                                     input_data: Dict[str, Any], options: Dict[str, Any] = None) -> Dict[str, Any]:
        try:
            self.workflow_id = workflow_id
            self._workflow_start_time = time.time()
            
            if self.metrics_collector:
                self.metrics_collector.start_metrics_collection(workflow_id)
            
            options = options or {}
            max_retries = options.get('max_retries', 3)
            retry_delay = options.get('retry_delay', 1.0)
            failover_enabled = options.get('failover_enabled', True)
            
            if not failover_enabled:
                from .workflow_executor import WorkflowExecutor
                executor = WorkflowExecutor(self.config)
                result = executor.execute(workflow_id, flow_definition, input_data)
                self._record_workflow_completion('success', result)
                return result
            
            provider_class = options.get('provider_class')
            if not provider_class:
                raise ValueError("No provider class specified for failover-enabled execution")
            
            provider_id = self.failover_manager.get_available_provider(
                required_capabilities=provider_class.required_capabilities,
                current_load={}
            )
            
            if provider_id is None:
                raise Exception("No available providers found")
            
            workflow_executor = self._create_workflow_executor(provider_id, provider_class)
            result = workflow_executor.execute(workflow_id, flow_definition, input_data)
            self._record_workflow_completion('success', result)
            
            return result
            
        except Exception as e:
            logger.error(f"Workflow {workflow_id} failed: {e}")
            self._record_workflow_completion('error', {'error': str(e)})
            raise
    
    def _create_workflow_executor(self, provider_id: str, provider_class: type):
        from .workflow_executor import WorkflowExecutor
        
        executor_config = self.config.copy()
        executor_config['provider_id'] = provider_id
        executor_config['provider_class'] = provider_class
        executor_config['failover_manager'] = self.failover_manager
        
        return WorkflowExecutor(executor_config, self.orchestrator_name)
    
    def _record_workflow_completion(self, status: str, result: Dict[str, Any]):
        if not self.metrics_collector:
            return
        
        with self._metrics_lock:
            end_time = time.time()
            duration = end_time - self._workflow_start_time if self._workflow_start_time else 0
            
            metrics = {
                'experiment_id': self.experiment_id,
                'workflow_id': self.workflow_id,
                'orchestrator_name': self.orchestrator_name,
                'status': status,
                'duration': duration,
                'result': result,
                'timestamp': datetime.now().isoformat(),
                'failover_info': self.failover_manager.get_current_failover_strategy(self._get_provider_id_from_result(result))
            }
            
            self._metrics_buffer.append(metrics)
            
            if len(self._metrics_buffer) >= 10:
                self._flush_metrics()
    
    def _get_provider_id_from_result(self, result: Dict[str, Any]) -> Optional[str]:
        return result.get('provider_id') if 'provider_id' in result else None
    
    def _flush_metrics(self):
        if not self.metrics_collector or not self._metrics_buffer:
            return
        
        try:
            batch = self._metrics_buffer.copy()
            self._metrics_buffer.clear()
            self.metrics_collector.collect_batch(batch)
        except Exception as e:
            logger.error(f"Failed to flush metrics: {e}")
    
    def get_failover_status(self) -> Dict[str, Any]:
        return {
            'orchestrator_name': self.orchestrator_name,
            'experiment_id': self.experiment_id,
            'failover_manager_status': self.failover_manager.get_provider_status(),
            'quorum_status': self.failover_manager.get_quorum_status(),
            'active_failover_strategies': self.failover_manager.active_failover_strategies
        }
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        if not self.metrics_collector:
            return {'error': 'Metrics collection not enabled'}
        
        return self.metrics_collector.get_metrics_summary()
    
    def get_realtime_failover_status(self) -> Dict[str, Any]:
        return {
            'timestamp': datetime.now().isoformat(),
            'failover_info': self.failover_manager.get_current_failover_strategy('any'),
            'quorum_info': self.failover_manager.get_quorum_status(),
            'provider_status': list(self.failover_manager.providers.keys())
        }
    
    def stop(self):
        self.failover_manager.stop()
        if self.metrics_collector:
            self._flush_metrics()
        logger.info(f"Stopped FailoverOrchestrator: {self.orchestrator_name}")
