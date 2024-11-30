from typing import Optional, Dict, Any, List, Union
from datetime import datetime, timedelta
import logging
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)

class ComponentType(Enum):
    WORKFLOW = "workflow"
    LLM_PROVIDER = "llm_provider"
    QUEUE_MANAGER = "queue_manager"
    RESOURCE_MANAGER = "resource_manager"
    PERFORMANCE_ANALYZER = "performance_analyzer"
    WORKFLOW_SCHEDULER = "workflow_scheduler"
    FAILOVER_MANAGER = "failover_manager"
    DISTRIBUTED_ORCHESTRATOR = "distributed_orchestrator"

@dataclass
class MetricValue:
    value: float
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'value': self.value,
            'timestamp': self.timestamp.isoformat(),
            'metadata': self.metadata
        }

class MetricType(Enum):
    NUMBER = "number" 
    RATE = "rate"
    DISTRIBUTION = "distribution"
    COUNTER = "counter"
    BOOLEAN = "boolean"

@dataclass 
class MetricConfig:
    name: str
    metric_type: MetricType
    component_type: ComponentType
    description: str
    unit: str = ""
    tags: Dict[str, str] = field(default_factory=dict)
    aggregation_window: timedelta = timedelta(minutes=1)

class WorkflowMetricValue(MetricValue):
    def __init__(self, 
                 value: float, 
                 metric_config: MetricConfig,
                 workflow_id: Optional[str] = None, 
                 step_name: Optional[str] = None,
                 component_instance: Optional[str] = None):
        super().__init__(value, metadata={
            'metric_config': metric_config.to_dict(),
            'workflow_id': workflow_id,
            'step_name': step_name,
            'component_instance': component_instance
        })

class MetricStore:
    def __init__(self, retention_days: int = 30):
        self.retention_days = retention_days
        self.metrics: Dict[str, List[MetricValue]] = {}
        self._cleanup_cycle = 0
        
    def record(self, metric_name: str, value: float, 
               metadata: Optional[Dict[str, Any]] = None):
        if metric_name not in self.metrics:
            self.metrics[metric_name] = []
        
        metric_value = MetricValue(value=value, timestamp=datetime.now(), metadata=metadata or {})
        self.metrics[metric_name].append(metric_value)
        
        self._cleanup_cycle += 1
        if self._cleanup_cycle >= 10:
            self._cleanup_old_data()
            self._cleanup_cycle = 0
    
    def get_metrics(self, metric_name: str, since: Optional[datetime] = None) -> List[MetricValue]:
        if metric_name not in self.metrics:
            return []
        
        if since is None:
            since = datetime.now() - timedelta(days=self.retention_days)
        
        metrics = self.metrics[metric_name]
        filtered = [m for m in metrics if m.timestamp >= since]
        return filtered
    
    def get_aggregated_metrics(self, metric_name: str, window_seconds: int = 60) -> List[Dict[str, Any]]:
        metrics = self.get_metrics(metric_name)
        if not metrics:
            return []
        
        window_size = window_seconds
        buckets = {}
        
        for metric in metrics:
            bucket_index = int((metric.timestamp - metrics[0].timestamp).total_seconds() / window_size)
            if bucket_index not in buckets:
                buckets[bucket_index] = []
            buckets[bucket_index].append(metric.value)
        
        aggregated = []
        for bucket_index, values in buckets.items():
            start_time = metrics[0].timestamp + timedelta(seconds=bucket_index * window_size)
            aggregated.append({
                'timestamp': start_time.isoformat(),
                'window_seconds': window_size,
                'count': len(values),
                'min': min(values),
                'max': max(values),
                'avg': sum(values) / len(values) if values else 0,
                'p50': self._percentile(values, 0.5),
                'p90': self._percentile(values, 0.9),
                'p95': self._percentile(values, 0.95),
                'p99': self._percentile(values, 0.99)
            })
        
        return aggregated
    
    def _percentile(self, values: List[float], percentile: float) -> float:
        sorted_values = sorted(values)
        index = int(len(sorted_values) * percentile)
        return sorted_values[index] if index < len(sorted_values) else sorted_values[-1]
    
    def _cleanup_old_data(self):
        cutoff_time = datetime.now() - timedelta(days=self.retention_days)
        deleted_count = 0
        
        for metric_name, values in self.metrics.items():
            original_length = len(values)
            self.metrics[metric_name] = [v for v in values if v.timestamp >= cutoff_time]
            deleted_count += original_length - len(self.metrics[metric_name])
        
        if deleted_count > 0:
            logger.debug(f"Cleaned up {deleted_count} old metric entries")
    
    def clear_all(self):
        self.metrics.clear()
        logger.info("Cleared all metrics")

class WorkflowMetrics:
    def __init__(self, workflow_id: str, metric_store: MetricStore):
        self.workflow_id = workflow_id
        self.metric_store = metric_store
        self._base_metadata = {'workflow_id': workflow_id}
        
    def record_llm_request(self, 
                          provider_name: str,
                          llm_model: str,
                          duration_ms: float,
                          tokens_used: int,
                          success: bool,
                          error_type: Optional[str] = None):
        
        metadata = {
            'provider_name': provider_name,
            'llm_model': llm_model,
            'tokens_used': tokens_used,
            'success': success,
            **self._base_metadata
        }
        
        if error_type:
            metadata['error_type'] = error_type
        
        self.metric_store.record('llm.request.duration_ms', duration_ms, metadata)
        self.metric_store.record('llm.request.tokens_used', tokens_used, metadata)
        self.metric_store.record('llm.request.success', 1.0 if success else 0.0, metadata)
        
        if not success and error_type:
            self.metric_store.record(f'llm.request.error.{error_type}', 1.0, {**metadata, 'error_type': error_type})
    
    def record_workflow_execution(self,
                                workflow_id: str,
                                step_name: str, 
                                step_duration_ms: float,
                                status: str,
                                retry_count: int = 0,
                                parallelism_level: int = 1):
        
        metadata = {
            'step_name': step_name,
            'status': status,
            'retry_count': retry_count,
            'parallelism_level': parallelism_level,
            'workflow_id': workflow_id,
            **self._base_metadata
        }
        
        self.metric_store.record('workflow.step.duration_ms', step_duration_ms, metadata)
        self.metric_store.record('workflow.step.status', 1.0 if status in ['success', 'completed'] else 0.0, metadata)
    
    def record_queue_operation(self,
                             queue_name: str,
                             operation: str,
                             queue_size: int,
                             duration_ms: float):
        
        metadata = {
            'queue_name': queue_name,
            'operation': operation,
            'queue_size': queue_size,
            **self._base_metadata
        }
        
        self.metric_store.record('queue.operation.duration_ms', duration_ms, metadata)
        self.metric_store.record('queue.size', queue_size, metadata)
    
    def record_resource_allocation(self,
                                 resource_type: str,
                                 allocated: int,
                                 utilization_pct: float):
        
        metadata = {
            'resource_type': resource_type,
            'allocated_instances': allocated,
            'utilization_pct': utilization_pct,
            **self._base_metadata
        }
        
        self.metric_store.record('resource.allocation.count', allocated, metadata)
        self.metric_store.record('resource.utilization_pct', utilization_pct, metadata)
    
    def record_cost(self, cost_type: str, amount: float, currency: str = "USD"):
        metadata = {
            'cost_type': cost_type,
            'currency': currency,
            **self._base_metadata
        }
        
        self.metric_store.record('cost.amount', amount, metadata)
    
    def record_failover_event(self, 
                            failover_type: str,
                            reason: str,
                            duration_ms: float,
                            affected_components: List[str]):
        
        metadata = {
            'failover_type': failover_type,
            'reason': reason,
            'duration_ms': duration_ms,
            'affected_components': ','.join(affected_components),
            **self._base_metadata
        }
        
        self.metric_store.record('failover.event.duration_ms', duration_ms, metadata)
        self.metric_store.record(f'failover.event.{failover_type}', 1.0, metadata)
    
    def record_cache_performance(self,
                               cache_type: str,
                               hit_rate: float,
                               miss_rate: float,
                               total_requests: int,
                               memory_kb: int):
        
        metadata = {
            'cache_type': cache_type,
            'total_requests': total_requests,
            'memory_kb': memory_kb,
            **self._base_metadata
        }
        
        self.metric_store.record('cache.performance.hit_rate', hit_rate, metadata)
        self.metric_store.record('cache.performance.miss_rate', miss_rate, metadata)
        self.metric_store.record('cache.performance.total_requests', total_requests, metadata)
    
    def get_summary_metrics(self) -> Dict[str, Any]:
        metrics = {}
        
        time_window = datetime.now() - timedelta(hours=1)
        recent_metrics = self.metric_store.get_metrics('', since=time_window)
        
        if not recent_metrics:
            return {
                'workflow_id': self.workflow_id,
                'time_window': '1h',
                'no_data': True
            }
        
        all_metric_names = set(m.metric_config.name for m in recent_metrics)
        
        result = {
            'workflow_id': self.workflow_id,
            'time_window': '1h',
            'metrics': {}
        }
        
        for metric_name in all_metric_names:
            values = [m.value for m in recent_metrics if m.metric_config.name == metric_name]
            if values:
                result['metrics'][metric_name] = {
                    'count': len(values),
                    'min': min(values),
                    'max': max(values),
                    'avg': sum(values) / len(values),
                    'p95': self._percentile(values, 0.95),
                    'p99': self._percentile(values, 0.99)
                }
        
        return result
    
    def _percentile(self, values: List[float], percentile: float) -> float:
        sorted_values = sorted(values)
        index = int(len(sorted_values) * percentile)
        return sorted_values[index] if index < len(sorted_values) else sorted_values[-1]

class SystemMetricsCollector:
    def __init__(self, metric_store: MetricStore):
        self.metric_store = metric_store
        self._base_metadata = {'component_type': 'system'}
        
    def record_cpu_usage(self, cpu_percent: float):
        metadata = {
            'cpu_percent': cpu_percent,
            **self._base_metadata
        }
        self.metric_store.record('system.cpu.usage_pct', cpu_percent, metadata)
    
    def record_memory_usage(self, memory_mb: float, memory_percent: float):
        metadata = {
            'memory_mb': memory_mb,
            'memory_percent': memory_percent,
            **self._base_metadata
        }
        self.metric_store.record('system.memory.usage_mb', memory_mb, metadata)
        self.metric_store.record('system.memory.usage_pct', memory_percent, metadata)
    
    def record_disk_usage(self, disk_bytes_used: int, disk_bytes_total: int):
        metadata = {
            'disk_bytes_used': disk_bytes_used,
            'disk_bytes_total': disk_bytes_total,
            **self._base_metadata
        }
        self.metric_store.record('system.disk.usage_bytes', disk_bytes_used, metadata)
        self.metric_store.record('system.disk.usage_pct', (disk_bytes_used / disk_bytes_total) * 100, metadata)
    
    def record_network_stats(self, bytes_sent: int, bytes_recv: int, packets_sent: int, packets_recv: int):
        metadata = {
            'bytes_sent': bytes_sent,
            'bytes_recv': bytes_recv,
            'packets_sent': packets_sent,
            'packets_recv': packets_recv,
            **self._base_metadata
        }
        self.metric_store.record('system.network.bytes_sent', bytes_sent, metadata)
        self.metric_store.record('system.network.bytes_recv', bytes_recv, metadata)
        self.metric_store.record('system.network.packets_sent', packets_sent, metadata)
        self.metric_store.record('system.network.packets_recv', packets_recv, metadata)

class MetricsRegistry:
    def __init__(self):
        self.registry: Dict[str, MetricConfig] = {}
        self._initialized = False
        
    def register(self, config: MetricConfig) -> None:
        self.registry[config.name] = config
        logger.info(f"Registered metric: {config.name}")
    
    def get_config(self, name: str) -> Optional[MetricConfig]:
        return self.registry.get(name)
    
    def list_metrics(self, component_type: Optional[ComponentType] = None) -> List[MetricConfig]:
        metrics = list(self.registry.values())
        if component_type:
            metrics = [m for m in metrics if m.component_type == component_type]
        return metrics
    
    def initialize_builtin_metrics(self) -> None:
        if self._initialized:
            return
        
        builtin_configs = [
            MetricConfig(
                name='llm.request.duration_ms',
                metric_type=MetricType.NUMBER,
                component_type=ComponentType.LLM_PROVIDER,
                description='Duration of LLM requests in milliseconds',
                unit='ms'
            ),
            MetricConfig(
                name='llm.request.tokens_used',
                metric_type=MetricType.NUMBER,
                component_type=ComponentType.LLM_PROVIDER,
                description='Number of tokens used in LLM requests',
                unit='tokens'
            ),
            MetricConfig(
                name='llm.request.success',
                metric_type=MetricType.BOOLEAN,
                component_type=ComponentType.LLM_PROVIDER,
                description='Whether LLM request was successful',
                unit='boolean'
            ),
            MetricConfig(
                name='workflow.step.duration_ms',
                metric_type=MetricType.NUMBER,
                component_type=ComponentType.WORKFLOW,
                description='Duration of workflow steps in milliseconds',
                unit='ms'
            ),
            MetricConfig(
                name='workflow.step.status',
                metric_type=MetricType.BOOLEAN,
                component_type=ComponentType.WORKFLOW,
                description='Workflow step status (1=success, 0=failure)',
                unit='boolean'
            ),
            MetricConfig(
                name='queue.operation.duration_ms',
                metric_type=MetricType.NUMBER,
                component_type=ComponentType.QUEUE_MANAGER,
                description='Duration of queue operations in milliseconds',
                unit='ms'
            ),
            MetricConfig(
                name='queue.size',
                metric_type=MetricType.COUNTER,
                component_type=ComponentType.QUEUE_MANAGER,
                description='Current queue size',
                unit='count'
            ),
            MetricConfig(
                name='system.cpu.usage_pct',
                metric_type=MetricType.NUMBER,
                component_type=ComponentType.PERFORMANCE_ANALYZER,
                description='CPU usage percentage',
                unit='%'
            ),
            MetricConfig(
                name='system.memory.usage_pct',
                metric_type=MetricType.NUMBER,
                component_type=ComponentType.PERFORMANCE_ANALYZER,
                description='Memory usage percentage',
                unit='%'
            )
        ]
        
        for config in builtin_configs:
            self.register(config)
        
        self._initialized = True
        logger.info("Initialized built-in metrics")