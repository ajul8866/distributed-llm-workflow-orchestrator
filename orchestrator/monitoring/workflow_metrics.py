from typing import Dict, List, Any, Optional, Union
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from enum import Enum
import json
import threading
import queue
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict, deque

from orchestrator.core.workflow_status import WorkflowStatus
from orchestrator.monitoring.workflow_visualizer import WorkflowNode
from orchestrator.core.performance_monitor import PerformanceMonitor


class MetricType(Enum):
    DURATION = "duration"
    THROUGHPUT = "throughput"
    COST = "cost"
    ERROR_RATE = "error_rate"
    RESOURCE_UTILIZATION = "resource_utilization"
    PARALLELISM = "parallelism"


@dataclass
class WorkflowMetric:
    metric_type: MetricType
    value: float
    timestamp: datetime
    metadata: Dict[str, Any]
    workflow_id: str
    node_id: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'metric_type': self.metric_type.value,
            'value': self.value,
            'timestamp': self.timestamp.isoformat(),
            'metadata': self.metadata,
            'workflow_id': self.workflow_id,
            'node_id': self.node_id
        }


@dataclass
class WorkflowMetricsCollection:
    workflow_id: str
    start_time: datetime
    end_time: Optional[datetime] = None
    metrics: List[WorkflowMetric] = None
    status: Optional[WorkflowStatus] = None
    
    def __post_init__(self):
        if self.metrics is None:
            self.metrics = []
    
    def add_metric(self, metric: WorkflowMetric):
        self.metrics.append(metric)
    
    def add_metrics(self, metrics: List[WorkflowMetric]):
        self.metrics.extend(metrics)
    
    @property
    def is_ended(self) -> bool:
        return self.end_time is not None
    
    @property
    def duration(self) -> Optional[float]:
        if not self.start_time or not self.end_time:
            return None
        return (self.end_time - self.start_time).total_seconds()
    
    @property
    def total_cost(self) -> float:
        return sum(m.value for m in self.metrics if m.metric_type == MetricType.COST)
    
    @property
    def average_duration(self) -> Optional[float]:
        duration_metrics = [m for m in self.metrics 
                          if m.metric_type == MetricType.DURATION]
        if not duration_metrics:
            return None
        return sum(m.value for m in duration_metrics) / len(duration_metrics)
    
    @property
    def error_rate(self) -> float:
        total_nodes = len(self.metrics) if len(self.metrics) > 0 else 1
        error_metrics = [m for m in self.metrics 
                        if m.metric_type == MetricType.ERROR_RATE and m.value > 0]
        if not error_metrics:
            return 0.0
        return sum(m.value for m in error_metrics) / total_nodes
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        return {
            'workflow_id': self.workflow_id,
            'duration': self.duration,
            'total_cost': self.total_cost,
            'average_duration': self.average_duration,
            'error_rate': self.error_rate,
            'status': self.status.value if self.status else None,
            'start_time': self.start_time.isoformat(),
            'end_time': self.end_time.isoformat() if self.end_time else None,
            'metric_count': len(self.metrics)
        }


class WorkflowMetricsCollector:
    def __init__(self, max_history: int = 1000):
        self._metrics_history: Dict[str, Dict[str, Any]] = {}
        self._node_metrics: Dict[str, Dict[str, Any]] = {}
        self._per_node_collections: Dict[str, WorkflowMetricsCollection] = {}
        self._lock = threading.RLock()
        self.max_history = max_history
        self._performance_monitor = PerformanceMonitor()
        self.executor = ThreadPoolExecutor(max_workers=4)
        
    def start_collection(self, workflow_id: str, start_time: datetime):
        with self._lock:
            collection = WorkflowMetricsCollection(
                workflow_id=workflow_id,
                start_time=start_time
            )
            self._per_node_collections[workflow_id] = collection
            
            history_record = {
                'collection_start': start_time,
                'collection_end': None,
                'workflow_id': workflow_id,
                'metrics': []
            }
            self._metrics_history[workflow_id] = history_record
    
    def record_workflow_start(self, workflow_id: str):
        start_time = datetime.now()
        self.start_collection(workflow_id, start_time)
        
        metric = WorkflowMetric(
            metric_type=MetricType.DURATION,
            value=0.0,
            timestamp=start_time,
            metadata={'event': 'workflow_start'},
            workflow_id=workflow_id
        )
        self._add_metric_for_workflow(workflow_id, metric)
        return start_time
    
    def record_workflow_end(self, workflow_id: str, end_time: Optional[datetime] = None):
        if end_time is None:
            end_time = datetime.now()
        
        with self._lock:
            collection = self._per_node_collections.get(workflow_id)
            if collection:
                collection.end_time = end_time
                
                metric = WorkflowMetric(
                    metric_type=MetricType.DURATION,
                    value=end_time.timestamp(),
                    timestamp=end_time,
                    metadata={'event': 'workflow_end'},
                    workflow_id=workflow_id
                )
                self._add_metric_for_workflow(workflow_id, metric)
    
    def record_node_start(self, workflow_id: str, node_id: str):
        start_time = datetime.now()
        
        metric = WorkflowMetric(
            metric_type=MetricType.DURATION,
            value=0.0,
            timestamp=start_time,
            metadata={'event': 'node_start'},
            workflow_id=workflow_id,
            node_id=node_id
        )
        self._add_metric_for_workflow(workflow_id, metric)
        return start_time
    
    def record_node_end(self, workflow_id: str, node_id: str, end_time: Optional[datetime] = None):
        if end_time is None:
            end_time = datetime.now()
        
        node_duration = (end_time - self.record_node_start(workflow_id, node_id)).total_seconds()
        
        node_cost = 0.0
        try:
            node_cost = self._performance_monitor.get_node_cost(workflow_id, node_id)
        except AttributeError:
            node_cost = 0.0  # Default cost if not available
        
        metrics = [
            WorkflowMetric(
                metric_type=MetricType.DURATION,
                value=node_duration,
                timestamp=end_time,
                metadata={'event': 'node_end'},
                workflow_id=workflow_id,
                node_id=node_id
            ),
            WorkflowMetric(
                metric_type=MetricType.COST,
                value=node_cost,
                timestamp=end_time,
                metadata={'event': 'node_end', 'provider': 'unknown'},
                workflow_id=workflow_id,
                node_id=node_id
            ),
            WorkflowMetric(
                metric_type=MetricType.PARALLELISM,
                value=1.0,
                timestamp=end_time,
                metadata={'event': 'node_end'},
                workflow_id=workflow_id,
                node_id=node_id
            )
        ]
        
        self._add_metrics_for_workflow(workflow_id, metrics)
        self._update_node_collections(workflow_id, node_id, end_time)
    
    def record_node_processed(self, workflow_id: str, node_id: str, throughput: float):
        metric = WorkflowMetric(
            metric_type=MetricType.THROUGHPUT,
            value=throughput,
            timestamp=datetime.now(),
            metadata={'event': 'node_process'},
            workflow_id=workflow_id,
            node_id=node_id
        )
        self._add_metric_for_workflow(workflow_id, metric)
    
    def _update_node_collections(self, workflow_id: str, node_id: str, timestamp: datetime):
        node_collection = self._node_metrics.get(workflow_id, {}).get(node_id, {
            'count': 0,
            'total_duration': 0.0,
            'total_cost': 0.0,
            'timestamps': deque(maxlen=100)
        })
        
        node_collection['timestamps'].append(timestamp)
        
        collection = self._per_node_collections.get(workflow_id)
        if collection and collection.is_ended:
            return
        
        node_collection['count'] += 1
        
        duration_metrics = [m for m in self._get_metrics(workflow_id) 
                          if m.node_id == node_id and m.metric_type == MetricType.DURATION]
        duration_sum = sum(m.value for m in duration_metrics)
        node_collection['total_duration'] = duration_sum
        
        cost_metrics = [m for m in self._get_metrics(workflow_id) 
                       if m.node_id == node_id and m.metric_type == MetricType.COST]
        cost_sum = sum(m.value for m in cost_metrics)
        node_collection['total_cost'] = cost_sum
        
        self._node_metrics.setdefault(workflow_id, {})[node_id] = node_collection
    
    def _add_metric_for_workflow(self, workflow_id: str, metric: WorkflowMetric):
        with self._lock:
            self._add_metrics_for_workflow(workflow_id, [metric])
    
    def _add_metrics_for_workflow(self, workflow_id: str, metrics: List[WorkflowMetric]):
        with self._lock:
            collection = self._per_node_collections.get(workflow_id)
            if collection and not collection.is_ended:
                collection.add_metrics(metrics)
            
            if workflow_id in self._metrics_history:
                self._metrics_history[workflow_id]['metrics'].extend(
                    [m.to_dict() for m in metrics]
                )
                
                if len(self._metrics_history[workflow_id]['metrics']) > self.max_history:
                    self._metrics_history[workflow_id]['metrics'] = self._metrics_history[workflow_id]['metrics'][-self.max_history:]
    
    def _get_metrics(self, workflow_id: str) -> List[WorkflowMetric]:
        importance_metrics = []
        if workflow_id in self._per_node_collections:
            collection = self._per_node_collections[workflow_id]
            importance_metrics = collection.metrics
        
        history_metrics = []
        if workflow_id in self._metrics_history:
            import json
            history_metrics = [WorkflowMetric(**m) for m in self._metrics_history[workflow_id]['metrics']]
        
        return importance_metrics + history_metrics
    
    def get_workflow_metrics(self, workflow_id: str, metric_type: Optional[MetricType] = None) -> List[WorkflowMetric]:
        metrics = self._get_metrics(workflow_id)
        if metric_type:
            metrics = [m for m in metrics if m.metric_type == metric_type]
        return metrics
    
    def get_workflow_summary(self, workflow_id: str) -> Dict[str, Any]:
        collection = self._per_node_collections.get(workflow_id)
        
        collective_metrics = self.get_workflow_metrics(workflow_id)
        
        summary_metrics = []
        
        for metric_type in MetricType:
            type_metrics = [m for m in collective_metrics if m.metric_type == metric_type]
            if type_metrics:
                summary_metrics.append({
                    'metric_type': metric_type.value,
                    'average_value': sum(m.value for m in type_metrics) / len(type_metrics),
                    'max_value': max(m.value for m in type_metrics),
                    'min_value': min(m.value for m in type_metrics),
                    'count': len(type_metrics)
                })
        
        return {
            'workflow_id': workflow_id,
            'status': collection.status.value if collection and collection.status else None,
            'summary_metrics': summary_metrics,
            'total_metrics': len(collective_metrics),
            'max_history_size': self.max_history
        }
    
    def calculate_resource_utilization(self, workflow_id: str, node_id: str) -> Dict[str, float]:
        metrics = self.get_workflow_metrics(workflow_id, MetricType.RESOURCE_UTILIZATION)
        
        utilization_by_resource = defaultdict(lambda: {
            'total': 0.0,
            'times': []
        })
        
        for metric in metrics:
            if metric.node_id == node_id or metric.node_id is None:
                resource_type = metric.metadata.get('resource_type', 'cpu')
                utilization_by_resource[resource_type]['total'] += metric.value
                utilization_by_resource[resource_type]['times'].append(metric.timestamp)
        
        return {
            resource: {
                'total_usage': data['total'],
                'usage_count': len(data['times']),
                'avg_usage': data['total'] / len(data['times']) if data['times'] else 0.0
            }
            for resource, data in utilization_by_resource.items()
        }
    
    def get_performance_insights(self, workflow_id: str) -> Dict[str, Any]:
        workflow_collection = self._per_node_collections.get(workflow_id)
        summary = self.get_workflow_summary(workflow_id)
        
        insights = {
            'workflow_id': workflow_id,
            'recommendations': [],
            'bottlenecks': [],
            'optimization_suggestions': []
        }
        
        if summary['status'] == WorkflowStatus.COMPLETED.value and summary['duration']:
            if summary['duration'] > 300:  # More than 5 minutes
                insights['bottlenecks'].append({
                    'type': 'duration',
                    'severity': 'high',
                    'description': f'Workflow took {summary["duration"]:.2f}s to complete'
                })
            
            avg_duration_metric = next((m for m in summary['summary_metrics'] 
                                      if m['metric_type'] == MetricType.DURATION), None)
            if avg_duration_metric and avg_duration_metric['average_value'] > 30:
                insights['bottlenecks'].append({
                    'type': 'node_duration',
                    'severity': 'medium',
                    'description': 'Some nodes took untypically long to execute'
                })
        
        if summary['error_rate'] > 0.1:
            insights['bottlenecks'].append({
                'type': 'error_rate',
                'severity': 'high',
                'description': f'Error rate of {summary["error_rate"]:.2f} is above acceptable threshold (0.1)'
            })
        
        total_cost = summary.get('summary_metrics', [])
        cost_metrics = [m for m in total_cost if m['metric_type'] == MetricType.COST.value]
        
        if cost_metrics:
            avg_cost = next((m['average_value'] for m in cost_metrics if m['metric_type'] == MetricType.COST.value), 0)
            
            if avg_cost > 100:
                insights['optimization_suggestions'].append({
                    'type': 'cost',
                    'severity': 'medium',
                    'description': f'Workflow cost of ${avg_cost:.2f} is above average'
                })
        
        return insights
    
    def export_metrics(self, workflow_id: str, format: str = 'json') -> Union[str, bytes]:
        import tempfile
        import os
        
        collection = self._per_node_collections.get(workflow_id)
        
        if not collection:
            raise ValueError(f'No metrics found for workflow {workflow_id}')
        
        import json
        
        if format.lower() == 'json':
            data = {
                'collection': collection.to_dict(),
                'summary': collection.get_metrics_summary(),
                'node_metrics': {
                    node_id: {
                        'metrics': [m.to_dict() for m in self.get_workflow_metrics(workflow_id)],
                        'collection_stats': self.calculate_resource_utilization(workflow_id, node_id)
                    }
                    for node_id in self._node_metrics.get(workflow_id, {})
                }
            }
            
            with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
                json.dump(data, f, indent=2)
                temp_path = f.name
            
            # Read the file and clean up
            with open(temp_path, 'r') as f:
                content = f.read()
            os.unlink(temp_path)
            
            return content
        else:
            raise ValueError(f'Unsupported export format: {format}')