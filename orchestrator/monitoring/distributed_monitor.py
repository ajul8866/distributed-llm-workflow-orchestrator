"""
Distributed monitoring agent for real-time metrics collection and aggregation
across the orchestrator cluster.
"""

import asyncio
import time
import logging
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from collections import defaultdict
import threading
import queue
import json
from datetime import datetime

try:
    import zmq
    from zmq.asyncio import Context as AsyncContext
    ZMQ_AVAILABLE = True
except ImportError:
    ZMQ_AVAILABLE = False
    raise ImportError("zeromq package required for distributed monitoring. Install with: pip install pyzmq")

from ..core.workflow_metrics import WorkflowMetrics
from ..core.workflow_status import WorkflowStatus
from .workflow_metrics_collector import WorkflowMetricsCollector
from .performance_analyzer import PerformanceAnalyzer

logger = logging.getLogger(__name__)

@dataclass
class MetricPoint:
    """A single metric measurement point."""
    timestamp: float
    workflow_id: str
    task_id: Optional[str]
    metric_type: str  # 'performance', 'cost', 'reliability'
    value: float
    additional_data: Dict[str, Any] = field(default_factory=dict)

@dataclass
class AggregationWindow:
    """Time window for metric aggregation."""
    start_time: float
    end_time: float
    metrics: List[MetricPoint]
    
    def duration(self) -> float:
        return self.end_time - self.start_time

class DistributedMonitor:
    """Monitors the orchestrator cluster and aggregates metrics."""
    
    def __init__(self, node_id: str, collector_port: int = 5556, aggregator_port: int = 5557):
        if not ZMQ_AVAILABLE:
            raise ImportError("zmq package required for distributed monitoring")
        
        self.node_id = node_id
        self.collector_port = collector_port
        self.aggregator_port = aggregator_port
        
        self._collector_running = False
        self._aggregator_running = False
        self._collector_thread: Optional[threading.Thread] = None
        self._aggregator_thread: Optional[threading.Thread] = None
        
        # Metrics storage
        self._raw_metrics: queue.Queue[MetricPoint] = queue.Queue()
        self._aggregated_metrics: Dict[str, List[AggregationWindow]] = defaultdict(list)
        
        # Components
        self._metrics_collector = WorkflowMetricsCollector()
        self._performance_analyzer = PerformanceAnalyzer()
        
        # ZeroMQ context and sockets
        self._zmq_ctx: Optional[AsyncContext] = None
        self._collector_socket: Optional[zmq.Socket] = None
        self._aggregator_socket: Optional[zmq.Socket] = None
        self._publisher_socket: Optional[zmq.Socket] = None
        
        self._setup_zmq()
    
    def _setup_zmq(self):
        """Initialize ZeroMQ sockets for distributed communication."""
        self._zmq_ctx = AsyncContext()
        
        self._collector_socket = self._zmq_ctx.socket(zmq.PUB)
        self._collector_socket.bind(f"tcp://*:5556")
        
        self._aggregator_socket = self._zmq_ctx.socket(zmq.PULL)
        self._aggregator_socket.bind(f"tcp://*:5557")
        
        self._publisher_socket = self._zmq_ctx.socket(zmq.PUB)
        self._publisher_socket.bind(f"tcp://*:5558")
        
        # Subscribe to all metrics
        self._publisher_socket.setsockopt(zmq.SUBSCRIBE, b"")
        
        logger.info(f"DistributedMonitor {self.node_id}: ZeroMQ setup complete")
    
    def start(self):
        """Start the distributed monitoring agent."""
        if self._collector_running:
            logger.warning("Collector already running")
            return
            
        self._collector_running = True
        self._aggregator_running = True
        
        # Start collector thread
        self._collector_thread = threading.Thread(
            target=self._collector_worker,
            daemon=True
        )
        self._collector_thread.start()
        
        # Start aggregator thread
        self._aggregator_thread = threading.Thread(
            target=self._aggregator_worker,
            daemon=True
        )
        self._aggregator_thread.start()
        
        # Start async publisher task
        asyncio.create_task(self._publisher_worker())
        
        logger.info(f"DistributedMonitor {self.node_id}: Started")
    
    def stop(self):
        """Stop the distributed monitoring agent."""
        self._collector_running = False
        self._aggregator_running = False
        
        if self._collector_thread:
            self._collector_thread.join(timeout=2.0)
        
        if self._aggregator_thread:
            self._aggregator_thread.join(timeout=2.0)
        
        if self._zmq_ctx:
            self._zmq_ctx.term()
        
        logger.info(f"DistributedMonitor {self.node_id}: Stopped")
    
    def _collector_worker(self):
        """Worker thread for collecting metrics from local workflows."""
        while self._collector_running:
            try:
                # Collect metrics from all running workflows
                workflows = self._metrics_collector.get_active_workflows()
                
                for workflow_id in workflows:
                    metrics = self._metrics_collector.get_workflow_metrics(workflow_id)
                    
                    for metric_type, metric_data in metrics.items():
                        for metric_point in metric_data:
                            point = MetricPoint(
                                timestamp=metric_point['timestamp'],
                                workflow_id=workflow_id,
                                task_id=metric_point.get('task_id'),
                                metric_type=metric_type,
                                value=metric_point['value'],
                                additional_data=metric_point.get('additional_data', {})
                            )
                            self._raw_metrics.put(point)
                
                # Wait before next collection cycle
                time.sleep(0.5)
                
            except Exception as e:
                logger.error(f"Collector worker error: {e}")
                time.sleep(1.0)
    
    def _aggregator_worker(self):
        """Worker thread for aggregating metrics from all nodes."""
        while self._aggregator_running:
            try:
                # Receive metrics from other nodes
                message = self._aggregator_socket.recv_json(flags=zmq.NOBLOCK)
                node_metrics = json.loads(message)
                
                for workflow_id, metrics in node_metrics.items():
                    for metric_point in metrics:
                        point = MetricPoint(
                            timestamp=metric_point['timestamp'],
                            workflow_id=metric_point['workflow_id'],
                            task_id=metric_point.get('task_id'),
                            metric_type=metric_point['metric_type'],
                            value=metric_point['value'],
                            additional_data=metric_point.get('additional_data', {})
                        )
                        self._raw_metrics.put(point)
                
            except zmq.Again:
                # No incoming messages
                pass
            except Exception as e:
                logger.error(f"Aggregator worker error: {e}")
                time.sleep(1.0)
    
    async def _publisher_worker(self):
        """Async worker for publishing aggregated metrics."""
        while self._collector_running:
            if not self._raw_metrics.empty():
                try:
                    # Aggregate metrics from last 5 seconds
                    window_start = time.time() - 5.0
                    window_end = time.time()
                    
                    # Collect raw metrics in time window
                    window_metrics = []
                    empty_point = None
                    
                    while not self._raw_metrics.empty():
                        point = self._raw_metrics.get()
                        if point.timestamp >= window_start:
                            window_metrics.append(point)
                        else:
                            empty_point = point
                            if window_metrics:
                                break
                    
                    if window_metrics:
                        # Aggregate metrics
                        aggregated = self._aggregate_metrics(window_metrics)
                        
                        # Create aggregation window
                        agg_window = AggregationWindow(
                            start_time=window_start,
                            end_time=window_end,
                            metrics=window_metrics
                        )
                        
                        # Store for current node
                        node_key = f"node_{self.node_id}"
                        self._aggregated_metrics[node_key].append(agg_window)
                        
                        # Publish aggregated metrics
                        message = {
                            'node_id': self.node_id,
                            'metrics': aggregated,
                            'timestamp': datetime.utcnow().isoformat()
                        }
                        
                        self._publisher_socket.send_json(message)
                        
                        logger.debug(f"Published {len(aggregated)} aggregated metrics")
                    
                except Exception as e:
                    logger.error(f"Publisher worker error: {e}")
            
            await asyncio.sleep(0.1)
    
    def _aggregate_metrics(self, metrics: List[MetricPoint]) -> List[Dict[str, Any]]:
        """Aggregate raw metrics into summary statistics."""
        aggregated = []
        
        # Group by workflow and metric type
        groups = defaultdict(lambda: defaultdict(list))
        
        for metric in metrics:
            key = (metric.workflow_id, metric.metric_type)
            groups[key][metric.task_id or 'overall'].append(metric.value)
        
        for (workflow_id, metric_type), task_data in groups.items():
            result = {
                'workflow_id': workflow_id,
                'metric_type': metric_type,
                'count': len(task_data),
                'min': min(task_data),
                'max': max(task_data),
                'avg': sum(task_data) / len(task_data),
                'p50': self._percentile(task_data, 0.5),
                'p90': self._percentile(task_data, 0.9),
                'p95': self._percentile(task_data, 0.95),
                'p99': self._percentile(task_data, 0.99),
                'sum': sum(task_data)
            }
            
            # Add task-specific breakdown if needed
            task_breakdown = {}
            for task_id, values in task_data.items():
                if task_id != 'overall':
                    task_breakdown[task_id] = {
                        'min': min(values),
                        'max': max(values),
                        'avg': sum(values) / len(values)
                    }
            
            if task_breakdown:
                result['task_breakdown'] = task_breakdown
            
            aggregated.append(result)
        
        return aggregated
    
    def _percentile(self, values: List[float], percentile: float) -> float:
        """Calculate percentile from sorted values."""
        sorted_values = sorted(values)
        index = int(len(sorted_values) * percentile)
        return sorted_values[min(index, len(sorted_values) - 1)]
    
    def get_cluster_metrics(self, node_ids: Optional[List[str]] = None) -> Dict[str, List[Dict]]:
        """Get aggregated metrics from the cluster."""
        # This method would be called by the main orchestrator
        # to get cluster-wide metric summaries
        pass
    
    def analyze_performance(self, workflow_id: str) -> Dict[str, Any]:
        """Perform performance analysis for a specific workflow."""
        return self._performance_analyzer.analyze_workflow(workflow_id)
    
    def get_optimal_distribution(self, workflow_id: str) -> Dict[str, Any]:
        """Get optimal task distribution across cluster for a workflow."""
        # This would use cluster metrics to suggest optimal
        # task distribution for load balancing
        pass
    
    def health_check(self) -> Dict[str, Any]:
        """Perform health check of the distributed monitor."""
        return {
            'node_id': self.node_id,
            'collector_running': self._collector_running,
            'aggregator_running': self._aggregator_running,
            'memory_usage': self._get_memory_usage(),
            'queue_size': self._raw_metrics.qsize(),
            'uptime': time.time() - getattr(self, '_start_time', time.time())
        }
    
    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB."""
        import psutil
        return psutil.Process().memory_info().rss / 1024 / 1024