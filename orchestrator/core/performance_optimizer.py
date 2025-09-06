"""Performance optimization utilities for distributed LLM workflows."""

import time
import threading
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
from collections import defaultdict, deque
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging

from .workflow_metrics import WorkflowMetricsCollector
from .workflow_executor import WorkflowExecutor


logger = logging.getLogger(__name__)


@dataclass
class PerformanceMetric:
    """Represents a performance metric for analysis."""
    metric_name: str
    value: float
    timestamp: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def time_since_creation(self) -> float:
        """Get time since this metric was created."""
        return time.time() - self.timestamp


class AdaptiveOptimizer:
    """Adapts optimization strategies based on performance feedback."""
    
    def __init__(self, optimizer_id: str, evaluation_interval: float = 30.0):
        """Initialize adaptive optimizer."""
        self.optimizer_id = optimizer_id
        self.evaluation_interval = evaluation_interval
        self.metrics_buffer: deque = deque(maxlen=1000)
        self.optimizer_state: Dict[str, Any] = {}
        self.thresholds: Dict[str, Any] = {
            'cpu_cpu': 80.0,
            'memory_memory': 85.0,
            'latency_avg': 500.0,
            'throughput_change': 20.0,
            'error_rate': 5.0
        }
        self._lock = threading.Lock()
        self._last_eval = time.time()
        self._running = True
        
        # Start background evaluation
        self._evaluation_thread = threading.Thread(target=self._background_evaluation)
        self._evaluation_thread.daemon = True
        self._evaluation_thread.start()
    
    def record_metric(self, metric: PerformanceMetric) -> None:
        """Record a performance metric for adaptive optimization."""
        with self._lock:
            self.metrics_buffer.append(metric)
            
            # Update optimizer state if new window available
            if len(self.metrics_buffer) == self.metrics_buffer.maxlen:
                self._update_optimizer_state()
    
    def _update_optimizer_state(self) -> None:
        """Update optimizer state based on metrics analysis."""
        recent_metrics = list(self.metrics_buffer)[-500:]  # Last 500 metrics
        
        avg_latency = self._calculate_average_latency(recent_metrics)
        avg_throughput = self._calculate_average_throughput(recent_metrics)
        cpu_usage = self._calculate_cpu_usage(recent_metrics)
        memory_usage = self._calculate_memory_usage(recent_metrics)
        error_rate = self._calculate_error_rate(recent_metrics)
        
        with self._lock:
            self.optimizer_state = {
                'timestamp': time.time(),
                'average_latency': avg_latency,
                'throughput': avg_throughput,
                'cpu_usage': cpu_usage,
                'memory_usage': memory_usage,
                'error_rate': error_rate,
                'optimization_recommendations': self._generate_recommendations(
                    avg_latency, avg_throughput, cpu_usage, memory_usage, error_rate
                )
            }
            
            self._last_eval = time.time()
    
    def _calculate_average_latency(self, metrics: List[PerformanceMetric]) -> float:
        """Calculate average execution latency from metrics."""
        latencies = []
        for metric in metrics:
            if 'execution_time' in metric.metadata:
                latencies.append(metric.metadata['execution_time'])
        
        return statistics.mean(latencies) if latencies else 0.0
    
    def _calculate_average_throughput(self, metrics: List[PerformanceMetric]) -> float:
        """Calculate average throughput from metrics."""
        throughputs = []
        for metric in metrics:
            if 'tokens_per_second' in metric.metadata:
                throughputs.append(metric.metadata['tokens_per_second'])
        
        return statistics.mean(throughputs) if throughputs else 0.0
    
    def _calculate_cpu_usage(self, metrics: List[PerformanceMetric]) -> float:
        """Calculate average CPU usage from metrics."""
        usages = []
        for metric in metrics:
            if 'cpu_usage' in metric.metadata:
                usages.append(metric.metadata['cpu_usage'])
        
        return statistics.mean(usages) if usages else 0.0
    
    def _calculate_memory_usage(self, metrics: List[PerformanceMetric]) -> float:
        """Calculate average memory usage from metrics."""
        usages = []
        for metric in metrics:
            if 'memory_usage' in metric.metadata:
                usages.append(metric.metadata['memory_usage'])
        
        return statistics.mean(usages) if usages else 0.0
    
    def _calculate_error_rate(self, metrics: List[PerformanceMetric]) -> float:
        """Calculate error rate from metrics."""
        error_metrics = [m for m in metrics if 'error' in str(m.metric_name).lower()]
        
        if len(metrics) == 0:
            return 0.0
        
        return (len(error_metrics) / len(metrics)) * 100.0
    
    def _generate_recommendations(self, avg_latency: float, avg_throughput: float, 
                                 cpu_usage: float, memory_usage: float, error_rate: float) -> List[str]:
        """Generate optimization recommendations based on current performance."""
        recommendations = []
        
        # CPU usage threshold
        if cpu_usage > self.thresholds['cpu_cpu']:
            recommendations.append(
                f"High CPU usage: Consider reducing batch size or increasing parallelism"
            )
        
        # Memory usage threshold
        if memory_usage > self.thresholds['memory_memory']:
            recommendations.append(
                f"High memory usage: Consider reducing memory allocation or enabling predication"
            )
        
        # Latency threshold
        if avg_latency > self.thresholds['latency_avg']:
            recommendations.append(
                f"High latency: Consider priority queuing or parallel execution"
            )
        
        # Throughput change
        if len(self.metrics_buffer) >= 100:  # Need sufficient data
            recent_throughput = avg_throughput
            older_throughput = self._calculate_average_throughput(
                list(self.metrics_buffer)[:500]
            )
            
            if older_throughput > 0 and recent_throughput < older_throughput * 0.8:
                recommendations.append(
                    "Declining throughput: Consider troubleshooting network issues"
                )
        
        # Error rate
        if error_rate > self.thresholds['error_rate']:
            recommendations.append(
                f"High error rate: Consider retry logic or error handling improvements"
            )
        
        return recommendations if recommendations else ["No optimization recommendations"]
    
    def _background_evaluation(self):
        """Background thread for periodic evaluation."""
        while self._running:
            try:
                evaluation_time = time.time()
                if evaluation_time - self._last_eval >= self.evaluation_interval:
                    self._update_optimizer_state()
                time.sleep(1)
            except Exception as e:
                logger.error(f"Error in optimizer background evaluation: {e}")
                time.sleep(1)
    
    def get_optimizer_state(self) -> Dict[str, Any]:
        """Get current optimizer state."""
        with self._lock:
            return self.optimizer_state.copy()
    
    def get_recommendations(self) -> List[str]:
        """Get current optimizer recommendations."""
        state = self.get_optimizer_state()
        return state.get('optimization_recommendations', [])
    
    def stop(self):
        """Stop the background evaluation thread."""
        self._running = False
        if hasattr(self, '_evaluation_thread'):
            self._evaluation_thread.join(timeout=5.0)


class PerformanceOptimizer:
    """Main performance optimization orchestrator."""
    
    def __init__(self):
        """Initialize performance optimizer."""
        self.optimizers: Dict[str, AdaptiveOptimizer] = {}
        self.current_optimizer: Optional[AdaptiveOptimizer] = None
        self.active_optimizations = {}
        self.metrics_collector = WorkflowMetricsCollector()
        self.workflows: List[str] = []
        
        # Performance counters
        self.total_tasks_processed = 0
        self.total_time_saved = 0.0
        self.optimization_count = 0
        self._lock = threading.Lock()
    
    def register_workflow(self, workflow_id: str) -> None:
        """Register a workflow for optimization."""
        with self._lock:
            if workflow_id not in self.workflows:
                self.workflows.append(workflow_id)
                self.optimizers[workflow_id] = AdaptiveOptimizer(
                    f"opt_{workflow_id}_{len(self.optimizers)}"
                )
                logger.info(f"Registered workflow {workflow_id} for optimization")
    
    def optimize_workflow(self, workflow_id: str) -> Dict[str, Any]:
        """Optimize workflow based on performance metrics."""
        if workflow_id not in self.optimizers:
            self.register_workflow(workflow_id)
        
        optimizer = self.optimizers[workflow_id]
        
        with self._lock:
            # Collect recent metrics
            metrics = self.metrics_collector.get_metrics(
                workflow_id=workflow_id,
                time_window=60.0,  # Last minute
                metric_types=['execution_time', 'throughput', 'cpu_usage', 'memory_usage']  # Include in PerformanceMetric
            )
        
        logger.info(f"Analyzing {len(metrics)} metrics for workflow {workflow_id}")
        
        # Analyze metrics and generate recommendations
        recommendations = []
        if metrics:
            avg_latency = self._calculate_average_metric([m for m in metrics if 'execution_time' in m.metadata], 'execution_time')
            avg_throughput = self._calculate_average_metric([m for m in metrics if 'throughput' in m.metric_name], 'throughput')
            avg_cpu = self._calculate_average_metric([m for m in metrics if 'cpu' in m.metric_name], 'cpu_usage')
            avg_memory = self._calculate_average_metric([m for m in metrics if 'memory' in m.metric_name], 'memory_usage')
            error_rate = self._calculate_average_metric([m for m in metrics if 'error' in m.metric_name], 'error_rate')
            
            recommendations = optimizer.get_recommendations()
            
            if recommendations:
                self.optimization_count += 1
                return {
                    'workflow_id': workflow_id,
                    'recommendations': recommendations,
                    'metrics_analysis': {
                        'avg_latency': avg_latency,
                        'avg_throughput': avg_throughput,
                        'avg_cpu_usage': avg_cpu,
                        'avg_memory_usage': avg_memory,
                        'error_rate': error_rate
                    }
                }
        
        return {
            'workflow_id': workflow_id,
            'recommendations': ['No significant optimization needed'],
            'metrics_analysis': {}
        }
    
    def apply_optimization(self, workflow_id: str, recommendation: str) -> bool:
        """Apply a specific optimization recommendation."""
        self.total_tasks_processed += 1
        
        optimizer = self.optimizers.get(workflow_id)
        if not optimizer:
            logger.warning(f"No optimizer registered for workflow {workflow_id}")
            return False
        
        # Record performance metric for the optimization
        metric = PerformanceMetric(
            metric_name='Optimization Applied',
            value=1.0,
            timestamp=time.time(),
            metadata={'recommendation': recommendation}
        )
        optimizer.record_metric(metric)
        
        self.total_time_saved += time.time() - time.time() if recommendation == "Apply priority queuing" else 0
        
        logger.info(f"Applied optimization {recommendation} for workflow {workflow_id}")
        return True
    
    def get_performance_report(self, workflow_id: Optional[str] = None) -> Dict[str, Any]:
        """Generate performance optimization report."""
        with self._lock:
            report = {
                'timestamp': time.time(),
                'total_workflows': len(self.workflows),
                'total_tasks_processed': self.total_tasks_processed,
                'optimization_count': self.optimization_count,
                'total_time_saved': self.total_time_saved
            }
            
            if workflow_id:
                report['workflows'] = {
                    workflow_id: self._get_workflow_metrics(workflow_id)
                }
            else:
                report['workflows'] = {}
                for wf_id in self.workflows:
                    report['workflows'][wf_id] = self._get_workflow_metrics(wf_id)
            
            return report
    
    def _calculate_average_metric(self, metrics: List[PerformanceMetric], metric_type: str) -> float:
        """Calculate average of a specific metric type."""
        values = []
        for metric in metrics:
            if metric_type in metric.metadata:
                values.append(metric.metadata[metric_type])
        
        return statistics.mean(values) if values else 0.0
    
    def _get_workflow_metrics(self, workflow_id: str) -> Dict[str, Any]:
        """Get metrics for a specific workflow."""
        return {
            'optimizer_id': self.optimizers.get(workflow_id, AdaptiveOptimizer('unknown')).optimizer_id,
            'active': workflow_id in self.optimizers
        }
    
    def monitor_performance(self) -> None:
        """Continuously monitor and optimize performance."""
        logger.info("Starting performance optimization monitoring")
        
        try:
            while True:
                # Analyze each workflow
                for workflow_id in self.workflows:
                    optimization_data = self.optimize_workflow(workflow_id)
                    
                    if optimization_data['recommendations'] and optimization_data['recommendations'] != ["No significant optimization needed"]:
                        # Apply or suggest optimizations
                        for rec in optimization_data['recommendations']:
                            if self.apply_optimization(workflow_id, rec):
                                logger.info(f"Optimization applied to workflow {workflow_id}: {rec}")
                        
                        self.metrics_collector.record_optimization_workflow(workflow_id, optimization_data)
                
                time.sleep(self.metrics_collector.evaluation_interval if hasattr(self.metrics_collector, 'evaluation_interval') else 30)
                
        except KeyboardInterrupt:
            logger.info("Performance monitoring stopped")
        except Exception as e:
            logger.error(f"Error in performance monitoring: {e}")


# Utility functions for performance monitoring
def monitor_task_execution(func):
    """Decorator to monitor task execution performance."""
    def wrapper(*args, **kwargs):
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            return result
        finally:
            execution_time = time.time() - start_time
            logger.debug(f"Task execution time: {execution_time:.4f}s")
    return wrapper


def optimize_workflow_parallelism(workflow_id: str, 
                                 num_workers: int, 
                                 current_metrics: Dict[str, Any]) -> int:
    """Optimize number of parallel workers for a workflow."""
    cpu_cores = current_metrics.get('cpu_cores', 4)
    memory_available = current_metrics.get('memory_gb', 16)
    
    # Conservative estimate: 2 workers per CPU core
    max_workers = min(num_workers, cpu_cores * 2)
    
    # Adjust based on memory constraints
    memory_per_worker = current_metrics.get('memory_per_task', 1)
    max_memory_workers = int((memory_available * 1024 * 1024 * 1024) / (memory_per_worker * 1024 * 1024))
    
    optimal_workers = min(max_workers, max_memory_workers, max_workers)
    
    logger.info(f"Optimizing {workflow_id} to use {optimal_workers} parallel workers")
    return optimal_workers


def optimize_batch_size(workflow_id: str,
                       tasks_per_batch: int,
                       current_metrics: Dict[str, Any]) -> int:
    """Optimize batch size for processing."""
    processor_capacity = current_metrics.get('processor_capacity', 1000)  # tokens/sec
    
    # Estimate batch size based on processing capability
    batch_size = max(1, int(processor_capacity * 0.1))  # 10% of capacity per batch
    
    # Ensure batch size is reasonable
    max_batch = 1000
    optimal_batch = min(batch_size, min(tasks_per_batch, max_batch))
    
    logger.info(f"Optimizing {workflow_id} batch size to {optimal_batch}")
    return optimal_batch