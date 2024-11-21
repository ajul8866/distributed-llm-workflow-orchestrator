from typing import Dict, Any, Optional
import time
from functools import wraps
import threading
from collections import defaultdict
import logging

from orchestrator.core.workflow_cache import WorkflowCache
from orchestrator.core.result_cache import ResultCache
from orchestrator.core.workflow_metrics import WorkflowMetricsCollector

logger = logging.getLogger(__name__)

class CachePerformanceMonitor:
    """Monitors performance metrics for workflow and result caches."""
    
    def __init__(self, metrics_collector: Optional[WorkflowMetricsCollector] = None):
        self.metrics_collector = metrics_collector or WorkflowMetricsCollector()
        self.cache_stats = defaultdict(lambda: {
            'hits': 0,
            'misses': 0,
            'evictions': 0,
            'size': 0,
            'access_times': []
        })
        self.lock = threading.RLock()
        
    def collect_cache_metrics(self, cache_type: str, cache_name: str) -> Dict[str, Any]:
        """Collect performance metrics for a specific cache."""
        with self.lock:
            stats = self.cache_stats[cache_name]
            
            if not stats['access_times']:
                avg_latency = 0.0
                hit_rate = 0.0
            else:
                access_times = stats['access_times']
                avg_latency = sum(access_times[-100:]) / min(100, len(access_times))
                hit_rate = stats['hits'] / (stats['hits'] + stats['misses']) if (stats['hits'] + stats['misses']) > 0 else 0.0
            
            return {
                'cache_type': cache_type,
                'cache_name': cache_name,
                'current_size': stats['size'],
                'hit_rate': hit_rate,
                'avg_access_latency_ms': avg_latency * 1000,
                'total_hits': stats['hits'],
                'total_misses': stats['misses'],
                'evictions': stats['evictions'],
                'timestamp': time.time()
            }
    
    def record_cache_access(self, cache_name: str, hit: bool, latency: float):
        """Record cache access for performance analysis."""
        with self.lock:
            self.cache_stats[cache_name]['access_times'].append(latency)
            if len(self.cache_stats[cache_name]['access_times']) > 1000:
                self.cache_stats[cache_name]['access_times'].pop(0)
            
            if hit:
                self.cache_stats[cache_name]['hits'] += 1
            else:
                self.cache_stats[cache_name]['misses'] += 1
    
    def record_eviction(self, cache_name: str):
        """Record cache eviction event."""
        with self.lock:
            self.cache_stats[cache_name]['evictions'] += 1

@wraps
class CachePerformanceDecorator:
    """Decorator to measure cache performance automatically."""
    
    def __init__(self, cache_instance, cache_type: str, cache_name: str, 
                 monitor: CachePerformanceMonitor, 
                 metrics_collector: Optional[WorkflowMetricsCollector] = None):
        self.cache = cache_instance
        self.cache_type = cache_type
        self.cache_name = cache_name
        self.monitor = monitor
        self.metrics_collector = metrics_collector or WorkflowMetricsCollector()
    
    def _measure_operation(self, func_name: str):
        """Measure operation execution time."""
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                start_time = time.time()
                try:
                    result = func(*args, **kwargs)
                    end_time = time.time()
                    latency = end_time - start_time
                    
                    # Determine if operation was a hit
                    is_hit = False
                    if hasattr(self.cache, '_last_operation') and func_name in ['get', '__contains__']:
                        is_hit = self.cache._last_operation == 'hit'
                    
                    self.monitor.record_cache_access(self.cache_name, is_hit, latency)
                    
                    # Record metrics
                    if func_name == 'get':
                        metric_data = {
                            'operation': 'cache_get',
                            'cache_type': self.cache_type,
                            'cache_name': self.cache_name,
                            'latency_ms': latency * 1000,
                            'success': result is not None,
                            'hit': is_hit
                        }
                        self.metrics_collector.record_metric(metric_data)
                    
                    if func_name in ['set', 'put']:
                        metric_data = {
                            'operation': 'cache_set',
                            'cache_type': self.cache_type,
                            'cache_name': self.cache_name,
                            'latency_ms': latency * 1000,
                            'success': True
                        }
                        self.metrics_collector.record_metric(metric_data)
                    
                    if func_name == 'get' and not result:
                        # Cache miss
                        metric_data = {
                            'operation': 'cache_miss',
                            'cache_type': self.cache_type,
                            'cache_name': self.cache_name,
                            'latency_ms': latency * 1000,
                            'key_size': len(str(args[0])) if args else 0
                        }
                        self.metrics_collector.record_metric(metric_data)
                    
                except Exception as e:
                    end_time = time.time()
                    latency = end_time - start_time
                    self.monitor.record_cache_access(self.cache_name, False, latency)
                    logger.error(f"Cache operation {func_name} failed: {str(e)}")
                    raise
                
                return result
            return wrapper
        return decorator
    
    def _wrap_methods(self):
        """Wrap cache methods to measure performance."""
        cache_methods = ['get', 'set', 'put', 'get_many', 'set_many', 'delete', 'clear', '__contains__']
        
        for method_name in cache_methods:
            if hasattr(self.cache, method_name):
                original_method = getattr(self.cache, method_name)
                method_type = 'get' if method_name == '__contains__' else method_name
                
                @self._measure_operation(method_type)
                def wrapper(original=original_method, name=method_name):
                    return original
                
                setattr(self.cache, method_name, wrapper(original_method))
    
    def __getattr__(self, name):
        """Delegate unknown attributes to the wrapped cache."""
        return getattr(self.cache, name)
    
    def __getstate__(self):
        """Support for serialization."""
        return {
            'cache': self.cache,
            'cache_type': self.cache_type,
            'cache_name': self.cache_name,
            'monitor': self.monitor
        }
    
    def __setstate__(self, state):
        """Support for deserialization."""
        self.cache = state['cache']
        self.cache_type = state['cache_type']
        self.cache_name = state['cache_name']
        self.monitor = state['monitor']
        self._wrap_methods()

def monitor_cache_performance(cache_instance, cache_type: str, cache_name: str,
                             monitor: Optional[CachePerformanceMonitor] = None,
                             metrics_collector: Optional[WorkflowMetricsCollector] = None):
    """Create a decorated cache instance with performance monitoring."""
    monitor = monitor or CachePerformanceMonitor(metrics_collector)
    return CachePerformanceDecorator(cache_instance, cache_type, cache_name, monitor, metrics_collector)