import time
import threading
from typing import Dict, Any, Optional, Callable
from functools import wraps
from collections import OrderedDict
import threading
import weakref
from orchestrator.core.workflow_cache import WorkflowCache
from orchestrator.core.result_cache import ResultCache
from orchestrator.core.workflow_metrics_collector import WorkflowMetricsCollector
from orchestrator.core.performance_monitor import PerformanceMonitor
from orchestrator.monitoring.cache_performance import CachePerformanceTracker

class WorkflowCacheOptimizer:
    """
    Advanced caching optimizer for workflow execution that includes:
    - LRU eviction with time-based TTL
    - Cache warming strategies
    - Memory-aware evictions
    - Performance-based cache selection
    """
    
    def __init__(self, max_memory_gb: float = 2.0, ttl_seconds: int = 3600):
        self.max_memory_gb = max_memory_gb
        self.ttl_seconds = ttl_seconds
        self.workflow_cache = WorkflowCache()
        self.result_cache = ResultCache()
        self.metrics_collector = WorkflowMetricsCollector()
        self.performance_monitor = PerformanceMonitor.get_instance()
        self.cache_tracker = CachePerformanceTracker.get_instance()
        
        # LRU cache implementation with TTL
        self._lru_cache = OrderedDict()
        self._lru_timestamps = {}
        self._cache_stats = {
            'hits': 0,
            'misses': 0,
            'evictions': 0,
            'warmups': 0,
            'memory_usage_mb': 0
        }
        
        self._lock = threading.RLock()
        self._cache_warmer = None
        self._stop_warmer = threading.Event()
        self._initialize_cache_warmer()
    
    def _initialize_cache_warmer(self):
        """Initialize background cache warming thread"""
        self._warmer_thread = threading.Thread(
            target=self._cache_warming_loop, 
            daemon=True
        )
        self._warmer_thread.start()
    
    def _cache_warming_loop(self):
        """Background loop to pre-warm frequently accessed cache entries"""
        while not self._stop_warmer.is_set():
            try:
                # Analyze execution patterns and warm up relevant caches
                self._analyze_execution_patterns()
                time.sleep(60)  # Check every minute
            except Exception as e:
                self.performance_monitor.record_error(
                    "cache_warmer", str(e)
                )
    
    def _analyze_execution_patterns(self):
        """Analyze workflow execution patterns to identify cache warming targets"""
        recent_executions = self.metrics_collector.get_recent_executions(
            hours=1, max_executions=50
        )
        
        # Identify most frequently accessed cache patterns
        pattern_counter = {}
        for execution in recent_executions:
            workflow_id = execution.get('workflow_id')
            if workflow_id:
                pattern_counter[workflow_id] = pattern_counter.get(workflow_id, 0) + 1
        
        # Warm up top 3 most accessed workflows
        sorted_patterns = sorted(
            pattern_counter.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:3]
        
        for workflow_id, _ in sorted_patterns:
            if self._should_warmup(workflow_id):
                self._warmup_workflow(workflow_id)
    
    def _should_warmup(self, workflow_id: str) -> bool:
        """Determine if a workflow should be warmed up based on:
        1. Recent execution frequency
        2. Cache hit rate
        3. Memory availability
        """
        recent_hits = self.cache_tracker.get_cache_hit_rate(workflow_id)
        memory_available = self._get_memory_usage() < (self.max_memory_gb * 0.8)
        return recent_hits > 0.7 and memory_available
    
    def _warmup_workflow(self, workflow_id: str):
        """Pre-load workflow components into cache"""
        try:
            workflow = self.workflow_cache.get_workflow(workflow_id)
            if workflow:
                # Warm up dependencies
                self._warmup_dependencies(workflow)
                self._cache_stats['warmups'] += 1
        except Exception as e:
            self.performance_monitor.record_error(
                f"cache_warmup_{workflow_id}", str(e)
            )
    
    def _warmup_dependencies(self, workflow: Any):
        """Warm up all workflow components and dependencies"""
        dependencies = getattr(workflow, '__dependencies__', [])
        for dep_id in dependencies:
            try:
                self.result_cache.get_cached_result(dep_id)
            except Exception:
                pass  # Dependency may not exist yet
    
    def get_cached_result(self, cache_key: str) -> Optional[Any]:
        """Get result from cache with LRU optimization and TTL checking"""
        with self._lock:
            if cache_key in self._lru_cache:
                # Check TTL
                if (time.time() - self._lru_timestamps[cache_key]) > self.ttl_seconds:
                    self._evict(cache_key)
                    self._cache_stats['misses'] += 1
                    return None
                
                # Move to end (most recently used)
                value = self._lru_cache.pop(cache_key)
                self._lru_timestamps.pop(cache_key)
                self._lru_cache[cache_key] = value
                self._lru_timestamps[cache_key] = time.time()
                self._cache_stats['hits'] += 1
                
                return value
            
            self._cache_stats['misses'] += 1
            return None
    
    def cache_result(self, cache_key: str, result: Any, 
                     dependencies: Optional[list] = None,
                     metadata: Optional[dict] = None) -> None:
        """Cache a result with memory management and TTL"""
        with self._lock:
            if self._get_memory_usage() > (self.max_memory_gb * 1024 * 1024):
                self._perform_memory_cleanup()
            
            # Remove old entries if needed
            while len(self._lru_cache) >= 1000:  # Limit cache size
                oldest_key = next(iter(self._lru_cache))
                self._evict(oldest_key)
            
            # Cache the result
            self._lru_cache[cache_key] = {
                'result': result,
                'dependencies': dependencies or [],
                'metadata': metadata or {},
                'timestamp': time.time(),
                'access_count': 0
            }
            self._lru_timestamps[cache_key] = time.time()
    
    def _perform_memory_cleanup(self):
        """Perform memory cleanup based on usage patterns"""
        # LRU-based cleanup
        if len(self._lru_cache) > 800:  # Clean up 20% when approaching limit
            cleaning_count = len(self._lru_cache) // 5
            for _ in range(cleaning_count):
                oldest_key = next(iter(self._lru_cache))
                self._evict(oldest_key)
    
    def _evict(self, cache_key: str):
        """Evict a cache entry and update statistics"""
        evicted_entry = self._lru_cache.pop(cache_key, None)
        if evicted_entry:
            self._lru_timestamps.pop(cache_key, None)
            self._cache_stats['evictions'] += 1
            self.cache_tracker.record_cache_eviction(
                cache_key, 
                evicted_entry
            )
    
    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB"""
        import psutil
        process = psutil.Process()
        return process.memory_info().rss / 1024 / 1024
    
    def get_cache_stats(self) -> dict:
        """Get comprehensive cache statistics"""
        with self._lock:
            return {
                **self._cache_stats,
                'memory_usage_mb': self._get_memory_usage(),
                'cache_size': len(self._lru_cache),
                'hit_rate': (
                    self._cache_stats['hits'] / 
                    (self._cache_stats['hits'] + self._cache_stats['misses']) 
                    if self._cache_stats['hits'] + self._cache_stats['misses'] > 0 
                    else 0
                )
            }
    
    def invalidate_cache(self, pattern: Optional[str] = None) -> int:
        """Invalidate cache entries matching pattern"""
        with self._lock:
            if pattern:
                invalidations = 0
                keys_to_remove = []
                for key in self._lru_cache.keys():
                    if pattern in key:
                        keys_to_remove.append(key)
                
                for key in keys_to_remove:
                    self._evict(key)
                    invalidations += 1
                
                return invalidations
            else:
                count = len(self._lru_cache)
                self._lru_cache.clear()
                self._lru_timestamps.clear()
                return count

class CacheDecorator:
    """Decorator for workflows to automatically leverage cache optimizations"""
    
    def __init__(self, cache_optimizer: WorkflowCacheOptimizer):
        self.cache_optimizer = cache_optimizer
    
    def __call__(self, func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Generate cache key from function name and args
            cache_key = f"{func.__name__}:{str(args)}:{str(sorted(kwargs.items()))}"
            
            # Try to get from cache
            cached_result = self.cache_optimizer.get_cached_result(cache_key)
            if cached_result is not None:
                return cached_result
            
            # Execute function
            result = func(*args, **kwargs)
            
            # Cache the result
            self.cache_optimizer.cache_result(cache_key, result)
            
            return result
        
        # Add LRU cache methods to the wrapped function
        wrapper.get_cache_key = lambda: f"{func.__name__}:dynamic_key"
        wrapper.invalidate_cache = lambda: self.cache_optimizer.invalidate_cache(pattern=func.__name__)
        
        return wrapper