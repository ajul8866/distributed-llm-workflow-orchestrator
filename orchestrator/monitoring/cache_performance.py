import time
import json
from typing import Dict, List, Optional, Any
from collections import defaultdict
from datetime import datetime, timedelta
import threading
from enum import Enum

from orchestrator.core.performance_monitor import PerformanceMonitor
from orchestrator.monitoring.workflow_metrics_collector import WorkflowMetricsCollector


class CacheOperation(Enum):
    """Enumeration of cache operation types for metrics tracking."""
    HIT = "hit"
    MISS = "miss"
    INSERT = "insert"
    UPDATE = "update"
    DELETE = "delete"
    CLEAR = "clear"
    ERROR = "error"


class CachePerformanceTracker:
    """Tracks cache performance metrics and provides insights."""
    
    def __init__(self):
        self.metrics_collector = WorkflowMetricsCollector()
        self.operation_timers: Dict[str, List[float]] = defaultdict(list)
        self.operation_counts: Dict[str, int] = defaultdict(int)
        self.hit_rates: Dict[str, float] = {}
        self.cache_effectiveness: Dict[str, Any] = {}
        
        # Performance thresholds
        self.min_average_latency = 0.01  # 10ms
        self.max_average_latency = 1.0   # 1 second
        self.min_hit_rate = 0.1          # 10%
        self.max_cache_size = 1000
        
        self.monitoring_thread = None
        self.monitoring_active = False
        self.lock = threading.Lock()
        
    def start_monitoring(self, interval: int = 60):
        """Start background monitoring of cache performance."""
        if self.monitoring_active:
            return
            
        self.monitoring_active = True
        self.monitoring_thread = threading.Thread(
            target=self._background_monitor,
            args=(interval,),
            daemon=True
        )
        self.monitoring_thread.start()
        
        # Record monitoring start
        self.metrics_collector.record_cache_monitoring_start()
    
    def stop_monitoring(self):
        """Stop background monitoring."""
        self.monitoring_active = False
        if self.monitoring_thread:
            self.monitoring_thread.join()
        self.metrics_collector.record_cache_monitoring_stop()
    
    def record_operation(self, cache_name: str, operation: CacheOperation, 
                        latency: Optional[float] = None, metadata: Optional[Dict] = None):
        """Record a cache operation with timing and metadata."""
        current_time = time.time()
        operation_id = f"{cache_name}_{operation.value}_{int(current_time)}"
        
        # Start timer if latency not provided
        if latency is None:
            start_time = current_time
        else:
            start_time = None
        
        try:
            # Record operation
            with self.lock:
                self.operation_counts[operation.value] += 1
                
                if start_time:
                    self.operation_timers[operation.value].append(current_time - start_time)
                
                # Update hit rate calculations
                if operation in [CacheOperation.HIT, CacheOperation.MISS]:
                    self._update_hit_rate(cache_name, operation)
                    
                # Record error if applicable
                if operation == CacheOperation.ERROR:
                    self._record_error(metadata)
                
        except Exception:
            pass
    
    def _background_monitor(self, interval: int):
        """Background monitoring task."""
        while self.monitoring_active:
            try:
                current_time = time.time()
                
                # Calculate average latencies
                with self.lock:
                    for operation_type, latencies in self.operation_timers.items():
                        if latencies:
                            avg_latency = sum(latencies) / len(latencies)
                            self._evaluate_performance(cache_name="global", 
                                                     operation_type=operation_type,
                                                     avg_latency=avg_latency)
                            
                            # Clear old latencies
                            if len(latencies) > 100:
                                self.operation_timers[operation_type] = latencies[-100:]
                
                # Perform cleanup if needed
                self._perform_cleanup_if_needed()
                
                time.sleep(interval)
                
            except Exception:
                break
    
    def _update_hit_rate(self, cache_name: str, operation: CacheOperation):
        """Update hit rate statistics for a cache."""
        try:
            # This would integrate with the workflow cache manager
            pass
        except Exception:
            pass
    
    def _evaluate_performance(self, cache_name: str, operation_type: str, 
                            avg_latency: float):
        """Evaluate cache performance against thresholds."""
        performance_issues = []
        
        if avg_latency > self.max_average_latency:
            performance_issues.append(f"High latency: {avg_latency}s")
        
        if performance_issues:
            self.metrics_collector.record_cache_performance_issue(
                cache_name, operation_type, performance_issues
            )
    
    def _perform_cleanup_if_needed(self):
        """Perform cache cleanup if performance degrades."""
        try:
            # Check if cleanup is needed based on metrics
            current_metrics = self.metrics_collector.get_current_cache_metrics()
            if current_metrics.get('error_rate') > 0.01:  # 1% error rate
                # Attempt cleanup
                self.metrics_collector.record_cache_cleanup_attempt()
                return True
        except Exception:
            pass
            
        return False
    
    def _record_error(self, error_metadata: Optional[Dict]):
        """Record an error occurrence in cache operations."""
        try:
            if error_metadata:
                self.metrics_collector.record_cache_error(
                    error_type=error_metadata.get('type', 'unknown'),
                    error_message=error_metadata.get('message', ''),
                    context=error_metadata.get('context', {})
                )
        except Exception:
            pass
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get comprehensive cache performance statistics."""
        stats = {
            'timestamp': datetime.now().isoformat(),
            'operations': dict(self.operation_counts),
            'average_latencies': {},
            'hit_rates': {},
            'performance_score': 0.0,
            'recommendations': []
        }
        
        try:
            with self.lock:
                for operation_type in CacheOperation:
                    if self.operation_timers.get(operation_type.value):
                        avg_latency = sum(self.operation_timers[operation_type.value]) / len(
                            self.operation_timers[operation_type.value]
                        )
                        stats['average_latencies'][operation_type.value] = avg_latency
                        
                        # Convert to seconds for consistency
                        stats['average_latencies'][f"{operation_type.value}_seconds"] = avg_latency
                
                # Calculate hit rates
                total_hits = self.operation_counts.get('hit', 0)
                total_misses = self.operation_counts.get('miss', 0)
                if total_hits + total_misses > 0:
                    hit_rate = total_hits / (total_hits + total_misses)
                    stats['hit_rates']['overall'] = hit_rate
                    
                    # Check if hit rate is acceptable
                    if hit_rate < self.min_hit_rate:
                        stats['recommendations'].append(
                            f"Low hit rate ({hit_rate:.2%}). Consider increasing cache TTL or capacity."
                        )
                
                # Calculate performance score
                stats['performance_score'] = self._calculate_performance_score(stats)
                
                # Add specific recommendations
                stats['recommendations'].extend(self._generate_recommendations(stats))
                
        except Exception:
            pass
            
        return stats
    
    def _calculate_performance_score(self, stats: Dict[str, Any]) -> float:
        """Calculate an overall cache performance score (0-100)."""
        try:
            score = 100.0
            
            # Deduct points for high latencies
            latencies = stats.get('average_latencies', {})
            for key, value in latencies.items():
                if isinstance(value, (int, float)):
                    if value > 0.1:  # > 100ms
                        score -= min(20, value * 50)
                    if value > 1.0:  # > 1 second
                        score -= min(40, value * 25)
            
            # Deduct points for low hit rate
            hit_rate = stats.get('hit_rates', {}).get('overall', 0)
            if hit_rate < self.min_hit_rate:
                score -= (self.min_hit_rate - hit_rate) * 100
            
            # Deduct points for high operation count
            total_operations = sum(stats.get('operations', {}).values())
            if total_operations > self.max_cache_size:
                score -= min(10, (total_operations - self.max_cache_size) / 100)
            
            return max(0.0, min(100.0, score))
            
        except Exception:
            return 0.0
    
    def _generate_recommendations(self, stats: Dict[str, Any]) -> List[str]:
        """Generate specific recommendations based on cache performance."""
        recommendations = []
        
        try:
            # Check cache size
            total_operations = sum(stats.get('operations', {}).values())
            if total_operations > self.max_cache_size * 0.8:
                recommendations.append(
                    f"Cache size approaching limit ({total_operations}/{self.max_cache_size}). "
                    "Consider increasing max_cache_size or implementing cache eviction."
                )
            
            # Check hit rate
            hit_rate = stats.get('hit_rates', {}).get('overall', 0)
            if hit_rate < self.min_hit_rate:
                recommendations.append(
                    "Consider adjusting cache TTL or implementing smarter cache keys."
                )
            
            # Check latency
            latencies = stats.get('average_latencies', {})
            for key, value in latencies.items():
                if isinstance(value, (int, float)) and value > self.max_average_latency:
                    recommendations.append(
                        f"High {key} latency detected. Consider optimizing cache implementation."
                    )
            
        except Exception:
            pass
            
        return recommendations
    
    def reset_metrics(self):
        """Reset all cache performance metrics."""
        try:
            with self.lock:
                self.operation_timers.clear()
                self.operation_counts.clear()
                self.hit_rates.clear()
                self.cache_effectiveness.clear()
            
            self.metrics_collector.record_metrics_reset()
            
        except Exception:
            pass


# Global cache performance tracker instance
_cache_performance_tracker = None

def get_cache_performance_tracker() -> CachePerformanceTracker:
    """Get global cache performance tracker instance."""
    global _cache_performance_tracker
    if _cache_performance_tracker is None:
        _cache_performance_tracker = CachePerformanceTracker()
    return _cache_performance_tracker

def init_cache_performance_tracker() -> CachePerformanceTracker:
    """Initialize global cache performance tracker."""
    global _cache_performance_tracker
    _cache_performance_tracker = CachePerformanceTracker()
    return _cache_performance_tracker
