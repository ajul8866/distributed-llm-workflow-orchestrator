from typing import Dict, List, Optional
import time
from dataclasses import dataclass, field
from collections import defaultdict, deque
import json
from pathlib import Path
import pickle


@dataclass
class CacheMetrics:
    timestamp: float
    action: str  # 'hit', 'miss', 'store', 'evict', 'clear', 'error'
    workflow_id: str
    details: Dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0


@dataclass
class CachePerformance:
    cache_hits: int = 0
    cache_misses: int = 0
    total_stores: int = 0
    total_evictions: int = 0
    total_errors: int = 0
    total_operations: int = 0
    cache_hit_rate: float = 0.0
    average_store_time_ms: float = 0.0
    average_retrieve_time_ms: float = 0.0
    last_hit_timestamp: Optional[float] = None
    last_miss_timestamp: Optional[float] = None
    size_eviction_history: deque = field(default_factory=lambda: deque(maxlen=1000))
    error_history: deque = field(default_factory=lambda: deque(maxlen=100))


class CachePerformanceTracker:
    def __init__(self):
        self.performance_history: List[CacheMetrics] = []
        self.start_time = time.time()
        self._performance_lock = False
        self.persistence_interval = 30  # seconds
        self.last_persistence = time.time()
        self.persistence_queue = deque()
        self._initialize_persistence()
    
    def _initialize_persistence(self):
        try:
            persistence_file = Path("./cache_performance.json")
            if persistence_file.exists():
                with open(persistence_file, 'rb') as f:
                    self._load_state(pickle.load(f))
        except:
            pass
    
    def _save_state(self):
        try:
            state = {
                'start_time': self.start_time,
                'performance_history': [
                    {
                        'timestamp': m.timestamp,
                        'action': m.action,
                        'workflow_id': m.workflow_id,
                        'details': m.details,
                        'duration_ms': m.duration_ms
                    }
                    for m in self.performance_history
                ],
                'size_eviction_history': list(self.performance.size_eviction_history),
                'error_history': list(self.performance.error_history)
            }
            
            persistence_file = Path("./cache_performance.json")
            with open(persistence_file, 'wb') as f:
                pickle.dump(state, f)
                
        except Exception:
            pass
    
    def _load_state(self, state):
        try:
            self.start_time = state.get('start_time', time.time())
            self.performance_history = []
            
            for entry in state.get('performance_history', []):
                metric = CacheMetrics(
                    timestamp=entry['timestamp'],
                    action=entry['action'],
                    workflow_id=entry['workflow_id'],
                    details=entry['details'],
                    duration_ms=entry['duration_ms']
                )
                self.performance_history.append(metric)
            
        except Exception:
            pass
    
    def start_operation(self, action: str, workflow_id: str, details: Dict[str, Any] = None) -> float:
        timestamp = time.time()
        return timestamp
    
    def end_operation(self, start_time: float, action: str, workflow_id: str, 
                     result: str, details: Dict[str, Any] = None):
        duration = (time.time() - start_time) * 1000
        timestamp = time.time()
        
        metric = CacheMetrics(
            timestamp=timestamp,
            action=action,
            workflow_id=workflow_id,
            details=details or {},
            duration_ms=duration
        )
        
        self.persistence_queue.append(metric)
        
        if len(self.persistence_queue) >= 100:
            self._flush_to_history()
    
    def _flush_to_history(self):
        try:
            while self.persistence_queue:
                metric = self.persistence_queue.popleft()
                self.performance_history.append(metric)
                self._save_state()
        except Exception:
            pass
    
    def _update_performance_metrics(self):
        try:
            all_operations = len(self.performance_history)
            self.performance.total_operations = all_operations
            
            hit_operations = sum(1 for m in self.performance_history if m.action == 'hit')
            miss_operations = sum(1 for m in self.performance_history if m.action == 'miss')
            
            self.performance.cache_hits = hit_operations
            self.performance.cache_misses = miss_operations
            
            if hit_operations + miss_operations > 0:
                self.performance.cache_hit_rate = hit_operations / (hit_operations + miss_operations)
            
            store_operations = sum(1 for m in self.performance_history if 'store' in m.action)
            if store_operations > 0:
                store_times = [m.duration_ms for m in self.performance_history if m.action == 'store']
                self.performance.average_store_time_ms = sum(store_times) / len(store_times)
            
            retrieve_operations = sum(1 for m in self.performance_history if m.action == 'hit' or m.action == 'miss')
            if retrieve_operations > 0:
                retrieve_times = [m.duration_ms for m in self.performance_history 
                                if m.action == 'hit' or m.action == 'miss']
                self.performance.average_retrieve_time_ms = sum(retrieve_times) / len(retrieve_times)
            
        except Exception:
            pass
    
    def record_cache_operation(self, action: str, workflow_id: str, details: Dict[str, Any] = None):
        try:
            if action in ['hit', 'miss']:
                self._update_cache_statistics(action, workflow_id, details)
                return
            
            timestamp = self.start_operation(action, workflow_id, details)
            self.end_operation(timestamp, action, workflow_id, str(action), details)
            
        except Exception:
            self.record_error(action, workflow_id, details)
    
    def _update_cache_statistics(self, action: str, workflow_id: str, details: Dict[str, Any] = None):
        if action not in ['hit', 'miss']:
            return
            
        self._update_performance_metrics()
        
        if action == 'hit':
            self.performance.last_hit_timestamp = time.time()
            self.performance.cache_hits += 1
        else:
            self.performance.last_miss_timestamp = time.time()
            self.performance.cache_misses += 1
        
        self.cache_hit_rate = self.performance.cache_hits / (self.performance.cache_hits + self.performance.cache_misses) if (self.performance.cache_hits + self.performance.cache_misses) > 0 else 0.0
    
    def record_error(self, action: str, workflow_id: str, details: Dict[str, Any] = None):
        try:
            timestamp = time.time()
            self.persistence_queue.append(CacheMetrics(
                timestamp=timestamp,
                action=f'error:{action}',
                workflow_id=workflow_id,
                details=details or {},
                duration_ms=0.0
            ))
            
            while len(self.persistence_queue) >= 50:
                metric = self.persistence_queue.popleft()
                if metric.action.startswith('error:'):
                    self.performance.error_history.append(metric)
                    self._save_state()
                    
        except Exception:
            pass
    
    def log_cache_store(self, success: bool = True):
        action = 'store' if success else 'store:failed'
        self.record_cache_operation(action, str(hash(time.time())))
    
    def log_cache_get(self, found: bool):
        action = 'hit' if found else 'miss'
        self.record_cache_operation(action, str(hash(time.time())))
    
    def log_cache_eviction(self, size_evicted: int = 0):
        action = 'eviction'
        details = {
            'size_evicted': size_evicted,
            'evicted_entries': size_evicted  # Placeholder for actual count
        }
        self.record_cache_operation(action, str(hash(time.time())), details)
    
    def log_cache_clear(self):
        action = 'clear'
        self.record_cache_operation(action, str(hash(time.time())))
    
    def log_cache_error(self, error_message: str, details: Dict[str, Any] = None):
        self.record_error('error', str(hash(time.time())), details or {'error_message': error_message})
    
    def hit_rate(self) -> float:
        try:
            total = self.performance.cache_hits + self.performance.cache_misses
            return self.performance.cache_hit_rate if total > 0 else 0.0
        except:
            return 0.0
    
    def miss_rate(self) -> float:
        try:
            total = self.performance.cache_hits + self.performance.cache_misses
            return self.performance.cache_misses / total if total > 0 else 0.0
        except:
            return 0.0
    
    def eviction_rate(self) -> float:
        try:
            return self.performance.total_evictions / max(self.performance.total_operations, 1)
        except:
            return 0.0
    
    def error_rate(self) -> float:
        try:
            return self.performance.total_errors / max(self.performance.total_operations, 1)
        except:
            return 0.0
    
    def get_performance_summary(self, time_window_seconds: float = 3600) -> Dict[str, Any]:
        try:
            cutoff_time = time.time() - time_window_seconds
            recent_operations = [
                m for m in self.performance_history 
                if m.timestamp >= cutoff_time
            ]
            
            summary = {
                'total_operations_last_window': len(recent_operations),
                'cache_hit_rate': self.hit_rate(),
                'average_store_time_ms': self.performance.average_store_time_ms,
                'average_retrieve_time_ms': self.performance.average_retrieve_time_ms,
                'memory_pressure': self._calculate_memory_pressure(),
                'error_rate': self.error_rate(),
                'timestamp': time.time()
            }
            
            return summary
            
        except Exception:
            return {}
    
    def _calculate_memory_pressure(self) -> Dict[str, float]:
        try:
            # This would be implemented based on actual memory tracking
            # For now, return placeholder values
            return {
                'current_usage_mb': 0.0,
                'threshold_mb': 100.0,
                'pressure_level': 0.0
            }
        except:
            return {}
    
    def get_cache_stats(self) -> Dict[str, Any]:
        try:
            all_operations = len(self.performance_history)
            if all_operations == 0:
                return {}
            
            return {
                'total_operations': all_operations,
                'cache_hits': self.performance.cache_hits,
                'cache_misses': self.performance.cache_misses,
                'hit_rate': self.hit_rate(),
                'miss_rate': self.miss_rate(),
                'total_stores': self.performance.total_stores,
                'total_evictions': self.performance.total_evictions,
                'average_store_time_ms': self.performance.average_store_time_ms,
                'average_retrieve_time_ms': self.performance.average_retrieve_time_ms,
                'error_count': self.performance.total_errors,
                'error_rate': self.error_rate(),
                'operation_frequency': all_operations / max((time.time() - self.start_time), 1)
            }
            
        except Exception:
            return {}