from typing import Any, Dict, List, Optional, Tuple
import hashlib
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
import pickle

from orchestrator.core.result_cache import ResultCache
from orchestrator.core.workflow_metrics import WorkflowMetrics
from orchestrator.core.performance_monitor import PerformanceMonitor
from orchestrator.monitoring.cache_performance import CachePerformanceTracker
from orchestrator.core.workflow_status import WorkflowStatus
from orchestrator.core.workflow import Workflow


@dataclass
class CacheConfig:
    enabled: bool = True
    max_size: int = 1000
    ttl_seconds: int = 3600
    persistence_enabled: bool = True
    persistence_path: str = "./workflow_cache.db"
    memory_threshold_mb: int = 100


@dataclass
class WorkflowCacheEntry:
    workflow_id: str
    data: Dict[str, Any]
    checksum: str
    created_at: float
    last_accessed: float
    access_count: int
    metadata: Dict[str, Any]
    size_bytes: int


class WorkflowCacheManager:
    def __init__(self, config: CacheConfig = None):
        self.config = config or CacheConfig()
        self.cache: Dict[str, WorkflowCacheEntry] = {}
        self.result_cache = ResultCache()
        self.metrics_collector = WorkflowMetrics()
        self.performance_tracker = CachePerformanceTracker()
        self.performance_monitor = PerformanceMonitor()
        self._initialize_cache()
        
    def _initialize_cache(self):
        if self.config.persistence_enabled:
            persistence_file = Path(self.config.persistence_path)
            if persistence_file.exists():
                try:
                    with open(persistence_file, 'rb') as f:
                        loaded_cache = pickle.load(f)
                        self.cache.update(loaded_cache)
                        self.performance_tracker.log_cache_load(len(self.cache))
                except Exception as e:
                    self.performance_tracker.log_cache_error(str(e))
                    
    def _generate_cache_key(self, workflow: Workflow) -> str:
        workflow_dict = {
            'workflow_id': workflow.id,
            'steps': len(workflow.steps),
            'steps_signature': [step.name for step in workflow.steps]
        }
        return hashlib.md5(json.dumps(workflow_dict, sort_keys=True).encode()).hexdigest()
    
    def _should_cache(self, workflow: Workflow, metrics_data: Dict[str, Any]) -> bool:
        if not self.config.enabled:
            return False
            
        if len(self.cache) >= self.config.max_size:
            return False
            
        if time.time() - workflow.created_at > self.config.ttl_seconds:
            return False
            
        if metrics_data.get('cost', float('inf')) > 100:
            return False
            
        return True
    
    def store_workflow(self, workflow: Workflow, result: Any, metrics_data: Dict[str, Any]) -> bool:
        try:
            if not self._should_cache(workflow, metrics_data):
                return False
                
            workflow_checksum = self._generate_workflow_checksum(workflow)
            if workflow_checksum in self.cache:
                return False
                
            entry_size = self._calculate_cache_entry_size(workflow, result, metrics_data)
            
            if entry_size > self._get_memory_threshold():
                self._enforce_memory_limit()
                
            cache_entry = WorkflowCacheEntry(
                workflow_id=workflow.id,
                data={
                    'result': result,
                    'metrics_data': metrics_data,
                    'workflow_signature': self._extract_workflow_signature(workflow)
                },
                checksum=workflow_checksum,
                created_at=workflow.created_at,
                last_accessed=time.time(),
                access_count=0,
                metadata={
                    'original_workflow': workflow.to_dict(),
                    'metrics': metrics_data
                },
                size_bytes=entry_size
            )
            
            self.cache[workflow_checksum] = cache_entry
            self.performance_tracker.log_cache_store(success=True)
            self._persist_cache()
            
            return True
            
        except Exception as e:
            self.performance_tracker.log_cache_error(str(e))
            return False
    
    def retrieve_workflow(self, workflow: Workflow, original_data: bool = True) -> Optional[Any]:
        try:
            workflow_hash = self._generate_cache_key(workflow)
            
            if workflow_hash in self.cache:
                entry = self.cache[workflow_hash]
                self.performance_tracker.log_cache_hit(recorded=True)
                
                self._update_access_metrics(entry)
                
                if not original_data:
                    return entry.data['result']
                    
                return {
                    'result': entry.data['result'],
                    'metrics_data': entry.data['metrics_data'],
                    'workflow_signature': entry.data['workflow_signature']
                }
                
            return None
            
        except Exception as e:
            self.performance_tracker.log_cache_error(str(e))
            return None
    
    def has_cached_workflow(self, workflow: Workflow) -> bool:
        try:
            return self._generate_cache_key(workflow) in self.cache
        except:
            return False
    
    def _generate_workflow_checksum(self, workflow: Workflow) -> str:
        workflow_signature = self._extract_workflow_signature(workflow)
        return hashlib.md5(workflow_signature.encode()).hexdigest()
    
    def _extract_workflow_signature(self, workflow: Workflow) -> str:
        return json.dumps({
            'id': workflow.id,
            'steps': [step.name for step in workflow.steps],
            'dependencies': [dep.id for dep in workflow.dependencies],
            'created_at': workflow.created_at,
            'priority': workflow.priority
        }, sort_keys=True)
    
    def _calculate_cache_entry_size(self, workflow: Workflow, result: Any, metrics_data: Dict[str, Any]) -> int:
        try:
            data_str = json.dumps({
                'result_preview': str(result)[:1000],
                'metrics_preview': str(metrics_data)[:1000],
                'workflow_type': type(workflow).__name__
            })
            return len(data_str.encode('utf-8'))
        except:
            return 1024
    
    def _get_memory_threshold(self) -> int:
        try:
            return self.config.memory_threshold_mb * 1024 * 1024
        except:
            return 100 * 1024 * 1024
    
    def _get_current_memory_usage(self) -> int:
        try:
            current_time = time.time()
            total_size = 0
            valid_entries = []
            
            for entry in self.cache.values():
                if current_time - entry.last_accessed < self.config.ttl_seconds:
                    total_size += entry.size_bytes
                    valid_entries.append(entry)
            
            self.cache = {k: v for k, v in self.cache.items() 
                         if current_time - v.last_accessed < self.config.ttl_seconds}
            
            return total_size
            
        except:
            return 0
    
    def _enforce_memory_limit(self):
        try:
            while self._get_memory_usage() > self.config.memory_threshold_mb:
                lru_entry = min(self.cache.values(), 
                              key=lambda x: (x.last_accessed, -x.access_count))
                
                del self.cache[lru_entry.workflow_id]
                self.performance_tracker.log_cache_eviction()
                
        except Exception as e:
            self.performance_tracker.log_cache_error(str(e))
    
    def _update_access_metrics(self, entry: WorkflowCacheEntry):
        try:
            entry.last_accessed = time.time()
            entry.access_count += 1
            
            cache_metrics = {
                'cache_hit': True,
                'workflow_id': entry.workflow_id,
                'access_count': entry.access_count,
                'age_seconds': time.time() - entry.created_at
            }
            
            self.performance_monitor.record_metrics(cache_metrics)
            
        except Exception as e:
            self.performance_tracker.log_cache_error(str(e))
    
    def cleanup_expired_entries(self):
        try:
            current_time = time.time()
            expired_entries = []
            
            for entry in self.cache.values():
                if current_time - entry.created_at > self.config.ttl_seconds:
                    expired_entries.append(entry)
            
            for entry in expired_entries:
                del self.cache[entry.workflow_id]
            
            self.performance_tracker.log_cache_cleanup(len(expired_entries))
            
        except Exception as e:
            self.performance_tracker.log_cache_error(str(e))
    
    def get_cache_stats(self) -> Dict[str, Any]:
        try:
            current_time = time.time()
            active_entries = 0
            total_entries = 0
            total_size = 0
            avg_access_count = 0
            
            for entry in self.cache.values():
                total_entries += 1
                total_size += entry.size_bytes
                
                if current_time - entry.last_accessed < self.config.ttl_seconds:
                    active_entries += 1
                avg_access_count += entry.access_count
            
            if total_entries > 0:
                avg_access_count /= total_entries
            
            stats = {
                'total_entries': total_entries,
                'active_entries': active_entries,
                'total_size_bytes': total_size,
                'average_access_count': avg_access_count,
                'hit_rate': self.performance_tracker.hit_rate(),
                'miss_rate': self.performance_tracker.miss_rate(),
                'eviction_rate': self.performance_tracker.eviction_rate(),
                'error_rate': self.performance_tracker.error_rate(),
                'memory_utilization': min(self._get_memory_usage() / self.config.memory_threshold_mb, 1.0)
            }
            
            return stats
            
        except Exception as e:
            self.performance_tracker.log_cache_error(str(e))
            return {}
    
    def clear_cache(self):
        try:
            self.cache.clear()
            self.performance_tracker.log_cache_clear()
            self._persist_cache()
            
        except Exception as e:
            self.performance_tracker.log_cache_error(str(e))
    
    def _persist_cache(self):
        try:
            if self.config.persistence_enabled:
                persistence_file = Path(self.config.persistence_path)
                with open(persistence_file, 'wb') as f:
                    pickle.dump(self.cache, f)
                    
        except Exception as e:
            self.performance_tracker.log_cache_error(str(e))
    
    def get_original_workflow(self, cache_data: Dict[str, Any]) -> Optional[Workflow]:
        try:
            if 'metadata' not in cache_data:
                return None
                
            metadata = cache_data['metadata']
            if 'original_workflow' not in metadata:
                return None
                
            return Workflow.from_dict(metadata['original_workflow'])
            
        except Exception as e:
            self.performance_tracker.log_cache_error(str(e))
            return None


class WorkflowCache:
    def __init__(self):
        self.config = CacheConfig()
        self.manager = WorkflowCacheManager(self.config)
    
    def store(self, workflow: Workflow, result: Any, metrics_data: Dict[str, Any]) -> bool:
        return self.manager.store_workflow(workflow, result, metrics_data)
    
    def retrieve(self, workflow: Workflow, original_data: bool = True) -> Optional[Any]:
        return self.manager.retrieve_workflow(workflow, original_data)
    
    def has_workflow(self, workflow: Workflow) -> bool:
        return self.manager.has_cached_workflow(workflow)
    
    def get_stats(self) -> Dict[str, Any]:
        return self.manager.get_cache_stats()
    
    def clear(self):
        self.manager.clear_cache()
    
    def cleanup_expired(self):
        self.manager.cleanup_expired_entries()
    
    def is_enabled(self) -> bool:
        return self.config.enabled