import json
import time
from typing import Any, Optional, Dict, List
from datetime import datetime, timedelta
import hashlib
import threading
from pathlib import Path

from orchestrator.core.result_cache import ResultCache
from orchestrator.monitoring.workflow_metrics_collector import WorkflowMetricsCollector


class WorkflowCachingManager:
    """Manages caching layer for workflow results with monitoring integration."""
    
    def __init__(self, cache_dir: str = "cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        
        self.result_cache = ResultCache()
        self.metrics_collector = WorkflowMetricsCollector()
        
        self.active_caches: Dict[str, Any] = {}
        self.cache_lock = threading.Lock()
        
        self.cache_ttl = 3600  # 1 hour default TTL
        self.max_cache_size = 1000  # Maximum number of cached items
        
    def cache_workflow_result(self, workflow_id: str, result: Any, 
                            execution_time: float, metadata: Optional[Dict] = None) -> bool:
        """Cache workflow execution results with performance metrics."""
        try:
            cache_key = f"workflow_{workflow_id}"
            
            cache_entry = {
                'workflow_id': workflow_id,
                'result': result,
                'execution_time': execution_time,
                'timestamp': datetime.now().isoformat(),
                'metadata': metadata or {},
                'cache_hash': self._generate_cache_hash(result)
            }
            
            with self.cache_lock:
                self.active_caches[cache_key] = cache_entry
                
                # Store in persistent cache if configured
                try:
                    self.result_cache.set(cache_key, cache_entry, ttl=self.cache_ttl)
                except Exception as e:
                    self.metrics_collector.increment_cache_errors()
                    return False
                
                # Update metrics
                self.metrics_collector.record_cache_hit_rate_workflow(
                    workflow_id, cache_key in self.active_caches
                )
                
                return True
                
        except Exception as e:
            self.metrics_collector.increment_cache_errors()
            return False
    
    def get_cached_workflow_result(self, workflow_id: str, 
                                 request_metadata: Optional[Dict] = None) -> Optional[Any]:
        """Retrieve cached workflow result if available and valid."""
        try:
            cache_key = f"workflow_{workflow_id}"
            
            with self.cache_lock:
                if cache_key in self.active_caches:
                    cached_entry = self.active_caches[cache_key]
                    
                    # Check if cache entry is too old
                    cache_time = datetime.fromisoformat(cached_entry['timestamp'])
                    if datetime.now() - cache_time > timedelta(seconds=self.cache_ttl):
                        del self.active_caches[cache_key]
                        return None
                    
                    # Update metrics
                    self.metrics_collector.record_cache_lookup(cached_entry['workflow_id'])
                    
                    return cached_entry['result']
                
                # Check persistent cache
                try:
                    cached_entry = self.result_cache.get(cache_key)
                    if cached_entry and self._validate_cache_entry(cached_entry, request_metadata):
                        # Move to active cache for better performance
                        self.active_caches[cache_key] = cached_entry
                        return cached_entry['result']
                except Exception:
                    pass
                    
                return None
                
        except Exception as e:
            self.metrics_collector.increment_cache_errors()
            return None
    
    def clear_workflow_cache(self, workflow_id: Optional[str] = None) -> bool:
        """Clear cached results for specific workflow or all workflows."""
        try:
            with self.cache_lock:
                if workflow_id:
                    cache_key = f"workflow_{workflow_id}"
                    if cache_key in self.active_caches:
                        del self.active_caches[cache_key]
                    # Also clear from persistent cache
                    try:
                        self.result_cache.delete(cache_key)
                    except:
                        pass
                else:
                    self.active_caches.clear()
                    # Clear all persistent cache entries (expensive but safe)
                    all_entries = self.result_cache.get_all_keys()
                    for key in all_entries:
                        if key.startswith('workflow_'):
                            try:
                                self.result_cache.delete(key)
                            except:
                                pass
                
                self.metrics_collector.record_cache_clear_workflow(workflow_id)
                return True
                
        except Exception as e:
            self.metrics_collector.increment_cache_errors()
            return False
    
    def cleanup_expired_caches(self) -> int:
        """Remove expired cache entries and return count removed."""
        removed_count = 0
        current_time = datetime.now()
        
        try:
            with self.cache_lock:
                expired_keys = []
                for cache_key, entry in self.active_caches.items():
                    cache_time = datetime.fromisoformat(entry['timestamp'])
                    if current_time - cache_time > timedelta(seconds=self.cache_ttl):
                        expired_keys.append(cache_key)
                
                for key in expired_keys:
                    del self.active_caches[key]
                    removed_count += 1
                
                self.metrics_collector.record_cache_cleanup(removed_count)
                
            # Also cleanup in persistent cache
            try:
                for cache_key in self.result_cache.get_all_keys():
                    try:
                        entry = self.result_cache.get(cache_key)
                        cache_time = datetime.fromisoformat(entry['timestamp'])
                        if current_time - cache_time > timedelta(seconds=self.cache_ttl):
                            self.result_cache.delete(cache_key)
                            removed_count += 1
                    except:
                        pass
            except:
                pass
                
        except Exception:
            pass
            
        return removed_count
    
    def _generate_cache_hash(self, data: Any) -> str:
        """Generate hash for cache integrity verification."""
        try:
            data_str = json.dumps(data, sort_keys=True, default=str)
            return hashlib.md5(data_str.encode()).hexdigest()[:16]
        except:
            return "invalid"
    
    def _validate_cache_entry(self, entry: Dict[str, Any], 
                            request_metadata: Optional[Dict]) -> bool:
        """Validate cached entry integrity."""
        try:
            if not entry or 'cache_hash' not in entry:
                return False
            
            if request_metadata:
                expected_hash = self._generate_cache_hash(entry.get('result', {}))
                return entry['cache_hash'] == expected_hash
            
            return True
            
        except:
            return False


# Global cache manager instance
_workflow_cache_manager = None

def get_workflow_cache_manager() -> WorkflowCachingManager:
    """Get global workflow caching manager instance."""
    global _workflow_cache_manager
    if _workflow_cache_manager is None:
        _workflow_cache_manager = WorkflowCachingManager()
    return _workflow_cache_manager

def init_workflow_cache_manager(cache_dir: str = "cache") -> WorkflowCachingManager:
    """Initialize global workflow caching manager."""
    global _workflow_cache_manager
    _workflow_cache_manager = WorkflowCachingManager(cache_dir)
    return _workflow_cache_manager
