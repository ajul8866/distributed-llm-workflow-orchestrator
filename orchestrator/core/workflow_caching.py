from typing import Dict, List, Any, Optional, Tuple
import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path
import pickle
import logging
from orchestrator.core.result_cache import ResultCache
from orchestrator.core.workflow_cache import WorkflowCache
from orchestrator.core.workflow_cache_optimizer import WorkflowCacheOptimizer
from orchestrator.monitoring.cache_performance import CachePerformanceMonitor

logger = logging.getLogger(__name__)

class WorkflowCachingService:
    def __init__(self):
        self.result_cache = ResultCache()
        self.workflow_cache = WorkflowCache()
        self.cache_optimizer = WorkflowCacheOptimizer()
        self.performance_monitor = CachePerformanceMonitor()
        self.cleanup_interval = timedelta(minutes=30)
        self.last_cleanup = datetime.now()
        
    def cache_workflow_result(self, workflow_id: str, result: Any, 
                            metadata: Optional[Dict[str, Any]] = None) -> bool:
        try:
            cache_key = self._generate_cache_key(workflow_id)
            ttl = self.cache_optimizer.get_cache_ttl(workflow_id)
            
            if metadata is None:
                metadata = {}
            metadata.update({
                'cached_at': datetime.now().isoformat(),
                'workflow_id': workflow_id,
                'size_estimate': self._estimate_data_size(result)
            })
            
            success = self.result_cache.set(cache_key, {
                'result': result,
                'metadata': metadata,
                'ttl': ttl
            }, ttl=ttl)
            
            if success:
                logger.info(f"Successfully cached workflow result for {workflow_id}")
                self.performance_monitor.record_cache_hit(1)
            else:
                logger.warning(f"Failed to cache workflow result for {workflow_id}")
                self.performance_monitor.record_cache_miss(1)
                
            return success
            
        except Exception as e:
            logger.error(f"Error caching workflow result for {workflow_id}: {str(e)}")
            self.performance_monitor.record_cache_error(1)
            return False
            
    def get_cached_workflow_result(self, workflow_id: str) -> Optional[Any]:
        try:
            cache_key = self._generate_cache_key(workflow_id)
            cached_data = self.result_cache.get(cache_key)
            
            if cached_data:
                logger.info(f"Retrieved cached workflow result for {workflow_id}")
                self.performance_monitor.record_cache_hit(1)
                return cached_data['result']
            else:
                logger.debug(f"No cached result found for workflow {workflow_id}")
                self.performance_monitor.record_cache_miss(1)
                return None
                
        except Exception as e:
            logger.error(f"Error retrieving cached workflow result for {workflow_id}: {str(e)}")
            self.performance_monitor.record_cache_error(1)
            return None
            
    def get_cached_workflow_metadata(self, workflow_id: str) -> Optional[Dict[str, Any]]:
        try:
            cache_key = self._generate_cache_key(workflow_id)
            cached_data = self.result_cache.get(cache_key)
            
            if cached_data and 'metadata' in cached_data:
                return cached_data['metadata']
            return None
            
        except Exception as e:
            logger.error(f"Error retrieving cached workflow metadata for {workflow_id}: {str(e)}")
            return None
            
    def invalidate_workflow_cache(self, workflow_id: str) -> bool:
        try:
            cache_key = self._generate_cache_key(workflow_id)
            success = self.result_cache.delete(cache_key)
            
            if success:
                logger.info(f"Invalidated cache for workflow {workflow_id}")
                self.workflow_cache.invalidate_workflow(workflow_id)
            else:
                logger.warning(f"Failed to invalidate cache for workflow {workflow_id}")
                
            return success
            
        except Exception as e:
            logger.error(f"Error invalidating workflow cache for {workflow_id}: {str(e)}")
            return False
            
    def get_cache_stats(self) -> Dict[str, Any]:
        try:
            return self.performance_monitor.get_performance_stats()
        except Exception as e:
            logger.error(f"Error getting cache stats: {str(e)}")
            return {'error': str(e)}
            
    def perform_maintenance(self) -> int:
        try:
            logger.info("Starting workflow cache maintenance")
            
            stale_keys = self.result_cache.get_stale_keys()
            num_removed = len(stale_keys)
            
            for key in stale_keys:
                self.result_cache.delete(key)
                
            self.last_cleanup = datetime.now()
            
            logger.info(f"Cache maintenance completed. Removed {num_removed} stale entries")
            return num_removed
            
        except Exception as e:
            logger.error(f"Error during cache maintenance: {str(e)}")
            return 0
            
    def needs_cleanup(self) -> bool:
        return (datetime.now() - self.last_cleanup) > self.cleanup_interval
            
    def remove_expired_cache_entries(self) -> int:
        try:
            logger.info("Removing expired cache entries")
            expired_keys = self.result_cache.get_expired_keys()
            num_removed = len(expired_keys)
            
            for key in expired_keys:
                self.result_cache.delete(key)
                
            logger.info(f"Removed {num_removed} expired cache entries")
            return num_removed
            
        except Exception as e:
            logger.error(f"Error removing expired entries: {str(e)}")
            return 0
            
    def _generate_cache_key(self, workflow_id: str) -> str:
        return f"workflow_{workflow_id}"
        
    def _estimate_data_size(self, data: Any) -> int:
        try:
            serialized = pickle.dumps(data)
            return len(serialized)
        except:
            return -1
            
    def get_memory_usage(self) -> Dict[str, Any]:
        try:
            cache_info = self.result_cache.get_cache_info()
            performance_data = self.performance_monitor.get_real_time_metrics()
            
            return {
                'memory_usage': cache_info.get('memory_usage', 0),
                'cache_size': cache_info.get('key_count', 0),
                'hit_rate': performance_data.get('hit_rate', 0),
                'recent_hits': performance_data.get('recent_hits', 0),
                'recent_misses': performance_data.get('recent_misses', 0)
            }
        except Exception as e:
            logger.error(f"Error getting memory usage: {str(e)}")
            return {'error': str(e)}
            
    def optimize_cache_strategy(self, workflow_id: str, strategy: str) -> bool:
        try:
            self.cache_optimizer.set_cache_strategy(workflow_id, strategy)
            logger.info(f"Updated cache strategy for workflow {workflow_id} to {strategy}")
            return True
        except Exception as e:
            logger.error(f"Error optimizing cache strategy for {workflow_id}: {str(e)}")
            return False
            
    def enable_compression(self, workflow_id: str, enabled: bool) -> bool:
        try:
            self.cache_optimizer.set_compression_enabled(workflow_id, enabled)
            logger.info(f"Compression {'enabled' if enabled else 'disabled'} for workflow {workflow_id}")
            return True
        except Exception as e:
            logger.error(f"Error setting compression for {workflow_id}: {str(e)}")
            return False
            
    def get_cache_config(self) -> Dict[str, Any]:
        return {
            'cleanup_interval_minutes': self.cleanup_interval.total_seconds() / 60,
            'max_cache_size': self.result_cache.get_max_size(),
            'default_ttl': self.cache_optimizer.get_default_ttl()
        }