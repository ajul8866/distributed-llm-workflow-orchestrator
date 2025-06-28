from typing import Dict, Any, Optional, List, Tuple
import logging
import json
from datetime import datetime, timedelta
from orchestrator.core.workflow_status import WorkflowStatus
from orchestrator.core.workflow_metrics import WorkflowMetrics

logger = logging.getLogger(__name__)

class WorkflowCache:
    def __init__(self):
        self.strategies: Dict[str, str] = {}
        self.ttls: Dict[str, int] = {}
        self.compression_settings: Dict[str, bool] = {}
        self.created_at: Dict[str, datetime] = {}
        self.last_accessed: Dict[str, datetime] = {}
        self.hit_count: Dict[str, int] = {}
        self.miss_count: Dict[str, int] = {}
        self.max_cache_size = 500
        self.default_ttls = {
            'aggressive': 1800,
            'balanced': 3600,
            'conservative': 7200,
            'realtime': 300
        }
        
    def set_cache_strategy(self, workflow_id: str, strategy: str) -> bool:
        try:
            if strategy not in self.default_ttls:
                logger.warning(f"Unknown strategy {strategy}, using default balanced")
                strategy = 'balanced'
                
            self.strategies[workflow_id] = strategy
            self.compression_settings[workflow_id] = True
            self.created_at[workflow_id] = datetime.now()
            self.last_accessed[workflow_id] = datetime.now()
            self.hit_count[workflow_id] = 0
            self.miss_count[workflow_id] = 0
            
            logger.info(f"Set cache strategy {strategy} for workflow {workflow_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error setting cache strategy for {workflow_id}: {str(e)}")
            return False
            
    def get_cache_strategy(self, workflow_id: str) -> Optional[str]:
        return self.strategies.get(workflow_id)
        
    def set_cache_ttl(self, workflow_id: str, ttl: int) -> bool:
        try:
            if ttl <= 0:
                raise ValueError("TTL must be positive")
                
            self.ttls[workflow_id] = ttl
            logger.info(f"Set cache TTL for workflow {workflow_id} to {ttl} seconds")
            return True
        except Exception as e:
            logger.error(f"Error setting cache TTL for {workflow_id}: {str(e)}")
            return False
            
    def get_cache_ttl(self, workflow_id: str) -> Optional[int]:
        return self.ttls.get(workflow_id)
        
    def set_compression_enabled(self, workflow_id: str, enabled: bool) -> bool:
        try:
            self.compression_settings[workflow_id] = enabled
            logger.info(f"Compression {'enabled' if enabled else 'disabled'} for workflow {workflow_id}")
            return True
        except Exception as e:
            logger.error(f"Error setting compression for {workflow_id}: {str(e)}")
            return False
            
    def is_compression_enabled(self, workflow_id: str) -> bool:
        return self.compression_settings.get(workflow_id, True)
        
    def is_workflow_cached(self, workflow_id: str) -> bool:
        return workflow_id in self.strategies
        
    def get_created_time(self, workflow_id: str) -> Optional[datetime]:
        return self.created_at.get(workflow_id)
        
    def get_last_accessed(self, workflow_id: str) -> Optional[datetime]:
        return self.last_accessed.get(workflow_id)
        
    def update_last_accessed(self, workflow_id: str) -> bool:
        try:
            self.last_accessed[workflow_id] = datetime.now()
            return True
        except Exception as e:
            logger.error(f"Error updating access time for {workflow_id}: {str(e)}")
            return False
            
    def increment_cache_hit(self, workflow_id: str) -> bool:
        try:
            if workflow_id not in self.hit_count:
                self.hit_count[workflow_id] = 1
            else:
                self.hit_count[workflow_id] += 1
            return True
        except Exception as e:
            logger.error(f"Error incrementing cache hit for {workflow_id}: {str(e)}")
            return False
            
    def increment_cache_miss(self, workflow_id: str) -> bool:
        try:
            if workflow_id not in self.miss_count:
                self.miss_count[workflow_id] = 1
            else:
                self.miss_count[workflow_id] += 1
            return True
        except Exception as e:
            logger.error(f"Error incrementing cache miss for {workflow_id}: {str(e)}")
            return False
            
    def get_cache_stats(self, workflow_id: str) -> Dict[str, Any]:
        stats = {
            'hit_count': self.hit_count.get(workflow_id, 0),
            'miss_count': self.miss_count.get(workflow_id, 0),
            'total_requests': self.hit_count.get(workflow_id, 0) + self.miss_count.get(workflow_id, 0),
            'strategy': self.strategies.get(workflow_id),
            'ttl': self.ttls.get(workflow_id),
            'compression': self.compression_settings.get(workflow_id, True)
        }
        
        if stats['total_requests'] > 0:
            stats['hit_rate'] = stats['hit_count'] / stats['total_requests']
        else:
            stats['hit_rate'] = 0.0
            
        return stats
        
    def should_evict_workflow(self, workflow_id: str, current_size: int) -> bool:
        try:
            strategy = self.strategies.get(workflow_id)
            if not strategy:
                return True
                
            priority = self._get_strategy_priority(strategy)
            
            if total_size >= self.max_cache_size:
                if priority == 'high':
                    return False
                else:
                    return True
                    
            return False
            
        except Exception as e:
            logger.error(f"Error checking if workflow {workflow_id} should be evicted: {str(e)}")
            return True
            
    def increment_priority_score(self, workflow_id: str) -> bool:
        try:
            strategy = self.strategies.get(workflow_id)
            if strategy:
                current_priority = self._get_strategy_priority(strategy)
                priority_levels = {'realtime': 3, 'aggressive': 2, 'balanced': 1, 'conservative': 0}
                
                if current_priority < 3:
                    new_priority = priority_levels[priority_levels[workflow_id]] + 1 if current_priority < 3 else current_priority
                    # In a real implementation, we would update the priority in the cache
                    logger.info(f"Incremented priority for workflow {workflow_id}")
            return True
        except Exception as e:
            logger.error(f"Error incrementing priority for {workflow_id}: {str(e)}")
            return False
            
    def get_workflow_age(self, workflow_id: str) -> Optional[int]:
        try:
            created_time = self.created_at.get(workflow_id)
            if created_time:
                age_timedelta = datetime.now() - created_time
                return int(age_timedelta.total_seconds())
            return None
        except Exception as e:
            logger.error(f"Error getting age for workflow {workflow_id}: {str(e)}")
            return None
            
    def get_workflow_last_hit_duration(self, workflow_id: str) -> Optional[int]:
        try:
            last_accessed = self.last_accessed.get(workflow_id)
            if last_accessed:
                duration_timedelta = datetime.now() - last_accessed
                return int(duration_timedelta.total_seconds())
            return None
        except Exception as e:
            logger.error(f"Error getting last hit duration for workflow {workflow_id}: {str(e)}")
            return None
            
    def get_workflows_by_priority(self, priority: int) -> List[str]:
        workflows = []
        for workflow_id, strategy in self.strategies.items():
            if self._get_strategy_priority(strategy) >= priority:
                workflows.append(workflow_id)
        return workflows
        
    def get_workflows_by_size(self, max_size: int) -> List[str]:
        workflows = []
        for workflow_id in self.strategies.keys():
            if len(workflows) < max_size:
                workflows.append(workflow_id)
        return workflows
        
    def invalidate_all_caches(self) -> int:
        invalidation_count = 0
        for workflow_id in list(self.strategies.keys()):
            try:
                self.strategies.pop(workflow_id, None)
                self.ttls.pop(workflow_id, None)
                self.compression_settings.pop(workflow_id, None)
                self.created_at.pop(workflow_id, None)
                self.last_accessed.pop(workflow_id, None)
                self.hit_count.pop(workflow_id, None)
                self.miss_count.pop(workflow_id, None)
                invalidation_count += 1
            except Exception as e:
                logger.error(f"Error invalidating cache for workflow {workflow_id}: {str(e)}")
                
        logger.info(f"Invalidated {invalidation_count} caches")
        return invalidation_count
        
    def cleanup_expired_workflows(self, max_age_seconds: int = 7200) -> int:
        expired_count = 0
        current_time = datetime.now()
        workflows_to_remove = []
        
        for workflow_id, created_time in self.created_at.items():
            if (current_time - created_time).total_seconds() > max_age_seconds:
                workflows_to_remove.append(workflow_id)
                
        for workflow_id in workflows_to_remove:
            try:
                self.strategies.pop(workflow_id, None)
                self.ttls.pop(workflow_id, None)
                self.compression_settings.pop(workflow_id, None)
                self.created_at.pop(workflow_id, None)
                self.last_accessed.pop(workflow_id, None)
                self.hit_count.pop(workflow_id, None)
                self.miss_count.pop(workflow_id, None)
                expired_count += 1
            except Exception as e:
                logger.error(f"Error cleaning up expired workflow {workflow_id}: {str(e)}")
                
        logger.info(f"Cleaned up {expired_count} expired workflows")
        return expired_count
        
    def get_all_workflows(self) -> List[str]:
        return list(self.strategies.keys())
        
    def get_active_workflows(self) -> List[str]:
        current_time = datetime.now()
        active_workflows = []
        
        for workflow_id, last_accessed in self.last_accessed.items():
            if last_accessed and (current_time - last_accessed).total_seconds() < 3600:
                active_workflows.append(workflow_id)
                
        return active_workflows
        
    def get_performance_summary(self) -> Dict[str, Any]:
        summary = {
            'total_workflows': len(self.strategies),
            'total_hits': sum(self.hit_count.values()),
            'total_misses': sum(self.miss_count.values()),
            'total_requests': sum(self.hit_count.values()) + sum(self.miss_count.values()),
            'overall_hit_rate': 0.0,
            'average_ttl': 0,
            'oldest_workflow': None,
            'newest_workflow': None
        }
        
        if summary['total_requests'] > 0:
            summary['overall_hit_rate'] = summary['total_hits'] / summary['total_requests']
            
        if self.ttls:
            valid_ttls = [ttl for ttl in self.ttls.values() if ttl > 0]
            if valid_ttls:
                summary['average_ttl'] = sum(valid_ttls) / len(valid_ttls)
                
        if self.created_at:
            created_times = list(self.created_at.values())
            summary['oldest_workflow'] = min(created_times).isoformat()
            summary['newest_workflow'] = max(created_times).isoformat()
            
        return summary
        
    def get_cache_strategy_distribution(self) -> Dict[str, int]:
        distribution = {}
        for strategy in self.strategies.values():
            distribution[strategy] = distribution.get(strategy, 0) + 1
        return distribution
        
    def migrate_workflow(self, source_workflow_id: str, target_workflow_id: str) -> bool:
        try:
            if not self.is_workflow_cached(source_workflow_id):
                logger.warning(f"Source workflow {source_workflow_id} not found for migration")
                return False
                
            strategy = self.strategies.get(source_workflow_id)
            ttl = self.ttls.get(source_workflow_id)
            compression = self.compression_settings.get(source_workflow_id, True)
            created_time = self.created_at.get(source_workflow_id)
            last_accessed = self.last_accessed.get(source_workflow_id)
            hit_count = self.hit_count.get(source_workflow_id, 0)
            miss_count = self.miss_count.get(source_workflow_id, 0)
            
            self.strategies[target_workflow_id] = strategy
            self.ttls[target_workflow_id] = ttl
            self.compression_settings[target_workflow_id] = compression
            if created_time:
                self.created_at[target_workflow_id] = created_time
            if last_accessed:
                self.last_accessed[target_workflow_id] = last_accessed
            self.hit_count[target_workflow_id] = hit_count
            self.miss_count[target_workflow_id] = miss_count
            
            self.strategies.pop(source_workflow_id, None)
            self.ttls.pop(source_workflow_id, None)
            self.compression_settings.pop(source_workflow_id, None)
            self.created_at.pop(source_workflow_id, None)
            self.last_accessed.pop(source_workflow_id, None)
            self.hit_count.pop(source_workflow_id, None)
            self.miss_count.pop(source_workflow_id, None)
            
            logger.info(f"Migrated workflow {source_workflow_id} to {target_workflow_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error migrating workflow {source_workflow_id} to {target_workflow_id}: {str(e)}")
            return False
            
    def _get_strategy_priority(self, strategy: str) -> int:
        priority_map = {
            'realtime': 3,
            'aggressive': 2,
            'balanced': 1,
            'conservative': 0
        }
        return priority_map.get(strategy, 1)