from typing import Dict, Any, Optional, List
import logging
import json
from orchestrator.core.workflow_cache import WorkflowCache
from orchestrator.monitoring.performance_analyzer import PerformanceAnalyzer

logger = logging.getLogger(__name__)

class WorkflowCacheOptimizer:
    def __init__(self):
        self.workflow_cache = WorkflowCache()
        self.performance_analyzer = PerformanceAnalyzer()
        self.default_ttl = 3600
        self.compression_enabled = True
        self.cache_strategies = {
            'aggressive': {
                'ttl': 1800,
                'compression': True,
                'max_size': 100,
                'priority': 'high'
            },
            'balanced': {
                'ttl': 3600,
                'compression': True,
                'max_size': 200,
                'priority': 'medium'
            },
            'conservative': {
                'ttl': 7200,
                'compression': False,
                'max_size': 50,
                'priority': 'low'
            },
            'realtime': {
                'ttl': 300,
                'compression': False,
                'max_size': 300,
                'priority': 'high'
            }
        }
        
    def get_cache_ttl(self, workflow_id: str) -> int:
        try:
            strategy = self.workflow_cache.get_cache_strategy(workflow_id)
            if strategy in self.cache_strategies:
                return self.cache_strategies[strategy]['ttl']
            
            priority = self._assess_workflow_priority(workflow_id)
            return self.cache_strategies[priority]['ttl']
            
        except Exception as e:
            logger.error(f"Error getting cache TTL for workflow {workflow_id}: {str(e)}")
            return self.default_ttl
            
    def get_default_ttl(self) -> int:
        return self.default_ttl
        
    def set_cache_ttl(self, workflow_id: str, ttl: int) -> bool:
        try:
            self._validate_ttl(ttl)
            self.workflow_cache.set_cache_ttl(workflow_id, ttl)
            logger.info(f"Set cache TTL for workflow {workflow_id} to {ttl} seconds")
            return True
        except Exception as e:
            logger.error(f"Error setting cache TTL: {str(e)}")
            return False
            
    def set_cache_strategy(self, workflow_id: str, strategy: str) -> bool:
        try:
            if strategy not in self.cache_strategies:
                raise ValueError(f"Invalid cache strategy: {strategy}")
                
            self.workflow_cache.set_cache_strategy(workflow_id, strategy)
            logger.info(f"Set cache strategy for workflow {workflow_id} to {strategy}")
            return True
        except Exception as e:
            logger.error(f"Error setting cache strategy: {str(e)}")
            return False
            
    def is_compression_enabled(self, workflow_id: str) -> bool:
        try:
            cache_strategy = self.workflow_cache.get_cache_strategy(workflow_id)
            if cache_strategy in self.cache_strategies:
                return self.cache_strategies[cache_strategy]['compression']
            
            return self.compression_enabled
        except Exception as e:
            logger.error(f"Error checking compression status for {workflow_id}: {str(e)}")
            return self.compression_enabled
            
    def set_compression_enabled(self, workflow_id: str, enabled: bool) -> bool:
        try:
            cache_strategy = self.workflow_cache.get_cache_strategy(workflow_id)
            if cache_strategy in self.cache_strategies:
                self.cache_strategies[cache_strategy]['compression'] = enabled
            else:
                self.compression_enabled = enabled
                
            logger.info(f"Compression {'enabled' if enabled else 'disabled'} for workflow {workflow_id}")
            return True
        except Exception as e:
            logger.error(f"Error setting compression: {str(e)}")
            return False
            
    def optimize_for_workflow_type(self, workflow_id: str, workflow_type: str) -> bool:
        try:
            if workflow_type == 'data_processing':
                self.set_cache_strategy(workflow_id, 'aggressive')
                self.set_compression_enabled(workflow_id, True)
                self.set_cache_ttl(workflow_id, 1800)
            elif workflow_type == 'compute_intensive':
                self.set_cache_strategy(workflow_id, 'realtime')
                self.set_compression_enabled(workflow_id, False)
                self.set_cache_ttl(workflow_id, 300)
            elif workflow_type == 'analytics':
                self.set_cache_strategy(workflow_id, 'balanced')
                self.set_compression_enabled(workflow_id, True)
                self.set_cache_ttl(workflow_id, 3600)
            elif workflow_type == 'batch_processing':
                self.set_cache_strategy(workflow_id, 'conservative')
                self.set_compression_enabled(workflow_id, False)
                self.set_cache_ttl(workflow_id, 7200)
            else:
                logger.warning(f"Unknown workflow type {workflow_type}, using default settings")
                
            logger.info(f"Optimized cache settings for workflow {workflow_id} (type: {workflow_type})")
            return True
        except Exception as e:
            logger.error(f"Error optimizing cache for workflow {workflow_id}: {str(e)}")
            return False
            
    def get_recommended_cache_size(self, workflow_id: str) -> int:
        try:
            cache_strategy = self.workflow_cache.get_cache_strategy(workflow_id)
            if cache_strategy in self.cache_strategies:
                return self.cache_strategies[cache_strategy]['max_size']
            
            priority = self._assess_workflow_priority(workflow_id)
            return self.cache_strategies[priority]['max_size']
        except Exception as e:
            logger.error(f"Error getting recommended cache size for {workflow_id}: {str(e)}")
            return 100
            
    def should_compress_data(self, workflow_id: str, data_size: int) -> bool:
        try:
            if not self.is_compression_enabled(workflow_id):
                return False
                
            max_size = self.get_recommended_cache_size(workflow_id)
            compression_ratio = 0.3
            
            if data_size * compression_ratio > max_size:
                return True
            
            return False
        except Exception as e:
            logger.error(f"Error checking if data should be compressed for {workflow_id}: {str(e)}")
            return False
            
    def get_cache_hit_probability(self, workflow_id: str) -> float:
        try:
            performance_data = self.performance_analyzer.get_workflow_metrics(workflow_id)
            total_runs = performance_data.get('total_executions', 1)
            successful_runs = performance_data.get('successful_executions', 0)
            
            if total_runs == 0:
                return 0.0
                
            cache_hit_rate = successful_runs / total_runs
            
            if cache_hit_rate > 0.8:
                return 0.9
            elif cache_hit_rate > 0.6:
                return 0.7
            elif cache_hit_rate > 0.4:
                return 0.5
            else:
                return 0.2
                
        except Exception as e:
            logger.error(f"Error getting cache hit probability for {workflow_id}: {str(e)}")
            return 0.5
            
    def get_optimal_query_parameters(self, workflow_id: str, query_params: Dict[str, Any]) -> Dict[str, Any]:
        try:
            cache_strategy = self.workflow_cache.get_cache_strategy(workflow_id)
            
            if cache_strategy == 'aggressive':
                query_params['ttl'] = 1800
                query_params['compression'] = True
                query_params['max_results'] = 100
            elif cache_strategy == 'realtime':
                query_params['ttl'] = 300
                query_params['compression'] = False
                query_params['max_results'] = 1000
            elif cache_strategy == 'conservative':
                query_params['ttl'] = 7200
                query_params['compression'] = False
                query_params['max_results'] = 10
            else:
                query_params['ttl'] = 3600
                query_params['compression'] = True
                query_params['max_results'] = 50
                
            return query_params
        except Exception as e:
            logger.error(f"Error getting optimal query parameters for {workflow_id}: {str(e)}")
            return query_params
            
    def _validate_ttl(self, ttl: int) -> None:
        if ttl <= 0:
            raise ValueError("TTL must be greater than 0")
        if ttl > 86400:
            raise ValueError("TTL cannot exceed 24 hours")
            
    def _assess_workflow_priority(self, workflow_id: str) -> str:
        try:
            cache_strategy = self.workflow_cache.get_cache_strategy(workflow_id)
            return cache_strategy if cache_strategy in self.cache_strategies else 'balanced'
        except Exception as e:
            logger.warning(f"Error assessing workflow priority: {str(e)}, using balanced")
            return 'balanced'
            
    def get_all_strategies(self) -> List[str]:
        return list(self.cache_strategies.keys())
        
    def update_strategy(self, strategy_name: str, config: Dict[str, Any]) -> bool:
        try:
            self._validate_config(config)
            self.cache_strategies[strategy_name] = config
            logger.info(f"Updated cache strategy: {strategy_name}")
            return True
        except Exception as e:
            logger.error(f"Error updating strategy {strategy_name}: {str(e)}")
            return False
            
    def _validate_config(self, config: Dict[str, Any]) -> None:
        required_keys = ['ttl', 'compression', 'max_size', 'priority']
        for key in required_keys:
            if key not in config:
                raise ValueError(f"Missing required config key: {key}")
                
        if config['ttl'] <= 0 or config['ttl'] > 86400:
            raise ValueError("TTL must be between 1 and 86400 seconds")
        if config['max_size'] <= 0:
            raise ValueError("Max size must be greater than 0")