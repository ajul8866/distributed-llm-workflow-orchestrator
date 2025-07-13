import asyncio
import logging
from typing import Dict, List, Optional, Any, Tuple
from concurrent.futures import ThreadPoolExecutor
import time

from .workflow_executor import WorkflowExecutor
from .workflow_scheduler import WorkflowScheduler
from .resource_manager import ResourceManager
from .failover_manager import FailoverManager
from .performance_optimizer import PerformanceOptimizer
from .workflow_metrics_collector import WorkflowMetricsCollector
from ..providers import LLMProviderManager
from ..providers.config import ProviderConfig
from ..monitoring.distributed_monitor import DistributedMonitor

logger = logging.getLogger(__name__)


class DistributedOrchestrator:
    """Advanced distributed orchestrator with intelligent load balancing and failover capabilities."""
    
    def __init__(
        self,
        provider_configs: Dict[str, ProviderConfig],
        num_workers: int = 4,
        enable_monitoring: bool = True,
        enable_caching: bool = True
    ):
        self.provider_configs = provider_configs
        self.provider_manager = LLMProviderManager(provider_configs)
        self.resource_manager = ResourceManager()
        self.failover_manager = FailoverManager(self.provider_manager)
        self.optimizer = PerformanceOptimizer()
        self.metrics_collector = WorkflowMetricsCollector()
        
        self.deployment_strategy = self._determine_deployment_strategy()
        self.workflow_scheduler = WorkflowScheduler(
            self.resource_manager,
            self.deployment_strategy,
            num_workers=num_workers
        )
        self.workflow_executor = WorkflowExecutor(
            self.provider_manager,
            self.failover_manager,
            self.metrics_collector,
            enable_caching=enable_caching
        )
        
        self.running_workflows: Dict[str, Dict[str, Any]] = {}
        self.global_metrics: Dict[str, Any] = {
            'total_workflows': 0,
            'successful_runs': 0,
            'failed_runs': 0,
            'average_latency': 0.0,
            'cost_per_workflow': 0.0
        }
        
        self.distributed_monitor = DistributedMonitor() if enable_monitoring else None
        
        self.executor = ThreadPoolExecutor(max_workers=num_workers)
        
        self._validate_configuration()
    
    def _determine_deployment_strategy(self) -> str:
        """Determine the optimal deployment strategy based on available resources."""
        available_resources = self.resource_manager.get_available_resources()
        
        if available_resources.get('gpus', 0) > 0:
            return 'gpu_optimized'
        elif available_resources.get('cpu_cores', 0) >= 8:
            return 'cpu_optimized'
        else:
            return 'memory_constrained'
    
    def _validate_configuration(self):
        """Validate that all necessary configuration is available."""
        if not self.provider_configs:
            raise ValueError("At least one LLM provider configuration is required")
        
        for provider_name, config in self.provider_configs.items():
            if not hasattr(config, 'model') or not config.model:
                raise ValueError(f"Provider {provider_name} must specify a model")
    
    async def execute_workflow(
        self,
        workflow_id: str,
        workflow_spec: Dict[str, Any],
        priority: int = 5,
        timeout: Optional[int] = None
    ) -> Dict[str, Any]:
        """Execute a workflow with intelligent load balancing and failover."""
        start_time = time.time()
        
        try:
            logger.info(f"Starting execution of workflow {workflow_id}")
            
            if workflow_id in self.running_workflows:
                raise ValueError(f"Workflow {workflow_id} is already running")
            
            self.running_workflows[workflow_id] = {
                'status': 'running',
                'priority': priority,
                'start_time': start_time,
                'timeout': timeout
            }
            
            if self.distributed_monitor:
                self.distributed_monitor.register_workflow(workflow_id, start_time)
            
            scheduled_nodes = await self.workflow_scheduler.schedule_workflow(workflow_spec)
            
            results = await self.workflow_executor.execute_workflow(
                workflow_id=workflow_id,
                scheduled_nodes=scheduled_nodes,
                timeout=timeout
            )
            
            execution_time = time.time() - start_time
            total_cost = await self._calculate_workflow_cost(workflow_spec)
            
            final_result = {
                'workflow_id': workflow_id,
                'status': 'completed',
                'results': results,
                'execution_time': execution_time,
                'total_cost': total_cost,
                'timestamp': time.time()
            }
            
            self.global_metrics['total_workflows'] += 1
            self.global_metrics['successful_runs'] += 1
            self.global_metrics['average_latency'] = self._calculate_moving_average(
                self.global_metrics['average_latency'],
                execution_time,
                self.global_metrics['successful_runs']
            )
            self.global_metrics['cost_per_workflow'] = self._calculate_moving_average(
                self.global_metrics['cost_per_workflow'],
                total_cost,
                self.global_metrics['successful_runs']
            )
            
            self._update_deployment_strategy()
            
            logger.info(f"Successfully completed workflow {workflow_id} in {execution_time:.2f}s")
            
        except Exception as e:
            logger.error(f"Failed to execute workflow {workflow_id}: {str(e)}")
            execution_time = time.time() - start_time
            
            final_result = {
                'workflow_id': workflow_id,
                'status': 'failed',
                'error': str(e),
                'execution_time': execution_time,
                'timestamp': time.time()
            }
            
            self.global_metrics['failed_runs'] += 1
            
            await self.failover_manager.handle_failure(workflow_id, e)
        
        finally:
            self.running_workflows.pop(workflow_id, None)
            
        if self.distributed_monitor:
            self.distributed_monitor.complete_workflow(workflow_id, final_result['status'])
        
        return final_result
    
    async def submit_workflows(self, workflows: List[Dict[str, Any]]) -> List[str]:
        """Submit multiple workflows for parallel execution."""
        async_tasks = []
        
        for workflow in workflows:
            task = self.execute_workflow(
                workflow_id=workflow['id'],
                workflow_spec=workflow['spec'],
                priority=workflow.get('priority', 5),
                timeout=workflow.get('timeout')
            )
            async_tasks.append(task)
        
        results = await asyncio.gather(*async_tasks)
        
        workflow_ids = [result['workflow_id'] for result in results]
        logger.info(f"Successfully submitted {len(workflow_ids)} workflows for execution")
        
        return workflow_ids
    
    async def get_workflow_status(self, workflow_id: str) -> Dict[str, Any]:
        """Get the current status of a workflow."""
        if workflow_id not in self.running_workflows:
            return {'workflow_id': workflow_id, 'status': 'not_found'}
        
        return self.running_workflows[workflow_id]
    
    async def get_orchestrator_metrics(self) -> Dict[str, Any]:
        """Get comprehensive metrics about the orchestrator's performance."""
        current_resources = self.resource_manager.get_current_resources()
        
        metrics = {
            'global_metrics': self.global_metrics.copy(),
            'current_resources': current_resources,
            'running_workflows': len(self.running_workflows),
            'deployment_strategy': self.deployment_strategy,
            'providers_status': self.provider_manager.get_provider_status()
        }
        
        if self.distributed_monitor:
            metrics['distributed_monitor'] = self.distributed_monitor.get_monitor_metrics()
        
        return metrics
    
    async def optimize_deployment(self) -> Dict[str, Any]:
        """Optimize deployment strategy based on current workload patterns."""
        optimization_results = {
            'current_strategy': self.deployment_strategy,
            'recommendations': [],
            'metrics_before': self.global_metrics.copy(),
            'metrics_after': None
        }
        
        recommendations = await self.optimizer.generate_recommendations(self.global_metrics)
        optimization_results['recommendations'] = recommendations
        
        if recommendations:
            self._apply_recommendations(recommendations)
            optimization_results['metrics_after'] = self.global_metrics.copy()
        
        return optimization_results
    
    async def _calculate_workflow_cost(self, workflow_spec: Dict[str, Any]) -> float:
        """Calculate the estimated cost of a workflow execution."""
        total_cost = 0.0
        
        for node in workflow_spec.get('nodes', []):
            provider = node.get('provider', 'default')
            model = node.get('model', 'default')
            node_count = node.get('count', 1)
            
            per_node_cost = self.provider_configs.get(provider, {}).get('pricing', {}).get(model, 0.01)
            total_cost += per_node_cost * node_count
        
        return total_cost
    
    def _calculate_moving_average(self, current_avg: float, new_value: float, count: int) -> float:
        """Calculate a moving average with improved precision."""
        if count == 1:
            return new_value
        
        return (current_avg * (count - 1) + new_value) / count
    
    def _update_deployment_strategy(self):
        """Update the deployment strategy based on performance trends."""
        current_resources = self.resource_manager.get_available_resources()
        
        if current_resources.get('gpus', 0) > 0 and self.deployment_strategy != 'gpu_optimized':
            self.deployment_strategy = 'gpu_optimized'
            logger.info("Optimized deployment strategy: GPU optimized")
        elif current_resources.get('cpu_cores', 0) >= 8 and self.deployment_strategy != 'cpu_optimized':
            self.deployment_strategy = 'cpu_optimized'
            logger.info("Optimized deployment strategy: CPU optimized")
    
    def _apply_recommendations(self, recommendations: List[Dict[str, Any]]):
        """Apply optimization recommendations to the orchestrator."""
        for recommendation in recommendations:
            action = recommendation.get('action')
            parameters = recommendation.get('parameters', {})
            
            if action == 'increase_workers':
                self.workflow_scheduler.update_workers(parameters.get('count', 1))
            elif action == 'switch_provider':
                self.provider_manager.switch_primary_provider(parameters.get('provider'))
            elif action == 'enable_feature':
                feature = parameters.get('feature')
                if feature == 'caching':
                    self.workflow_executor.enable_caching()
                elif feature == 'monitoring':
                    if not self.distributed_monitor:
                        self.distributed_monitor = DistributedMonitor()
            
            logger.info(f"Applied optimization recommendation: {action}")
    
    async def close(self):
        """Clean up resources and shutdown the orchestrator."""
        logger.info("Shutting down DistributedOrchestrator")
        
        if self.distributed_monitor:
            await self.distributed_monitor.shutdown()
        
        self.executor.shutdown(wait=True)
        await self.workflow_executor.cleanup()
        
        logger.info("DistributedOrchestrator shutdown complete")