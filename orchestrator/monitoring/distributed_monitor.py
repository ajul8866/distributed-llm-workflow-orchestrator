from typing import Dict, List, Optional, Any
import asyncio
import logging
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor

from orchestrator.core.workflow_metrics import WorkflowMetrics
from orchestrator.core.performance_optimizer import PerformanceOptimizer
from orchestrator.core.workflow_cache import WorkflowCache
from orchestrator.core.distributed_orchestrator import DistributedOrchestrator

logger = logging.getLogger(__name__)

class DistributedMonitor:
    """
    Monitors and manages distributed workflow execution across multiple nodes.
    Provides centralized monitoring with node-specific insights and coordinated optimization.
    """
    
    def __init__(self, orchestrator: DistributedOrchestrator):
        self.orchestrator = orchestrator
        self.nodes = orchestrator.get_nodes()
        self.monitoring_tasks = {}
        self.node_metrics: Dict[str, WorkflowMetrics] = {}
        self.performance_optimizer = PerformanceOptimizer()
        self.workflow_cache = WorkflowCache()
        self.cache_performance = CachePerformanceAnalyzer()
        
        self.executor = ThreadPoolExecutor(max_workers=len(self.nodes) + 2)
        self.monitoring_interval = 30  # seconds
        
        logger.info(f"Initialized DistributedMonitor for {len(self.nodes)} nodes")
    
    async def start_monitoring(self):
        """Start continuous monitoring of all distributed nodes."""
        logger.info("Starting distributed workflow monitoring")
        
        # Start monitoring for each node
        for node_id in self.nodes:
            task = asyncio.create_task(self._monitor_node(node_id))
            self.monitoring_tasks[node_id] = task
        
        # Start cache optimization monitoring
        cache_task = asyncio.create_task(self._monitor_cache_performance())
        self.monitoring_tasks['cache_optimizer'] = cache_task
        
        # Start metrics aggregation
        metrics_task = asyncio.create_task(self._aggregate_metrics())
        self.monitoring_tasks['metrics_aggregator'] = metrics_task
    
    async def _monitor_node(self, node_id: str):
        """Monitor a specific node and collect metrics."""
        logger.info(f"Starting monitoring for node: {node_id}")
        
        while node_id in self.nodes:
            try:
                node_metrics = await self._collect_node_metrics(node_id)
                self.node_metrics[node_id] = node_metrics
                
                # Check for performance issues
                await self._analyze_node_performance(node_id, node_metrics)
                
                await asyncio.sleep(self.monitoring_interval)
                
            except Exception as e:
                logger.error(f"Error monitoring node {node_id}: {e}")
                await self._handle_node_failure(node_id)
                break
        
        logger.warning(f"Stopped monitoring for node: {node_id}")
    
    async def _collect_node_metrics(self, node_id: str) -> WorkflowMetrics:
        """Collect comprehensive metrics from a specific node."""
        try:
            node_info = self.orchestrator.get_node_info(node_id)
            
            # Collect CPU metrics
            cpu_usage = node_info.get('cpu_usage', 0)
            
            # Collect memory metrics
            memory_info = node_info.get('memory_info', {})
            memory_usage = memory_info.get('used', 0)
            memory_total = memory_info.get('total', 1000000000)  # 1GB default
            memory_percent = (memory_usage / memory_total) * 100 if memory_total > 0 else 0
            
            # Collect workflow metrics
            active_workflows = len(self.orchestrator.get_active_workflows(node_id))
            pending_workflows = len(self.orchestrator.get_pending_workflows(node_id))
            
            # Create metrics object
            metrics = WorkflowMetrics(
                node_id=node_id,
                timestamp=datetime.now(),
                cpu_usage=cpu_usage,
                memory_usage=memory_usage,
                memory_percent=memory_percent,
                active_workflows=active_workflows,
                pending_workflows=pending_workflows
            )
            
            return metrics
            
        except Exception as e:
            logger.error(f"Failed to collect metrics for node {node_id}: {e}")
            raise
    
    async def _analyze_node_performance(self, node_id: str, metrics: WorkflowMetrics):
        """Analyze node performance and trigger optimizations if needed."""
        try:
            # Check CPU usage threshold (80%)
            if metrics.cpu_usage > 80:
                logger.warning(f"High CPU usage on node {node_id}: {metrics.cpu_usage}%")
                await self._optimize_node_workload(node_id)
            
            # Check memory usage threshold (85%)
            if metrics.memory_percent > 85:
                logger.warning(f"High memory usage on node {node_id}: {metrics.memory_percent}%")
                await self._optimize_node_memory(node_id)
            
            # Check if node is overloaded
            if metrics.active_workflows > 10:
                logger.warning(f"Node {node_id} overloaded with {metrics.active_workflows} active workflows")
                await self._redistribute_workflows(node_id)
                
        except Exception as e:
            logger.error(f"Performance analysis failed for node {node_id}: {e}")
    
    async def _optimize_node_workload(self, node_id: str):
        """Optimize workload distribution for an overloaded node."""
        try:
            logger.info(f"Optimizing workload for overloaded node: {node_id}")
            
            # Get active workflows on the node
            active_workflows = self.orchestrator.get_active_workflows(node_id)
            
            # Find less loaded nodes for redistribution
            candidates = [nid for nid in self.nodes if nid != node_id and 
                         len(self.orchestrator.get_active_workflows(nid)) < 5]
            
            # Redistribute workflows if possible
            if candidates:
                for workflow_id in list(active_workflows)[:3]:  # Redistribute top 3
                    if workflow_id in candidates:
                        await self.orchestrator.migrate_workflow(workflow_id, node_id, candidates[0])
                        logger.info(f"Migrated workflow {workflow_id} from {node_id} to {candidates[0]}")
            
        except Exception as e:
            logger.error(f"Workload optimization failed for node {node_id}: {e}")
    
    async def _optimize_node_memory(self, node_id: str):
        """Optimize memory usage on a node."""
        try:
            logger.info(f"Optimizing memory for node: {node_id}")
            
            # Clear workflow caches on the node
            await self._clear_node_workflow_cache(node_id)
            
            # Trigger garbage collection if supported
            await self.orchestrator.run_node_command(node_id, 'gc')
            
        except Exception as e:
            logger.error(f"Memory optimization failed for node {node_id}: {e}")
    
    async def _redistribute_workflows(self, node_id: str):
        """Redistribute workflows from an overloaded node."""
        try:
            logger.info(f"Redistributing workflows from overloaded node: {node_id}")
            
            # Identify workflows that can be moved
            overloaded_workflows = self.orchestrator.get_active_workflows(node_id)
            
            # Find suitable target nodes
            targets = [nid for nid in self.nodes if nid != node_id and 
                      len(self.orchestrator.get_active_workflows(nid)) < 8]
            
            if targets:
                for workflow_id in list(overloaded_workflows):
                    if workflow_id not in targets:
                        try:
                            await self.orchestrator.migrate_workflow(workflow_id, node_id, targets[0])
                            logger.info(f"Redistributed workflow {workflow_id} from {node_id} to {targets[0]}")
                        except Exception as e:
                            logger.error(f"Failed to redistribute workflow {workflow_id}: {e}")
                            break
            
        except Exception as e:
            logger.error(f"Workflow redistribution failed for node {node_id}: {e}")
    
    async def _monitor_cache_performance(self):
        """Monitor cache performance across all nodes."""
        logger.info("Starting cache performance monitoring")
        
        while True:
            try:
                await self.cache_performance.analyze_cache_performance(self.nodes)
                await asyncio.sleep(self.monitoring_interval * 2)
            except Exception as e:
                logger.error(f"Cache monitoring error: {e}")
                await asyncio.sleep(self.monitoring_interval)
    
    async def _aggregate_metrics(self):
        """Aggregate metrics from all nodes for analysis."""
        logger.info("Starting metrics aggregation")
        
        while True:
            try:
                aggregated_metrics = self._create_aggregated_metrics()
                await self._analyze_aggregated_metrics(aggregated_metrics)
                await asyncio.sleep(self.monitoring_interval * 3)
            except Exception as e:
                logger.error(f"Metrics aggregation error: {e}")
                await asyncio.sleep(self.monitoring_interval)
    
    def _create_aggregated_metrics(self) -> Dict[str, Any]:
        """Create aggregated metrics from all node metrics."""
        total_nodes = len(self.node_metrics)
        total_active_workflows = sum(
            metrics.active_workflows for metrics in self.node_metrics.values()
        )
        total_memory_usage = sum(
            metrics.memory_usage for metrics in self.node_metrics.values()
        )
        total_cpu_usage = sum(
            metrics.cpu_usage for metrics in self.node_metrics.values()
        )
        
        return {
            'timestamp': datetime.now(),
            'total_nodes': total_nodes,
            'total_active_workflows': total_active_workflows,
            'total_memory_usage': total_memory_usage,
            'average_cpu_usage': total_cpu_usage / total_nodes if total_nodes > 0 else 0,
            'average_memory_percent': total_memory_usage / total_nodes if total_nodes > 0 else 0
        }
    
    async def _analyze_aggregated_metrics(self, metrics: Dict[str, Any]):
        """Analyze aggregated metrics to detect system-wide issues."""
        try:
            # Check if system is approaching capacity
            if metrics['average_cpu_usage'] > 75:
                logger.warning(f"System approaching CPU capacity: {metrics['average_cpu_usage']:.1f}%")
                await self._optimize_system_resources()
            
            # Check workflow density
            if metrics['total_active_workflows'] > len(self.nodes) * 5:
                logger.warning(f"High workflow density: {metrics['total_active_workflows']} active workflows")
                await self._optimize_workflow_distribution()
            
        except Exception as e:
            logger.error(f"Aggregated metrics analysis error: {e}")
    
    async def _optimize_system_resources(self):
        """Optimize system-wide resources."""
        logger.info("Optimizing system-wide resources")
        
        # Trigger cache optimization
        await self.workflow_cache.optimize_all_caches(self.nodes)
        
        # Rebalance workload across nodes
        await self._rebalance_system_workloads()
    
    async def _rebalance_system_workloads(self):
        """Rebalance workloads across the entire system."""
        try:
            logger.info("Rebalancing system workloads")
            
            # Get metrics for each node
            node_metrics = {}
            for node_id in self.nodes:
                node_metrics[node_id] = await self._collect_node_metrics(node_id)
            
            # Identify overloaded and underloaded nodes
            overloaded_nodes = []
            underloaded_nodes = []
            
            for node_id, metrics in node_metrics.items():
                if metrics.active_workflows > 10:
                    overloaded_nodes.append(node_id)
                elif metrics.active_workflows < 3:
                    underloaded_nodes.append(node_id)
            
            # Rebalance workflows
            if overloaded_nodes and underloaded_nodes:
                for overloaded in overloaded_nodes:
                    for underloaded in underloaded_nodes:
                        if len(overloaded_nodes) > 0 and len(underloaded_nodes) > 0:
                            # Migrate one workflow from overloaded to underloaded
                            workflows_to_migrate = self.orchestrator.get_active_workflows(overloaded)
                            if workflows_to_migrate:
                                workflow_id = list(workflows_to_migrate)[0]
                                await self.orchestrator.migrate_workflow(
                                    workflow_id, overloaded, underloaded
                                )
                                logger.info(f"Rebalanced workflow from {overloaded} to {underloaded}")
                                
                                # Clean up lists
                                overloaded_nodes.remove(overloaded)
                                underloaded_nodes.remove(underloaded)
                                break
                                
        except Exception as e:
            logger.error(f"System resource rebalance error: {e}")
    
    async def _optimize_workflow_distribution(self):
        """Optimize workflow distribution across nodes."""
        try:
            logger.info("Optimizing workflow distribution")
            
            # Analyze current distribution
            distribution = {}
            total_workflows = 0
            
            for node_id in self.nodes:
                active_count = len(self.orchestrator.get_active_workflows(node_id))
                pending_count = len(self.orchestrator.get_pending_workflows(node_id))
                distribution[node_id] = active_count + pending_count
                total_workflows += distribution[node_id]
            
            # Identify overloaded nodes
            overloaded_nodes = [nid for nid, count in distribution.items() 
                              if count > total_workflows / len(self.nodes) * 1.5]
            
            # Optimize based on workload patterns
            for node_id in overloaded_nodes:
                await self._optimize_node_workload(node_id)
                
        except Exception as e:
            logger.error(f"Workflow distribution optimization error: {e}")
    
    async def _handle_node_failure(self, node_id: str):
        """Handle node failure and redistribute workloads."""
        logger.warning(f"Handling node failure for: {node_id}")
        
        try:
            # Migrate active workflows to healthy nodes
            active_workflows = self.orchestrator.get_active_workflows(node_id)
            healthy_nodes = [nid for nid in self.nodes if nid != node_id and not 
                           await self.orchestrator.is_node_healthy(nid)]
            
            for workflow_id in list(active_workflows):
                if healthy_nodes:
                    target_node = healthy_nodes[0]
                    await self.orchestrator.migrate_workflow(workflow_id, node_id, target_node)
                    logger.info(f"Migrated workflow {workflow_id} from failed node {node_id} to {target_node}")
            
            # Remove the failed node from the list
            if node_id in self.nodes:
                self.nodes.remove(node_id)
            
            # Clean up node metrics
            if node_id in self.node_metrics:
                del self.node_metrics[node_id]
                
        except Exception as e:
            logger.error(f"Node failure handling error for {node_id}: {e}")
    
    async def cleanup(self):
        """Clean up monitoring resources."""
        logger.info("Cleaning up distributed monitor")
        
        # Cancel monitoring tasks
        for task in self.monitoring_tasks.values():
            task.cancel()
        
        # Wait for tasks to complete
        await asyncio.gather(*self.monitoring_tasks.values(), return_exceptions=True)
        
        # Shutdown thread pool
        self.executor.shutdown(wait=True)


class CachePerformanceAnalyzer:
    """Analyzes cache performance and identifies optimization opportunities."""
    
    def __init__(self):
        self.cache_hit_rate_threshold = 0.8
        self.cache_miss_rate_threshold = 0.2
    
    async def analyze_cache_performance(self, nodes: List[str]):
        """Analyze cache performance across all nodes."""
        for node_id in nodes:
            try:
                node_cache_performance = await self._get_node_cache_performance(node_id)
                await self._analyze_node_cache_performance(node_id, node_cache_performance)
            except Exception as e:
                logger.error(f"Cache performance analysis failed for node {node_id}: {e}")
    
    async def _get_node_cache_performance(self, node_id: str) -> Dict[str, Any]:
        """Get cache performance metrics from a node."""
        # This would interface with the actual cache monitoring system
        # For now, return mock data
        return {
            'hit_rate': 0.85,
            'miss_rate': 0.15,
            'average_response_time': 0.001,
            'cache_utilization': 0.75,
            'memory_used_gb': 0.5
        }
    
    async def _analyze_node_cache_performance(self, node_id: str, performance: Dict[str, Any]):
        """Analyze cache performance for a specific node."""
        hit_rate = performance['hit_rate']
        
        if hit_rate < self.cache_hit_rate_threshold:
            logger.warning(f"Low cache hit rate on {node_id}: {hit_rate:.2%}")
            # Trigger cache optimization
            await self._optimize_node_cache(node_id)
        elif hit_rate > 0.95:
            logger.info(f"Excellent cache hit rate on {node_id}: {hit_rate:.2%}")
        
        # Check for memory usage
        memory_used = performance['memory_used_gb']
        if memory_used > 0.8:
            logger.warning(f"High cache memory usage on {node_id}: {memory_used}GB")
    
    async def _optimize_node_cache(self, node_id: str):
        """Optimize cache on a specific node."""
        logger.info(f"Optimizing cache on node {node_id}")
        # Implementation would trigger cache eviction and warming policies
    
    async def generate_optimization_report(self) -> Dict[str, Any]:
        """Generate a comprehensive cache optimization report."""
        report = {
            'timestamp': datetime.now(),
            'performance_summary': {},
            'optimization_recommendations': []
        }
        return report