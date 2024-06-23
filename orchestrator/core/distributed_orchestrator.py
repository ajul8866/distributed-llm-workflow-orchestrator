import asyncio
import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import time

from .workflow import Workflow
from .workflow_status import WorkflowStatus
from .workflow_scheduler import WorkflowScheduler, SchedulingStrategy
from .failover_manager import FailoverManager, FailoverLevel
from .queue_manager import QueueManager
from .resource_manager import ResourceManager
from .workflow_executor import WorkflowExecutor
from .performance_monitor import PerformanceMonitor
from ..providers.llm_providers import LLMProvider
from ..providers.config import ProviderConfig
from ..monitoring.workflow_metrics import WorkflowMetricsCollector
from ..monitoring.performance_analyzer import PerformanceAnalyzer

logger = logging.getLogger(__name__)

@dataclass
class DistributedOrchestratorConfig:
    max_concurrent_workflows: int = 100
    scheduling_strategy: str = "round_robin"
    failover_level: str = "explicit_switch"
    health_check_interval: int = 30
    enable_performance_optimization: bool = True
    auto_scale_enabled: bool = False

class DistributedOrchestrator:
    def __init__(self, config: DistributedOrchestratorConfig):
        self.config = config
        self.workflows: Dict[str, Workflow] = {}
        self.active_executions: Dict[str, bool] = {}
        self.start_time = time.time()
        
        self.performance_monitor = PerformanceMonitor()
        self.performance_analyzer = PerformanceAnalyzer()
        self.metrics_collector = WorkflowMetricsCollector()
        
        self.queue_manager = QueueManager(max_size=config.max_concurrent_workflows)
        self.resource_manager = ResourceManager()
        self.workflow_executor = WorkflowExecutor()
        
        self.scheduler = WorkflowScheduler(self.performance_monitor)
        self.failover_manager = FailoverManager(
            scheduler=self.scheduler,
            performance_monitor=self.performance_monitor,
            failover_level=FailoverLevel(config.failover_level)
        )
        
        self._initialization_complete = False
        self._shutdown_event = asyncio.Event()
        
        logger.info("Distributed orchestrator initialized with config")
    
    async def initialize(self) -> None:
        if self._initialization_complete:
            return
        
        try:
            await self._initialize_providers()
            await self._initialize_components()
            await self._start_health_monitoring()
            
            self._initialization_complete = True
            logger.info("Distributed orchestrator fully initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize distributed orchestrator: {e}")
            raise
    
    async def _initialize_providers(self) -> None:
        provider_configs = ProviderConfig.get_all_configs()
        
        for config in provider_configs:
            provider = await LLMProvider.create(config)
            self.scheduler.register_provider(provider)
            logger.info(f"Initialized provider: {config.name}")
    
    async def _initialize_components(self) -> None:
        await self.queue_manager.initialize()
        await self.resource_manager.initialize()
        await self.workflow_executor.initialize()
        
        self.scheduler.set_scheduling_strategy(SchedulingStrategy(self.config.scheduling_strategy))
        
        logger.info("All orchestrator components initialized")
    
    async def _start_health_monitoring(self) -> None:
        tasks = []
        for provider_name in self.scheduler.providers.keys():
            tasks.append(self.failover_manager.monitor_provider_health(provider_name))
        
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
    
    async def submit_workflow(self, workflow: Workflow) -> str:
        if not self._initialization_complete:
            raise RuntimeError("Orchestrator not initialized")
        
        workflow_id = workflow.id
        
        try:
            await workflow.validate()
            self.workflows[workflow_id] = workflow
            
            self.active_executions[workflow_id] = True
            
            await self.metrics_collector.start_collecting(workflow_id)
            
            execution_id = await self.scheduler.schedule_workflow(workflow)
            
            self.performance_monitor.record_workflow_submission(workflow_id)
            
            logger.info(f"Submitted workflow {workflow_id} for execution")
            
        except Exception as e:
            self.active_executions.pop(workflow_id, None)
            logger.error(f"Failed to submit workflow {workflow_id}: {e}")
            raise
        
        return execution_id
    
    async def execute_workflow(self, workflow: Workflow) -> WorkflowStatus:
        if not self._initialization_complete:
            raise RuntimeError("Orchestrator not initialized")
        
        execution_id = await self.submit_workflow(workflow)
        
        try:
            status = await self.workflow_executor.execute_workflow(workflow, execution_id)
        except Exception as e:
            self.performance_monitor.record_workflow_failure(workflow.id)
            raise
        
        self.metrics_collector.stop_collecting(workflow.id)
        
        return status
    
    async def cancel_workflow(self, workflow_id: str) -> bool:
        if workflow_id not in self.workflows:
            return False
        
        try:
            workflow = self.workflows[workflow_id]
            
            if workflow_id in self.active_executions:
                success = await self.workflow_executor.cancel_workflow(workflow)
                
                if success:
                    self.workflows.pop(workflow_id)
                    self.active_executions.pop(workflow_id)
                    logger.info(f"Cancelled workflow {workflow_id}")
                
                return success
            
        except Exception as e:
            logger.error(f"Failed to cancel workflow {workflow_id}: {e}")
            return False
        
        return False
    
    async def get_workflow_status(self, workflow_id: str) -> Optional[WorkflowStatus]:
        workflow = self.workflows.get(workflow_id)
        if not workflow:
            return None
        
        current_status = workflow.status
        
        if workflow_id in self.active_executions:
            performance_metrics = self.performance_monitor.get_workflow_metrics(workflow_id)
            
            optimized_status = WorkflowStatus(
                id=workflow_id,
                status=current_status.status,
                progress=current_status.progress,
                metadata={
                    **current_status.metadata,
                    **performance_metrics
                }
            )
            
            return optimized_status
        
        return current_status
    
    async def get_system_metrics(self) -> Dict[str, Any]:
        if not self._initialization_complete:
            return {"status": "not_initialized"}
        
        total_submitted = len(self.workflows)
        running = len(self.active_executions)
        failed = self.performance_monitor.get_total_failures()
        
        system_metrics = {
            "orchestrator_status": "active",
            "uptime_seconds": time.time() - self.start_time,
            "workflows": {
                "total_submitted": total_submitted,
                "running": running,
                "completed": self.performance_monitor.get_total_completed(),
                "failed": failed
            },
            "providers": self.scheduler.get_scheduling_metrics(),
            "failover_status": self.failover_manager.get_failover_status(),
            "resource_utilization": self.resource_manager.get_utilization_metrics(),
            "queue_status": self.queue_manager.get_status(),
            "performance_optimization": {
                "auto_scale_enabled": self.config.auto_scale_enabled,
                "optimization_enabled": self.config.enable_performance_optimization,
                "analysis_enabled": True
            }
        }
        
        return system_metrics
    
    async def get_workflow_performance_analysis(self, workflow_id: str) -> Dict[str, Any]:
        if not self.performance_monitor.has_workflow_metrics(workflow_id):
            return {"error": "No metrics available for this workflow"}
        
        metrics = self.performance_monitor.get_workflow_metrics(workflow_id)
        analysis = self.performance_analyzer.analyze_workflow_performance(metrics)
        
        return analysis
    
    async def run_optimization_pass(self) -> None:
        if not self.config.enable_performance_optimization:
            return
        
        try:
            analysis_results = await self.performance_analyzer.run_system_analysis(
                self.performance_monitor,
                self.resource_manager
            )
            
            if analysis_results:
                await self._apply_optimizer_recommendations(analysis_results)
                
                logger.info("Optimization pass completed")
        
        except Exception as e:
            logger.error(f"Error during optimization pass: {e}")
    
    async def _apply_optimizer_recommendations(self, recommendations: Dict[str, Any]) -> None:
        if recommendations.get("SchedulingStrategyChanged"):
            new_strategy = recommendations["SchedulingStrategyChanged"]
            self.scheduler.set_scheduling_strategy(SchedulingStrategy(new_strategy))
        
        if recommendations.get("ProviderLoadBalancingUpdated"):
            provider_loads = recommendations["ProviderLoadBalancingUpdated"]
            for provider_name, load_data in provider_loads.items():
                logger.info(f"Load balancing updated for {provider_name}: {load_data}")
        
        if recommendations.get("FailoverRulesModified"):
            rule_changes = recommendations["FailoverRulesModified"]
            for change in rule_changes:
                logger.info(f"Failover rule change: {change}")
    
    async def start(self) -> None:
        await self.initialize()
        
        tasks = [
            asyncio.create_task(self.queue_manager.process_workflows()),
            asyncio.create_task(self.resource_manager.monitor_resources()),
            asyncio.create_task(self.metrics_collector.background_collection()),
            asyncio.create_task(self.auto_scaling_loop()) if self.config.auto_scale_enabled else None
        ]
        
        active_tasks = [task for task in tasks if task is not None]
        
        try:
            await asyncio.gather(*active_tasks)
        except asyncio.CancelledError:
            logger.info("Orchestrator shutdown requested")
        except Exception as e:
            logger.error(f"Unhandled error in orchestrator: {e}")
    
    async def auto_scaling_loop(self) -> None:
        while not self._shutdown_event.is_set():
            try:
                await self.resource_manager.auto_scale()
                await asyncio.sleep(60)  # Check every minute
            except Exception as e:
                logger.error(f"Error in auto scaling loop: {e}")
                await asyncio.sleep(60)
    
    async def shutdown(self) -> None:
        logger.info("Starting orchestrator shutdown")
        self._shutdown_event.set()
        
        tasks = [
            self.queue_manager.shutdown(),
            self.resource_manager.shutdown(),
            self.metrics_collector.shutdown(),
            self.workflow_executor.shutdown()
        ]
        
        await asyncio.gather(*tasks, return_exceptions=True)
        
        logger.info("Orchestrator shutdown complete")
