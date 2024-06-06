from typing import Dict, List, Optional, Any, Callable, Set
from enum import Enum
import asyncio
import time
from dataclasses import dataclass, field
from datetime import datetime
import logging

from .workflow import Workflow, WorkflowStatus
from .workflow_status import WorkflowExecutionStatus, TaskStatus
from .queue_manager import QueueManager
from .performance_monitor import PerformanceMonitor
from .resource_manager import ResourceManager
from ..monitoring.workflow_metrics import WorkflowMetricsCollector
from .performance_monitor import ExecutionMetrics

logger = logging.getLogger(__name__)

class TaskPriority(Enum):
    CRITICAL = 1
    HIGH = 2
    NORMAL = 3
    LOW = 4

@dataclass
class TaskExecutionContext:
    task_id: str
    workflow_id: str
    task_data: Dict[str, Any]
    dependencies: Set[str]
    execution_start: datetime = field(default_factory=datetime.now)
    execution_end: Optional[datetime] = None
    metrics: ExecutionMetrics = field(default_factory=ExecutionMetrics)

class WorkflowExecutor:
    def __init__(self, 
                 queue_manager: QueueManager,
                 performance_monitor: PerformanceMonitor,
                 resource_manager: ResourceManager,
                 metrics_collector: WorkflowMetricsCollector):
        self.queue_manager = queue_manager
        self.performance_monitor = performance_monitor
        self.resource_manager = resource_manager
        self.metrics_collector = metrics_collector
        self.active_tasks: Dict[str, TaskExecutionContext] = {}
        self.completed_tasks: Dict[str, TaskExecutionContext] = {}
        
    async def execute_workflow(self, 
                              workflow: Workflow,
                              context: Optional[Dict[str, Any]] = None) -> WorkflowStatus:
        """Execute a complete workflow from start to finish"""
        start_time = time.time()
        logger.info(f"Starting workflow execution: {workflow.id}")
        
        try:
            workflow.status = WorkflowStatus.EXECUTING
            workflow.start_time = datetime.now()
            
            context = context or {}
            execution_plan = self._build_execution_plan(workflow)
            
            await self._execute_tasks_sequentially(workflow, execution_plan, context)
            
            await self._handle_workflow_completion(workflow, start_time)
            
            return WorkflowStatus.COMPLETED
            
        except Exception as e:
            logger.error(f"Workflow execution failed: {str(e)}")
            await self._handle_workflow_failure(workflow, str(e))
            return WorkflowStatus.FAILED

    def _build_execution_plan(self, workflow: Workflow) -> List[TaskExecutionContext]:
        """Analyze workflow dependencies and build execution order"""
        execution_order = []
        task_queue = asyncio.PriorityQueue()
        
        for task in workflow.tasks.values():
            dependencies_met = set(task.dependencies).issubset(workflow.completed_tasks.keys())
            priority = self._assign_task_priority(task)
            
            if dependencies_met:
                context = TaskExecutionContext(
                    task_id=task.id,
                    workflow_id=workflow.id,
                    task_data=task.config,
                    dependencies=task.dependencies
                )
                task_queue.put_nowait((priority, context))
            
        while not task_queue.empty():
            _, task_context = task_queue.get_nowait()
            execution_order.append(task_context)
            
        return execution_order

    def _assign_task_priority(self, task) -> int:
        """Assign priority based on task type and dependencies"""
        if task.is_critical:
            return TaskPriority.CRITICAL.value
        elif task.has_retry:
            return TaskPriority.HIGH.value
        elif task.requires_special_resource:
            return TaskPriority.NORMAL.value
        else:
            return TaskPriority.LOW.value

    async def _execute_tasks_sequentially(self,
                                         workflow: Workflow,
                                         execution_plan: List[TaskExecutionContext],
                                         context: Dict[str, Any]):
        """Execute tasks in dependency order with resource management"""
        semaphore = asyncio.Semaphore(await self.resource_manager.get_max_concurrent_tasks())
        
        for task_context in execution_plan:
            async with semaphore:
                await self._execute_single_task(workflow, task_context, context)

    async def _execute_single_task(self,
                                  workflow: Workflow,
                                  context: TaskExecutionContext,
                                  global_context: Dict[str, Any]):
        """Execute a single task with error handling and metrics tracking"""
        logger.info(f"Executing task {context.task_id} in workflow {workflow.id}")
        
        try:
            task_context.execution_start = datetime.now()
            
            await self.performance_monitor.start_task_monitoring(context.task_id, context.workflow_id)
            
            resource_spec = await self._prepare_task_resources(context)
            
            result = await self._run_task_with_resources(
                workflow, context, resource_spec, global_context
            )
            
            context.execution_end = datetime.now()
            context.metrics.execution_duration = (context.execution_end - context.execution_start).total_seconds()
            
            await self._handle_task_completion(workflow, context, result)
            
        except Exception as e:
            logger.error(f"Task {context.task_id} failed: {str(e)}")
            await self._handle_task_failure(workflow, context, str(e))

    async def _prepare_task_resources(self, context: TaskExecutionContext) -> Dict[str, Any]:
        """Prepare required resources for task execution"""
        return await self.resource_manager.allocate_resources(
            task_id=context.task_id,
            task_config=context.task_data
        )

    async def _run_task_with_resources(self,
                                      workflow: Workflow,
                                      context: TaskExecutionContext,
                                      resource_spec: Dict[str, Any],
                                      global_context: Dict[str, Any]) -> Dict[str, Any]:
        """Run task with allocated resources and performance tracking"""
        start_time = time.time()
        
        try:
            result = await self._execute_task_logic(
                workflow, context, resource_spec, global_context
            )
            
            execution_metrics = self.performance_monitor.get_task_metrics(context.task_id)
            context.metrics.tokens_processed = execution_metrics.get('tokens_processed', 0)
            context.metrics.inference_time = execution_metrics.get('inference_time', 0)
            
            return result
            
        finally:
            execution_time = time.time() - start_time
            await self.performance_monitor.complete_task_monitoring(context.task_id)

    async def _execute_task_logic(self,
                                 workflow: Workflow,
                                 context: TaskExecutionContext,
                                 resource_spec: Dict[str, Any],
                                 global_context: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the actual task logic with resource allocation"""
        resource_manager = resource_spec.get('resource_manager')
        if resource_manager:
            result = await resource_manager.execute_task(context.task_data)
        else:
            result = {
                'status': 'error',
                'message': 'No resource manager provided',
                'task_data': context.task_data
            }
        
        return result

    async def _handle_task_completion(self,
                                     workflow: Workflow,
                                     context: TaskExecutionContext,
                                     result: Dict[str, Any]):
        """Handle successful task completion"""
        task = workflow.tasks[context.task_id]
        task.result = result
        task.status = TaskStatus.COMPLETED
        workflow.completed_tasks[context.task_id] = True
        
        await self.performance_monitor.record_task_success(context.task_id)
        await self.metrics_collector.record_task_completion(workflow, context, result)
        
        logger.info(f"Task {context.task_id} completed successfully")

    async def _handle_task_failure(self,
                                  workflow: Workflow,
                                  context: TaskExecutionContext,
                                  error: str):
        """Handle task execution failure with retry logic"""
        task = workflow.tasks[context.task_id]
        
        if task.retry_count < task.max_retries:
            task.retry_count += 1
            logger.info(f"Retrying task {context.task_id} (attempt {task.retry_count})")
            await self._retry_task(workflow, context)
        else:
            task.status = TaskStatus.FAILED
            await self.metrics_collector.record_task_failure(workflow, context, error)
            logger.error(f"Task {context.task_id} failed after {task.max_retries} attempts: {error}")

    async def _retry_task(self, workflow: Workflow, context: TaskExecutionContext):
        """Re-queue a failed task for retry"""
        retry_context = TaskExecutionContext(
            task_id=context.task_id,
            workflow_id=context.workflow_id,
            task_data=context.task_data,
            dependencies=context.dependencies
        )
        
        await self.queue_manager.add_task(retry_context)
        await self.metrics_collector.record_retry(workflow, context)

    async def _handle_workflow_completion(self, workflow: Workflow, start_time: float):
        """Handle successful workflow completion"""
        workflow.status = WorkflowStatus.COMPLETED
        workflow.end_time = datetime.now()
        workflow.duration = workflow.end_time - workflow.start_time
        
        end_time = time.time()
        performance_metrics = await self.performance_monitor.get_workflow_metrics(workflow.id)
        
        if performance_metrics:
            workflow.metrics = {
                'total_tasks': len(workflow.tasks),
                'successful_tasks': len([t for t in workflow.tasks.values() if t.status == TaskStatus.COMPLETED]),
                'failed_tasks': len([t for t in workflow.tasks.values() if t.status == TaskStatus.FAILED]),
                'duration': end_time - start_time,
                'tokens_per_second': performance_metrics.get('tokens_per_second', 0),
                'cost_estimate': performance_metrics.get('cost_estimate', 0)
            }

    async def _handle_workflow_failure(self, workflow: Workflow, error: str):
        """Handle workflow execution failure"""
        workflow.status = WorkflowStatus.FAILED
        workflow.error_message = error
        workflow.end_time = datetime.now()
        
        logger.error(f"Workflow {workflow.id} failed: {error}")

    def get_queue_status(self) -> Dict[str, int]:
        """Get current queue status"""
        return self.queue_manager.get_queue_status()

    async def cancel_workflow(self, workflow_id: str) -> bool:
        """Attempt to cancel a running workflow"""
        workflow = getattr(self, f'workflows_{workflow_id}', None)
        if workflow and workflow.status == WorkflowStatus.EXECUTING:
            workflow.status = WorkflowStatus.CANCELLED
            return True
        return False

    def get_active_tasks(self) -> List[TaskExecutionContext]:
        """Get list of currently active tasks"""
        return list(self.active_tasks.values())

    def get_completed_tasks(self, limit: Optional[int] = None) -> List[TaskExecutionContext]:
        """Get recently completed tasks"""
        if limit:
            return list(self.completed_tasks.values())[-limit:]
        return list(self.completed_tasks.values())