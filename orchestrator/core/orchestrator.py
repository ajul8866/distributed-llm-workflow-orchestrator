"""Main workflow orchestrator implementation."""

import asyncio
import logging
import time
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor

from orchestrator.core.workflow import Workflow, WorkflowStep
from orchestrator.providers.registry import ProviderRegistry
from orchestrator.monitoring.monitoring import WorkflowMonitor
from orchestrator.exceptions import OrchestratorError, ValidationError, ExecutionError

logger = logging.getLogger(__name__)


@dataclass
class OrchestratorConfig:
    """Configuration for the workflow orchestrator."""
    max_workers: int = 4
    retry_attempts: int = 3
    retry_delay: float = 1.0
    timeout: float = 300.0
    enable_monitoring: bool = True
    enable_caching: bool = True


class WorkflowOrchestrator:
    """Main orchestrator class for managing distributed LLM workflows."""
    
    def __init__(self, config: Optional[OrchestratorConfig] = None):
        """Initialize the orchestrator with configuration."""
        self.config = config or OrchestratorConfig()
        self.provider_registry = ProviderRegistry()
        self.monitor = WorkflowMonitor() if self.config.enable_monitoring else None
        self._cache = {} if self.config.enable_caching else None
        self._running_workflows: Dict[str, Workflow] = {}
        self._executor = ThreadPoolExecutor(max_workers=self.config.max_workers)
        
        logger.info(f"Initialized WorkflowOrchestrator with {self.config.max_workers} workers")
    
    async def orchestrate(
        self, 
        workflow: Workflow,
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Execute a workflow with dependency resolution and parallel execution."""
        if not isinstance(workflow, Workflow):
            raise ValidationError(f"Expected Workflow instance, got {type(workflow)}")
        
        if workflow.id in self._running_workflows:
            raise OrchestratorError(f"Workflow {workflow.id} is already running")
        
        if self.monitor:
            await self.monitor.start_workflow(workflow)
        
        try:
            self._running_workflows[workflow.id] = workflow
            
            # Validate workflow
            await self._validate_workflow(workflow)
            
            # Execute workflow steps
            result = await self._execute_workflow(workflow, context or {})
            
            if self.monitor:
                await self.monitor.complete_workflow(workflow.id, result)
            
            logger.info(f"Successfully completed workflow {workflow.id}")
            return result
            
        except Exception as e:
            if self.monitor:
                await self.monitor.fail_workflow(workflow.id, str(e))
            logger.error(f"Workflow {workflow.id} failed: {e}")
            raise
        finally:
            self._running_workflows.pop(workflow.id, None)
    
    async def _validate_workflow(self, workflow: Workflow) -> None:
        """Validate workflow structure and dependencies."""
        if not workflow.steps:
            raise ValidationError("Workflow has no steps")
        
        # Check for circular dependencies
        visited = set()
        visiting = set()
        
        def check_cycle(step: WorkflowStep) -> None:
            if step.id in visiting:
                raise ValidationError(f"Circular dependency detected: {step.id}")
            if step.id not in visited:
                visiting.add(step.id)
                for dep_id in step.dependencies:
                    dep_step = workflow.get_step(dep_id)
                    if dep_step:
                        check_cycle(dep_step)
                visiting.remove(step.id)
                visited.add(step.id)
        
        for step in workflow.steps:
            check_cycle(step)
    
    async def _execute_workflow(
        self, 
        workflow: Workflow, 
        context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute workflow steps in correct dependency order."""
        results = {}
        step_results = {}
        
        # Group steps by dependency level
        dependency_graph = self._build_dependency_graph(workflow)
        
        while dependency_graph:
            # Find steps with no remaining dependencies
            ready_steps = []
            for step_id, step_info in dependency_graph.items():
                if not step_info['dependencies']:
                    ready_steps.append(step_id)
            
            if not ready_steps:
                raise ExecutionError("Deadlock detected: circular dependency in workflow")
            
            # Execute ready steps in parallel
            tasks = []
            for step_id in ready_steps:
                step = workflow.get_step(step_id)
                task = asyncio.create_task(
                    self._execute_step(step, context, results, step_results)
                )
                tasks.append(task)
            
            step_results = await asyncio.gather(*tasks)
            
            # Update results and dependency graph
            for step_id, result in zip(ready_steps, step_results):
                results[step_id] = result
                if step_id in dependency_graph:
                    del dependency_graph[step_id]
                
                # Update dependencies for downstream steps
                for downstream_id in workflow.get_downstream_steps(step_id):
                    if downstream_id in dependency_graph:
                        dependency_graph[downstream_id]['dependencies'].remove(step_id)
        
        return results
    
    def _build_dependency_graph(self, workflow: Workflow) -> Dict[str, Dict[str, Any]]:
        """Build dependency graph for workflow steps."""
        graph = {}
        
        for step in workflow.steps:
            graph[step.id] = {
                'step': step,
                'dependencies': list(step.dependencies)
            }
        
        return graph
    
    async def _execute_step(
        self,
        step: WorkflowStep,
        context: Dict[str, Any],
        global_results: Dict[str, Any],
        step_results: Dict[str, Any]
    ) -> Any:
        """Execute a single workflow step with retry logic."""
        for attempt in range(self.config.retry_attempts):
            try:
                start_time = time.time()
                
                # Get provider for this step
                provider_name = step.provider
                provider = self.provider_registry.get_provider(provider_name)
                
                # Prepare step context
                step_context = context.copy()
                for key, value in step.input_params.items():
                    if isinstance(value, str) and value.startswith("context."):
                        context_key = value[9:]  # Remove "context." prefix
                        if context_key in context:
                            step_context[key] = context[context_key]
                        elif context_key in global_results:
                            step_context[key] = global_results[context_key]
                        elif key in step_defaults:
                            step_context[key] = step_defaults[key]
                
                # Execute step
                if asyncio.iscoroutinefunction(provider.execute):
                    result = await provider.execute(step.action, step_context)
                else:
                    loop = asyncio.get_event_loop()
                    with ThreadPoolExecutor() as executor:
                        result = await loop.run_in_executor(
                            executor, 
                            provider.execute, 
                            step.action, 
                            step_context
                        )
                
                execution_time = time.time() - start_time
                
                # Cache result if enabled
                if self._cache:
                    cache_key = f"{step.id}:{hash(frozenset(step_context.items()))}"
                    self._cache[cache_key] = result
                
                # Record performance metrics
                if self.monitor:
                    await self.monitor.record_step_execution(
                        step.id, 
                        execution_time, 
                        step.provider
                    )
                
                return result
                
            except Exception as e:
                if attempt < self.config.retry_attempts - 1:
                    logger.warning(f"Step {step.id} failed on attempt {attempt + 1}, retrying...")
                    await asyncio.sleep(self.config.retry_delay * (attempt + 1))
                else:
                    logger.error(f"Step {step.id} failed after {self.config.retry_attempts} attempts")
                    raise ExecutionError(f"Step {step.id} execution failed: {e}") from e
    
    def cancel_workflow(self, workflow_id: str) -> bool:
        """Cancel a running workflow."""
        if workflow_id not in self._running_workflows:
            return False
        
        workflow = self._running_workflows[workflow_id]
        workflow.status = "canceled"
        
        if self.monitor:
            self.monitor.cancel_workflow(workflow_id)
        
        logger.info(f"Cancelled workflow {workflow_id}")
        return True
    
    async def get_workflow_status(self, workflow_id: str) -> str:
        """Get the status of a workflow."""
        workflow = self._running_workflows.get(workflow_id)
        if not workflow:
            return "not_found"
        
        if self.monitor:
            return await self.monitor.get_workflow_status(workflow_id)
        
        return workflow.status
    
    def shutdown(self) -> None:
        """Shutdown the orchestrator and cleanup resources."""
        logger.info("Shutting down WorkflowOrchestrator")
        
        # Cancel all running workflows
        for workflow_id in list(self._running_workflows.keys()):
            self.cancel_workflow(workflow_id)
        
        # Shutdown executor
        self._executor.shutdown(wait=True)
        
        if self.monitor:
            self.monitor.shutdown()


# Default values for step context resolution
defaults = {
    "model": "gpt-3.5-turbo",
    "temperature": 0.7,
    "max_tokens": 1000,
    "timeout": 30.0
}