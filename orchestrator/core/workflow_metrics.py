from datetime import datetime
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict
from enum import Enum

from orchestrator.core.workflow_status import WorkflowStatus
from orchestrator.core.workflow_executor import WorkflowExecutor
from orchestrator.monitoring.performance_analyzer import PerformanceAnalyzer


class MetricType(Enum):
    TASK_EXECUTION = "task_execution"
    WORKFLOW_EXECUTION = "workflow_execution"
    RESOURCE_UTILIZATION = "resource_utilization"
    PERFORMANCE_METRIC = "performance_metric"
    COST_ANALYSIS = "cost_analysis"
    DEPENDENCY_GRAPHS = "dependency_graphs"


@dataclass
class TaskMetrics:
    task_id: str
    task_name: str
    llm_provider: str
    status: WorkflowStatus
    start_time: datetime
    end_time: Optional[datetime] = None
    duration: Optional[float] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cost: Optional[float] = None
    error_message: Optional[str] = None
    retry_count: int = 0
    dependencies_satisfied: bool = False
    resource_allocations: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.end_time and self.start_time:
            self.duration = (self.end_time - self.start_time).total_seconds()
        
        if self.resource_allocations is None:
            self.resource_allocations = {}


@dataclass
class WorkflowMetrics:
    workflow_id: str
    workflow_name: str
    status: WorkflowStatus
    start_time: datetime
    end_time: Optional[datetime] = None
    duration: Optional[float] = None
    total_tasks: int = 0
    completed_tasks: int = 0
    failed_tasks: int = 0
    pending_tasks: int = 0
    tasks: Dict[str, TaskMetrics] = None
    success_rate: float = 0.0
    average_task_duration: float = 0.0
    total_cost: float = 0.0
    resource_utilization: Dict[str, Any] = None
    dependency_analysis: Dict[str, Any] = None
    performance_bottlenecks: List[Dict[str, Any]] = None
    load_balancing_events: List[Dict[str, Any]] = None
    failover_events: List[Dict[str, Any]] = None
    
    def __post_init__(self):
        if self.tasks is None:
            self.tasks = {}
        
        if self.resource_utilization is None:
            self.resource_utilization = {}
        
        if self.dependency_analysis is None:
            self.dependency_analysis = {}
        
        if self.performance_bottlenecks is None:
            self.performance_bottlenecks = []
        
        if self.load_balancing_events is None:
            self.load_balancing_events = []
        
        if self.failover_events is None:
            self.failover_events = []
        
        self._calculate_derived_metrics()
        
    def _calculate_derived_metrics(self) -> None:
        """Calculate derived metrics from task data."""
        if not self.tasks:
            return
            
        self.total_tasks = len(self.tasks)
        self.completed_tasks = sum(1 for task in self.tasks.values() if task.status == WorkflowStatus.COMPLETED)
        self.failed_tasks = sum(1 for task in self.tasks.values() if task.status == WorkflowStatus.FAILED)
        self.pending_tasks = sum(1 for task in self.tasks.values() if task.status == WorkflowStatus.PENDING)
        
        durations = []
        costs = []
        
        for task in self.tasks.values():
            if task.duration:
                durations.append(task.duration)
            if task.cost:
                costs.append(task.cost)
                
        self.success_rate = (
            self.completed_tasks / self.total_tasks * 100 if self.total_tasks > 0 else 0
        )
        
        self.average_task_duration = (
            sum(durations) / len(durations) if durations else 0
        )
        
        self.total_cost = sum(costs) if costs else 0
        
    def add_task(self, task_id: str, task_name: str, llm_provider: str, start_time: datetime) -> TaskMetrics:
        """Add a new task to the workflow metrics."""
        task_metrics = TaskMetrics(
            task_id=task_id,
            task_name=task_name,
            llm_provider=llm_provider,
            status=WorkflowStatus.PENDING,
            start_time=start_time
        )
        self.tasks[task_id] = task_metrics
        return task_metrics
        
    def update_task_status(self, task_id: str, status: WorkflowStatus, end_time: Optional[datetime] = None, error_message: Optional[str] = None, **kwargs) -> None:
        """Update task status and any associated metrics."""
        if task_id not in self.tasks:
            return
            
        task = self.tasks[task_id]
        task.status = status
        
        if status == WorkflowStatus.COMPLETED and end_time:
            task.end_time = end_time
            task.duration = (end_time - task.start_time).total_seconds()
            
        if error_message:
            task.error_message = error_message
            task.retry_count += 1
            
        if kwargs:
            for key, value in kwargs.items():
                if hasattr(task, key):
                    setattr(task, key, value)
                    
    def calculate_failure_rate(self) -> float:
        """Calculate the failure rate for this workflow."""
        if self.total_tasks == 0:
            return 0.0
            
        failure_rate = (self.failed_tasks / self.total_tasks) * 100
        return round(failure_rate, 2)
        
    def get_task_statistics(self) -> Dict[str, Any]:
        """Get detailed statistics for all tasks in the workflow."""
        return {
            "total_tasks": self.total_tasks,
            "completed_tasks": self.completed_tasks,
            "failed_tasks": self.failed_tasks,
            "pending_tasks": self.pending_tasks,
            "success_rate": self.success_rate,
            "estimated_duration": self.duration,
            "estimated_cost": self.total_cost,
            "task_details": [
                {
                    "task_id": task_id,
                    "task_name": task.task_name,
                    "status": task.status.value,
                    "duration": task.duration,
                    "cost": task.cost,
                    "retry_count": task.retry_count,
                    "llm_provider": task.llm_provider
                }
                for task_id, task in self.tasks.items()
            ]
        }
        
    def get_performance_insights(self) -> Dict[str, Any]:
        """Get performance insights and recommendations."""
        insights = {
            "overall_health": self._assess_workflow_health(),
            "bottlenecks": self._identify_bottlenecks(),
            "recommendations": self._generate_recommendations(),
            "efficiency_metrics": self._calculate_efficiency_metrics(),
            "cost_analysis": self._analyze_cost_efficiency()
        }
        return insights
        
    def _assess_workflow_health(self) -> Dict[str, Any]:
        """Assess the overall health of the workflow."""
        health_score = 100
        
        # Deduct points for failures
        health_score -= self.failed_tasks * 10
        
        # Deduct points for poor success rate
        if self.success_rate < 100:
            health_score -= (100 - self.success_rate)
            
        # Deduct points for long duration
        if self.duration and self.duration > 300:  # 5 minutes
            health_score -= 20
            
        return {
            "health_score": max(0, health_score),
            "status": "healthy" if health_score > 80 else "degraded" if health_score > 50 else "unhealthy"
        }
        
    def _identify_bottlenecks(self) -> List[Dict[str, Any]]:
        """Identify performance bottlenecks in the workflow."""
        bottlenecks = []
        
        long_tasks = [
            {
                "task_id": task_id,
                "task_name": task.task_name,
                "duration": task.duration,
                "llm_provider": task.llm_provider
            }
            for task_id, task in self.tasks.items()
            if task.duration and task.duration > 60  # 1 minute threshold
        ]
        
        if long_tasks:
            bottlenecks.extend(long_tasks)
            
        return bottlenecks
        
    def _generate_recommendations(self) -> List[Dict[str, str]]:
        """Generate actionable recommendations."""
        recommendations = []
        
        if self.failed_tasks > 0:
            recommendations.append({
                "type": "failure_handling",
                "priority": "high",
                "recommendation": f"Address {self.failed_tasks} failed tasks to improve reliability"
            })
            
        if self.average_task_duration > 30:
            recommendations.append({
                "type": "performance_optimization",
                "priority": "medium",
                "recommendation": "Consider optimizing slower tasks or adjusting resource allocation"
            })
            
        if self.total_cost > 1000:  # Arbitrary high cost threshold
            recommendations.append({
                "type": "cost_optimization",
                "priority": "medium",
                "recommendation": "Review cost efficiency - current workflow cost is high"
            })
            
        if self.success_rate < 95:
            recommendations.append({
                "type": "reliability_improvement",
                "priority": "high",
                "recommendation": "Increase reliability through retry mechanisms or failover strategies"
            })
            
        return recommendations
        
    def _calculate_efficiency_metrics(self) -> Dict[str, Any]:
        """Calculate workflow efficiency metrics."""
        if not self.tasks:
            return {}
            
        avg_efficiency = 0
        efficiency_by_provider = {}
        
        for task in self.tasks.values():
            if task.duration and task.status == WorkflowStatus.COMPLETED:
                efficiency = 100 / task.duration  # Inverse of duration (higher is better)
                avg_efficiency += efficiency
                
                provider = task.llm_provider
                if provider not in efficiency_by_provider:
                    efficiency_by_provider[provider] = []
                efficiency_by_provider[provider].append(efficiency)
                
        avg_efficiency /= len(self.tasks)
        
        return {
            "average_efficiency": round(avg_efficiency, 2),
            "efficiency_by_provider": {
                provider: round(sum(effs) / len(effs), 2)
                for provider, effs in efficiency_by_provider.items()
            }
        }
        
    def _analyze_cost_efficiency(self) -> Dict[str, Any]:
        """Analyze cost efficiency of the workflow."""
        if not self.tasks:
            return {}
            
        total_cost = sum(task.cost or 0 for task in self.tasks.values())
        avg_cost_per_task = total_cost / len(self.tasks) if self.total_tasks > 0 else 0
        
        return {
            "total_cost": round(total_cost, 4),
            "average_cost_per_task": round(avg_cost_per_task, 4),
            "cost_distribution": {
                task.task_name: round(task.cost or 0, 4)
                for task in self.tasks.values()
            }
        }
