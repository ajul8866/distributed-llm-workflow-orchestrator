from typing import Dict, Any, Optional, List
from datetime import datetime
from enum import Enum
from dataclasses import dataclass, asdict
import json
from pathlib import Path

from orchestrator.core.workflow_metrics import WorkflowMetrics
from orchestrator.monitoring.performance_analyzer import PerformanceAnalyzer


class MetricType(Enum):
    WORKFLOW_START = "workflow_start"
    WORKFLOW_END = "workflow_end"
    TASK_START = "task_start"
    TASK_END = "task_end"
    ERROR_OCCURRED = "error_occurred"
    RESOURCE_ALLOCATION = "resource_allocation"
    LOAD_BALANCING = "load_balancing"
    FAILOVER_EVENT = "failover_event"


@dataclass
class MetricEvent:
    metric_type: MetricType
    timestamp: datetime
    workflow_id: Optional[str] = None
    task_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class WorkflowMetricsCollector:
    """
    Centralized metrics collector for capturing and storing workflow execution metrics.
    Handles aggregation, persistence, and retrieval of performance data.
    """
    
    def __init__(self, storage_path: str = "metrics_data"):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(exist_ok=True)
        
        self._current_metrics: Dict[str, List[MetricEvent]] = {}
        self._aggregated_metrics: Dict[str, Dict[str, Any]] = {}
        self._performance_analyzer = PerformanceAnalyzer()
        
    def record_event(self, event: MetricEvent) -> None:
        """Record a single metric event and update relevant metrics."""
        if event.workflow_id not in self._current_metrics:
            self._current_metrics[event.workflow_id] = []
        
        self._current_metrics[event.workflow_id].append(event)
        self._update_aggregated_metrics(event)
        
    def record_workflow_start(self, workflow_id: str, **kwargs) -> None:
        """Record workflow start event."""
        event = MetricEvent(
            metric_type=MetricType.WORKFLOW_START,
            timestamp=datetime.now(),
            workflow_id=workflow_id,
            metadata=kwargs
        )
        self.record_event(event)
        
    def record_workflow_end(self, workflow_id: str, success: bool = True, **kwargs) -> None:
        """Record workflow completion event."""
        event = MetricEvent(
            metric_type=MetricType.WORKFLOW_END,
            timestamp=datetime.now(),
            workflow_id=workflow_id,
            metadata={**kwargs, "success": success}
        )
        self.record_event(event)
        
    def record_task_start(self, workflow_id: str, task_id: str, **kwargs) -> None:
        """Record task start event."""
        event = MetricEvent(
            metric_type=MetricType.TASK_START,
            timestamp=datetime.now(),
            workflow_id=workflow_id,
            task_id=task_id,
            metadata=kwargs
        )
        self.record_event(event)
        
    def record_task_end(self, workflow_id: str, task_id: str, success: bool = True, **kwargs) -> None:
        """Record task completion event."""
        event = MetricEvent(
            metric_type=MetricType.TASK_END,
            timestamp=datetime.now(),
            workflow_id=workflow_id,
            task_id=task_id,
            metadata={**kwargs, "success": success}
        )
        self.record_event(event)
        
    def record_error(self, workflow_id: str, task_id: Optional[str] = None, **kwargs) -> None:
        """Record error occurrence event."""
        event = MetricEvent(
            metric_type=MetricType.ERROR_OCCURRED,
            timestamp=datetime.now(),
            workflow_id=workflow_id,
            task_id=task_id,
            metadata=kwargs
        )
        self.record_event(event)
        
    def record_load_balancing(self, workflow_id: str, source_node: str, target_node: str, **kwargs) -> None:
        """Record load balancing event."""
        event = MetricEvent(
            metric_type=MetricType.LOAD_BALANCING,
            timestamp=datetime.now(),
            workflow_id=workflow_id,
            metadata={
                "source_node": source_node,
                "target_node": target_node,
                **kwargs
            }
        )
        self.record_event(event)
        
    def record_failover_event(self, workflow_id: str, failed_component: str, failover_target: str, **kwargs) -> None:
        """Record failover event."""
        event = MetricEvent(
            metric_type=MetricType.FAILOVER_EVENT,
            timestamp=datetime.now(),
            workflow_id=workflow_id,
            metadata={
                "failed_component": failed_component,
                "failover_target": failover_target,
                **kwargs
            }
        )
        self.record_event(event)
        
    def _update_aggregated_metrics(self, event: MetricEvent) -> None:
        """Update aggregated metrics based on new event."""
        key = f"{event.metric_type.value}:{event.workflow_id}"
        
        if key not in self._aggregated_metrics:
            self._aggregated_metrics[key] = {
                "event_count": 0,
                "first_occurrence": event.timestamp,
                "last_occurrence": event.timestamp,
                "success_rate": 0.0,
                "average_duration": 0.0,
                "total_cost": 0.0,
                "node_distribution": {},
                "error_patterns": [],
                "performance_trends": []
            }
        
        metrics = self._aggregated_metrics[key]
        metrics["event_count"] += 1
        metrics["last_occurrence"] = event.timestamp
        
        if event.metadata and "success" in event.metadata:
            metrics["success_rate"] = self._calculate_success_rate(metrics["event_count"], event.metadata["success"])
            
    def _calculate_success_rate(self, total_events: int, successful_events: int) -> float:
        """Calculate success rate from event data."""
        if total_events == 0:
            return 0.0
        return (successful_events / total_events) * 100
        
    def get_workflow_metrics(self, workflow_id: str) -> Optional[WorkflowMetrics]:
        """Retrieve complete metrics for a specific workflow."""
        events = self._current_metrics.get(workflow_id, [])
        if not events:
            return None
            
        return self._performance_analyzer.analyze_workflow(workflow_id, events)
        
    def get_system_metrics(self) -> Dict[str, Any]:
        """Retrieve aggregated system-wide metrics."""
        total_workflows = len(self._current_metrics)
        total_events = sum(len(events) for events in self._current_metrics.values())
        
        active_workflows = sum(1 for events in self._current_metrics.values() if any(
            event.metric_type in [
                MetricType.WORKFLOW_START,
                MetricType.TASK_START
            ] for event in events
        ))
        
        completed_workflows = sum(1 for events in self._current_metrics.values() if any(
            event.metric_type == MetricType.WORKFLOW_END for event in events
        ))
        
        avg_duration_per_task = self._calculate_avg_task_duration()
        
        return {
            "total_workflows": total_workflows,
            "active_workflows": active_workflows,
            "completed_workflows": completed_workflows,
            "total_events": total_events,
            "avg_task_duration": avg_duration_per_task,
            "aggregated_metrics": self._aggregated_metrics
        }
        
    def _calculate_avg_task_duration(self) -> float:
        """Calculate average task duration across all workflows."""
        total_durations = []
        
        for events in self._current_metrics.values():
            task_starts = {}
            task_ends = {}
            
            for event in events:
                if event.task_id and event.metric_type in [
                    MetricType.TASK_START,
                    MetricType.TASK_END
                ]:
                    if event.metric_type == MetricType.TASK_START:
                        task_starts[event.task_id] = event.timestamp
                    elif event.metric_type == MetricType.TASK_END and event.task_id in task_starts:
                        duration = (event.timestamp - task_starts[event.task_id]).total_seconds()
                        total_durations.append(duration)
                        del task_starts[event.task_id]
        
        return sum(total_durations) / len(total_durations) if total_durations else 0.0
        
    def export_metrics(self, workflow_id: Optional[str] = None) -> str:
        """Export metrics to JSON format."""
        if workflow_id:
            data = {
                "workflow_metrics": asdict(self.get_workflow_metrics(workflow_id)) if self.get_workflow_metrics(workflow_id) else {},
                "collected_at": datetime.now().isoformat()
            }
        else:
            export_data = {
                "system_metrics": self.get_system_metrics(),
                "collected_at": datetime.now().isoformat()
            }
            
            events_data = {}
            for wid, events in self._current_metrics.items():
                events_data[wid] = [asdict(event) for event in events]
            export_data["raw_events"] = events_data
            
            data = export_data
            
        filename = f"metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        if workflow_id:
            filename += f"_{workflow_id}"
        filename += ".json"
        
        filepath = self.storage_path / filename
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2, default=str)
            
        return str(filepath)
        
    def get_metric_history(self, workflow_id: str, metric_types: Optional[List[MetricType]] = None) -> List[MetricEvent]:
        """Get historical metric events for a workflow filtered by type."""
        events = self._current_metrics.get(workflow_id, [])
        
        if not metric_types:
            return events
            
        return [
            event for event in events
            if event.metric_type in metric_types
        ]
        
    def clear_metrics(self, workflow_id: Optional[str] = None) -> None:
        """Clear metrics for specific workflow or all workflows."""
        if workflow_id:
            if workflow_id in self._current_metrics:
                del self._current_metrics[workflow_id]
                del self._aggregated_metrics[f"*_*{workflow_id}"]
        else:
            self._current_metrics.clear()
            self._aggregated_metrics.clear()
