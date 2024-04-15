# Workflow status enumeration and related utilities
from enum import Enum
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from datetime import datetime


class WorkflowStatus(Enum):
    """Enumeration of workflow execution states."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    PAUSED = "paused"
    RETRYING = "retrying"
    
    def __str__(self):
        return self.value
    
    def __repr__(self):
        return f"WorkflowStatus.{self.name}"


STATUS_TRANSITIONS = {
    WorkflowStatus.PENDING: [WorkflowStatus.RUNNING, WorkflowStatus.CANCELLED],
    WorkflowStatus.RUNNING: [WorkflowStatus.COMPLETED, WorkflowStatus.FAILED, WorkflowStatus.CANCELLED],
    WorkflowStatus.COMPLETED: [],
    WorkflowStatus.FAILED: [WorkflowStatus.RETRYING, WorkflowStatus.CANCELLED],
    WorkflowStatus.CANCELLED: [],
    WorkflowStatus.PAUSED: [WorkflowStatus.RUNNING, WorkflowStatus.CANCELLED],
    WorkflowStatus.RETRYING: [WorkflowStatus.PENDING, WorkflowStatus.RUNNING, WorkflowStatus.CANCELLED]
}


class StatusManager:
    """Manages workflow status transitions and validation."""
    
    @staticmethod
    def can_transition(current_status: WorkflowStatus, new_status: WorkflowStatus) -> bool:
        """Check if a status transition is valid."""
        return new_status in STATUS_TRANSITIONS.get(current_status, [])
    
    @staticmethod
    def get_possible_transitions(current_status: WorkflowStatus) -> List[WorkflowStatus]:
        """Get all valid transitions from current status."""
        return STATUS_TRANSITIONS.get(current_status, [])
    
    @staticmethod
    def validate_status_transition(current_status: WorkflowStatus, 
                                 new_status: WorkflowStatus) -> tuple[bool, str]:
        """
        Validate a status transition.
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        if not StatusManager.can_transition(current_status, new_status):
            return False, f"Invalid transition from {current_status} to {new_status}"
        
        return True, ""
    
    @staticmethod
    def get_status_count(workflows: List['Workflow']) -> Dict[str, int]:
        """Get count of workflows by status."""
        counts = {}
        for status in WorkflowStatus:
            counts[status.name] = len([w for w in workflows if w.status == status])
        return counts


@dataclass
class WorkflowMetrics:
    """Metrics related to workflow execution."""
    workflow_id: str
    status: WorkflowStatus
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    execution_time: Optional[float] = None
    error_message: Optional[str] = None
    retry_count: int = 0
    
    @property
    def is_finished(self) -> bool:
        """Check if workflow execution has finished."""
        return self.status in [WorkflowStatus.COMPLETED, WorkflowStatus.FAILED, WorkflowStatus.CANCELLED]
    
    @property
    def duration(self) -> Optional[float]:
        """Get workflow duration if available."""
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return self.execution_time


def get_status_color(status: WorkflowStatus) -> str:
    """Get CSS color for a workflow status."""
    colors = {
        WorkflowStatus.PENDING: "#FFC107",
        WorkflowStatus.RUNNING: "#2196F3",
        WorkflowStatus.COMPLETED: "#4CAF50",
        WorkflowStatus.FAILED: "#F44336",
        WorkflowStatus.CANCELLED: "#9E9E9E",
        WorkflowStatus.PAUSED: "#FF9800",
        WorkflowStatus.RETRYING: "#E91E63"
    }
    return colors.get(status, "#616161")


def format_status_for_display(status: WorkflowStatus, 
                            show_duration: bool = True,
                            duration: Optional[float] = None) -> str:
    """Format status with time information for display."""
    base_text = f"Status: {status.value.title()}"
    
    if show_duration and duration:
        if duration < 1:
            time_text = f"({duration * 1000:.0f}ms)"
        else:
            time_text = f"({duration:.1f}s)"
        base_text += f" - {time_text}"
    
    return base_text