"""Workflow and step definitions for orchestrator."""

import uuid
from typing import Dict, List, Any, Optional, Set
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class WorkflowStep:
    """Definition of a single step in a workflow."""
    
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""
    action: str = ""
    provider: str = ""
    
    # Input parameters that will be passed to the provider
    input_params: Dict[str, Any] = field(default_factory=dict)
    
    # Dependencies on other steps in the same workflow
    dependencies: Set[str] = field(default_factory=set)
    
    # Output parameters extracted from provider response
    output_params: List[str] = field(default_factory=list)
    
    # Timeout for this step in seconds
    timeout: Optional[float] = None
    
    # Retry configuration
    max_retries: int = 3
    retry_delay: float = 1.0
    
    # Metadata
    description: str = ""
    tags: List[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.utcnow)
    
    def __post_init__(self):
        """Validate step configuration."""
        if not self.name:
            self.name = self.action
        if not self.id:
            self.id = str(uuid.uuid4())
    
    def get_output_mapping(self) -> Dict[str, str]:
        """Get mapping from output parameters to context keys."""
        mapping = {}
        for param in self.output_params:
            # Default mapping: output param -> context key
            mapping[param] = param
        return mapping


@dataclass
class Workflow:
    """Definition of a complete workflow with multiple steps."""
    
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""
    description: str = ""
    
    # Steps in the workflow
    steps: List[WorkflowStep] = field(default_factory=list)
    
    # Global workflow configuration
    timeout: Optional[float] = None
    
    # Metadata
    created_by: str = ""
    tags: List[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    
    # Workflow metadata
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Validate workflow configuration."""
        if not self.name:
            self.name = self.description or "Unnamed Workflow"
        if not self.steps:
            raise ValueError("Workflow must have at least one step")
        
        # Auto-generate step IDs if not provided
        for step in self.steps:
            if not step.id:
                step.id = str(uuid.uuid4())
        
        self.updated_at = datetime.utcnow()
    
    def get_step(self, step_id: str) -> Optional[WorkflowStep]:
        """Get a step by its ID."""
        for step in self.steps:
            if step.id == step_id:
                return step
        return None
    
    def get_downstream_steps(self, step_id: str) -> List[str]:
        """Get all steps that depend on the given step."""
        downstream = []
        for step in self.steps:
            if step_id in step.dependencies:
                downstream.append(step.id)
        return downstream
    
    def validate(self) -> bool:
        """Validate the workflow structure."""
        try:
            # Check for circular dependencies
            visited = set()
            visiting = set()
            
            def check_cycle(step: WorkflowStep) -> None:
                if step.id in visiting:
                    return True  # Cycle detected
                if step.id in visited:
                    return False
                
                visiting.add(step.id)
                for dep_id in step.dependencies:
                    dep_step = self.get_step(dep_id)
                    if dep_step and check_cycle(dep_step):
                        return True
                visiting.remove(step.id)
                visited.add(step.id)
                return False
            
            for step in self.steps:
                if check_cycle(step):
                    return False
            
            return True
        except Exception:
            return False
    
    def get_execution_plan(self) -> List[List[WorkflowStep]]:
        """Get a plan of steps grouped by dependency level."""
        # Group steps by dependency level using topological sort
        in_degree = {}
        graph = {}
        
        # Initialize
        for step in self.steps:
            in_degree[step.id] = len(step.dependencies)
            graph[step.id] = step
            
            if step.id not in in_degree:
                in_degree[step.id] = 0
        
        # Find steps with no dependencies
        queue = []
        for step_id, degree in in_degree.items():
            if degree == 0:
                queue.append(step_id)
        
        execution_plan = []
        
        while queue:
            current_level = []
            next_queue = []
            
            for step_id in queue:
                current_level.append(graph[step_id])
                
                # Update dependencies of downstream steps
                for downstream_id in self.get_downstream_steps(step_id):
                    in_degree[downstream_id] -= 1
                    if in_degree[downstream_id] == 0:
                        next_queue.append(downstream_id)
            
            execution_plan.append(current_level)
            queue = next_queue
        
        return execution_plan
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert workflow to dictionary representation."""
        return {
            'id': self.id,
            'name': self.name,
            'description': self.description,
            'steps': [step.__dict__ for step in self.steps],
            'timeout': self.timeout,
            'created_by': self.created_by,
            'tags': self.tags,
            'created_at': self.created_at.isoformat(),
            'updated_at': self.updated_at.isoformat(),
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Workflow':
        """Create workflow from dictionary representation."""
        workflow = cls(
            id=data.get('id', str(uuid.uuid4())),
            name=data['name'],
            description=data.get('description', ''),
            timeout=data.get('timeout'),
            created_by=data.get('created_by', ''),
            tags=data.get('tags', []),
            metadata=data.get('metadata', {})
        )
        
        # Recreate steps
        for step_data in data.get('steps', []):
            step = WorkflowStep(**step_data)
            workflow.steps.append(step)
        
        return workflow
    
    def __str__(self) -> str:
        return f"Workflow(id={self.id}, name={self.name}, steps={len(self.steps)})"
    
    def __repr__(self) -> str:
        return self.__str__()