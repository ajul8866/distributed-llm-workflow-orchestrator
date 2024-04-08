import threading
import time
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum

from orchestrator.core.workflow import Workflow
from orchestrator.core.orchestrator import Orchestrator
from orchestrator.core.performance_monitor import PerformanceMonitor

logger = logging.getLogger(__name__)

class ResourceType(Enum):
    CPU = "cpu"
    GPU = "gpu"
    MEMORY = "memory"
    NETWORK = "network"
    DISK = "disk"

@dataclass
class ResourceAllocation:
    resource_type: ResourceType
    allocated_resources: Dict[str, Any]
    workflow_id: str
    timestamp: float

@dataclass
class ResourceMetrics:
    cpu_usage: float
    gpu_usage: float
    memory_usage: float
    network_io: float
    disk_io: float
    timestamp: float

class ResourceManager:
    def __init__(self, orchestrator: Orchestrator, performance_monitor: PerformanceMonitor):
        self.orchestrator = orchestrator
        self.performance_monitor = performance_monitor
        self._resource_lock = threading.RLock()
        self._allocations: Dict[str, ResourceAllocation] = {}
        self._available_resources: Dict[ResourceType, Dict[str, Any]] = {
            ResourceType.CPU: {"count": 0},
            ResourceType.GPU: {"count": 0},
            ResourceType.MEMORY: {"bytes": 0},
            ResourceType.NETWORK: {"bandwidth_mbps": 0},
            ResourceType.DISK: {"iops": 0}
        }
        self._metrics_history: List[ResourceMetrics] = []
        self._max_resources: Dict[ResourceType, Dict[str, Any]] = {
            ResourceType.CPU: {"count": 0},
            ResourceType.GPU: {"count": 0},
            ResourceType.MEMORY: {"bytes": 0},
            ResourceType.NETWORK: {"bandwidth_mbps": 0},
            ResourceType.DISK: {"iops": 0}
        }
        self._monitoring_thread: Optional[threading.Thread] = None
        self._shutdown_event = threading.Event()
        self._metrics_collection_interval = 5.0
        self._resource_thresholds = {
            "cpu": 0.8,
            "gpu": 0.9,
            "memory": 0.85,
            "network": 0.7,
            "disk": 0.75
        }
        self._initialize_default_resources()
        self._start_monitoring()

    def _initialize_default_resources(self):
        try:
            total_cpu = threading.active_count()
            self._max_resources[ResourceType.CPU]["count"] = total_cpu
            
            import psutil
            memory = psutil.virtual_memory()
            self._max_resources[ResourceType.MEMORY]["bytes"] = memory.total
            
            import GPUtil
            gpu_count = len(GPUtil.getGPUs())
            self._max_resources[ResourceType.GPU]["count"] = gpu_count
        except ImportError as e:
            logging.warning(f"Missing dependencies for detailed resource monitoring: {e}")
        except Exception as e:
            logging.error(f"Error initializing resource manager: {e}")

    def allocate_resources(self, workflow: Workflow, allocation_request: Dict[ResourceType, Dict[str, Any]]) -> bool:
        with self._resource_lock:
            try:
                required_resources = self._normalize_allocation_request(allocation_request)
                
                for resource_type, requirements in required_resources.items():
                    if not self._can_allocate_resource(resource_type, requirements):
                        logger.warning(f"Cannot allocate {resource_type.value} for workflow {workflow.id}")
                        self._free_resources(workflow.id)
                        return False
                
                for resource_type, requirements in required_resources.items():
                    self._allocate_resource(resource_type, requirements, workflow.id)
                
                allocation = ResourceAllocation(
                    resource_type=ResourceType.CPU,
                    allocated_resources=required_resources,
                    workflow_id=workflow.id,
                    timestamp=time.time()
                )
                self._allocations[workflow.id] = allocation
                
                logger.info(f"Successfully allocated resources for workflow {workflow.id}")
                return True
                
            except Exception as e:
                logger.error(f"Error allocating resources: {e}")
                self._free_resources(workflow.id)
                return False

    def deallocate_resources(self, workflow_id: str) -> bool:
        with self._resource_lock:
            try:
                if workflow_id not in self._allocations:
                    logger.warning(f"No active allocation for workflow {workflow_id}")
                    return False
                
                allocation = self._allocations[workflow_id]
                resource_type = allocation.resource_type
                allocated_resources = allocation.allocated_resources
                
                self._free_resources(workflow_id)
                
                deallocation = ResourceAllocation(
                    resource_type=resource_type,
                    allocated_resources=allocated_resources,
                    workflow_id=workflow_id,
                    timestamp=time.time()
                )
                
                logger.info(f"Deallocated resources for workflow {workflow_id}")
                return True
                
            except Exception as e:
                logger.error(f"Error deallocating resources for workflow {workflow_id}: {e}")
                return False

    def _allocate_resource(self, resource_type: ResourceType, requirements: Dict[str, Any], workflow_id: str):
        if resource_type not in self._available_resources:
            return
        
        current_allocation = self._available_resources[resource_type].copy()
        
        if resource_type == ResourceType.CPU:
            current_allocation["count"] += requirements.get("count", 0)
        elif resource_type == ResourceType.MEMORY:
            current_allocation["bytes"] += requirements.get("bytes", 0)
        elif resource_type == ResourceType.GPU:
            current_allocation["count"] += requirements.get("count", 0)
        
        self._available_resources[resource_type] = current_allocation

    def _free_resources(self, workflow_id: str):
        if workflow_id not in self._allocations:
            return
        
        allocation = self._allocations[workflow_id]
        resource_type = allocation.resource_type
        allocated_resources = allocation.allocated_resources
        
        if resource_type not in self._available_resources:
            return
        
        current_allocation = self._available_resources[resource_type].copy()
        
        if resource_type == ResourceType.CPU:
            current_allocation["count"] -= allocated_resources.get("count", 0)
        elif resource_type == ResourceType.MEMORY:
            current_allocation["bytes"] -= allocated_resources.get("bytes", 0)
        elif resource_type == ResourceType.GPU:
            current_allocation["count"] -= allocated_resources.get("count", 0)
        
        if current_allocation.get("count", 0) < 0:
            current_allocation["count"] = 0
        if current_allocation.get("bytes", 0) < 0:
            current_allocation["bytes"] = 0
        
        self._available_resources[resource_type] = current_allocation
        
        del self._allocations[workflow_id]

    def _can_allocate_resource(self, resource_type: ResourceType, requirements: Dict[str, Any]) -> bool:
        if resource_type not in self._available_resources:
            return True
        
        current_allocation = self._available_resources[resource_type]
        
        if resource_type == ResourceType.CPU:
            current_count = current_allocation.get("count", 0)
            required_count = requirements.get("count", 0)
            available = current_count >= required_count
            
            cpu_threshold = self._resource_thresholds.get("cpu", 0.8)
            cpu_metrics = self.performance_monitor.get_cpu_metrics()
            is_within_threshold = cpu_metrics.get("usage", 0) < (cpu_threshold * 100)
            
            return available and is_within_threshold
        
        elif resource_type == ResourceType.GPU:
            current_count = current_allocation.get("count", 0)
            required_count = requirements.get("count", 0)
            return current_count >= required_count
        
        elif resource_type == ResourceType.MEMORY:
            current_bytes = current_allocation.get("bytes", 0)
            required_mb = requirements.get("bytes", 0) / (1024 * 1024)
            available = (current_bytes / (1024 * 1024)) >= required_mb
            
            memory_threshold = self._resource_thresholds.get("memory", 0.85)
            memory_metrics = self.performance_monitor.get_memory_metrics()
            is_within_threshold = memory_metrics.get("usage", 0) < (memory_threshold * 100)
            
            return available and is_within_threshold
        
        return True

    def _normalize_allocation_request(self, allocation_request: Dict[ResourceType, Dict[str, Any]]) -> Dict[ResourceType, Dict[str, Any]]:
        normalized = {}
        for resource_type, requirements in allocation_request.items():
            if resource_type in normalized:
                normalized[resource_type].update(requirements)
            else:
                normalized[resource_type] = requirements.copy()
        return normalized

    def get_available_resources(self) -> Dict[str, Any]:
        with self._resource_lock:
            return {resource_type.value: resources.copy() 
                   for resource_type, resources in self._available_resources.items()}

    def get_all_allocations(self) -> List[Dict[str, Any]]:
        with self._resource_lock:
            return [
                {
                    'workflow_id': allocation.workflow_id,
                    'resource_type': allocation.resource_type.value,
                    'allocated_resources': allocation.allocated_resources,
                    'timestamp': allocation.timestamp
                }
                for allocation in self._allocations.values()
            ]

    def get_resource_metrics(self) -> Dict[str, Any]:
        try:
            import psutil
            cpu_percent = psutil.cpu_percent(interval=1)
            memory = psutil.virtual_memory()
            disk = psutil.disk_usage('/')
            
            metrics = ResourceMetrics(
                cpu_usage=cpu_percent,
                gpu_usage=0.0,
                memory_usage=memory.percent,
                network_io=0.0,
                disk_io=disk.percent,
                timestamp=time.time()
            )
            
            return metrics.__dict__
        except Exception as e:
            logger.error(f"Error getting resource metrics: {e}")
            return {}

    def get_metrics_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._resource_lock:
            return [metrics.__dict__ for metrics in self._metrics_history[-limit:]]

    def _collect_metrics(self):
        try:
            metrics = self.get_resource_metrics()
            
            if metrics:
                self._metrics_history.append(ResourceMetrics(**metrics))
                
                if len(self._metrics_history) > 1000:
                    self._metrics_history = self._metrics_history[-1000:]
            
        except Exception as e:
            logger.error(f"Error collecting metrics: {e}")

    def _start_monitoring(self):
        self._monitoring_thread = threading.Thread(
            target=self._monitoring_loop,
            daemon=True
        )
        self._monitoring_thread.start()

    def _monitoring_loop(self):
        while not self._shutdown_event.is_set():
            try:
                self._collect_metrics()
                time.sleep(self._metrics_collection_interval)
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")
                break

    def shutdown(self):
        if self._monitoring_thread and self._monitoring_thread.is_alive():
            self._shutdown_event.set()
            self._monitoring_thread.join(timeout=5.0)

    def update_max_resources(self, resource_type: ResourceType, max_resources: Dict[str, Any]):
        with self._resource_lock:
            if resource_type in self._max_resources:
                self._max_resources[resource_type].update(max_resources)
                if resource_type in self._available_resources:
                    self._available_resources[resource_type].update(max_resources)

    def get_max_resources(self) -> Dict[str, Any]:
        with self._resource_lock:
            return {
                resource_type.value: resources.copy()
                for resource_type, resources in self._max_resources.items()
            }

    def set_resource_threshold(self, resource_type: ResourceType, threshold: float):
        if resource_type.value not in self._resource_thresholds:
            raise ValueError(f"Unknown resource type: {resource_type.value}")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"Threshold must be between 0.0 and 1.0")
        self._resource_thresholds[resource_type.value] = threshold