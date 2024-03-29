from typing import Dict, List, Optional, Any, Deque
from collections import deque, defaultdict
import threading
import time
from datetime import datetime
from dataclasses import dataclass, field
from enum import Enum
import logging
from orchestrator.core.performance_monitor import PerformanceMonitor
from orchestrator.core.workflow import Workflow
from orchestrator.providers.llm_providers import LLMProviderManager

logger = logging.getLogger(__name__)

class QueuePriority(Enum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    URGENT = 4

@dataclass
class WorkflowQueueItem:
    workflow_id: str
    workflow: Workflow
    priority: QueuePriority = QueuePriority.MEDIUM
    submitted_at: datetime = field(default_factory=datetime.now)
    estimated_priority: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    attempts: int = 0
    max_attempts: int = 3

    def get_priority_score(self) -> float:
        base_score = self.priority.value * self.estimated_priority
        if self.attempts > 0:
            base_score *= (1 + self.attempts * 0.5)
        return base_score

class WorkflowQueue:
    def __init__(self, queue_id: str, max_workers: int = 4, 
                 performance_monitor: Optional[PerformanceMonitor] = None):
        self.queue_id = queue_id
        self.queue = Deque()
        self.priority_queues: Dict[QueuePriority, Deque[WorkflowQueueItem]] = {
            priority: deque() for priority in QueuePriority
        }
        self.locked_workflows: Dict[str, WorkflowQueueItem] = {}
        self.max_workers = max_workers
        self.performance_monitor = performance_monitor
        self._lock = threading.Lock()
        self._worker_pool = []
        self.is_processing = False
        self._stop_event = threading.Event()
        
        logger.info(f"Initialized workflow queue {queue_id} with {max_workers} workers")

    def submit_workflow(self, workflow: Workflow, priority: QueuePriority = QueuePriority.MEDIUM,
                        estimated_priority: float = 1.0, metadata: Optional[Dict[str, Any]] = None) -> str:
        item = WorkflowQueueItem(
            workflow_id=workflow.id,
            workflow=workflow,
            priority=priority,
            submitted_at=datetime.now(),
            estimated_priority=estimated_priority,
            metadata=metadata or {}
        )
        
        with self._lock:
            self._enqueue(item)
            logger.info(f"Submitted workflow {workflow.id} to queue {self.queue_id} with priority {priority}")
        
        if self.performance_monitor:
            self.performance_monitor.record_queue_event(
                queue_id=self.queue_id,
                event_type="workflows_submitted",
                count=1,
                metadata={"priority": priority.name}
            )
        
        return workflow.id

    def _enqueue(self, item: WorkflowQueueItem):
        if item.priority == QueuePriority.URGENT:
            self.priority_queues[QueuePriority.URGENT].appendleft(item)
        else:
            self.priority_queues[item.priority].append(item)
            self._merge_queues()

    def _merge_queues(self):
        sorted_items = []
        for priority in [QueuePriority.URGENT, QueuePriority.HIGH, QueuePriority.MEDIUM, QueuePriority.LOW]:
            sorted_items.extend(self.priority_queues[priority])
        
        current_queue_items = list(self.queue)
        all_items = sorted_items + current_queue_items
        
        self.queue.clear()
        for item in all_items:
            self.queue.append(item)

    def get_queue_status(self) -> Dict[str, Any]:
        with self._lock:
            pending_items = len(self.queue) + sum(len(q) for q in self.priority_queues.values())
            active_items = len(self.locked_workflows)
            
            return {
                "queue_id": self.queue_id,
                "pending_count": pending_items,
                "active_count": active_items,
                "max_workers": self.max_workers,
                "is_processing": self.is_processing,
                "queue_distribution": {
                    priority.name: len(queue) for priority, queue in self.priority_queues.items()
                }
            }

    def start_processing(self):
        self.is_processing = True
        for i in range(self.max_workers):
            worker = threading.Thread(
                target=self._process_workflow_worker,
                args=(i,),
                name=f"WF-Queue-Worker-{self.queue_id}-{i}"
            )
            worker.daemon = True
            worker.start()
            self._worker_pool.append(worker)
        
        logger.info(f"Started {self.max_workers} workflow processing workers for queue {self.queue_id}")

    def stop_processing(self):
        self.is_processing = False
        self._stop_event.set()
        
        for worker in self._worker_pool:
            worker.join(timeout=5)
        
        logger.info(f"Stopped workflow processing for queue {self.queue_id}")

    def retry_failed_workflow(self, workflow_id: str) -> bool:
        with self._lock:
            if workflow_id in self.locked_workflows:
                item = self.locked_workflows.pop(workflow_id)
                if item.attempts < item.max_attempts:
                    item.attempts += 1
                    self._enqueue(item)
                    logger.warning(f"Retried workflow {workflow_id} (attempt {item.attempts})")
                    return True
                else:
                    logger.error(f"Workflow {workflow_id} failed after {item.max_attempts} attempts")
                    return False
            return False

    def cancel_workflow(self, workflow_id: str) -> bool:
        with self._lock:
            if workflow_id in self.locked_workflows:
                del self.locked_workflows[workflow_id]
                logger.info(f"Cancelled workflow {workflow_id}")
                return True
            
            for priority, queue in self.priority_queues.items():
                for item in list(queue):
                    if item.workflow_id == workflow_id:
                        queue.remove(item)
                        logger.info(f"Cancelled workflow {workflow_id}")
                        return True
            
            return False

    def _process_workflow_worker(self, worker_id: int):
        logger.info(f"Worker {worker_id} started for queue {self.queue_id}")
        
        while not self._stop_event.is_set():
            try:
                item = self._get_next_item()
                if not item:
                    time.sleep(0.1)
                    continue
                
                self._process_item(item)
                
            except Exception as e:
                logger.error(f"Error in worker {worker_id}: {str(e)}", exc_info=True)
                time.sleep(1)
        
        logger.info(f"Worker {worker_id} stopped for queue {self.queue_id}")

    def _get_next_item(self) -> Optional[WorkflowQueueItem]:
        with self._lock:
            if not self.queue:
                if not self.priority_queues[QueuePriority.URGENT]:
                    while self.priority_queues[QueuePriority.HIGH]:
                        self._promote_items()
                    if not self.priority_queues[QueuePriority.HIGH]:
                        if not self.priority_queues[QueuePriority.MEDIUM]:
                            while self.priority_queues[QueuePriority.LOW]:
                                self._promote_low_items()
                            return None
                        else:
                            items = list(self.priority_queues[QueuePriority.MEDIUM])
                            self.priority_queues[QueuePriority.MEDIUM] = deque()
                            self.queue = deque(items)
                            return self.queue.popleft()
                
                self._promote_items()
            
            if self.queue:
                return self.queue.popleft()
            return None

    def _process_item(self, item: WorkflowQueueItem):
        self.locked_workflows[item.workflow_id] = item
        
        try:
            logger.info(f"Processing workflow {item.workflow_id} in queue {self.queue_id}")
            
            item.workflow.execute()
            
            logger.info(f"Successfully processed workflow {item.workflow_id}")
            
            if self.performance_monitor:
                self.performance_monitor.record_queue_event(
                    queue_id=self.queue_id,
                    event_type="workflows_completed",
                    count=1,
                    metadata={"workflow_id": item.workflow_id}
                )
            
        except Exception as e:
            logger.error(f"Failed to process workflow {item.workflow_id}: {str(e)}")
            
            if self.performance_monitor:
                self.performance_monitor.record_queue_event(
                    queue_id=self.queue_id,
                    event_type="workflow_failed",
                    count=1,
                    metadata={"workflow_id": item.workflow_id, "error": str(e)}
                )
            
            if item.attempts < item.max_attempts:
                logger.info(f"Retrying workflow {item.workflow_id} (attempt {item.attempts + 1})")
                item.attempts += 1
                self._enqueue(item)
            else:
                logger.error(f"Workflow {item.workflow_id} failed after {item.max_attempts} attempts")
                if self.performance_monitor:
                    self.performance_monitor.record_queue_event(
                        queue_id=self.queue_id,
                        event_type="workflow_max_retries_exceeded",
                        count=1,
                        metadata={"workflow_id": item.workflow_id}
                    )
        finally:
            with self._lock:
                self.locked_workflows.pop(item.workflow_id, None)

    def _promote_items(self):
        if self.priority_queues[QueuePriority.HIGH]:
            items = list(self.priority_queues[QueuePriority.HIGH])
            self.priority_queues[QueuePriority.HIGH] = deque()
            self.queue.extend(items)
        elif self.priority_queues[QueuePriority.MEDIUM]:
            items = list(self.priority_queues[QueuePriority.MEDIUM])
            self.priority_queues[QueuePriority.MEDIUM] = deque()
            self.queue.extend(items)
        elif self.priority_queues[QueuePriority.LOW]:
            items = list(self.priority_queues[QueuePriority.LOW])[:5]
            self.priority_queues[QueuePriority.LOW] = deque(self.priority_queues[QueuePriority.LOW][5:])
            self.queue.extend(items)

    def _promote_low_items(self):
        if self.priority_queues[QueuePriority.LOW]:
            items = list(self.priority_queues[QueuePriority.LOW])
            self.priority_queues[QueuePriority.LOW] = deque(self.priority_queues[QueuePriority.LOW][5:])
            self.queue.extend(items)

    def __len__(self) -> int:
        with self._lock:
            return len(self.queue) + sum(len(q) for q in self.priority_queues.values())

    def __repr__(self) -> str:
        return f"WorkflowQueue(id={self.queue_id}, pending={len(self)}, processing={len(self.locked_workflows)})"


class WorkflowQueueManager:
    def __init__(self, performance_monitor: Optional[PerformanceMonitor] = None):
        self.queues: Dict[str, WorkflowQueue] = {}
        self.performance_monitor = performance_monitor
        self._lock = threading.Lock()
        
        logger.info("Initialized workflow queue manager")

    def create_queue(self, queue_id: str, max_workers: int = 4) -> WorkflowQueue:
        with self._lock:
            if queue_id in self.queues:
                raise ValueError(f"Queue {queue_id} already exists")
            
            queue = WorkflowQueue(queue_id, max_workers, self.performance_monitor)
            self.queues[queue_id] = queue
            
            logger.info(f"Created workflow queue {queue_id}")
            return queue

    def get_queue(self, queue_id: str) -> Optional[WorkflowQueue]:
        with self._lock:
            return self.queues.get(queue_id)

    def get_all_queues(self) -> Dict[str, WorkflowQueue]:
        with self._lock:
            return dict(self.queues)

    def delete_queue(self, queue_id: str) -> bool:
        with self._lock:
            queue = self.queues.pop(queue_id, None)
            if queue:
                queue.stop_processing()
                logger.info(f"Deleted workflow queue {queue_id}")
                return True
            return False

    def stop_all_queues(self):
        with self._lock:
            for queue in self.queues.values():
                queue.stop_processing()
            logger.info("Stopped all workflow queues")

    def get_global_queue_status(self) -> Dict[str, Any]:
        with self._lock:
            status = {
                "total_queues": len(self.queues),
                "queues_by_status": {}
            }
            
            for queue_id, queue in self.queues.items():
                status["queues_by_status"][queue_id] = queue.get_queue_status()
            
            return status

    def get_queue_statistics(self, queue_id: str) -> Optional[Dict[str, Any]]:
        queue = self.get_queue(queue_id)
        if not queue:
            return None
        
        with queue._lock:
            sessions = len(queue._worker_pool)
            active_processing = len(queue.locked_workflows)
            pending = len(queue.queue) + sum(len(q) for q in queue.priority_queues.values())
            
            return {
                "queue_id": queue_id,
                "total_submissions": queue._calculate_total_submissions(),
                "average_processing_time": queue._calculate_average_processing_time(),
                "success_rate": queue._calculate_success_rate(),
                "current_load": {
                    "sessions": sessions,
                    "active_processing": active_processing,
                    "pending": pending
                },
                "worker_pool": len(queue._worker_pool)
            }

    def _start_all_queues(self, max_workers_per_queue: int = 4):
        for queue_id, queue in self.queues.items():
            if not queue.is_processing:
                queue.start_processing()
        
        logger.info(f"Started all {len(self.queues)} workflow queues with {max_workers_per_queue} workers each")

    def __getitem__(self, queue_id: str) -> WorkflowQueue:
        with self._lock:
            queue = self.queues.get(queue_id)
            if not queue:
                queue = self.create_queue(queue_id)
            return queue

    def __contains__(self, queue_id: str) -> bool:
        with self._lock:
            return queue_id in self.queues
