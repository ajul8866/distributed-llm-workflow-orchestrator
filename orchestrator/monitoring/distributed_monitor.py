import asyncio
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import json
from pathlib import Path
import threading
from concurrent.futures import ThreadPoolExecutor
import queue
import time

from orchestrator.core.workflow import Workflow
from orchestrator.core.workflow_status import WorkflowStatus
from orchestrator.monitoring.workflow_metrics import WorkflowMetrics
from orchestrator.monitoring.workflow_metrics_collector import MetricsCollector
from orchestrator.core.distributed_orchestrator import DistributedOrchestrator
from orchestrator.config.settings import get_settings

logger = logging.getLogger(__name__)

@dataclass
class DistributedNodeMetrics:
    node_id: str
    cpu_usage: float
    memory_usage: float
    gpu_usage: Optional[float] = None
    network_in: float = 0.0
    network_out: float = 0.0
    task_count: int = 0
    error_count: int = 0
    last_update: datetime = field(default_factory=datetime.utcnow)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'node_id': self.node_id,
            'cpu_usage': self.cpu_usage,
            'memory_usage': self.memory_usage,
            'gpu_usage': self.gpu_usage,
            'network_in': self.network_in,
            'network_out': self.network_out,
            'task_count': self.task_count,
            'error_count': self.error_count,
            'last_update': self.last_update.isoformat()
        }

@dataclass
class ClusterMetrics:
    total_nodes: int
    active_nodes: int
    pending_workflows: int
    active_workflows: int
    total_tasks: int
    completed_tasks: int
    failed_tasks: int
    avg_task_duration: float
    cluster_health_score: float
    last_update: datetime = field(default_factory=datetime.utcnow)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'total_nodes': self.total_nodes,
            'active_nodes': self.active_nodes,
            'pending_workflows': self.pending_workflows,
            'active_workflows': self.active_workflows,
            'total_tasks': self.total_tasks,
            'completed_tasks': self.completed_tasks,
            'failed_tasks': self.failed_tasks,
            'avg_task_duration': self.avg_task_duration,
            'cluster_health_score': self.cluster_health_score,
            'last_update': self.last_update.isoformat()
        }

class DistributedMonitor:
    def __init__(self, orchestrator: DistributedOrchestrator):
        self.orchestrator = orchestrator
        self.metrics_collector = MetricsCollector()
        self.distributed_nodes: Dict[str, DistributedNodeMetrics] = {}
        self.cluster_metrics: Dict[str, ClusterMetrics] = {}
        self.monitoring_interval = get_settings().MONITORING_INTERVAL
        self._running = False
        self._monitor_thread: Optional[threading.Thread] = None
        self._data_queue = queue.Queue(maxsize=10000)
        self._lock = threading.Lock()
        
        self.monitoring_history_file = Path("monitoring_history.json")
        self.cluster_snapshot_file = Path("cluster_snapshots")
        self.cluster_snapshot_file.mkdir(exist_ok=True)
    
    async def start_monitoring(self):
        if self._running:
            return
            
        self._running = True
        self._monitor_thread = threading.Thread(
            target=self._monitoring_worker,
            name="DistributedMonitor",
            daemon=True
        )
        self._monitor_thread.start()
        logger.info("Distributed monitoring started")
    
    def stop_monitoring(self):
        if not self._running:
            return
            
        self._running = False
        if self._monitor_thread:
            self._monitor_thread.join()
        logger.info("Distributed monitoring stopped")
    
    def _monitoring_worker(self):
        while self._running:
            try:
                start_time = time.time()
                self._collect_node_metrics()
                self._gather_cluster_metrics()
                self._update_cluster_health()
                self._persist_metrics()
                
                elapsed = time.time() - start_time
                sleep_time = max(0, self.monitoring_interval - elapsed)
                time.sleep(sleep_time)
                
            except Exception as e:
                logger.error(f"Error in monitoring worker: {e}")
                time.sleep(self.monitoring_interval)
    
    def _collect_node_metrics(self):
        try:
            nodes = self.orchestrator.get_all_nodes()
            for node_id in nodes:
                node_metrics = self._collect_node_metrics_single(node_id)
                
                with self._lock:
                    self.distributed_nodes[node_id] = node_metrics
        except Exception as e:
            logger.error(f"Failed to collect node metrics: {e}")
    
    def _collect_node_metrics_single(self, node_id: str) -> DistributedNodeMetrics:
        try:
            node_info = self.orchestrator.get_node_info(node_id)
            current_metrics = node_info.get('current_metrics', {})
            
            data = DistributedNodeMetrics(
                node_id=node_id,
                cpu_usage=current_metrics.get('cpu_usage', 0.0),
                memory_usage=current_metrics.get('memory_usage', 0.0),
                gpu_usage=current_metrics.get('gpu_usage'),
                network_in=current_metrics.get('network_in', 0.0),
                network_out=current_metrics.get('network_out', 0.0),
                task_count=current_metrics.get('task_count', 0),
                error_count=current_metrics.get('error_count', 0)
            )
            
            return data
            
        except Exception as e:
            logger.error(f"Failed to collect metrics for node {node_id}: {e}")
            return DistributedNodeMetrics(
                node_id=node_id,
                cpu_usage=0.0,
                memory_usage=0.0,
                task_count=0,
                error_count=0
            )
    
    def _gather_cluster_metrics(self):
        try:
            with self._lock:
                total_nodes = len(self.distributed_nodes)
                active_nodes = sum(1 for node in self.distributed_nodes.values() 
                                 if node.cpu_usage > 0 or node.memory_usage > 0)
                
                pending_workflows = len([
                    wf for wf in self.orchestrator.active_workflows 
                    if wf.status == WorkflowStatus.PENDING
                ])
                
                active_workflows = len(self.orchestrator.active_workflows)
                
                total_tasks = sum(node.task_count for node in self.distributed_nodes.values())
                completed_tasks = sum(node.task_count - node.error_count 
                                    for node in self.distributed_nodes.values())
                failed_tasks = sum(node.error_count for node in self.distributed_nodes.values())
                
                avg_duration = self.metrics_collector.get_average_task_duration()
                
                if total_nodes > 0:
                    cluster_health_score = (
                        (active_nodes / total_nodes) * 0.4 +
                        (completed_tasks / max(total_tasks, 1)) * 0.3 +
                        (1 - avg(task.error_count/task.task_count for task in [node] if node.task_count > 0)) * 0.3
                    )
                else:
                    cluster_health_score = 0.0
                
                cluster_metrics = ClusterMetrics(
                    total_nodes=total_nodes,
                    active_nodes=active_nodes,
                    pending_workflows=pending_workflows,
                    active_workflows=active_workflows,
                    total_tasks=total_tasks,
                    completed_tasks=completed_tasks,
                    failed_tasks=failed_tasks,
                    avg_task_duration=avg_duration,
                    cluster_health_score=cluster_health_score
                )
                
                self.cluster_metrics[str(datetime.utcnow())] = cluster_metrics
                
        except Exception as e:
            logger.error(f"Failed to gather cluster metrics: {e}")
    
    def _update_cluster_health(self):
        try:
            if not self.cluster_metrics:
                return
            
            latest_metrics = list(self.cluster_metrics.values())[-1]
            
            health_thresholds = {
                'high': 0.8,
                'medium': 0.6,
                'low': 0.4
            }
            
            for threshold_name, threshold_value in reversed(sorted(health_thresholds.items())):
                if latest_metrics.cluster_health_score >= threshold_value:
                    logger.info(f"Cluster health: {threshold_name.upper()} - Score: {latest_metrics.cluster_health_score:.2f}")
                    break
                    
        except Exception as e:
            logger.error(f"Failed to update cluster health: {e}")
    
    def get_cluster_overview(self) -> Dict[str, Any]:
        with self._lock:
            overview = {
                'cluster_metrics': {
                    k: v.to_dict() for k, v in self.cluster_metrics.items()
                },
                'active_nodes': len([n for n in self.distributed_nodes.values() if n.task_count > 0]),
                'total_processes': len(self.distributed_nodes),
                'critical_alerts': self._generate_critical_alerts()
            }
            return overview
    
    def get_node_status(self, node_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            if node_id in self.distributed_nodes:
                return self.distributed_nodes[node_id].to_dict()
            return None
    
    def _generate_critical_alerts(self) -> List[Dict[str, Any]]:
        alerts = []
        
        for node in self.distributed_nodes.values():
            if node.cpu_usage > 0.9:
                alerts.append({
                    'type': 'high_cpu',
                    'node_id': node.node_id,
                    'message': f'High CPU usage on node {node.node_id}: {node.cpu_usage:.1%}',
                    'severity': 'critical'
                })
            
            if node.memory_usage > 0.9:
                alerts.append({
                    'type': 'high_memory',
                    'node_id': node.node_id,
                    'message': f'High memory usage on node {node.node_id}: {node.memory_usage:.1%}',
                    'severity': 'critical'
                })
            
            if node.error_count > node.task_count * 0.2:
                alerts.append({
                    'type': 'high_error_rate',
                    'node_id': node.node_id,
                    'message': f'High error rate on node {node.node_id}: {node.error_count}/{node.task_count}',
                    'severity': 'critical'
                })
        
        return alerts
    
    def _persist_metrics(self):
        try:
            current_time = datetime.utcnow().isoformat()
            snapshot = {
                'timestamp': current_time,
                'nodes': [
                    node.to_dict() for node in self.distributed_nodes.values()
                ],
                'cluster': self.cluster_metrics.get(current_time, ClusterMetrics(
                    total_nodes=0,
                    active_nodes=0,
                    pending_workflows=0,
                    active_workflows=0,
                    total_tasks=0,
                    completed_tasks=0,
                    failed_tasks=0,
                    avg_task_duration=0.0,
                    cluster_health_score=0.0
                )).to_dict()
            }
            
            with open(self.monitoring_history_file, 'a') as f:
                json.dump(snapshot, f)
                f.write('\n')
                
        except Exception as e:
            logger.error(f"Failed to persist metrics: {e}")
    
    async def generate_performance_report(self) -> Dict[str, Any]:
        try:
            with self._lock:
                nodes_data = [node.to_dict() for node in self.distributed_nodes.values()]
                cluster_data = [metrics.to_dict() for metrics in self.cluster_metrics.values()]
            
            report = {
                'generation_time': datetime.utcnow().isoformat(),
                'node_metrics': {
                    'count': len(nodes_data),
                    'data': nodes_data
                },
                'cluster_metrics': {
                    'count': len(cluster_data),
                    'data': cluster_data
                }
            }
            
            return report
            
        except Exception as e:
            logger.error(f"Failed to generate performance report: {e}")
            return {'error': str(e)}
    
    def get_history_data(self, hours: int = 24) -> List[Dict[str, Any]]:
        try:
            history_data = []
            
            if self.monitoring_history_file.exists():
                with open(self.monitoring_history_file, 'r') as f:
                    for line in f:
                        try:
                            data = json.loads(line.strip())
                            timestamp = datetime.fromisoformat(data['timestamp'])
                            if datetime.utcnow() - timestamp <= timedelta(hours=hours):
                                history_data.append(data)
                        except:
                            continue
            
            return history_data
            
        except Exception as e:
            logger.error(f"Failed to get history data: {e}")
            return []
