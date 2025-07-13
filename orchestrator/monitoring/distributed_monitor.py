import asyncio
import json
import logging
import time
from datetime import datetime
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from pathlib import Path
import threading


@dataclass
class WorkflowMetrics:
    """Metrics for a single workflow execution."""
    workflow_id: str
    start_time: float
    end_time: Optional[float] = None
    status: str = 'running'
    final_status: Optional[str] = None
    execution_time: Optional[float] = None
    error_message: Optional[str] = None
    provider_usage: Dict[str, int] = None
    resource_usage: Dict[str, float] = None
    cost: float = 0.0
    timestamp: float = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = time.time()
        if self.provider_usage is None:
            self.provider_usage = {}
        if self.resource_usage is None:
            self.resource_usage = {}


class DistributedMonitor:
    """Monitors workflow execution across distributed environments."""
    
    def __init__(self, 
                 data_dir: str = "./monitoring_data",
                 enable_file_logging: bool = True,
                 retention_days: int = 7):
        self.workflows: Dict[str, WorkflowMetrics] = {}
        self.active_workflows: Dict[str, Dict[str, Any]] = {}
        
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.enable_file_logging = enable_file_logging
        self.retention_days = retention_days
        
        self.metrics_history: List[Dict[str, Any]] = []
        self.performance_alerts: List[Dict[str, Any]] = []
        
        self._monitoring_thread = None
        self._stop_monitoring = threading.Event()
        
        self._setup_logging()
        
        self.start_monitoring()
    
    def _setup_logging(self):
        """Setup logging for the distributed monitor."""
        log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        
        if self.enable_file_logging:
            log_file = self.data_dir / 'distributed_monitor.log'
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(logging.INFO)
            
            formatter = logging.Formatter(log_format)
            file_handler.setFormatter(formatter)
            
            monitor_logger = logging.getLogger('DistributedMonitor')
            monitor_logger.setLevel(logging.INFO)
            monitor_logger.addHandler(file_handler)
            
            self.logger = monitor_logger
        else:
            self.logger = logging.getLogger('DistributedMonitor')
    
    def start_monitoring(self):
        """Start the monitoring thread."""
        if self._monitoring_thread is None or not self._monitoring_thread.is_alive():
            self._stop_monitoring.clear()
            self._monitoring_thread = threading.Thread(target=self._monitoring_loop, daemon=True)
            self._monitoring_thread.start()
            self.logger.info("Started distributed workflow monitoring")
    
    def stop_monitoring(self):
        """Stop the monitoring thread."""
        self._stop_monitoring.set()
        if self._monitoring_thread:
            self._monitoring_thread.join()
        self.logger.info("Stopped distributed workflow monitoring")
    
    def _monitoring_loop(self):
        """Main monitoring loop that runs in a separate thread."""
        while not self._stop_monitoring.is_set():
            try:
                self._cleanup_old_data()
                self._generate_performance_reports()
                self._export_metrics()
                
                time.sleep(60)  # Check every minute
            except Exception as e:
                self.logger.error(f"Error in monitoring loop: {str(e)}")
    
    def register_workflow(self, workflow_id: str, start_time: float):
        """Register a new workflow for monitoring."""
        metrics = WorkflowMetrics(
            workflow_id=workflow_id,
            start_time=start_time
        )
        
        self.workflows[workflow_id] = metrics
        self.active_workflows[workflow_id] = {
            'start_time': start_time,
            'status': 'running'
        }
        
        self.logger.info(f"Registered workflow {workflow_id} for monitoring")
    
    def complete_workflow(self, workflow_id: str, status: str):
        """Mark a workflow as completed."""
        if workflow_id not in self.workflows:
            return
        
        metrics = self.workflows[workflow_id]
        metrics.end_time = time.time()
        metrics.status = 'completed'
        metrics.final_status = status
        
        if status == 'failed':
            metrics.error_message = self.active_workflows[workflow_id].get('error')
            del self.active_workflows[workflow_id]
        else:
            metrics.execution_time = metrics.end_time - metrics.start_time
            
            self.active_workflows.pop(workflow_id, None)
            self._analyze_performance(metrics)
        
        self.logger.info(f"Completed workflow {workflow_id} with status: {status}")
    
    def update_workflow_resources(self, workflow_id: str, resource_usage: Dict[str, float]):
        """Update resource usage metrics for a workflow."""
        if workflow_id in self.workflows:
            self.workflows[workflow_id].resource_usage = resource_usage.copy()
    
    def update_workflow_providers(self, workflow_id: str, provider_usage: Dict[str, int]):
        """Update provider usage metrics for a workflow."""
        if workflow_id in self.workflows:
            self.workflows[workflow_id].provider_usage = provider_usage.copy()
    
    def update_workflow_cost(self, workflow_id: str, cost: float):
        """Update cost metrics for a workflow."""
        if workflow_id in self.workflows:
            self.workflows[workflow_id].cost = cost
    
    def add_performance_alert(self, alert_type: str, workflow_id: str, 
                             details: Dict[str, Any]):
        """Add a performance alert for monitoring."""
        alert = {
            'id': f"alert_{int(time.time() * 1000)}",
            'type': alert_type,
            'workflow_id': workflow_id,
            'timestamp': time.time(),
            'details': details
        }
        
        self.performance_alerts.append(alert)
        self.logger.warning(f"Performance alert added: {alert_type} for {workflow_id}")
    
    def get_active_workflows(self) -> List[Dict[str, Any]]:
        """Get list of currently active workflows."""
        return [
            {
                'workflow_id': wf_id,
                **data
            }
            for wf_id, data in self.active_workflows.items()
        ]
    
    def get_workflow_metrics(self, workflow_id: str) -> Optional[Dict[str, Any]]:
        """Get metrics for a specific workflow."""
        if workflow_id in self.workflows:
            metrics = self.workflows[workflow_id]
            return asdict(metrics)
        return None
    
    def get_all_metrics(self) -> List[Dict[str, Any]]:
        """Get all workflow metrics."""
        return [
            asdict(metrics)
            for metrics in self.workflows.values()
        ]
    
    def get_performance_alerts(self) -> List[Dict[str, Any]]:
        """Get all performance alerts."""
        return self.performance_alerts.copy()
    
    def _analyze_performance(self, metrics: WorkflowMetrics):
        """Analyze workflow performance and generate alerts if needed."""
        if not metrics.execution_time:
            return
        
        avg_execution_time = self._calculate_average_execution_time()
        
        if metrics.execution_time > avg_execution_time * 2:
            self.add_performance_alert(
                'SLOW_WORKFLOW',
                metrics.workflow_id,
                {
                    'execution_time': metrics.execution_time,
                    'average_time': avg_execution_time,
                    'provider_usage': metrics.provider_usage
                }
            )
        
        if metrics.cost > self._get_average_cost() * 3:
            self.add_performance_alert(
                'HIGH_COST',
                metrics.workflow_id,
                {
                    'total_cost': metrics.cost,
                    'average_cost': self._get_average_cost(),
                    'provider_usage': metrics.provider_usage
                }
            )
    
    def _calculate_average_execution_time(self) -> float:
        """Calculate the average execution time across all completed workflows."""
        completed_workflows = [
            m for m in self.workflows.values()
            if m.status == 'completed' and m.execution_time
        ]
        
        if not completed_workflows:
            return 1.0
        
        total_time = sum(m.execution_time for m in completed_workflows)
        return total_time / len(completed_workflows)
    
    def _get_average_cost(self) -> float:
        """Calculate the average cost across all completed workflows."""
        completed_workflows = [
            m for m in self.workflows.values()
            if m.status == 'completed' and m.cost > 0
        ]
        
        if not completed_workflows:
            return 0.0
        
        total_cost = sum(m.cost for m in completed_workflows)
        return total_cost / len(completed_workflows)
    
    def _generate_performance_reports(self):
        """Generate performance reports based on collected metrics."""
        completed_workflows = [
            m for m in self.workflows.values()
            if m.status == 'completed'
        ]
        
        if len(completed_workflows) < 5:
            return
        
        avg_latency = sum(m.execution_time for m in completed_workflows) / len(completed_workflows)
        
        if avg_latency > 30:  # If average execution time > 30 seconds
            self.add_performance_alert(
                'HIGH_LATENCY',
                'system_wide',
                {
                    'average_latency': avg_latency,
                    'workflow_count': len(completed_workflows),
                    'recommendation': 'Consider upgrading resources or optimizing workflows'
                }
            )
    
    def _export_metrics(self):
        """Export metrics to files for external analysis."""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            metrics_file = self.data_dir / f'metrics_export_{timestamp}.json'
            with open(metrics_file, 'w') as f:
                json.dump(self.get_all_metrics(), f, indent=2, default=str)
            
            alerts_file = self.data_dir / f'alerts_export_{timestamp}.json'
            with open(alerts_file, 'w') as f:
                json.dump(self.get_performance_alerts(), f, indent=2, default=str)
            
            self.logger.info(f"Exported {len(self.workflows)} metrics and {len(self.performance_alerts)} alerts")
            
        except Exception as e:
            self.logger.error(f"Error exporting metrics: {str(e)}")
    
    def _cleanup_old_data(self):
        """Clean up old metrics data to save storage."""
        try:
            current_time = time.time()
            cutoff_time = current_time - (self.retention_days * 24 * 3600)
            
            workflow_ids_to_remove = [
                wf_id for wf_id, metrics in self.workflows.items()
                if metrics.timestamp < cutoff_time and metrics.final_status == 'completed'
            ]
            
            for wf_id in workflow_ids_to_remove:
                del self.workflows[wf_id]
            
            if workflow_ids_to_remove:
                self.logger.info(f"Cleaned up {len(workflow_ids_to_remove)} old workflow entries")
                
        except Exception as e:
            self.logger.error(f"Error cleaning up old data: {str(e)}")
    
    def get_monitor_metrics(self) -> Dict[str, Any]:
        """Get comprehensive monitoring metrics."""
        completed_workflows = [
            m for m in self.workflows.values()
            if m.status == 'completed'
        ]
        
        total_workflows = len(self.workflows)
        completed_count = len(completed_workflows)
        failed_count = sum(1 for m in completed_workflows if m.final_status == 'failed')
        
        return {
            'total_workflows_monitored': total_workflows,
            'completed_workflows': completed_count,
            'failed_workflows': failed_count,
            'active_workflows': len(self.active_workflows),
            'performance_alerts': len(self.performance_alerts),
            'average_latency': self._calculate_average_execution_time(),
            'total_cost': sum(m.cost for m in completed_workflows),
            'monitoring_active': self._monitoring_thread and self._monitoring_thread.is_alive()
        }