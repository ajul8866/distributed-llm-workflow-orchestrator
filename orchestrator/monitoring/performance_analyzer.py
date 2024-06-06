from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import asyncio
import logging

from .workflow_metrics import WorkflowMetricsCollector
from .workflow_visualizer import WorkflowVisualizer
from ..core.performance_monitor import ExecutionMetrics
from ..core.workflow_status import WorkflowStatus, TaskStatus

logger = logging.getLogger(__name__)

@dataclass
class PerformanceInsight:
    insight_type: str
    description: str
    impact_score: float
    recommendation: str
    timestamp: datetime = field(default_factory=datetime.now)

@dataclass
class PerformanceReport:
    workflow_id: str
    execution_summary: Dict[str, Any]
    bottlenecks: List[PerformanceInsight]
    optimization_suggestions: List[PerformanceInsight]
    resource_utilization: Dict[str, float]
    cost_analysis: Dict[str, Any]
    timestamp: datetime = field(default_factory=datetime.now)

class PerformanceAnalyzer:
    def __init__(self,
                 metrics_collector: WorkflowMetricsCollector,
                 visualizer: WorkflowVisualizer):
        self.metrics_collector = metrics_collector
        self.visualizer = visualizer
        self.insight_cache: Dict[str, List[PerformanceInsight]] = {}
        self.executor = ThreadPoolExecutor(max_workers=4)
        
    async def generate_performance_report(self, 
                                         workflow_id: str,
                                         time_window: Optional[Dict[str, datetime]] = None) -> PerformanceReport:
        """Generate comprehensive performance report for a workflow"""
        try:
            if not time_window:
                time_window = {
                    'start': datetime.now() - timedelta(hours=24),
                    'end': datetime.now()
                }
            
            workflow_metrics = await self._collect_workflow_metrics(workflow_id, time_window)
            resource_metrics = await self._collect_resource_metrics(workflow_id, time_window)
            
            summary = await self._generate_execution_summary(workflow_metrics, resource_metrics)
            bottlenecks = await self._identify_bottlenecks(workflow_metrics, resource_metrics)
            optimizations = await self._generate_optimization_suggestions(workflow_metrics, bottlenecks)
            resource_usage = await self._analyze_resource_utilization(resource_metrics)
            cost_analysis = await self._analyze_cost_efficiency(workflow_metrics)
            
            report = PerformanceReport(
                workflow_id=workflow_id,
                execution_summary=summary,
                bottlenecks=bottlenecks,
                optimization_suggestions=optimizations,
                resource_utilization=resource_usage,
                cost_analysis=cost_analysis
            )
            
            await self._cache_report(workflow_id, report)
            return report
            
        except Exception as e:
            logger.error(f"Failed to generate performance report for {workflow_id}: {str(e)}")
            raise

    async def _collect_workflow_metrics(self,
                                       workflow_id: str,
                                       time_window: Dict[str, datetime]) -> Dict[str, Any]:
        """Collect workflow execution metrics"""
        metrics = await self.metrics_collector.get_workflow_history(workflow_id, time_window['start'], time_window['end'])
        
        if not metrics:
            metrics = await self.metrics_collector.get_workflow_metrics(workflow_id)
        
        return metrics or {}

    async def _collect_resource_metrics(self,
                                       workflow_id: str,
                                       time_window: Dict[str, datetime]) -> Dict[str, Any]:
        """Collect resource utilization metrics"""
        return await self.metrics_collector.get_resource_utilization(workflow_id, time_window['start'], time_window['end'])

    async def _generate_execution_summary(self,
                                         workflow_metrics: Dict[str, Any],
                                         resource_metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Generate high-level execution summary"""
        total_tasks = len(workflow_metrics.get('tasks', {}))
        completed_tasks = len([t for t in workflow_metrics.get('tasks', {}).values() if t.get('status') == 'completed'])
        failed_tasks = len([t for t in workflow_metrics.get('tasks', {}).values() if t.get('status') == 'failed'])
        
        total_duration = 0
        successful_durations = []
        token_stats = {'total': 0, 'rate': 0}
        cost_info = {'total': 0, 'per_task': 0}
        
        if workflow_metrics.get('start_time') and workflow_metrics.get('end_time'):
            total_duration = (workflow_metrics['end_time'] - workflow_metrics['start_time']).total_seconds()
        
        if workflow_metrics.get('successful_tasks', []):
            successful_durations = [t.get('duration', 0) for t in workflow_metrics.get('successful_tasks', []) if t.get('duration')]
            avg_duration = np.mean(successful_durations) if successful_durations else 0
            throughput = total_duration / total_tasks if total_tasks > 0 else 0
        
        if resource_metrics.get('tokens_processed'):
            token_stats['total'] = resource_metrics['tokens_processed']
            token_stats['rate'] = token_stats['total'] / total_duration if total_duration > 0 else 0
        
        if resource_metrics.get('total_cost'):
            cost_info['total'] = resource_metrics['total_cost']
            cost_info['per_task'] = cost_info['total'] / total_tasks if total_tasks > 0 else 0
        
        return {
            'workflow_id': workflow_id,
            'total_tasks': total_tasks,
            'successful_tasks': completed_tasks,
            'failed_tasks': failed_tasks,
            'success_rate': completed_tasks / total_tasks if total_tasks > 0 else 0,
            'total_duration': total_duration,
            'average_task_duration': avg_duration if successful_durations else 0,
            'throughput_tokens_per_second': token_stats['rate'],
            'total_cost': cost_info['total'],
            'cost_per_task': cost_info['per_task'],
            'efficiency_score': await self._calculate_efficiency_score(
                successful_durations, completed_tasks, total_tasks, token_stats['rate'], cost_info['total']
            )
        }

    async def _identify_bottlenecks(self,
                                  workflow_metrics: Dict[str, Any],
                                  resource_metrics: Dict[str, Any]) -> List[PerformanceInsight]:
        """Identify performance bottlenecks in the workflow"""
        insights = []
        
        tasks = workflow_metrics.get('tasks', {})
        failed_tasks = [t for t in tasks.values() if t.get('status') == 'failed']
        
        if failed_tasks:
            insight = PerformanceInsight(
                insight_type="Task Failure Rate",
                description=f"High task failure rate detected: {len(failed_tasks)}/{len(tasks)} tasks failed",
                impact_score=min(1.0, len(failed_tasks) / len(tasks) * 2),
                recommendation="Investigate failed tasks to identify root causes and optimize execution conditions"
            )
            insights.append(insight)
        
        avg_duration = await self._calculate_average_task_duration(tasks)
        long_running_tasks = [t for t in tasks.values() if t.get('duration', 0) > avg_duration * 2]
        
        if long_running_tasks:
            insight = PerformanceInsight(
                insight_type="Slow Task Execution",
                description=f"Several tasks exceeded average execution time: {len(long_running_tasks)} tasks",
                impact_score=min(0.9, len(long_running_tasks) / len(tasks) * 1.5),
                recommendation="Optimize task configuration, increase resource allocation, or review dependencies"
            )
            insights.append(insight)
        
        if resource_metrics.get('token_usage'):
            token_rate = resource_metrics['token_usage'].get('tokens_per_second', 0)
            if token_rate < 100:
                insight = PerformanceInsight(
                    insight_type="Low Token Throughput",
                    description=f"Token processing rate is below acceptable threshold: {token_rate} tokens/sec",
                    impact_score=min(0.8, max(0, (100 - token_rate) / 100)),
                    recommendation="Consider resource optimization or alternative LLM configurations"
                )
                insights.append(insight)
        
        resource_utilization = await self._calculate_resource_utilization(resource_metrics)
        if resource_utilization.get('cpu_utilization', 0) < 30:
            insight = PerformanceInsight(
                insight_type="Resource Underutilization",
                description=f"CPU utilization below optimal: {resource_utilization.get('cpu_utilization', 0)}%",
                impact_score=min(0.7, (60 - resource_utilization.get('cpu_utilization', 30)) / 70),
                recommendation="Scale down resources or review resource allocation strategy"
            )
            insights.append(insight)
        
        total_cost = resource_metrics.get('total_cost', 0)
        if total_cost > 100:  # Assuming dollar units
            insight = PerformanceInsight(
                insight_type="High Resource Cost",
                description=f"Total execution cost is high: ${total_cost:.4f}",
                impact_score=min(1.0, total_cost / 200),  # Normalizing to relative impact
                recommendation="Review cost optimization strategies or consider more efficient resource allocation"
            )
            insights.append(insight)
        
        return insights

    async def _generate_optimization_suggestions(self,
                                                workflow_metrics: Dict[str, Any],
                                                bottlenecks: List[PerformanceInsight]) -> List[PerformanceInsight]:
        """Generate specific optimization suggestions based on identified bottlenecks"""
        suggestions = []
        
        bottleneck_types = [insight.insight_type for insight in bottlenecks]
        
        if "Low Token Throughput" in bottleneck_types:
            suggestion = PerformanceInsight(
                insight_type="Throughput Optimization",
                description="Optimize token throughput through resource scaling",
                impact_score=0.9,
                recommendation="Implement auto-scaling policies based on token processing rate. Consider batch processing for better throughput"
            )
            suggestions.append(suggestion)
        
        if "Task Failure Rate" in bottleneck_types:
            suggestion = PerformanceInsight(
                insight_type="Reliability Enhancement",
                description="Improving task reliability and error handling",
                impact_score=0.8,
                recommendation="Invest in robust error handling, retry mechanisms, and fallback strategies. Consider circuit breaker patterns"
            )
            suggestions.append(suggestion)
        
        if "High Resource Cost" in bottleneck_types:
            suggestion = PerformanceInsight(
                insight_type="Cost Optimization",
                description="Reduce execution costs through efficiency improvements",
                impact_score=0.85,
                recommendation="Implement resource pooling, optimize model selection, use function calling where appropriate, configure adaptive batching"
            )
            suggestions.append(suggestion)
        
        if "Slow Task Execution" in bottleneck_types:
            suggestion = PerformanceInsight(
                insight_type="Latency Reduction",
                description="Improve task execution speed and overall workflow latency",
                impact_score=0.7,
                recommendation="Enable parallel execution for independent tasks, optimize prompts, reduce unnecessary computations, consider edge computing"
            )
            suggestions.append(suggestion)
        
        if "Resource Underutilization" in bottleneck_types:
            suggestion = PerformanceInsight(
                insight_type="Resource Optimization",
                description="Improve resource utilization efficiency",
                impact_score=0.6,
                recommendation="Implement autoscaling, right-size resource allocation based on actual usage patterns, optimize task batching"
            )
            suggestions.append(suggestion)
        
        return suggestions

    async def _analyze_resource_utilization(self, resource_metrics: Dict[str, Any]) -> Dict[str, float]:
        """Analyze resource utilization patterns"""
        utilization = {}
        
        if resource_metrics.get('resource_allocation'):
            allocation = resource_metrics['resource_allocation']
            utilization['cpu_utilization'] = allocation.get('cpu_usage', 0)
            utilization['memory_utilization'] = allocation.get('memory_usage', 0)
            utilization['network_utilization'] = allocation.get('network_usage', 0)
            utilization['storage_utilization'] = allocation.get('storage_usage', 0)
        
        return utilization

    async def _analyze_cost_efficiency(self, workflow_metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze cost efficiency of the workflow execution"""
        analysis = {
            'total_cost': 0,
            'cost_per_successful_task': 0,
            'cost_efficiency_score': 0,
            'optimization_potential': 0
        }
        
        tasks = workflow_metrics.get('tasks', {})
        total_cost = 0
        
        if workflow_metrics.get('successful_tasks'):
            for task in workflow_metrics['successful_tasks']:
                total_cost += task.get('cost', 0)
        
        analysis['total_cost'] = total_cost
        analysis['cost_per_successful_task'] = total_cost / len(workflow_metrics.get('successful_tasks', [])) if workflow_metrics.get('successful_tasks') else 0
        
        average_tokens = sum(task.get('token_count', 0) for task in tasks.values()) / len(tasks) if tasks else 0
        token_efficiency = average_tokens / total_cost if total_cost > 0 else 0
        
        analysis['cost_efficiency_score'] = min(1.0, token_efficiency / 10)  # Normalize to score
        
        analysis['optimization_potential'] = max(0, 1 - analysis['cost_efficiency_score'])
        
        return analysis

    async def _calculate_efficiency_score(self,
                                        durations: List[float],
                                        successful_tasks: int,
                                        total_tasks: int,
                                        throughput: float,
                                        total_cost: float) -> float:
        """Calculate overall workflow efficiency score"""
        try:
            if total_tasks == 0:
                return 0.0
            
            throughput_score = min(1.0, throughput / 1000)  # tokens per second
            cost_efficiency = max(0, 1 - (total_cost / (total_tasks * 10)))  # normalization
            success_rate = successful_tasks / total_tasks
            duration_efficiency = max(0, 1 - (np.mean(durations) / 3600)) if durations else 0  # per hour
            
            overall_score = (
                throughput_score * 0.3 +
                cost_efficiency * 0.25 +
                success_rate * 0.25 +
                duration_efficiency * 0.2
            )
            
            return min(1.0, overall_score)
            
        except Exception:
            return 0.0

    async def _calculate_average_task_duration(self, tasks: Dict[str, Any]) -> float:
        """Calculate average task duration from workflow metrics"""
        durations = [t.get('duration', 0) for t in tasks.values() if t.get('duration') and t.get('status') == 'completed']
        return np.mean(durations) if durations else 0

    async def _calculate_resource_utilization(self, resource_metrics: Dict[str, Any]) -> Dict[str, float]:
        """Calculate detailed resource utilization metrics"""
        utilization = {
            'cpu_utilization': 0.0,
            'memory_utilization': 0.0,
            'network_utilization': 0.0,
            'storage_utilization': 0.0
        }
        
        if resource_metrics.get('resource_usage'):
            usage = resource_metrics['resource_usage']
            if usage.get('cpu_percent'):
                utilization['cpu_utilization'] = usage['cpu_percent']
            if usage.get('memory_percent'):
                utilization['memory_utilization'] = usage['memory_percent']
            if usage.get('network_percent'):
                utilization['network_utilization'] = usage['network_percent']
            if usage.get('storage_percent'):
                utilization['storage_utilization'] = usage['storage_percent']
        
        return utilization

    async def _cache_report(self, workflow_id: str, report: PerformanceReport):
        """Cache the generated report"""
        if workflow_id not in self.insight_cache:
            self.insight_cache[workflow_id] = []
        self.insight_cache[workflow_id].append(report)
        
        # Keep only last 10 reports for specific workflow
        if len(self.insight_cache[workflow_id]) > 10:
            self.insight_cache[workflow_id].pop(0)

    async def get_cached_insights(self, workflow_id: str) -> List[PerformanceInsight]:
        """Get cached insights for a workflow"""
        return self.insight_cache.get(workflow_id, [])

    def generate_batch_reports(self, workflow_ids: List[str]) -> List[PerformanceReport]:
        """Generate performance reports for multiple workflows concurrently"""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        try:
            futures = [
                loop.run_in_executor(self.executor, self.generate_performance_report, wid)
                for wid in workflow_ids
            ]
            return loop.run_until_complete(asyncio.gather(*futures))
        finally:
            loop.close()

    def export_report_data(self, report: PerformanceReport, format: str = 'json') -> str:
        """Export report data in various formats"""
        report_dict = {
            'workflow_id': report.workflow_id,
            'timestamp': report.timestamp.isoformat(),
            'summary': report.execution_summary,
            'bottlenecks': [dict(insight._asdict()) for insight in report.bottlenecks],
            'suggestions': [dict(suggestion._asdict()) for suggestion in report.optimization_suggestions],
            'resource_utilization': report.resource_utilization,
            'cost_analysis': report.cost_analysis
        }
        
        return report_dict