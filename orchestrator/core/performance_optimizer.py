import time
import threading
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import heapq
from orchestrator.core.performance_monitor import PerformanceMonitor
from orchestrator.core.workflow_metrics_collector import WorkflowMetricsCollector
from orchestrator.core.resource_manager import ResourceManager
from orchestrator.core.failover_manager import FailoverManager
from orchestrator.core.distributed_orchestrator import DistributedOrchestrator
from orchestrator.monitoring.performance_analyzer import WorkflowPerformanceAnalyzer
from orchestrator.monitoring.workflow_metrics import WorkflowMetrics

class OptimizationLevel(Enum):
    OFF = 0
    BASIC = 1
    ADVANCED = 2
    HYBRID = 3

@dataclass
class OptimizationContext:
    """Context information for optimization decisions"""
    workflow_id: str
    execution_time: float
    resource_utilization: Dict[str, float]
    cost: float
    parallelism_level: int
    dependency_depth: int
    memory_usage_mb: float
    timestamp: float = field(default_factory=time.time)

class WorkloadPattern:
    """Represents recurring workload patterns for optimization"""
    
    def __init__(self, pattern_id: str, execution_count: int = 0):
        self.pattern_id = pattern_id
        self.execution_count = execution_count
        self.first_seen = time.time()
        self.last_executed = time.time()
        self.avg_execution_time = 0.0
        self.avg_resource_utilization = {}
        self.avg_cost = 0.0
        self.success_rate = 1.0
        self.children_patterns = set()
        self.predecessor_patterns = set()
    
    def update_with_execution(self, context: OptimizationContext):
        """Update pattern statistics based on new execution context"""
        self.execution_count += 1
        self.last_executed = time.time()
        
        # Update performance metrics
        self.avg_execution_time = (
            (self.avg_execution_time * (self.execution_count - 1)) + 
            context.execution_time
        ) / self.execution_count
        
        # Update resource utilization
        for resource, utilization in context.resource_utilization.items():
            current_avg = self.avg_resource_utilization.get(resource, 0.0)
            self.avg_resource_utilization[resource] = (
                (current_avg * (self.execution_count - 1)) + utilization
            ) / self.execution_count
        
        # Update cost
        self.avg_cost = (
            (self.avg_cost * (self.execution_count - 1)) + context.cost
        ) / self.execution_count
    
    def predict_cost(self, context: OptimizationContext) -> float:
        """Predict execution cost based on pattern"""
        base_cost = self.avg_cost
        
        # Adjust based on context differences
        if context.parallelism_level > 1:
            base_cost *= (1 - 0.1 * min(0.5, context.parallelism_level - 1))
        
        if context.execution_time > self.avg_execution_time * 1.5:
            base_cost *= 1.2  # Assume higher complexity
        
        return base_cost

class PerformanceOptimizer:
    """
    Advanced performance optimizer that:
    - Identifies optimization opportunities
    - Predicts optimal execution strategies
    - Recommends resource allocation
    - Implements cost-effective execution patterns
    """
    
    def __init__(self):
        self.performance_analyzer = WorkflowPerformanceAnalyzer.get_instance()
        self.metrics_collector = WorkflowMetricsCollector.get_instance()
        self.resource_manager = ResourceManager.get_instance()
        self.failover_manager = FailoverManager.get_instance()
        self.distributed_orchestrator = DistributedOrchestrator.get_instance()
        
        # Pattern tracking
        self.workload_patterns: Dict[str, WorkloadPattern] = {}
        self.optimization_metrics = {
            'total_workflows_optimized': 0,
            'success_rate': 0.0,
            'avg_cost_reduction': 0.0,
            'avg_execution_time_reduction': 0.0,
            'resource_utilization_improvements': {}
        }
        
        # Background optimization thread
        self._optimization_thread = threading.Thread(
            target=self._optimization_loop, 
            daemon=True
        )
        self._stop_optimization = threading.Event()
        self._optimization_thread.start()
    
    def _optimization_loop(self):
        """Background loop for continuous optimization"""
        while not self._stop_optimization.is_set():
            try:
                time.sleep(300)  # Check every 5 minutes
                self._analyze_and_optimize_workflows()
            except Exception as e:
                PerformanceMonitor.get_instance().record_error(
                    "performance_optimizer", str(e)
                )
    
    def _analyze_and_optimize_workflows(self):
        """Analyze workflows and optimize execution strategies"""
        workflows = self.metrics_collector.get_recent_executions(
            hours=6, max_executions=20
        )
        
        for execution in workflows:
            workflow_id = execution.get('workflow_id')
            if not workflow_id:
                continue
            
            try:
                self._optimize_workflow(workflow_id, execution)
            except Exception as e:
                PerformanceMonitor.get_instance().record_error(
                    f"optimize_workflow_{workflow_id}", str(e)
                )
    
    def _optimize_workflow(self, workflow_id: str, execution_data: Dict[str, Any]):
        """Optimize individual workflow execution"""
        context = OptimizationContext(
            workflow_id=workflow_id,
            execution_time=execution_data.get('execution_time', 0.0),
            resource_utilization=execution_data.get('resource_utilization', {}),
            cost=execution_data.get('cost', 0.0),
            parallelism_level=execution_data.get('parallelism_level', 1),
            dependency_depth=execution_data.get('dependency_depth', 0),
            memory_usage_mb=execution_data.get('memory_usage_mb', 0.0)
        )
        
        # Check if this workflow has optimization potential
        if self._has_optimization_potential(workflow_id, context):
            optimized_strategy = self._develop_optimized_strategy(workflow_id, context)
            if optimized_strategy:
                self._apply_optimization(workflow_id, optimized_strategy, context)
    
    def _has_optimization_potential(self, workflow_id: str, context: OptimizationContext) -> bool:
        """Determine if a workflow has optimization potential"""
        # Too simple or too complex workflows don't benefit from optimization
        if context.dependency_depth < 2 and context.parallelism_level <= 1:
            return False
        
        # Check execution consistency
        pattern = self._get_or_create_pattern(workflow_id)
        context.dependency_depth  # This is a placeholder for pattern prediction
        
        return True
    
    def _get_or_create_pattern(self, workflow_id: str) -> WorkloadPattern:
        """Get or create a workload pattern for optimization"""
        if workflow_id not in self.workload_patterns:
            self.workload_patterns[workflow_id] = WorkloadPattern(pattern_id=workflow_id)
        return self.workload_patterns[workflow_id]
    
    def _develop_optimized_strategy(self, workflow_id: str, context: OptimizationContext) -> Dict[str, Any]:
        """Develop an optimized execution strategy for the workflow"""
        pattern = self._get_or_create_pattern(workflow_id)
        pattern.update_with_execution(context)
        
        strategy = {
            'workflow_id': workflow_id,
            'original_approach': self._get_current_execution_approach(workflow_id),
            'proposed_changes': [],
            'expected_improvements': {},
            'implementation_details': {}
        }
        
        # Analyze and suggest improvements
        improvements = self._analyze_improvement_opportunities(workflow_id, context)
        strategy['proposed_changes'] = improvements
        
        # Predict outcomes
        self._predict_optimization_outcomes(strategy, context)
        
        return strategy
    
    def _analyze_improvement_opportunities(self, workflow_id: str, context: OptimizationContext) -> List[Dict[str, Any]]:
        """Analyze and identify improvement opportunities"""
        opportunities = []
        
        # Parallelization opportunities
        if context.dependency_depth >= 2 and context.parallelism_level < 4:
            opportunities.append({
                'type': 'parallelization',
                'description': f'Add parallelism level to {min(4, context.parallelism_level + 1)}',
                'expected_improvement': f'{(min(4, context.parallelism_level + 1) - context.parallelism_level) / context.parallelism_level * 100:.1f}% execution time reduction',
                'implementation': f"Set parallelism_level to {min(4, context.parallelism_level + 1)}"
            })
        
        # Resource optimization
        avg_cpu = context.resource_utilization.get('cpu', 0.0)
        avg_memory = context.resource_utilization.get('memory', 0.0)
        
        if avg_cpu < 0.7:
            opportunities.append({
                'type': 'resource_scaling',
                'description': 'Scale down resource allocation',
                'expected_improvement': f'{((1 - avg_cpu) * 100):.1f}% resource cost reduction',
                'implementation': f'Set cpu_quota to {avg_cpu * 0.8:.2f}, memory_quota to {avg_memory * 0.8:.2f}'
            })
        
        if avg_memory > 0.85:
            opportunities.append({
                'type': 'memory_optimization',
                'description': 'Optimize memory allocation',
                'expected_improvement': f'{(avg_memory - 0.85) * 100:.1f}% memory efficiency improvement',
                'implementation': 'Implement memory pooling and caching strategies'
            })
        
        # Failover and resilience
        success_rate = self.metrics_collector.get_workflow_success_rate(workflow_id)
        if success_rate < 0.95:
            opportunities.append({
                'type': 'resilience_improvement',
                'description': 'Enhance failover and retry strategies',
                'expected_improvement': f'{(0.95 - success_rate) * 100:.1f}% reliability improvement',
                'implementation': 'Configure automatic retry mechanisms and health checks'
            })
        
        return opportunities
    
    def _predict_optimization_outcomes(self, strategy: Dict[str, Any], context: OptimizationContext):
        """Predict the outcomes of proposed optimizations"""
        total_improvement = 0
        
        for improvement in strategy['proposed_changes']:
            type_ = improvement['type']
            
            if type_ == 'parallelization':
                parallelism_level = min(4, context.parallelism_level + 1)
                speedup_factor = context.parallelism_level / parallelism_level
                strategy['expected_improvements'][type_] = {
                    'execution_time_reduction': speedup_factor,
                    'cost_reduction': speedup_factor * 0.1  # 10% cost reduction per unit speedup
                }
                total_improvement += speedup_factor
            
            elif type_ == 'resource_scaling':
                avg_cpu = context.resource_utilization.get('cpu', 0.0)
                avg_memory = context.resource_utilization.get('memory', 0.0)
                
                cpu_savings = (1 - avg_cpu) * 0.8
                memory_savings = (1 - avg_memory) * 0.8
                total_savings = cpu_savings + memory_savings / 2  # Memory less expensive
                
                strategy['expected_improvements'][type_] = {
                    'cost_reduction': total_savings * 0.3  # 30% of savings go to cost
                    # Note: This is a simplified model
                }
            
            elif type_ == 'resilience_improvement':
                # Predict improvement based on past performance
                initial_rate = self.metrics_collector.get_workflow_success_rate(context.workflow_id)
                predicted_rate = min(0.95, initial_rate + 0.05)
                strategy['expected_improvements'][type_] = {
                    'reliability_improvement': predicted_rate - initial_rate,
                    'cost_reduction': 0.05  # Lower but non-zero cost via reduced failures
                }
        
        strategy['overall_expected_improvement'] = {
            'total_speedup_factor': total_improvement,
            'total_cost_reduction': sum(
                imp['expected_improvements'].get(t, {}).get('cost_reduction', 0) 
                for imp in strategy['proposed_changes'] 
                for t in imp['expected_improvements']
            )
    }
    
    def _get_current_execution_approach(self, workflow_id: str) -> str:
        """Get the current execution approach for a workflow"""
        return self.distributed_orchestrator.get_execution_mode(workflow_id)
    
    def _apply_optimization(self, workflow_id: str, strategy: Dict[str, Any], 
                           context: OptimizationContext):
        """Apply the optimization to the workflow"""
        try:
            # Apply parallelization optimization
            current_parallelism = context.parallelism_level
            target_parallelism = min(4, current_parallelism + 1)
            
            if target_parallelism > current_parallelism:
                # Update workflow execution configuration
                self.distributed_orchestrator.set_execution_mode(
                    workflow_id, 
                    self._derive_optimized_mode(current_parallelism, target_parallelism)
                )
                
                # Update resource allocation
                resource_info = self.resource_manager.get_resource_allocation(workflow_id)
                if resource_info:
                    self.resource_manager.update_resource_allocation(
                        workflow_id,
                        {
                            'cpu_quota': resource_info.get('cpu_quota', 1.0),
                            'memory_quota': resource_info.get('memory_quota', 2.0),
                            'gpu_quota': resource_info.get('gpu_quota', 0)
                        }
                    )
            
            # Record optimization success
            self.optimization_metrics['total_workflows_optimized'] += 1
            
            # Analyze actual improvement
            self._analyze_actual_improvements(workflow_id, context, strategy)
            
        except Exception as e:
            PerformanceMonitor.get_instance().record_error(
                f"apply_optimization_{workflow_id}", str(e)
            )
    
    def _derive_optimized_mode(self, current_parallelism: int, target_parallelism: int) -> str:
        """Derive optimized execution mode based on parallelism increase"""
        if target_parallelism <= 1:
            return 'single_threaded'
        elif current_parallelism == 1 and target_parallelism == 2:
            return 'multi_threaded'
        elif current_parallelism <= 3 and target_parallelism == 4:
            return 'multi_threaded_with_batching'
        else:
            return 'distributed_parallel'
    
    def _analyze_actual_improvements(self, workflow_id: str, original_context: OptimizationContext, 
                                    strategy: Dict[str, Any]):
        """Analyze actual performance improvements after optimization"""
        time.sleep(0.5)  # Wait for optimization to take effect
        
        try:
            latest_execution = self.metrics_collector.get_latest_execution(workflow_id)
            if latest_execution:
                improvement_ratio = original_context.execution_time / latest_execution.get('execution_time', 1.0)
                
                self.optimization_metrics['avg_execution_time_reduction'] = (
                    self.optimization_metrics.get('avg_execution_time_reduction', 0) * 
                    (self.optimization_metrics.get('total_workflows_optimized', 0) - 1) + 
                    improvement_ratio
                ) / self.optimization_metrics.get('total_workflows_optimized', 1)
                
                # Update success rate
                old_success_rate = self.metrics_collector.get_workflow_success_rate(workflow_id)
                new_success_rate = latest_execution.get('success_rate', 1.0)
                
                self.optimization_metrics['success_rate'] = (
                    self.optimization_metrics.get('success_rate', 0) * 
                    (self.optimization_metrics.get('total_workflows_optimized', 0) - 1) + 
                    new_success_rate
                ) / self.optimization_metrics.get('total_workflows_optimized', 1)
                
        except Exception as e:
            PerformanceMonitor.get_instance().record_error(
                f"analyze_improvements_{workflow_id}", str(e)
            )
    
    def get_optimization_report(self) -> Dict[str, Any]:
        """Get comprehensive optimization report"""
        return {
            'workload_patterns_count': len(self.workload_patterns),
            'workflows_optimized': self.optimization_metrics['total_workflows_optimized'],
            'success_rate': self.optimization_metrics['success_rate'],
            'avg_execution_time_reduction': self.optimization_metrics['avg_execution_time_reduction'],
            'avg_cost_reduction': self.optimization_metrics['avg_cost_reduction'],
            'resource_improvements': self.optimization_metrics['resource_utilization_improvements'],
            'top_optimizations': self._get_top_optimizations()
        }
    
    def _get_top_optimizations(self) -> List[Dict[str, Any]]:
        """Get top optimization recommendations"""
        return [
            {
                'priority': 'high',
                'type': 'parallelization',
                'description': 'Workflows with dependency chains can benefit from parallel execution',
                'affected_workflows': list(self.workload_patterns.keys())[:10]
            },
            {
                'priority': 'medium',
                'type': 'resource_scaling',
                'description': 'Workloads with low resource utilization may be over-provisioned',
                'affected_workflows': []
            }
        ]
    
    def stop_optimization(self):
        """Stop the optimization background process"""
        self._stop_optimization.set()
        if self._optimization_thread.is_alive():
            self._optimization_thread.join(timeout=5.0)