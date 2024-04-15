import json
import asyncio
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import networkx as nx
from PIL import Image
import io

from ..core.workflow import Workflow, WorkflowStatus
from ..core.orchestrator import Orchestrator
from ..core.performance_monitor import PerformanceMetrics


class WorkflowVisualizer:
    """
    Advanced workflow visualization and monitoring dashboard.
    Provides real-time visualization of workflow execution,
    performance metrics, and dependency relationships.
    """
    
    def __init__(self, orchestrator: Orchestrator, output_dir: str = "visualizations"):
        """
        Initialize the workflow visualizer.
        
        Args:
            orchestrator: The orchestrator instance to monitor
            output_dir: Directory to save visualization outputs
        """
        self.orchestrator = orchestrator
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Create subdirectories for different visualization types
        self.figures_dir = self.output_dir / "figures"
        self.charts_dir = self.output_dir / "charts"
        self.gifs_dir = self.output_dir / "gifs"
        
        for directory in [self.figures_dir, self.charts_dir, self.gifs_dir]:
            directory.mkdir(exist_ok=True)
        
        # Visualization state
        self.current_metrics: Optional[PerformanceMetrics] = None
        self.workflow_history: List[Dict] = []
        self.active_figures: Dict[str, plt.Figure] = {}
        
        # Performance tracking
        self.execution_times: List[float] = []
        self.resource_usage: Dict[str, List[float]] = {
            'cpu': [], 'memory': [], 'gpu': [], 'network': []
        }
        
        # Color mapping for workflow states
        self.state_colors = {
            WorkflowStatus.PENDING: '#FFD700',
            WorkflowStatus.RUNNING: '#4CAF50',
            WorkflowStatus.COMPLETED: '#2196F3',
            WorkflowStatus.FAILED: '#F44336',
            WorkflowStatus.CANCELLED: '#9E9E9E'
        }
        
    def update_metrics(self) -> None:
        """Update current performance metrics."""
        try:
            self.current_metrics = self.orchestrator.get_performance_metrics()
            if self.current_metrics:
                # Track execution times
                if hasattr(self.current_metrics, 'last_execution_time'):
                    self.execution_times.append(
                        self.current_metrics.last_execution_time
                    )
                    if len(self.execution_times) > 100:
                        self.execution_times.pop(0)
                
                # Track resource usage
                if hasattr(self.current_metrics, 'resource_usage'):
                    self.resource_usage['cpu'].append(
                        self.current_metrics.resource_usage.get('cpu', 0)
                    )
                    self.resource_usage['memory'].append(
                        self.current_metrics.resource_usage.get('memory', 0)
                    )
                    self.resource_usage['gpu'].append(
                        self.current_metrics.resource_usage.get('gpu', 0)
                    )
                
                # Record workflow history
                if hasattr(self, 'workflow_history'):
                    self.workflow_history.append({
                        'timestamp': datetime.now().isoformat(),
                        'total_workflows': len(self.orchestrator.workflows),
                        'active_workflows': len([w for w in self.orchestrator.workflows 
                                               if w.status == WorkflowStatus.RUNNING]),
                        'completed_workflows': len([w for w in self.orchestrator.workflows 
                                                  if w.status == WorkflowStatus.COMPLETED])
                    })
        except Exception as e:
            print(f"Error updating metrics: {e}")
    
    def visualize_workflow_dependencies(self, workflow_id: Optional[str] = None) -> str:
        """
        Create a visualization of workflow dependency graph.
        
        Args:
            workflow_id: Specific workflow ID to visualize (optional)
            
        Returns:
            Path to the generated visualization file
        """
        try:
            # Get workflows to visualize
            if workflow_id:
                workflows = [self.orchestrator.get_workflow(workflow_id)]
            else:
                workflows = self.orchestrator.workflows.copy()
            
            # Create dependency graph
            G = nx.DiGraph()
            
            # Add nodes
            positions = {}
            for idx, workflow in enumerate(workflows):
                G.add_node(workflow.id, 
                         name=workflow.name,
                         status=workflow.status.name,
                         created=workflow.created_at,
                         type=workflow.type)
                positions[workflow.id] = (idx * 2, 0)
            
            # Add edges for dependencies
            for workflow in workflows:
                for dep_id in workflow.dependencies:
                    if self.orchestrator.get_workflow(dep_id):
                        G.add_edge(dep_id, workflow.id)
            
            # Create figure
            plt.figure(figsize=(20, 12))
            
            # Draw graph
            nx.draw(G, positions, 
                   with_labels=True,
                   node_color=[self.state_colors.get(
                       getattr(w, 'status', WorkflowStatus.PENDING)
                   ) for w in workflows],
                   node_size=3000,
                   node_shape='s',
                   linewidths=2,
                   font_size=10,
                   font_weight='bold',
                   arrowsize=20,
                   connectionstyle='arc3,rad=0.1')
            
            # Add title and labels
            plt.title('Workflow Dependency Graph', fontsize=16, fontweight='bold')
            plt.xlabel('Workflows', fontsize=12)
            plt.ylabel('Dependencies', fontsize=12)
            
            # Add color legend
            status_patches = [mpatches.Patch(color=color, label=status.name) 
                            for status, color in self.state_colors.items()]
            plt.legend(handles=status_patches, loc='upper right')
            
            # Save figure
            output_path = self.figures_dir / f"workflow_dependencies_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.tight_layout()
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return str(output_path)
            
        except Exception as e:
            print(f"Error creating dependency visualization: {e}")
            return ""
    
    def visualize_performance_metrics(self) -> str:
        """
        Create performance metrics dashboard.
        
        Returns:
            Path to the generated visualization file
        """
        try:
            if not self.current_metrics:
                return ""
            
            plt.figure(figsize=(20, 15))
            
            # Create subplots
            gs = plt.GridSpec(3, 2, hspace=0.3, wspace=0.3)
            
            # Execution time plot
            ax1 = plt.subplot(gs[0, :])
            if self.execution_times:
                ax1.plot(self.execution_times, color='blue', linewidth=2)
                ax1.set_title('Execution Times Over Time', fontsize=14, fontweight='bold')
                ax1.set_xlabel('Execution Number')
                ax1.set_ylabel('Time (seconds)')
                ax1.grid(True, alpha=0.3)
            
            # Resource usage plots
            ax2 = plt.subplot(gs[1, 0])
            if self.resource_usage['cpu']:
                ax2.fill_between(range(len(self.resource_usage['cpu'])), 
                               self.resource_usage['cpu'], alpha=0.6, color='red')
                ax2.set_title('CPU Usage', fontsize=12, fontweight='bold')
                ax2.set_ylabel('CPU %')
            
            ax3 = plt.subplot(gs[1, 1])
            if self.resource_usage['memory']:
                ax3.fill_between(range(len(self.resource_usage['memory'])), 
                               self.resource_usage['memory'], alpha=0.6, color='blue')
                ax3.set_title('Memory Usage', fontsize=12, fontweight='bold')
                ax3.set_ylabel('Memory %')
            
            # Workflow status distribution
            ax4 = plt.subplot(gs[2, :])
            status_counts = {}
            for workflow in self.orchestrator.workflows:
                status_counts[workflow.status.name] = status_counts.get(workflow.status.name, 0) + 1
            
            colors = [self.state_colors.get(s, '#999999') for s in status_counts.keys()]
            wedges, texts, autotexts = ax4.pie(status_counts.values(), 
                                             labels=status_counts.keys(),
                                             colors=colors,
                                             autopct='%1.1f%%',
                                             startangle=90)
            ax4.set_title('Workflow Status Distribution', fontsize=14, fontweight='bold')
            
            plt.tight_layout()
            
            # Save figure
            output_path = self.charts_dir / f"performance_dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            return str(output_path)
            
        except Exception as e:
            print(f"Error creating performance visualization: {e}")
            return ""
    
    def generate_interactive_dashboard(self) -> str:
        """
        Generate an interactive dashboard with multiple visualizations.
        
        Returns:
            Path to the generated HTML dashboard
        """
        try:
            # Create summary metrics
            self.update_metrics()
            
            html_content = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <title>Distributed LLM Workflow Dashboard</title>
                <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
                <style>
                    body {{
                        font-family: Arial, sans-serif;
                        margin: 20px;
                        background-color: #f5f5f5;
                    }}
                    .dashboard {{
                        display: grid;
                        grid-template-columns: 1fr 1fr;
                        gap: 20px;
                        margin-bottom: 20px;
                    }}
                    .card {{
                        background: white;
                        border-radius: 8px;
                        padding: 20px;
                        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                    }}
                    .metric {{ text-align: center; padding: 10px; }}
                    .metric-value {{
                        font-size: 2em;
                        font-weight: bold;
                        color: #2196F3;
                    }}
                    .metric-label {{
                        color: #666;
                        font-size: 0.9em;
                    }}
                    .status-grid {{
                        display: grid;
                        grid-template-columns: repeat(3, 1fr);
                        gap: 10px;
                        margin-top: 10px;
                    }}
                    .status-item {{
                        padding: 10px;
                        border-radius: 4px;
                        text-align: center;
                        background-color: #f0f0f0;
                    }}
                </style>
            </head>
            <body>
                <h1>Distributed LLM Workflow Dashboard</h1>
                <div class="dashboard">
                    <div class="card">
                        <h2>System Overview</h2>
                        <div class="status-grid">
                            <div class="status-item">
                                <div class="metric-value">{len(self.orchestrator.workflows)}</div>
                                <div class="metric-label">Total Workflows</div>
                            </div>
                            <div class="status-item">
                                <div class="metric-value">{len([w for w in self.orchestrator.workflows if w.status.name == 'RUNNING'])}</div>
                                <div class="metric-label">Active</div>
                            </div>
                            <div class="status-item">
                                <div class="metric-value">{len([w for w in self.orchestrator.workflows if w.status.name == 'COMPLETED'])}</div>
                                <div class="metric-label">Completed</div>
                            </div>
                        </div>
                    </div>
                    
                    <div class="card">
                        <h2>Performance Metrics</h2>
                        <div class="metric">
                            <div class="metric-value">{self.current_metrics.avg_execution_time:.2f}s</div>
                            <div class="metric-label">Average Execution Time</div>
                        </div>
                        <div class="metric">
                            <div class="metric-value">{len(self.execution_times)}</div>
                            <div class="metric-label">Executions Recorded</div>
                        </div>
                    </div>
                </div>
                
                <div class="card">
                    <h2>Workflow Status</h2>
                    <div class="status-grid">
            """
            
            # Add status badges
            status_types = ['PENDING', 'RUNNING', 'COMPLETED', 'FAILED', 'CANCELLED']
            for status in status_types:
                count = len([w for w in self.orchestrator.workflows if w.status.name == status])
                html_content += f"""
                        <div class="status-item" style="background-color: {self.state_colors.get(WorkflowStatus[status], '#999999')}; color: white;">
                            <strong>{status}</strong><br>{count}
                        </div>
                """
            
            html_content += """
                    </div>
                </div>
            </body>
            </html>
            """
            
            # Save HTML file
            output_path = self.output_dir / f"dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
            with open(output_path, 'w') as f:
                f.write(html_content)
            
            return str(output_path)
            
        except Exception as e:
            print(f"Error creating interactive dashboard: {e}")
            return ""
    
    def start_realtime_monitoring(self, interval: float = 5.0) -> asyncio.Task:
        """
        Start real-time monitoring with automatic visualization updates.
        
        Args:
            interval: Update interval in seconds
            
        Returns:
            Async task for monitoring loop
        """
        async def monitor():
            while True:
                try:
                    self.update_metrics()
                    
                    # Generate visualizations periodically
                    if len(self.execution_times) % 10 == 0:
                        self.visualize_performance_metrics()
                    
                    await asyncio.sleep(interval)
                    
                except Exception as e:
                    print(f"Error in realtime monitoring: {e}")
                    await asyncio.sleep(interval)
        
        return asyncio.create_task(monitor())
    
    def generate_static_summary(self) -> str:
        """
        Generate a comprehensive static summary report.
        
        Returns:
            Path to the generated report
        """
        try:
            # Get workflow statistics
            total_workflows = len(self.orchestrator.workflows)
            completed = len([w for w in self.orchestrator.workflows if w.status == WorkflowStatus.COMPLETED])
            running = len([w for w in self.orchestrator.workflows if w.status == WorkflowStatus.RUNNING])
            failed = len([w for w in self.orchestrator.workflows if w.status == WorkflowStatus.FAILED])
            
            # Calculate success rate
            success_rate = (completed / total_workflows * 100) if total_workflows > 0 else 0
            
            # Generate LaTeX report
            report_content = f"""
            \\documentclass{{article}}
            \\usepackage[utf8]{{inputenc}}
            \\usepackage{{graphicx}}
            \\usepackage{{amsmath}}
            \\usepackage{{booktabs}}
            
            \\title{{Distributed LLM Workflow Report}}
            \\date{{{datetime.now().strftime('%B %d, %Y')}}}
            
            \\begin{{document}}
            
            \\maketitle
            
            \\section{{Executive Summary}}
            Total Workflows: {total_workflows}
            \\newline
            Success Rate: {success_rate:.1f}%
            \\newline
            Active Workflows: {running}
            \\newline
            Completed Workflows: {completed}
            \\newline
            Failed Workflows: {failed}
            
            \\section{{Performance Metrics}}
            
            \\subsection{{Execution Times}}
            Average: {self.current_metrics.avg_execution_time:.2f}s (if available)
            
            \\subsection{{Resource Utilization}}
            CPU: {sum(self.resource_usage['cpu'][-10:]) / max(len(self.resource_usage['cpu'][-10:]), 1):.1f}% avg
            Memory: {sum(self.resource_usage['memory'][-10:]) / max(len(self.resource_usage['memory'][-10:]), 1):.1f}% avg
            
            \\section{{Workflow Status Distribution}}
            
            <table>
            <tr>
            <th>Status</th>
            <th>Count</th>
            <th>Percentage</th>
            </tr>
            """
            
            for status in WorkflowStatus:
                count = len([w for w in self.orchestrator.workflows if w.status == status])
                percentage = (count / total_workflows * 100) if total_workflows > 0 else 0
                report_content += f"""
            <tr>
            <td>{status.name}</td>
            <td>{count}</td>
            <td>{percentage:.1f}%</td>
            </tr>
            """
            
            report_content += """
            </table>
            
            \\end{document}
            """
            
            # Save report
            output_path = self.output_dir / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.tex"
            with open(output_path, 'w') as f:
                f.write(report_content)
            
            return str(output_path)
            
        except Exception as e:
            print(f"Error generating static report: {e}")
            return ""
    
    def cleanup_old_visualizations(self, days_to_keep: int = 7) -> None:
        """Remove old visualization files."""
        try:
            cutoff_date = datetime.now() - timedelta(days=days_to_keep)
            
            # Clean up figures
            for file_path in self.figures_dir.iterdir():
                if file_path.stat().st_mtime < cutoff_date.timestamp():
                    file_path.unlink()
            
            # Clean up charts
            for file_path in self.charts_dir.iterdir():
                if file_path.stat().st_mtime < cutoff_date.timestamp():
                    file_path.unlink()
            
            # Clean up GIFs
            for file_path in self.gifs_dir.iterdir():
                if file_path.stat().st_mtime < cutoff_date.timestamp():
                    file_path.unlink()
                    
        except Exception as e:
            print(f"Error cleaning up old visualizations: {e}")


class WorkflowVisualizationManager:
    """
    Manager class for coordinating workflow visualizations across the orchestrator.
    """
    
    def __init__(self, orchestrator: Orchestrator):
        """Initialize the visualization manager."""
        self.orchestrator = orchestrator
        self.visualizers: Dict[str, WorkflowVisualizer] = {}
        self.monitoring_tasks: Dict[str, asyncio.Task] = {}
        
    def add_workflow_visualizer(self, workflow_id: str) -> WorkflowVisualizer:
        """Create a visualizer for a specific workflow."""
        visualizer = WorkflowVisualizer(self.orchestrator)
        self.visualizers[workflow_id] = visualizer
        return visualizer
    
    def get_visualizer(self, workflow_id: Optional[str] = None) -> WorkflowVisualizer:
        """Get or create a visualizer for a workflow."""
        if workflow_id:
            if workflow_id not in self.visualizers:
                self.visualizers[workflow_id] = WorkflowVisualizer(self.orchestrator)
            return self.visualizers[workflow_id]
        else:
            # Return the main orchestrator visualizer
            if 'main' not in self.visualizers:
                self.visualizers['main'] = WorkflowVisualizer(self.orchestrator)
            return self.visualizers['main']
    
    async def start_dashboard_monitoring(self) -> None:
        """Start the main dashboard monitoring."""
        if 'main' in self.visualizers:
            self.monitoring_tasks['main'] = self.visualizers['main'].start_realtime_monitoring()
    
    def get_dashboard_url(self) -> str:
        """Get the URL to the interactive dashboard."""
        dashboard_path = self.visualizers.get('main', WorkflowVisualizer(self.orchestrator)).generate_interactive_dashboard()
        return f"file://{dashboard_path}"


# Extended Orchestrator functionality
def visualize_workflow(workflow_visualizer: WorkflowVisualizer, 
                     workflow_id: Optional[str] = None) -> str:
    """Convenience function to visualize a workflow."""
    return workflow_visualizer.visualize_workflow_dependencies(workflow_id)


def visualize_performance(workflow_visualizer: WorkflowVisualizer) -> str:
    """Convenience function to visualize performance metrics."""
    return workflow_visualizer.visualize_performance_metrics()


def create_interactive_dashboard(orchestrator: Orchestrator,
                              output_dir: str = "dashboard") -> str:
    """Create an interactive dashboard for the orchestrator."""
    visualizer = WorkflowVisualizer(orchestrator, output_dir)
    return visualizer.generate_interactive_dashboard()
