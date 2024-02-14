import time
import threading
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

@dataclass
class MetricPoint:
    timestamp: float
    value: float
    metadata: Dict[str, Any] = field(default_factory=dict)

class PerformanceMonitor:
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.metrics: List[MetricPoint] = []
        self._lock = threading.Lock()
        self._monitoring = False
        self._monitor_thread = None
        
    def start_monitoring(self, interval: float = 1.0):
        if self._monitoring:
            return
            
        self._monitoring = True
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop, 
            args=(interval,),
            daemon=True
        )
        self._monitor_thread.start()
        logger.debug(f"Started performance monitoring with interval {interval}s")
    
    def stop_monitoring(self):
        self._monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join()
        logger.debug("Stopped performance monitoring")
    
    def _monitor_loop(self, interval: float):
        while self._monitoring:
            time.sleep(interval)
            self._record_timestamp()
    
    def record_metric(self, name: str, value: float, **metadata):
        with self._lock:
            self.metrics.append(MetricPoint(
                timestamp=time.time(),
                value=value,
                metadata={'name': name, **metadata}
            ))
            
            if len(self.metrics) > self.window_size:
                self.metrics.pop(0)
    
    def get_average(self, name: str, window: Optional[int] = None) -> float:
        with self._lock:
            window -= 1 if window else len(self.metrics)
            if window <= 0:
                return 0.0
                
            relevant_metrics = self.metrics[-window:]
            values = [
                m.value for m in relevant_metrics 
                if m.metadata.get('name') == name
            ]
            return sum(values) / len(values) if values else 0.0
    
    def get_stats(self, name: str) -> Dict[str, float]:
        with self._lock:
            values = [
                m.value for m in self.metrics 
                if m.metadata.get('name') == name
            ]
            if not values:
                return {'min': 0.0, 'max': 0.0, 'avg': 0.0}
            
            return {
                'min': min(values),
                'max': max(values),
                'avg': sum(values) / len(values)
            }
    
    def _record_timestamp(self):
        self.record_metric('timestamp', time.time())

class CostTracker:
    def __init__(self, currency: str = 'USD'):
        self.currency = currency
        self.costs: List[MetricPoint] = []
        self._lock = threading.Lock()
        self._rate_limits: Dict[str, float] = {}
        self._cache_misses: List[MetricPoint] = []
        
    def set_rate_limit(self, provider: str, tokens_per_second: float):
        self._rate_limits[provider] = tokens_per_second
        logger.debug(f"Set rate limit for {provider}: {tokens_per_second} tokens/s")
    
    def calculate_token_cost(self, provider: str, tokens: int, model: str = None) -> float:
        base_costs = {
            'openai': {
                'gpt-4': 0.03,
                'gpt-3.5-turbo': 0.0015,
                'gpt-4-turbo': 0.01
            },
            'anthropic': {
                'claude-3-opus': 0.015,
                'claude-3-sonnet': 0.003
            },
            'google': {
                'gemini-pro': 0.0005
            },
            'huggingface': {
                'default': 0.0001
            }
        }
        
        rate = self._rate_limits.get(provider, 100)
        time_cost = 1.0 / rate
        
        model_cost = base_costs.get(provider, {}).get(model, base_costs[provider].get('default', 0.0001))
        cost_per_token = model_cost / 1000
        
        total_cost = tokens * cost_per_token
        overhead_cost = time_cost * 0.01
        
        with self._lock:
            self.costs.append(MetricPoint(
                timestamp=time.time(),
                value=total_cost + overhead_cost,
                metadata={
                    'provider': provider,
                    'model': model or 'default',
                    'tokens': tokens,
                    'rate_limit': rate
                }
            ))
            
            if len(self.costs) > 100:
                self.costs.pop(0)
        
        return total_cost + overhead_cost
    
    def record_cache_miss(self, provider: str, miss_type: str = 'generic'):
        with self._lock:
            self._cache_misses.append(MetricPoint(
                timestamp=time.time(),
                value=0.001,
                metadata={
                    'provider': provider,
                    'type': miss_type
                }
            ))
            
            if len(self._cache_misses) > 100:
                self._cache_misses.pop(0)
    
    def get_total_cost(self, provider: Optional[str] = None) -> float:
        with self._lock:
            if provider:
                costs = [
                    m.value for m in self.costs 
                    if m.metadata.get('provider') == provider
                ]
            else:
                costs = [m.value for m in self.costs]
            
            return sum(costs) if costs else 0.0
    
    def get_cost_breakdown(self) -> Dict[str, Any]:
        with self._lock:
            providers = {}
            models = {}
            
            for metric in self.costs:
                provider = metric.metadata.get('provider')
                model = metric.metadata.get('model')
                
                if provider not in providers:
                    providers[provider] = 0.0
                providers[provider] += metric.value
                
                if model not in models:
                    models[model or 'default'] = {}
                if provider not in models[model]:
                    models[model][provider] = 0.0
                models[model][provider] += metric.value
            
            return {
                'total': sum([m.value for m in self.costs]),
                'by_provider': providers,
                'by_model': models
            }
    
    def get_cache_hit_rate(self) -> float:
        with self._lock:
            total_cache_seeks = len(self.costs) + len(self._cache_misses)
            cache_hits = len(self.costs)
            
            return cache_hits / total_cache_seeks if total_cache_seeks > 0 else 0.0
    
    def estimate_daily_cost(self, provider: str, queries_per_day: int) -> float:
        avg_cost = self.get_total_cost(provider) / len(self.costs) if self.costs else 0
        return avg_cost * queries_per_day