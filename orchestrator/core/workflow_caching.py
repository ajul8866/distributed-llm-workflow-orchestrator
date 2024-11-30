from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set
import hashlib
import json
from pathlib import Path
import pickle
import logging
from orchestrator.core.workflow_status import WorkflowStatus
from orchestrator.core.workflow_metrics import WorkflowMetrics

logger = logging.getLogger(__name__)

class WorkflowCache:
    def __init__(self, cache_dir: str = "cache/workflows", ttl_hours: int = 24):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ttl_hours = ttl_hours
        self._workflows: Dict[str, Dict[str, Any]] = {}
        self._load_cache()
        
    def _get_cache_key(self, workflow_id: str, step_name: str) -> str:
        content = f"{workflow_id}:{step_name}:{datetime.now().strftime('%Y%m%d')}"
        return hashlib.sha256(content.encode()).hexdigest()
    
    def _get_workflow_cache_key(self, workflow_id: str) -> str:
        content = f"workflow:{workflow_id}:{datetime.now().strftime('%Y%m%d')}"
        return hashlib.sha256(content.encode()).hexdigest()
    
    def _clean_expired_entries(self):
        current_time = datetime.now()
        expired_keys = []
        
        for key, data in self._workflows.items():
            last_access = data.get('last_access')
            if last_access:
                last_access_time = datetime.fromisoformat(last_access)
                if (current_time - last_access_time).total_seconds() > (self.ttl_hours * 3600):
                    expired_keys.append(key)
        
        for key in expired_keys:
            del self._workflows[key]
            logger.info(f"Removed expired cache entry: {key[:8]}...")
    
    def _load_cache(self):
        cache_file = self.cache_dir / "cache_data.pkl"
        if cache_file.exists():
            try:
                with open(cache_file, 'rb') as f:
                    self._workflows = pickle.load(f)
                self._clean_expired_entries()
                logger.info(f"Loaded {len(self._workflows)} cache entries")
            except Exception as e:
                logger.error(f"Failed to load cache: {e}")
                self._workflows = {}
    
    def _save_cache(self):
        cache_file = self.cache_dir / "cache_data.pkl"
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(self._workflows, f)
            logger.debug(f"Saved {len(self._workflows)} cache entries")
        except Exception as e:
            logger.error(f"Failed to save cache: {e}")
    
    def get_workflow_result(self, workflow_id: str, step_name: str) -> Optional[Any]:
        cache_key = self._get_cache_key(workflow_id, step_name)
        workflow_cache_key = self._get_workflow_cache_key(workflow_id)
        
        if workflow_cache_key in self._workflows and cache_key in self._workflows[workflow_cache_key]['step_cache']:
            cache_entry = self._workflows[workflow_cache_key]['step_cache'][cache_key]
            current_time = datetime.now()
            
            if (current_time - datetime.fromisoformat(cache_entry['timestamp'])).total_seconds() < (self.ttl_hours * 3600):
                logger.debug(f"Cache hit for workflow {workflow_id}, step {step_name}")
                return cache_entry['result']
            else:
                logger.debug(f"Cache expired for workflow {workflow_id}, step {step_name}")
                self._remove_cached_result(workflow_id, step_name)
        
        return None
    
    def set_workflow_result(self, workflow_id: str, step_name: str, result: Any, 
                          metadata: Optional[Dict[str, Any]] = None):
        workflow_cache_key = self._get_workflow_cache_key(workflow_id)
        
        if workflow_cache_key not in self._workflows:
            self._workflows[workflow_cache_key] = {
                'step_cache': {},
                'created_at': datetime.now().isoformat(),
                'last_access': datetime.now().isoformat()
            }
        
        cache_key = self._get_cache_key(workflow_id, step_name)
        self._workflows[workflow_cache_key]['step_cache'][cache_key] = {
            'result': result,
            'timestamp': datetime.now().isoformat(),
            'step_name': step_name
        }
        
        self._workflows[workflow_cache_key]['last_access'] = datetime.now().isoformat()
        
        self._save_cache()
        logger.debug(f"Cached result for workflow {workflow_id}, step {step_name}")
    
    def _remove_cached_result(self, workflow_id: str, step_name: str):
        workflow_cache_key = self._get_workflow_cache_key(workflow_id)
        cache_key = self._get_cache_key(workflow_id, step_name)
        
        if workflow_cache_key in self._workflows:
            if cache_key in self._workflows[workflow_cache_key]['step_cache']:
                del self._workflows[workflow_cache_key]['step_cache'][cache_key]
                
                if not self._workflows[workflow_cache_key]['step_cache']:
                    del self._workflows[workflow_cache_key]
    
    def get_workflow_step_cache(self, workflow_id: str) -> Dict[str, Any]:
        workflow_cache_key = self._get_workflow_cache_key(workflow_id)
        if workflow_cache_key in self._workflows:
            return self._workflows[workflow_cache_key]['step_cache'].copy()
        return {}
    
    def clear_workflow_cache(self, workflow_id: str):
        workflow_cache_key = self._get_workflow_cache_key(workflow_id)
        if workflow_cache_key in self._workflows:
            del self._workflows[workflow_cache_key]
            self._save_cache()
            logger.info(f"Cleared cache for workflow {workflow_id}")
    
    def clear_all_cache(self):
        self._workflows.clear()
        cache_file = self.cache_dir / "cache_data.pkl"
        if cache_file.exists():
            cache_file.unlink()
        logger.info("Cleared all workflow cache")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        total_entries = 0
        total_size = 0
        
        for workflow_data in self._workflows.values():
            total_entries += len(workflow_data.get('step_cache', {}))
            total_size += sum(sys.getsizeof(result) for result in workflow_data.get('step_cache', {}).values())
        
        return {
            'total_entries': total_entries,
            'total_size_bytes': total_size,
            'total_size_mb': round(total_size / (1024 * 1024), 2),
            'workflow_count': len(self._workflows)
        }

class ResultCache:
    def __init__(self, cache_dir: str = "cache/results", ttl_hours: int = 48):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ttl_hours = ttl_hours
        self._results: Dict[str, Dict[str, Any]] = {}
        self._load_cache()
        
    def _get_cache_key(self, result_key: str, content_hash: str) -> str:
        return f"{result_key}:{content_hash}"
    
    def _load_cache(self):
        cache_file = self.cache_dir / "result_cache.pkl"
        if cache_file.exists():
            try:
                with open(cache_file, 'rb') as f:
                    self._results = pickle.load(f)
                logger.info(f"Loaded {len(self._results)} result cache entries")
            except Exception as e:
                logger.error(f"Failed to load result cache: {e}")
                self._results = {}
    
    def _save_cache(self):
        cache_file = self.cache_dir / "result_cache.pkl"
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(self._results, f)
            logger.debug(f"Saved {len(self._results)} result cache entries")
        except Exception as e:
            logger.error(f"Failed to save result cache: {e}")
    
    def store_result(self, result_key: str, result_data: Any, metadata: Optional[Dict[str, Any]] = None) -> str:
        import hashlib
        
        content = json.dumps(result_data, default=str).encode()
        content_hash = hashlib.sha256(content).hexdigest()
        cache_key = self._get_cache_key(result_key, content_hash)
        
        self._results[cache_key] = {
            'result_data': result_data,
            'result_key': result_key,
            'content_hash': content_hash,
            'metadata': metadata or {},
            'timestamp': datetime.now().isoformat(),
            'access_count': 0
        }
        
        self._save_cache()
        logger.debug(f"Stored result: {result_key} (hash: {content_hash[:8]}...)")
        
        return content_hash
    
    def retrieve_result(self, result_key: str, content_hash: str) -> Optional[Any]:
        cache_key = self._get_cache_key(result_key, content_hash)
        
        if cache_key in self._results:
            entry = self._results[cache_key]
            current_time = datetime.now()
            
            if (current_time - datetime.fromisoformat(entry['timestamp'])).total_seconds() < (self.ttl_hours * 3600):
                entry['access_count'] += 1
                logger.debug(f"Retrieved cached result: {result_key}")
                return entry['result_data']
            else:
                logger.debug(f"Result expired: {result_key}")
                del self._results[cache_key]
                self._save_cache()
        
        return None
    
    def search_results(self, result_key_pattern: str) -> List[Dict[str, Any]]:
        import re
        results = []
        pattern = re.compile(result_key_pattern, re.IGNORECASE)
        
        for cache_key, entry in self._results.items():
            if pattern.match(entry['result_key']):
                results.append({
                    'cache_key': cache_key,
                    'result_key': entry['result_key'],
                    'timestamp': entry['timestamp'],
                    'access_count': entry['access_count'],
                    'metadata': entry['metadata']
                })
        
        return sorted(results, key=lambda x: x['access_count'], reverse=True)
    
    def get_result_stats(self) -> Dict[str, Any]:
        total_results = len(self._results)
        total_accesses = sum(entry['access_count'] for entry in self._results.values())
        unique_keys = len(set(entry['result_key'] for entry in self._results.values()))
        
        return {
            'total_results': total_results,
            'total_accesses': total_accesses,
            'unique_keys': unique_keys,
            'average_accesses': round(total_accesses / total_results, 2) if total_results > 0 else 0
        }
    
    def clear_expired_results(self):
        current_time = datetime.now()
        expired_keys = []
        
        for cache_key, entry in self._results.items():
            if (current_time - datetime.fromisoformat(entry['timestamp'])).total_seconds() > (self.ttl_hours * 3600):
                expired_keys.append(cache_key)
        
        for key in expired_keys:
            del self._results[key]
            logger.info(f"Removed expired result: {key[:8]}...")
        
        if expired_keys:
            self._save_cache()
    
    def clear_all_results(self):
        self._results.clear()
        cache_file = self.cache_dir / "result_cache.pkl"
        if cache_file.exists():
            cache_file.unlink()
        logger.info("Cleared all result cache")
    
    def get_cache_file_size(self) -> int:
        cache_file = self.cache_dir / "result_cache.pkl"
        if cache_file.exists():
            return cache_file.stat().st_size
        return 0