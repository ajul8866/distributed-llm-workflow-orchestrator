from typing import Optional, Dict, Any, List
import json
import os
import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from orchestrator.core.result_cache import CacheEntry

class ResultCache:
    """Simplified result cache implementation with direct cache access methods."""
    
    def __init__(self, cache_dir: Optional[str] = None, ttl_hours: int = 24):
        """Initialize result cache with default or provided cache directory.
        
        Args:
            cache_dir: Directory to store cache files. Defaults to ~/.orchestrator/cache
            ttl_hours: Time to live for cached entries in hours
        """
        if cache_dir is None:
            cache_dir = Path.home() / '.orchestrator' / 'cache'
        else:
            cache_dir = Path(cache_dir)
            
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ttl_hours = ttl_hours
        self.metadata_file = self.cache_dir / '.cache_metadata.json'
        self._metadata = self._load_metadata()
    
    def _generate_key(self, *args, **kwargs) -> str:
        """Generate a cache key from arguments and keyword arguments."""
        key_data = {
            'args': args,
            'kwargs': kwargs
        }
        key_json = json.dumps(key_data, sort_keys=True)
        key_hash = hashlib.sha256(key_json.encode()).hexdigest()
        return f"{key_hash}.json"
    
    def get(self, key: str) -> Optional[Any]:
        """Retrieve cached result by key.
        
        Args:
            key: Cache key to retrieve
            
        Returns:
            Cached result if valid and not expired, None otherwise
        """
        entry_path = self.cache_dir / key
        if not entry_path.exists():
            return None
            
        try:
            with open(entry_path, 'r') as f:
                entry_data = json.load(f)
                
            entry = CacheEntry.from_dict(entry_data)
            
            if entry.is_expired(self.ttl_hours):
                os.remove(entry_path)
                self._remove_metadata(key)
                return None
                
            return entry.data
            
        except (json.JSONDecodeError, KeyError, IOError):
            os.remove(entry_path)
            self._remove_metadata(key)
            return None
    
    def set(self, key: str, data: Any, metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Store result in cache with given key.
        
        Args:
            key: Cache key to store under
            data: Result data to cache
            metadata: Optional metadata to associate with cache entry
            
        Returns:
            True if cache was successful, False otherwise
        """
        try:
            if not isinstance(data, (dict, list, str, int, float, bool, type(None))):
                data = str(data)
                
            cache_entry = CacheEntry(data=data, metadata=metadata or {})
            entry_data = cache_entry.to_dict()
            
            entry_path = self.cache_dir / key
            with open(entry_path, 'w') as f:
                json.dump(entry_data, f, indent=2)
                
            self._update_metadata(key)
            return True
            
        except (IOError, OSError) as e:
            print(f"Error saving to cache: {e}")
            return False
    
    def delete(self, key: str) -> bool:
        """Delete cached entry by key.
        
        Args:
            key: Cache key to delete
            
        Returns:
            True if deletion was successful, False otherwise
        """
        try:
            entry_path = self.cache_dir / key
            if entry_path.exists():
                os.remove(entry_path)
                self._remove_metadata(key)
                return True
            return False
            
        except IOError as e:
            print(f"Error deleting from cache: {e}")
            return False
    
    def clear(self) -> bool:
        """Clear all cached entries.
        
        Returns:
            True if clearance was successful, False otherwise
        """
        try:
            for cache_file in self.cache_dir.glob('*.json'):
                cache_file.unlink()
                
            metadata_dir = self.cache_dir / '.metadata'
            if metadata_dir.exists():
                import shutil
                shutil.rmtree(metadata_dir)
                
            self._metadata = {}
            self._save_metadata()
            return True
            
        except (IOError, OSError) as e:
            print(f"Error clearing cache: {e}")
            return False
    
    def get_size(self) -> int:
        """Get total size of cache in bytes."""
        total_size = 0
        for cache_file in self.cache_dir.glob('*.json'):
            if cache_file.name != '.cache_metadata.json':
                total_size += cache_file.stat().st_size
        return total_size
    
    def list_keys(self) -> List[str]:
        """List all cache keys.
        
        Returns:
            List of cache keys currently stored
        """
        keys = []
        metadata_dir = self.cache_dir / '.metadata'
        if not metadata_dir.exists():
            metadata_dir.mkdir()
            
        metadata_file = metadata_dir / 'cache_keys.json'
        if metadata_file.exists():
            try:
                with open(metadata_file, 'r') as f:
                    keys = json.load(f)
            except (json.JSONDecodeError, IOError):
                keys = []
                
        return keys
    
    def _update_metadata(self, key: str):
        """Update cache metadata for a new or updated entry."""
        key_dir = self.cache_dir / '.metadata'
        key_dir.mkdir(exist_ok=True)
        
        metadata_file = key_dir / 'cache_keys.json'
        
        if key not in self._metadata:
            self._metadata[key] = datetime.now().isoformat()
            
        try:
            with open(metadata_file, 'w') as f:
                json.dump(list(self._metadata.keys()), f)
        except IOError as e:
            print(f"Error updating metadata: {e}")
    
    def _remove_metadata(self, key: str):
        """Remove metadata for a deleted entry."""
        if key in self._metadata:
            del self._metadata[key]
            self._save_metadata()
    
    def _load_metadata(self) -> Dict[str, str]:
        """Load cache metadata from file."""
        if not self.metadata_file.exists():
            return {}
            
        try:
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return {}
    
    def _save_metadata(self):
        """Save cache metadata to file."""
        try:
            self.metadata_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.metadata_file, 'w') as f:
                json.dump(self._metadata, f, indent=2)
        except IOError as e:
            print(f"Error saving cache metadata: {e}")
    
    def get_ttl_remaining(self, key: str) -> Optional[int]:
        """Get remaining time to live for a cache entry in hours.
        
        Args:
            key: Cache key to check
            
        Returns:
            Remaining TTL in hours or None if entry doesn't exist
        """
        entry_path = self.cache_dir / key
        if not entry_path.exists():
            return None
            
        try:
            with open(entry_path, 'r') as f:
                entry_data = json.load(f)
                
            creation_time = datetime.fromisoformat(entry_data['metadata']['created_at'])
            ttl_remaining = (creation_time + timedelta(hours=self.ttl_hours)) - datetime.now()
            
            return max(0, int(ttl_remaining.total_seconds() / 3600))
            
        except (json.JSONDecodeError, KeyError, IOError):
            return None
    
    def cleanup_expired(self):
        """Remove all expired cache entries."""
        expired_keys = []
        
        for key in self.list_keys():
            ttl_remaining = self.get_ttl_remaining(key)
            if ttl_remaining is None:
                expired_keys.append(key)
                
        for key in expired_keys:
            self.delete(key)