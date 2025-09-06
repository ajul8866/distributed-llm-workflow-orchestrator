"""Configuration management for LLM providers with validation."""

from typing import Dict, Any, Optional, List
import os
from jsonschema import validate, ValidationError


class ConfigValidator:
    """Validates configuration files against JSON schemas."""
    
    def __init__(self, schema_path: str):
        """Initialize validator with schema path."""
        self.schema_path = schema_path
        self._schema = self._load_schema(schema_path)
    
    def _load_schema(self, path: str) -> Dict[str, Any]:
        """Load JSON schema from file."""
        import json
        try:
            schema_file = open(path, 'r')
            return json.load(schema_file)
        except FileNotFoundError:
            raise FileNotFoundError(f"Schema file not found: {path}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON schema: {e}")
    
    def validate(self, config: Dict[str, Any]) -> None:
        """Validate configuration against schema."""
        try:
            validate(instance=config, schema=self._schema)
        except ValidationError as e:
            raise ValueError(f"Configuration validation failed: {e.message}")


CONFIG_DEFAULTS: Dict[str, Any] = {
    "llm_providers": {
        "timeout": 30,
        "max_retries": 3,
        "retry_delay": 1.0,
        "batch_size": 10
    },
    "workflow": {
        "max_concurrent_tasks": 50,
        "task_timeout": 300,
        "persistent_cache": True
    },
    "monitoring": {
        "metrics_interval": 10,
        "performance_sample_rate": 0.1
    }
}


class ConfigManager:
    """Manages configuration loading and validation."""
    
    def __init__(self, config_dir: str = "config"):
        """Initialize configuration manager."""
        self.config_dir = config_dir
        self._load_configs()
    
    def _get_config_path(self, filename: str) -> str:
        """Get full path to configuration file."""
        return os.path.join(self.config_dir, filename)
    
    def _load_configs(self) -> None:
        """Load and validate all configuration files."""
        self.configs = {}
        
        for filename in ["llm_providers.json", "workflow.json", "monitoring.json"]:
            config_path = self._get_config_path(filename)
            if os.path.exists(config_path):
                try:
                    with open(config_path, 'r') as f:
                        config = self._parse_config(f.read())
                        # Create validator and check config
                        validator = ConfigValidator(config_path.replace('.json', '.schema.json' if '.schema' not in config_path else config_path.replace('config/', '')))
                        validator.validate(config)
                        self.configs[filename.replace('.json', '')] = config
                except Exception as e:
                    print(f"Warning: Could not load {filename}: {e}")
                    self.configs[filename.replace('.json', '')] = {}
    
    def _parse_config(self, content: str) -> Dict[str, Any]:
        """Parse configuration content."""
        import json
        
        if not content.strip():
            return {}
        
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            # Try to parse with comments support
            import re
            # Remove comments
            content_no_comments = re.sub(r'#.*', '', content)
            return json.loads(content_no_comments)
    
    def get_provider_config(self, provider_name: Optional[str] = None) -> Dict[str, Any]:
        """Get configuration for provider(s)."""
        base_config = self.configs.get("llm_providers", CONFIG_DEFAULTS["llm_providers"]).copy()
        
        if provider_name:
            # Look for provider-specific overrides
            overrides = self.configs.get("provider_overrides", {})
            if provider_name in overrides:
                base_config.update(overrides[provider_name])
        
        return base_config
    
    def get_workflow_config(self) -> Dict[str, Any]:
        """Get workflow configuration."""
        return self.configs.get("workflow", CONFIG_DEFAULTS["workflow"]).copy()
    
    def get_monitoring_config(self) -> Dict[str, Any]:
        """Get monitoring configuration."""
        return self.configs.get("monitoring", CONFIG_DEFAULTS["monitoring"]).copy()
    
    def save_config(self, config_name: str, config: Dict[str, Any]) -> None:
        """Save configuration file."""
        config_path = self._get_config_path(f"{config_name}.json")
        try:
            os.makedirs(self.config_dir, exist_ok=True)
            
            # If schema doesn't exist, create a basic one
            schema_path = self._get_config_path(f"{config_name}.schema.json")
            if not os.path.exists(schema_path):
                self._create_default_schema(config_path.replace('.json', '.schema.json'))
            
            with open(config_path, 'w') as f:
                import json
                json.dump(config, f, indent=2)
            
            print(f"Configuration saved to {config_path}")
        except Exception as e:
            raise ValueError(f"Failed to save config: {e}")
    
    def _create_default_schema(self, schema_path: str) -> None:
        """Create default JSON schema for configuration files."""
        import json
        
        os.makedirs(os.path.dirname(schema_path), exist_ok=True)
        
        schema = {
            "type": "object",
            "properties": {
                "timeout": {"type": "number", "minimum": 0},
                "max_retries": {"type": "integer", "minimum": 0},
                "retry_delay": {"type": "number", "minimum": 0},
                "batch_size": {"type": "integer", "minimum": 1},
                "max_concurrent_tasks": {"type": "integer", "minimum": 1},
                "task_timeout": {"type": "integer", "minimum": 1},
                "persistent_cache": {"type": "boolean"},
                "metrics_interval": {"type": "integer", "minimum": 1},
                "performance_sample_rate": {"type": "number", "minimum": 0, "maximum": 1}
            },
            "required": []
        }
        
        with open(schema_path, 'w') as f:
            json.dump(schema, f, indent=2)
    
    def reload(self) -> None:
        """Reload all configurations."""
        self.configs = {}
        self._load_configs()


# Convenience functions
def get_config_manager(config_dir: str = "config") -> ConfigManager:
    """Get singleton configuration manager instance."""
    if not hasattr(get_config_manager, '_instance'):
        get_config_manager._instance = ConfigManager(config_dir)
    return get_config_manager._instance


def get_llm_provider_config(provider_name: Optional[str] = None) -> Dict[str, Any]:
    """Get LLM provider configuration with singleton pattern."""
    return get_config_manager().get_provider_config(provider_name)


def get_workflow_config() -> Dict[str, Any]:
    """Get workflow configuration with singleton pattern."""
    return get_config_manager().get_workflow_config()


def get_monitoring_config() -> Dict[str, Any]:
    """Get monitoring configuration with singleton pattern."""
    return get_config_manager().get_monitoring_config()


def save_provider_config(provider_name: str, config: Dict[str, Any]) -> None:
    """Save provider-specific configuration."""
    manager = get_config_manager()
    overrides = manager.configs.get("provider_overrides", {})
    overrides[provider_name] = config
    manager.configs["provider_overrides"] = overrides
    manager.save_config(f"{provider_name}_config", config)


def save_workflow_config(config: Dict[str, Any]) -> None:
    """Save workflow configuration."""
    get_config_manager().save_config("workflow", config)


def save_monitoring_config(config: Dict[str, Any]) -> None:
    """Save monitoring configuration."""
    get_config_manager().save_config("monitoring", config)