from typing import Dict, Any, Optional, Union
from dataclasses import dataclass, field
from pathlib import Path
import json
import yaml
import toml
from enum import Enum
import os
import logging

logger = logging.getLogger(__name__)


class ConfigFormat(Enum):
    JSON = "json"
    YAML = "yaml"
    TOML = "toml"
    ENV = "env"


@dataclass
class ProviderConfig:
    name: str
    config: Dict[str, Any]
    enabled: bool = True
    priority: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get value from nested config dictionary"""
        keys = key.split('.')
        value = self.config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value


@dataclass
class LLMConfig:
    providers: Dict[str, ProviderConfig] = field(default_factory=dict)
    default_model: Optional[str] = None
    timeout: int = 30
    max_retries: int = 3
    retry_delay: float = 1.0
    load_balancing: Dict[str, Any] = field(default_factory=dict)
    failover: Dict[str, Any] = field(default_factory=dict)
    caching: Dict[str, Any] = field(default_factory=dict)
    monitoring: Dict[str, Any] = field(default_factory=dict)
    
    def add_provider(self, provider_config: ProviderConfig) -> None:
        """Add or update a provider configuration"""
        self.providers[provider_config.name] = provider_config
        
    def get_provider(self, name: str) -> Optional[ProviderConfig]:
        """Get provider configuration by name"""
        return self.providers.get(name)
    
    def get_enabled_providers(self) -> Dict[str, ProviderConfig]:
        """Get all enabled providers"""
        return {name: config for name, config in self.providers.items() if config.enabled}
    
    def get_model_config(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        """Get configuration for a specific model or all models"""
        if not model_name:
            return {
                "default_model": self.default_model,
                "providers": {name: config.config for name, config in self.providers.items() if config.enabled}
            }
        
        provider_config = None
        model_specs = {}
        
        for name, config in self.providers.items():
            if config.get('model') == model_name:
                provider_config = config
                break
        
        if not provider_config:
            raise ValueError(f"No configuration found for model: {model_name}")
        
        return {
            "default_model": self.default_model,
            "provider": provider_config.name,
            "config": provider_config.config
        }
    
    def validate(self) -> bool:
        """Validate configuration"""
        enabled_count = len(self.get_enabled_providers())
        
        if enabled_count == 0:
            logger.warning("No enabled providers found in configuration")
            return False
        
        if not self.default_model:
            logger.warning("No default model specified")
            return False
        
        for name, config in self.providers.items():
            if config.enabled:
                if not config.get('model') and not config.get('model_name'):
                    logger.warning(f"Provider {name} has no model specified")
                    return False
                
                api_key_path = config.get('api_key_path') or config.get('api_key')
                if not api_key_path:
                    logger.warning(f"Provider {name} has no API key configured")
                    return False
        
        return True
    
    def merge(self, other: 'LLMConfig') -> 'LLMConfig':
        """Merge two configurations"""
        merged = LLMConfig()
        
        merged.providers = {**self.providers, **other.providers}
        merged.default_model = other.default_model or self.default_model
        merged.timeout = other.timeout or self.timeout
        merged.max_retries = other.max_retries or self.max_retries
        merged.retry_delay = other.retry_delay or self.retry_delay
        
        merged.load_balancing = {**self.load_balancing, **other.load_balancing}
        merged.failover = {**self.failover, **other.failover}
        merged.caching = {**self.caching, **other.caching}
        merged.monitoring = {**self.monitoring, **other.monitoring}
        
        return merged
    
    @classmethod
    def from_file(cls, filepath: Union[str, Path], format: Optional[ConfigFormat] = None) -> 'LLMConfig':
        """Load configuration from file"""
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Config file not found: {filepath}")
        
        if format is None:
            format = cls._detect_format(filepath)
        
        try:
            if format == ConfigFormat.JSON:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            elif format == ConfigFormat.YAML:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = yaml.safe_load(f)
            elif format == ConfigFormat.TOML:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = toml.load(f)
            else:
                raise ValueError(f"Unsupported format: {format}")
            
            return cls.from_dict(data)
            
        except Exception as e:
            logger.error(f"Error loading config from {filepath}: {e}")
            raise
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'LLMConfig':
        """Create configuration from dictionary"""
        config = cls()
        
        if 'providers' in data:
            for name, provider_data in data['providers'].items():
                config.add_provider(ProviderConfig(
                    name=name,
                    config=provider_data.get('config', {}),
                    enabled=provider_data.get('enabled', True),
                    priority=provider_data.get('priority', 0),
                    metadata=provider_data.get('metadata', {})
                ))
        
        config.default_model = data.get('default_model')
        config.timeout = data.get('timeout', 30)
        config.max_retries = data.get('max_retries', 3)
        config.retry_delay = data.get('retry_delay', 1.0)
        
        config.load_balancing = data.get('load_balancing', {})
        config.failover = data.get('failover', {})
        config.caching = data.get('caching', {})
        config.monitoring = data.get('monitoring', {})
        
        return config
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary"""
        return {
            'providers': {
                name: {
                    'config': config.config,
                    'enabled': config.enabled,
                    'priority': config.priority,
                    'metadata': config.metadata
                }
                for name, config in self.providers.items()
            },
            'default_model': self.default_model,
            'timeout': self.timeout,
            'max_retries': self.max_retries,
            'retry_delay': self.retry_delay,
            'load_balancing': self.load_balancing,
            'failover': self.failover,
            'caching': self.caching,
            'monitoring': self.monitoring
        }
    
    def save(self, filepath: Union[str, Path], format: Optional[ConfigFormat] = None) -> None:
        """Save configuration to file"""
        filepath = Path(filepath)
        
        if format is None:
            format = self._detect_format(filepath)
        
        try:
            data = self.to_dict()
            
            if format == ConfigFormat.JSON:
                with open(filepath, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2)
            elif format == ConfigFormat.YAML:
                with open(filepath, 'w', encoding='utf-8') as f:
                    yaml.dump(data, f, default_flow_style=False, indent=2)
            elif format == ConfigFormat.TOML:
                with open(filepath, 'w', encoding='utf-8') as f:
                    toml.dump(data, f)
            else:
                raise ValueError(f"Unsupported format: {format}")
            
            logger.info(f"Configuration saved to {filepath}")
            
        except Exception as e:
            logger.error(f"Error saving config to {filepath}: {e}")
            raise
    
    def _detect_format(self, filepath: Path) -> ConfigFormat:
        """Detect file format from extension"""
        ext = filepath.suffix.lower()
        
        if ext == '.json':
            return ConfigFormat.JSON
        elif ext in ['.yaml', '.yml']:
            return ConfigFormat.YAML
        elif ext == '.toml':
            return ConfigFormat.TOML
        else:
            raise ValueError(f"Could not detect format for file: {filepath}")
    
    def to_env_vars(self) -> Dict[str, str]:
        """Convert configuration to environment variables"""
        env_vars = {}
        
        for name, config in self.providers.items():
            for key, value in config.config.items():
                var_name = f"LLM_PROVIDER_{name.upper()}_{key.upper()}"
                if isinstance(value, bool):
                    env_vars[var_name] = str(value).lower()
                else:
                    env_vars[var_name] = str(value)
        
        if self.default_model:
            env_vars['LLM_DEFAULT_MODEL'] = self.default_model
        
        return env_vars
    
    @classmethod
    def from_env_vars(cls) -> 'LLMConfig':
        """Load configuration from environment variables"""
        config = cls()
        
        providers = {}
        for key, value in os.environ.items():
            if key.startswith('LLM_PROVIDER_'):
                parts = key.split('_', 3)
                if len(parts) >= 4:
                    provider_name = parts[2].lower()
                    config_key = '_'.join(parts[3:]).lower()
                    
                    if provider_name not in providers:
                        providers[provider_name] = {}
                    
                    if config_key == 'timeout':
                        providers[provider_name]['config']['timeout'] = int(value)
                    elif config_key == 'max_retries':
                        providers[provider_name]['config']['max_retries'] = int(value)
                    elif config_key == 'retry_delay':
                        providers[provider_name]['config']['retry_delay'] = float(value)
                    elif config_key == 'enabled':
                        providers[provider_name]['enabled'] = value.lower() == 'true'
                    elif config_key == 'api_key' and value:
                        providers[provider_name]['config']['api_key'] = value
                    else:
                        providers[provider_name]['config'][config_key] = value
        
        config.providers = {name: ProviderConfig(name, data) for name, data in providers.items()}
        
        default_model = os.getenv('LLM_DEFAULT_MODEL')
        if default_model:
            config.default_model = default_model
        
        return config


class ConfigManager:
    def __init__(self, config_paths: Optional[list] = None):
        self.config_paths = config_paths or []
        self.current_config: Optional[LLMConfig] = None
        self.load_configs()
    
    def load_configs(self) -> None:
        """Load all configuration files"""
        if not self.config_paths:
            self.config_paths = [
                'config/llm_providers.yml',
                'config/providers.json',
                'config/llm.yaml'
            ]
        
        base_config = LLMConfig()
        
        for path in self.config_paths:
            try:
                if Path(path).exists():
                    if path.endswith('.json'):
                        from_json = LLMConfig.from_file(path, ConfigFormat.JSON)
                    elif path.endswith('.yaml') or path.endswith('.yml'):
                        from_yaml = LLMConfig.from_file(path, ConfigFormat.YAML)
                    else:
                        from_json = LLMConfig.from_file(path, ConfigFormat.JSON)
                    
                    base_config = base_config.merge(from_json)
                    logger.info(f"Loaded configuration from {path}")
            except Exception as e:
                logger.error(f"Failed to load config {path}: {e}")
        
        env_config = LLMConfig.from_env_vars()
        self.current_config = base_config.merge(env_config)
        
        if not self.current_config.validate():
            logger.warning("Configuration validation failed")
            raise ValueError("Invalid LLM configuration")
        
        logger.info("Configuration loaded successfully")
    
    def get_provider_registry(self) -> LLMProviderRegistry:
        """Get the global provider registry configured by this config"""
        from orchestrator.providers.llm_providers import get_provider_registry
        
        registry = get_provider_registry()
        
        for name, provider_config in self.current_config.get_enabled_providers().items():
            if name == 'openai':
                from orchestrator.providers.llm_providers import OpenAIProvider
                registry.register_provider(
                    OpenAIProvider(provider_config.config)
                )
            elif name == 'anthropic':
                from orchestrator.providers.llm_providers import AnthropicProvider
                registry.register_provider(
                    AnthropicProvider(provider_config.config)
                )
            elif name == 'huggingface':
                from orchestrator.providers.llm_providers import HuggingFaceProvider
                registry.register_provider(
                    HuggingFaceProvider(provider_config.config)
                )
        
        registry.set_default_provider(
            self.current_config.default_model
        )
        
        return registry