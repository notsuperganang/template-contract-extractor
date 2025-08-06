"""
Configuration management for Telkom Contract Extractor
Handles YAML configuration loading and validation
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

class ConfigManager:
    """Manages application configuration from YAML files"""
    
    def __init__(self, config_dir: str = "config"):
        self.config_dir = Path(config_dir)
        self._settings = None
        self._templates = None
        self._logging_config = None
        
    def load_settings(self) -> Dict[str, Any]:
        """Load main settings configuration"""
        if self._settings is None:
            settings_path = self.config_dir / "settings.yaml"
            self._settings = self._load_yaml(settings_path)
            logger.info(f"Loaded settings from {settings_path}")
        return self._settings
    
    def load_templates(self) -> Dict[str, Any]:
        """Load template configurations"""
        if self._templates is None:
            templates_path = self.config_dir / "templates.yaml"
            self._templates = self._load_yaml(templates_path)
            logger.info(f"Loaded templates from {templates_path}")
        return self._templates
    
    def load_logging_config(self) -> Dict[str, Any]:
        """Load logging configuration"""
        if self._logging_config is None:
            logging_path = self.config_dir / "logging.yaml"
            self._logging_config = self._load_yaml(logging_path)
            logger.info(f"Loaded logging config from {logging_path}")
        return self._logging_config
    
    def get_setting(self, key_path: str, default: Any = None) -> Any:
        """
        Get setting value using dot notation
        Example: get_setting('models.paddleocr.languages')
        """
        settings = self.load_settings()
        keys = key_path.split('.')
        value = settings
        
        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            logger.warning(f"Setting '{key_path}' not found, using default: {default}")
            return default
    
    def get_template_config(self, template_name: str) -> Optional[Dict[str, Any]]:
        """Get configuration for specific template"""
        templates = self.load_templates()
        return templates.get(template_name)
    
    def _load_yaml(self, file_path: Path) -> Dict[str, Any]:
        """Load YAML file with error handling"""
        try:
            if not file_path.exists():
                raise FileNotFoundError(f"Configuration file not found: {file_path}")
            
            with open(file_path, 'r', encoding='utf-8') as file:
                content = yaml.safe_load(file)
                
            if content is None:
                raise ValueError(f"Empty or invalid YAML file: {file_path}")
                
            return content
            
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML syntax in {file_path}: {e}")
        except Exception as e:
            raise RuntimeError(f"Failed to load configuration from {file_path}: {e}")
    
    def validate_settings(self) -> bool:
        """Validate critical configuration settings"""
        settings = self.load_settings()
        
        # Check required sections
        required_sections = ['system', 'models', 'extraction', 'templates']
        for section in required_sections:
            if section not in settings:
                logger.error(f"Missing required configuration section: {section}")
                return False
        
        # Validate paths
        system_config = settings.get('system', {})
        temp_dir = Path(system_config.get('temp_dir', './temp'))
        output_dir = Path(system_config.get('output_dir', './output'))
        
        # Create directories if they don't exist
        temp_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("Configuration validation passed")
        return True

# Global configuration instance
config = ConfigManager()