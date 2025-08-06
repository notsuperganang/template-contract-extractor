"""
Logging utilities for Telkom Contract Extractor
Provides centralized logging configuration and utilities
"""

import logging
import logging.config
import os
from pathlib import Path
from typing import Optional
import yaml

def setup_logging(config_path: Optional[str] = None, log_dir: Optional[str] = None) -> None:
    """
    Setup logging configuration from YAML file
    
    Args:
        config_path: Path to logging configuration YAML file
        log_dir: Directory for log files (creates if doesn't exist)
    """
    
    # Set default paths
    if config_path is None:
        config_path = "config/logging.yaml"
    
    if log_dir is None:
        log_dir = "output/logs"
    
    # Create log directory
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    
    # Load logging configuration
    try:
        with open(config_path, 'r', encoding='utf-8') as file:
            logging_config = yaml.safe_load(file)
        
        # Update file paths in handlers to use absolute paths
        for handler_name, handler_config in logging_config.get('handlers', {}).items():
            if 'filename' in handler_config:
                filename = handler_config['filename']
                if not os.path.isabs(filename):
                    handler_config['filename'] = os.path.abspath(filename)
        
        # Apply logging configuration
        logging.config.dictConfig(logging_config)
        
        # Log successful setup
        logger = logging.getLogger('telkom_extractor')
        logger.info("Logging configuration loaded successfully")
        logger.info(f"Log files will be written to: {os.path.abspath(log_dir)}")
        
    except FileNotFoundError:
        # Fallback to basic configuration
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(f"{log_dir}/telkom_extractor.log", encoding='utf-8')
            ]
        )
        
        logger = logging.getLogger('telkom_extractor')
        logger.warning(f"Logging config file not found at {config_path}, using basic configuration")
    
    except Exception as e:
        # Emergency fallback
        logging.basicConfig(level=logging.INFO)
        logger = logging.getLogger('telkom_extractor')
        logger.error(f"Failed to load logging configuration: {e}")

def get_logger(name: str) -> logging.Logger:
    """
    Get logger instance with proper naming convention
    
    Args:
        name: Logger name (usually __name__ from calling module)
    
    Returns:
        Configured logger instance
    """
    if not name.startswith('telkom_extractor'):
        name = f'telkom_extractor.{name}'
    
    return logging.getLogger(name)

class LoggerMixin:
    """Mixin class to add logging capability to any class"""
    
    @property
    def logger(self) -> logging.Logger:
        """Get logger for this class"""
        name = f"{self.__class__.__module__}.{self.__class__.__name__}"
        return get_logger(name)

def log_function_call(func):
    """Decorator to log function calls with parameters and execution time"""
    import functools
    import time
    
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        logger = get_logger(func.__module__)
        
        # Log function entry
        logger.debug(f"Calling {func.__name__} with args={args[:2]}{'...' if len(args) > 2 else ''}, kwargs={list(kwargs.keys())}")
        
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            execution_time = time.time() - start_time
            logger.debug(f"{func.__name__} completed in {execution_time:.2f}s")
            return result
        
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"{func.__name__} failed after {execution_time:.2f}s: {e}")
            raise
    
    return wrapper