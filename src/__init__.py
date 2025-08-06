"""
Telkom Contract Extractor
Template-based PDF data extraction system
"""

__version__ = "1.0.0"
__author__ = "Telkom Extractor Team"

# Import main components for easier access
from .utils.config import config
from .utils.logger import setup_logging, get_logger

# Setup logging on import
setup_logging()