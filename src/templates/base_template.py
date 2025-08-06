"""
Base template class for Telkom Contract Extractor
Provides common functionality for all template types
"""

import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union
import logging

import cv2
import numpy as np
from PIL import Image

# Use absolute imports
import sys
from pathlib import Path

# Add src to path for absolute imports
src_path = Path(__file__).parent.parent
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from utils.logger import LoggerMixin, log_function_call
from utils.config import config

class BaseTemplate(LoggerMixin, ABC):
    """
    Abstract base class for document templates
    Provides common functionality for template matching and data extraction
    """
    
    def __init__(self, template_name: str):
        self.template_name = template_name
        self.template_config = config.get_template_config(template_name)
        
        if not self.template_config:
            raise ValueError(f"Template configuration not found: {template_name}")
        
        self.compliance_threshold = config.get_setting('templates.compliance_threshold', 0.75)
        self.logger.info(f"Initialized template: {template_name}")
    
    @abstractmethod
    def detect_compliance(self, image: Union[np.ndarray, Image.Image], ocr_results: Optional[List] = None) -> Tuple[bool, float]:
        """
        Detect if document complies with this template
        
        Args:
            image: Document image (OpenCV array or PIL Image)
            ocr_results: Optional OCR results for text-based detection
            
        Returns:
            Tuple of (is_compliant, confidence_score)
        """
        pass
    
    @abstractmethod  
    def get_regions(self, image_shape: Tuple[int, int]) -> Dict[str, Dict[str, float]]:
        """
        Get template regions for given image dimensions
        
        Args:
            image_shape: (height, width) of the image
            
        Returns:
            Dictionary mapping region names to bounding boxes
        """
        pass
    
    @abstractmethod
    def extract_fields(self, regions: Dict[str, np.ndarray], ocr_results: Dict[str, List]) -> Dict[str, Any]:
        """
        Extract specific fields from template regions
        
        Args:
            regions: Dictionary mapping region names to cropped images
            ocr_results: OCR results for each region
            
        Returns:
            Extracted field data
        """
        pass
    
    def normalize_image(self, image: Union[np.ndarray, Image.Image]) -> np.ndarray:
        """Convert various image formats to OpenCV numpy array"""
        if isinstance(image, Image.Image):
            image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        elif isinstance(image, np.ndarray):
            if len(image.shape) == 3 and image.shape[2] == 3:
                # Assume RGB, convert to BGR for OpenCV
                if image.dtype == np.uint8 and np.max(image) <= 1.0:
                    image = (image * 255).astype(np.uint8)
                # Check if it's RGB by looking at typical values
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")
        
        return image
    
    def crop_region(self, image: np.ndarray, region_config: Dict[str, float]) -> np.ndarray:
        """
        Crop image region based on relative coordinates
        
        Args:
            image: Input image (OpenCV format)
            region_config: Dictionary with 'top', 'bottom', 'left', 'right' (0.0-1.0)
            
        Returns:
            Cropped image region
        """
        height, width = image.shape[:2]
        
        top = int(region_config['top'] * height)
        bottom = int(region_config['bottom'] * height)
        left = int(region_config['left'] * width)
        right = int(region_config['right'] * width)
        
        # Ensure bounds are valid
        top = max(0, min(top, height))
        bottom = max(top + 1, min(bottom, height))
        left = max(0, min(left, width))
        right = max(left + 1, min(right, width))
        
        return image[top:bottom, left:right]
    
    def find_text_patterns(self, text: str, patterns: List[str]) -> Optional[str]:
        """
        Find text matching any of the given patterns
        
        Args:
            text: Input text to search
            patterns: List of regex patterns
            
        Returns:
            First matching text or None
        """
        for pattern in patterns:
            try:
                match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
                if match:
                    return match.group(1) if len(match.groups()) > 0 else match.group(0)
            except re.error as e:
                self.logger.warning(f"Invalid regex pattern '{pattern}': {e}")
        
        return None
    
    def calculate_text_confidence(self, expected_patterns: List[str], found_text: str) -> float:
        """
        Calculate confidence score based on text pattern matching
        
        Args:
            expected_patterns: List of expected text patterns
            found_text: Text found in document
            
        Returns:
            Confidence score (0.0-1.0)
        """
        if not expected_patterns or not found_text:
            return 0.0
        
        matches = 0
        for pattern in expected_patterns:
            try:
                if re.search(pattern, found_text, re.IGNORECASE):
                    matches += 1
            except re.error:
                continue
        
        return matches / len(expected_patterns)
    
    def preprocess_region_for_ocr(self, region: np.ndarray) -> np.ndarray:
        """
        Preprocess region image to improve OCR accuracy
        
        Args:
            region: Input region image
            
        Returns:
            Preprocessed image
        """
        # Convert to grayscale if needed
        if len(region.shape) == 3:
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        else:
            gray = region.copy()
        
        # Apply adaptive thresholding for better text contrast
        processed = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        
        # Denoise
        processed = cv2.medianBlur(processed, 3)
        
        # Convert back to BGR for consistency
        processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
        
        return processed
    
    def get_template_info(self) -> Dict[str, Any]:
        """Get template information and configuration"""
        return {
            'name': self.template_name,
            'version': self.template_config.get('version', 'unknown'),
            'description': self.template_config.get('description', ''),
            'regions': list(self.template_config.get('regions', {}).keys()),
            'fields': list(self.template_config.get('fields', {}).keys()),
            'compliance_threshold': self.compliance_threshold
        }
    
    @log_function_call
    def validate_template_config(self) -> bool:
        """
        Validate template configuration completeness
        
        Returns:
            True if configuration is valid
        """
        required_sections = ['identification', 'regions', 'fields']
        
        for section in required_sections:
            if section not in self.template_config:
                self.logger.error(f"Missing required section '{section}' in template config")
                return False
        
        # Validate regions have required coordinates
        regions = self.template_config.get('regions', {})
        for region_name, region_config in regions.items():
            required_coords = ['top', 'bottom', 'left', 'right']
            for coord in required_coords:
                if coord not in region_config:
                    self.logger.error(f"Missing coordinate '{coord}' in region '{region_name}'")
                    return False
                    
                if not (0.0 <= region_config[coord] <= 1.0):
                    self.logger.error(f"Invalid coordinate value for '{coord}' in region '{region_name}': {region_config[coord]}")
                    return False
        
        self.logger.info(f"Template configuration validation passed for {self.template_name}")
        return True