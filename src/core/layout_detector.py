"""
Layout detection module using DocLayout-YOLO for Telkom Contract Extractor
Handles document layout analysis and region detection
Uses local model file with correct DocLayout-YOLO package
"""

import os
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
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

class LayoutDetector(LoggerMixin):
    """
    Document layout detection using DocLayout-YOLO
    Detects and classifies document regions (header, body, table, footer)
    Uses local model file for faster initialization
    """
    
    def __init__(self):
        self.model = None
        self.model_config = config.get_setting('models.doclayout_yolo', {})
        self.model_path = Path(self.model_config.get('model_path', './models/doclayout_yolo_docstructbench_imgsz1024.pt'))
        self.confidence_threshold = self.model_config.get('confidence_threshold', 0.3)
        self.image_size = self.model_config.get('image_size', 1024)
        self.device = self.model_config.get('device', 'cpu')
        self.skip_download = self.model_config.get('skip_download', True)
        
        # Create models directory if it doesn't exist
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize model
        self._initialize_model()
    
    def _initialize_model(self) -> None:
        """Initialize DocLayout-YOLO model from local file using correct package"""
        try:
            # Check if model file exists
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"DocLayout-YOLO model not found at: {self.model_path}\n"
                    f"Please ensure the model file is placed at the correct location.\n"
                    f"Expected: {self.model_path.absolute()}"
                )
            
            # Check file size to ensure it's a valid model
            file_size_mb = self.model_path.stat().st_size / (1024 * 1024)
            if file_size_mb < 1:  # Model should be at least 1MB
                raise ValueError(f"Model file seems too small ({file_size_mb:.1f}MB). Please check if the file is complete.")
            
            self.logger.info(f"Loading DocLayout-YOLO model from: {self.model_path}")
            self.logger.info(f"Model file size: {file_size_mb:.1f}MB")
            
            # Load model using correct DocLayout-YOLO package
            try:
                from doclayout_yolo import YOLOv10
                self.logger.info("Using doclayout_yolo.YOLOv10 for model loading")
                self.model = YOLOv10(str(self.model_path))
                
            except ImportError as e:
                self.logger.warning(f"doclayout_yolo package not found: {e}")
                self.logger.info("Falling back to ultralytics YOLO (may cause compatibility issues)")
                
                # Fallback to ultralytics (with warning)
                from ultralytics import YOLO
                self.model = YOLO(str(self.model_path))
            
            # Set device if supported
            if hasattr(self.model, 'to'):
                self.model.to(self.device)
            
            # Test model with a small dummy image to ensure it works
            dummy_image = np.ones((200, 200, 3), dtype=np.uint8) * 255
            try:
                test_results = self.model.predict(
                    dummy_image,
                    conf=self.confidence_threshold,
                    imgsz=self.image_size,
                    device=self.device,
                    verbose=False
                )
                self.logger.info("✅ Model test prediction successful")
            except Exception as e:
                self.logger.warning(f"Model test prediction failed: {e}")
                # Don't fail initialization, just warn - some models may not work with tiny images
            
            self.logger.info(f"✅ DocLayout-YOLO model loaded successfully on {self.device}")
            
        except FileNotFoundError as e:
            self.logger.error(f"Model file not found: {e}")
            raise
        except Exception as e:
            self.logger.error(f"Failed to initialize DocLayout-YOLO model: {e}")
            raise RuntimeError(f"Model initialization failed: {e}")
    
    @log_function_call
    def detect_layout(self, image: Union[np.ndarray, Image.Image, str, Path]) -> Dict[str, Any]:
        """
        Detect document layout regions
        
        Args:
            image: Input image (OpenCV array, PIL Image, or file path)
            
        Returns:
            Dictionary with detected regions and metadata
        """
        if self.model is None:
            raise RuntimeError("Model not initialized")
        
        # Prepare image
        processed_image, original_shape = self._prepare_image(image)
        
        try:
            # Run detection
            self.logger.debug(f"Running layout detection on image shape: {processed_image.shape}")
            
            # Use different parameters based on model type
            predict_kwargs = {
                'conf': self.confidence_threshold,
                'imgsz': self.image_size,
                'verbose': False
            }
            
            # Add device parameter only if model supports it
            if hasattr(self.model, 'device') or 'device' in str(type(self.model)).lower():
                predict_kwargs['device'] = self.device
            
            results = self.model.predict(processed_image, **predict_kwargs)
            
            # Process results
            detected_regions = self._process_results(results, original_shape)
            
            self.logger.info(f"Layout detection completed. Found {len(detected_regions['regions'])} regions")
            
            return detected_regions
            
        except Exception as e:
            self.logger.error(f"Layout detection failed: {e}")
            raise RuntimeError(f"Layout detection failed: {e}")
    
    def _prepare_image(self, image: Union[np.ndarray, Image.Image, str, Path]) -> Tuple[np.ndarray, Tuple[int, int]]:
        """Prepare image for YOLO processing"""
        # Load image if path provided
        if isinstance(image, (str, Path)):
            image_path = Path(image)
            if not image_path.exists():
                raise FileNotFoundError(f"Image file not found: {image_path}")
            
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
        
        # Convert PIL to OpenCV
        elif isinstance(image, Image.Image):
            image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Ensure numpy array
        elif not isinstance(image, np.ndarray):
            raise ValueError(f"Unsupported image type: {type(image)}")
        
        original_shape = image.shape[:2]  # (height, width)
        
        # Ensure image is in correct format
        if len(image.shape) != 3 or image.shape[2] != 3:
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            else:
                raise ValueError(f"Invalid image shape: {image.shape}")
        
        return image, original_shape
    
    def _process_results(self, results, original_shape: Tuple[int, int]) -> Dict[str, Any]:
        """Process YOLO detection results with better error handling"""
        regions = []
        
        try:
            # Extract results from first (and usually only) result
            if len(results) > 0:
                result = results[0]
                
                # Different result formats handling
                boxes = None
                confidences = None
                class_ids = None
                
                # Try different attribute names for different model versions
                if hasattr(result, 'boxes') and result.boxes is not None:
                    # Standard ultralytics format
                    if hasattr(result.boxes, 'xyxy'):
                        boxes = result.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
                        confidences = result.boxes.conf.cpu().numpy()
                        class_ids = result.boxes.cls.cpu().numpy().astype(int)
                    elif hasattr(result.boxes, 'data'):
                        # Alternative format
                        data = result.boxes.data.cpu().numpy()
                        if data.shape[1] >= 6:  # [x1, y1, x2, y2, conf, cls]
                            boxes = data[:, :4]
                            confidences = data[:, 4]
                            class_ids = data[:, 5].astype(int)
                
                elif hasattr(result, 'pred') and result.pred is not None:
                    # Alternative result format
                    pred = result.pred[0] if isinstance(result.pred, list) else result.pred
                    if pred.shape[1] >= 6:
                        boxes = pred[:, :4].cpu().numpy()
                        confidences = pred[:, 4].cpu().numpy()
                        class_ids = pred[:, 5].cpu().numpy().astype(int)
                
                # Process detected boxes
                if boxes is not None and len(boxes) > 0:
                    class_mapping = self._get_class_mapping()
                    height, width = original_shape
                    
                    for i, (box, conf, cls_id) in enumerate(zip(boxes, confidences, class_ids)):
                        x1, y1, x2, y2 = box
                        
                        # Convert to relative coordinates
                        rel_x1 = max(0, x1 / width)
                        rel_y1 = max(0, y1 / height)
                        rel_x2 = min(1, x2 / width)
                        rel_y2 = min(1, y2 / height)
                        
                        region_type = class_mapping.get(cls_id, f'unknown_{cls_id}')
                        
                        region = {
                            'id': i,
                            'type': region_type,
                            'confidence': float(conf),
                            'bbox': {
                                'x1': float(x1),
                                'y1': float(y1),
                                'x2': float(x2),
                                'y2': float(y2)
                            },
                            'relative_bbox': {
                                'left': float(rel_x1),
                                'top': float(rel_y1),
                                'right': float(rel_x2),
                                'bottom': float(rel_y2)
                            }
                        }
                        
                        regions.append(region)
                        
                        self.logger.debug(f"Detected {region_type} region with confidence {conf:.3f}")
                
                else:
                    self.logger.info("No regions detected by model")
        
        except Exception as e:
            self.logger.warning(f"Error processing detection results: {e}")
            # Continue with empty regions rather than failing
        
        return {
            'regions': regions,
            'image_shape': original_shape,
            'total_regions': len(regions),
            'detection_summary': self._summarize_regions(regions)
        }
    
    def _get_class_mapping(self) -> Dict[int, str]:
        """Map DocLayout-YOLO class IDs to region types"""
        # DocStructBench model classes - update based on actual model
        # This may need adjustment based on the specific model you have
        return {
            0: 'text',
            1: 'title', 
            2: 'list',
            3: 'table',
            4: 'figure',
            5: 'header',
            6: 'footer',
            7: 'caption',
            8: 'equation',
            9: 'reference',
            10: 'section',
            11: 'abstract',
            12: 'author',
            13: 'paragraph'
        }
    
    def _summarize_regions(self, regions: List[Dict]) -> Dict[str, int]:
        """Create summary of detected regions by type"""
        summary = {}
        for region in regions:
            region_type = region['type']
            summary[region_type] = summary.get(region_type, 0) + 1
        return summary
    
    @log_function_call
    def refine_regions_with_template(self, detected_regions: Dict[str, Any], template_regions: Dict[str, Dict]) -> Dict[str, Any]:
        """
        Refine detected regions using template guidance
        
        Args:
            detected_regions: Regions from layout detection
            template_regions: Expected regions from template
            
        Returns:
            Refined regions mapping
        """
        refined_regions = {}
        
        # Map detected regions to template regions
        for template_name, template_config in template_regions.items():
            best_match = self._find_best_region_match(
                detected_regions['regions'],
                template_config,
                template_name
            )
            
            if best_match:
                refined_regions[template_name] = best_match
                self.logger.debug(f"Mapped template region '{template_name}' to detected region {best_match['id']}")
            else:
                # Use template default if no good match found
                refined_regions[template_name] = {
                    'id': f'template_{template_name}',
                    'type': template_name,
                    'confidence': 0.5,  # Template-based confidence
                    'relative_bbox': {
                        'left': template_config['left'],
                        'top': template_config['top'],
                        'right': template_config['right'],
                        'bottom': template_config['bottom']
                    },
                    'source': 'template'
                }
                self.logger.debug(f"Using template defaults for region '{template_name}'")
        
        return {
            'refined_regions': refined_regions,
            'original_detections': detected_regions,
            'mapping_summary': {name: region.get('source', 'detected') for name, region in refined_regions.items()}
        }
    
    def _find_best_region_match(self, detected_regions: List[Dict], template_config: Dict, template_name: str) -> Optional[Dict]:
        """Find best matching detected region for template region"""
        best_match = None
        best_score = 0.0
        
        template_center_x = (template_config['left'] + template_config['right']) / 2
        template_center_y = (template_config['top'] + template_config['bottom']) / 2
        
        for region in detected_regions:
            # Calculate overlap and position similarity
            rel_bbox = region['relative_bbox']
            
            # Calculate centers
            region_center_x = (rel_bbox['left'] + rel_bbox['right']) / 2
            region_center_y = (rel_bbox['top'] + rel_bbox['bottom']) / 2
            
            # Calculate IoU (Intersection over Union)
            iou = self._calculate_iou(rel_bbox, template_config)
            
            # Calculate center distance
            center_distance = np.sqrt(
                (template_center_x - region_center_x) ** 2 +
                (template_center_y - region_center_y) ** 2
            )
            
            # Combined score (IoU weighted more heavily)
            score = 0.7 * iou + 0.3 * (1.0 - center_distance)
            score *= region['confidence']  # Weight by detection confidence
            
            # Type matching bonus
            if self._regions_type_compatible(region['type'], template_name):
                score *= 1.2
            
            if score > best_score and score > 0.3:  # Minimum threshold
                best_score = score
                best_match = region.copy()
                best_match['match_score'] = score
        
        return best_match
    
    def _calculate_iou(self, bbox1: Dict, bbox2: Dict) -> float:
        """Calculate Intersection over Union between two bounding boxes"""
        # Convert template config to bbox format if needed
        if 'left' in bbox2:
            bbox2_converted = {
                'left': bbox2['left'],
                'top': bbox2['top'],
                'right': bbox2['right'],
                'bottom': bbox2['bottom']
            }
        else:
            bbox2_converted = bbox2
        
        # Calculate intersection
        left = max(bbox1['left'], bbox2_converted['left'])
        top = max(bbox1['top'], bbox2_converted['top'])
        right = min(bbox1['right'], bbox2_converted['right'])
        bottom = min(bbox1['bottom'], bbox2_converted['bottom'])
        
        if left >= right or top >= bottom:
            return 0.0
        
        intersection = (right - left) * (bottom - top)
        
        # Calculate areas
        area1 = (bbox1['right'] - bbox1['left']) * (bbox1['bottom'] - bbox1['top'])
        area2 = (bbox2_converted['right'] - bbox2_converted['left']) * (bbox2_converted['bottom'] - bbox2_converted['top'])
        
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def _regions_type_compatible(self, detected_type: str, template_name: str) -> bool:
        """Check if detected region type is compatible with template region"""
        compatibility_map = {
            'header': ['title', 'text', 'header'],
            'customer_info': ['text', 'list', 'paragraph'],
            'service_table': ['table', 'text'],
            'footer': ['footer', 'text']
        }
        
        compatible_types = compatibility_map.get(template_name, [])
        return detected_type in compatible_types
    
    @log_function_call
    def crop_regions(self, image: np.ndarray, regions: Dict[str, Dict]) -> Dict[str, np.ndarray]:
        """
        Crop image regions based on refined region mapping
        
        Args:
            image: Original image
            regions: Refined regions dictionary
            
        Returns:
            Dictionary mapping region names to cropped images
        """
        cropped_regions = {}
        height, width = image.shape[:2]
        
        for region_name, region_config in regions.items():
            try:
                rel_bbox = region_config.get('relative_bbox', {})
                
                # Convert relative coordinates to absolute
                left = int(rel_bbox['left'] * width)
                top = int(rel_bbox['top'] * height)
                right = int(rel_bbox['right'] * width)
                bottom = int(rel_bbox['bottom'] * height)
                
                # Ensure bounds are valid
                left = max(0, min(left, width))
                right = max(left + 1, min(right, width))
                top = max(0, min(top, height))
                bottom = max(top + 1, min(bottom, height))
                
                # Crop region
                cropped = image[top:bottom, left:right].copy()
                cropped_regions[region_name] = cropped
                
                self.logger.debug(f"Cropped region '{region_name}': {cropped.shape}")
                
            except Exception as e:
                self.logger.warning(f"Failed to crop region '{region_name}': {e}")
        
        return cropped_regions
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model"""
        model_type = "Unknown"
        if self.model is not None:
            model_type = type(self.model).__name__
            if hasattr(self.model, '__module__'):
                model_type = f"{self.model.__module__}.{model_type}"
        
        return {
            'model_path': str(self.model_path),
            'model_exists': self.model_path.exists(),
            'model_loaded': self.model is not None,
            'model_type': model_type,
            'model_size_mb': self.model_path.stat().st_size / (1024 * 1024) if self.model_path.exists() else 0,
            'confidence_threshold': self.confidence_threshold,
            'image_size': self.image_size,
            'device': self.device,
            'skip_download': self.skip_download,
            'config': self.model_config
        }