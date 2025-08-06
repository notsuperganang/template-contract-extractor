"""
Template Engine for Telkom Contract Extractor
Manages template detection, compliance checking, and data extraction coordination
"""

from pathlib import Path
from typing import Dict, List, Any, Optional, Union, Tuple
import numpy as np
from PIL import Image

import sys
from pathlib import Path

# Add src to path for absolute imports
src_path = Path(__file__).parent.parent
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from utils.logger import LoggerMixin, log_function_call
from utils.config import config
from core.layout_detector import LayoutDetector
from templates.telkom_template import TelkomTemplate
from utils.paddleocr_helper import create_paddleocr_instance

class TemplateEngine(LoggerMixin):
    """
    Main template engine that coordinates document processing
    Handles template detection, layout analysis, and data extraction
    """
    
    def __init__(self):
        # Initialize components
        self.layout_detector = LayoutDetector()
        self.ocr_processor = None
        
        # Load available templates
        self.templates = {
            'telkom_2024': TelkomTemplate()
        }
        
        # Configuration
        self.primary_template = config.get_setting('templates.primary_template', 'telkom_2024')
        self.fallback_enabled = config.get_setting('templates.fallback_enabled', True)
        self.ocr_config = config.get_setting('extraction.ocr', {})
        
        self.logger.info(f"Template engine initialized with {len(self.templates)} templates")
        self.logger.info(f"Primary template: {self.primary_template}")
    
    def _initialize_ocr(self) -> None:
        """Initialize OCR processor lazily"""
        if self.ocr_processor is None:
            self.logger.info("Initializing OCR processor...")
            self.ocr_processor = create_paddleocr_instance()
            self.logger.info("OCR processor initialized successfully")
    
    @log_function_call
    def process_document(self, image: Union[np.ndarray, Image.Image, str, Path]) -> Dict[str, Any]:
        """
        Process complete document through template pipeline
        
        Args:
            image: Input document image or path
            
        Returns:
            Complete processing results including extracted data
        """
        # Initialize OCR if needed
        self._initialize_ocr()
        
        # Prepare image
        if isinstance(image, (str, Path)):
            image_path = Path(image)
            if not image_path.exists():
                raise FileNotFoundError(f"Image file not found: {image_path}")
            image = Image.open(image_path)
        
        # Convert to numpy array for processing
        if isinstance(image, Image.Image):
            image_array = np.array(image)
            if len(image_array.shape) == 3 and image_array.shape[2] == 3:
                # RGB to BGR for OpenCV
                image_array = image_array[:, :, ::-1]
        else:
            image_array = image
        
        results = {
            'success': False,
            'template_detected': None,
            'template_confidence': 0.0,
            'layout_regions': {},
            'extracted_data': {},
            'processing_time': 0.0,
            'errors': []
        }
        
        import time
        start_time = time.time()
        
        try:
            # Step 1: Detect template compliance
            self.logger.info("Step 1: Template compliance detection")
            template_result = self.detect_template_compliance(image_array)
            
            results['template_detected'] = template_result['template_name']
            results['template_confidence'] = template_result['confidence']
            
            if not template_result['is_compliant']:
                if self.fallback_enabled:
                    self.logger.warning("Template compliance failed, attempting fallback processing")
                    results['errors'].append("Template compliance below threshold, using fallback")
                else:
                    raise ValueError(f"Document does not comply with any template (confidence: {template_result['confidence']:.3f})")
            
            # Step 2: Layout detection
            self.logger.info("Step 2: Layout detection")
            layout_result = self.layout_detector.detect_layout(image_array)
            
            # Step 3: Template-guided region refinement
            self.logger.info("Step 3: Template-guided region refinement")
            template = self.templates[template_result['template_name']]
            template_regions = template.get_regions(image_array.shape[:2])
            
            refined_result = self.layout_detector.refine_regions_with_template(
                layout_result, template_regions
            )
            
            results['layout_regions'] = refined_result['refined_regions']
            
            # Step 4: Crop regions
            self.logger.info("Step 4: Region cropping")
            cropped_regions = self.layout_detector.crop_regions(
                image_array, refined_result['refined_regions']
            )
            
            # Step 5: OCR processing per region
            self.logger.info("Step 5: OCR processing")
            ocr_results = self.process_regions_ocr(cropped_regions)
            
            # Step 6: Data extraction
            self.logger.info("Step 6: Data extraction")
            extracted_data = template.extract_fields(cropped_regions, ocr_results)
            
            results['extracted_data'] = extracted_data
            results['success'] = True
            
            # Calculate processing time
            results['processing_time'] = time.time() - start_time
            
            self.logger.info(f"Document processing completed successfully in {results['processing_time']:.2f}s")
            
        except Exception as e:
            results['errors'].append(str(e))
            results['processing_time'] = time.time() - start_time
            self.logger.error(f"Document processing failed: {e}")
            
        return results
    
    @log_function_call
    def detect_template_compliance(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detect which template the document complies with
        
        Args:
            image: Document image
            
        Returns:
            Template detection results
        """
        best_template = None
        best_confidence = 0.0
        best_compliant = False
        
        # Try primary template first
        primary_template = self.templates.get(self.primary_template)
        if primary_template:
            try:
                is_compliant, confidence = primary_template.detect_compliance(image)
                
                if is_compliant:
                    best_template = self.primary_template
                    best_confidence = confidence
                    best_compliant = True
                    self.logger.info(f"Primary template '{self.primary_template}' matches with confidence {confidence:.3f}")
                else:
                    self.logger.info(f"Primary template '{self.primary_template}' does not match (confidence: {confidence:.3f})")
                    
            except Exception as e:
                self.logger.warning(f"Error checking primary template: {e}")
        
        # Try other templates if primary didn't match
        if not best_compliant and self.fallback_enabled:
            for template_name, template in self.templates.items():
                if template_name == self.primary_template:
                    continue  # Already tried
                
                try:
                    is_compliant, confidence = template.detect_compliance(image)
                    
                    if is_compliant and confidence > best_confidence:
                        best_template = template_name
                        best_confidence = confidence
                        best_compliant = True
                        self.logger.info(f"Fallback template '{template_name}' matches with confidence {confidence:.3f}")
                        
                except Exception as e:
                    self.logger.warning(f"Error checking template '{template_name}': {e}")
        
        # Use primary template as fallback if none matched
        if not best_template:
            best_template = self.primary_template
            self.logger.warning(f"No template matched, using primary template '{self.primary_template}' as fallback")
        
        return {
            'template_name': best_template,
            'confidence': best_confidence,
            'is_compliant': best_compliant,
            'templates_checked': list(self.templates.keys())
        }
    
    @log_function_call
    def process_regions_ocr(self, regions: Dict[str, np.ndarray]) -> Dict[str, List]:
        """
        Process OCR for all regions
        
        Args:
            regions: Dictionary mapping region names to cropped images
            
        Returns:
            Dictionary mapping region names to OCR results
        """
        ocr_results = {}
        
        for region_name, region_image in regions.items():
            try:
                self.logger.debug(f"Processing OCR for region: {region_name}")
                
                # Apply preprocessing if configured
                processed_image = self._preprocess_for_ocr(region_image)
                
                # Run OCR based on configured method
                method = self.ocr_config.get('method', 'predict')
                
                if method == 'predict':
                    result = self.ocr_processor.predict(processed_image)
                else:
                    # Fallback to ocr method
                    result = self.ocr_processor.ocr(processed_image)
                
                ocr_results[region_name] = result if result else []
                
                # Log OCR result summary
                text_count = len(result) if result else 0
                self.logger.debug(f"OCR for {region_name}: {text_count} text elements detected")
                
            except Exception as e:
                self.logger.warning(f"OCR processing failed for region '{region_name}': {e}")
                ocr_results[region_name] = []
        
        return ocr_results
    
    def _preprocess_for_ocr(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for better OCR results"""
        try:
            import cv2
            
            # Ensure image is in correct format
            if len(image.shape) == 3:
                if image.shape[2] == 4:  # RGBA
                    image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
                elif image.shape[2] == 3:  # RGB or BGR
                    pass  # Keep as is
            
            # Apply gentle enhancement
            if self.ocr_config.get('context_aware', True):
                # Enhance contrast slightly
                lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
                l = clahe.apply(l)
                image = cv2.merge([l, a, b])
                image = cv2.cvtColor(image, cv2.COLOR_LAB2RGB)
            
            return image
            
        except Exception as e:
            self.logger.warning(f"OCR preprocessing failed: {e}")
            return image
    
    @log_function_call
    def extract_data_structured(self, processing_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract data in standardized structure matching the 11 required fields
        
        Args:
            processing_result: Result from process_document
            
        Returns:
            Structured data with validation info
        """
        if not processing_result.get('success', False):
            return {
                'extraction_success': False,
                'errors': processing_result.get('errors', []),
                'data': {}
            }
        
        extracted_data = processing_result.get('extracted_data', {})
        
        # Validate required fields
        required_fields = config.get_setting('validation.required_fields', 11)
        validation_result = self._validate_extracted_data(extracted_data, required_fields)
        
        return {
            'extraction_success': True,
            'template_used': processing_result.get('template_detected'),
            'template_confidence': processing_result.get('template_confidence'),
            'processing_time': processing_result.get('processing_time'),
            'validation': validation_result,
            'data': extracted_data
        }
    
    def _validate_extracted_data(self, data: Dict[str, Any], required_count: int) -> Dict[str, Any]:
        """Validate extracted data completeness"""
        # Flatten data to count non-null fields
        def flatten_dict(d, parent_key='', sep='.'):
            items = []
            for k, v in d.items():
                new_key = f"{parent_key}{sep}{k}" if parent_key else k
                if isinstance(v, dict):
                    items.extend(flatten_dict(v, new_key, sep=sep).items())
                elif isinstance(v, list):
                    items.append((new_key, len(v)))  # Count list items
                else:
                    items.append((new_key, v))
            return dict(items)
        
        flattened = flatten_dict(data)
        non_null_fields = sum(1 for v in flattened.values() if v is not None and v != "" and v != 0)
        
        completeness = non_null_fields / required_count if required_count > 0 else 0.0
        
        return {
            'total_fields_extracted': non_null_fields,
            'required_fields': required_count,
            'completeness_percentage': completeness * 100,
            'is_complete': completeness >= 0.8,  # 80% threshold
            'missing_fields': [k for k, v in flattened.items() if v is None or v == ""],
            'field_details': flattened
        }
    
    @log_function_call
    def get_available_templates(self) -> Dict[str, Any]:
        """Get information about available templates"""
        template_info = {}
        
        for name, template in self.templates.items():
            try:
                info = template.get_template_info()
                template_info[name] = info
            except Exception as e:
                template_info[name] = {'error': str(e)}
        
        return {
            'templates': template_info,
            'primary_template': self.primary_template,
            'fallback_enabled': self.fallback_enabled
        }
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """Get processing statistics and configuration"""
        return {
            'layout_detector': self.layout_detector.get_model_info(),
            'ocr_processor': {
                'initialized': self.ocr_processor is not None,
                'config': self.ocr_config
            },
            'templates': self.get_available_templates(),
            'configuration': {
                'primary_template': self.primary_template,
                'fallback_enabled': self.fallback_enabled,
                'compliance_threshold': config.get_setting('templates.compliance_threshold', 0.75)
            }
        }