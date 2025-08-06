"""
PaddleOCR v3.1.0 helper with configuration support
Uses settings.yaml for parameter configuration
"""

import logging
from typing import Dict, Any, Optional
import paddleocr


logger = logging.getLogger(__name__)

def create_paddleocr_instance(config: Optional[Dict[str, Any]] = None) -> 'paddleocr.PaddleOCR':
    """
    Create PaddleOCR instance using configuration
    
    Args:
        config: Configuration dictionary (optional, uses settings.yaml if None)
    
    Returns:
        PaddleOCR instance
    """
    
    import paddleocr
    
    if config is None:
        # Load from settings.yaml
        from utils.config import config as app_config
        settings = app_config.load_settings()
        
        # Get PaddleOCR v3.1.0 configuration
        paddleocr_config = settings.get('models', {}).get('paddleocr', {})
        v31_config = settings.get('paddleocr_v31', {})
        
        # Use default profile
        default_profile = v31_config.get('default_profile', 'balanced')
        profile_config = v31_config.get('profiles', {}).get(default_profile, {})
        
        # Merge configuration
        config = {
            **paddleocr_config,
            **profile_config
        }
        
        logger.info(f"Using configuration profile: {default_profile}")
    
    # Extract v3.1.0 parameters
    params = {
        'use_doc_orientation_classify': config.get('use_doc_orientation_classify', False),
        'use_doc_unwarping': config.get('use_doc_unwarping', False),
        'use_textline_orientation': config.get('use_textline_orientation', True)
    }
    
    logger.info(f"Creating PaddleOCR v3.1.0 with parameters: {params}")
    
    try:
        ocr = paddleocr.PaddleOCR(**params)
        logger.info("✅ PaddleOCR v3.1.0 created successfully")
        return ocr
        
    except Exception as e:
        logger.error(f"PaddleOCR creation failed: {e}")
        
        # Try fallback to minimal config
        try:
            logger.warning("Attempting fallback to minimal configuration")
            ocr = paddleocr.PaddleOCR(
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False
            )
            logger.info("✅ PaddleOCR created with minimal fallback")
            return ocr
        except Exception as e2:
            raise RuntimeError(f"Cannot initialize PaddleOCR: {e2}") from e

def test_paddleocr_functionality() -> bool:
    """Test PaddleOCR functionality"""
    try:
        import numpy as np
        ocr = create_paddleocr_instance()
        
        # Simple test
        test_img = np.ones((50, 200, 3), dtype=np.uint8) * 255
        result = ocr.predict(test_img)
        logger.info("✅ PaddleOCR functionality test passed")
        return True
        
    except Exception as e:
        logger.error(f"PaddleOCR functionality test failed: {e}")
        return False

def get_paddleocr_info() -> Dict[str, Any]:
    """Get PaddleOCR version and configuration info"""
    try:
        import paddleocr
        
        # Load configuration
        from utils.config import config as app_config
        settings = app_config.load_settings()
        paddleocr_config = settings.get('models', {}).get('paddleocr', {})
        
        return {
            'version': getattr(paddleocr, '__version__', 'unknown'),
            'configured_version': paddleocr_config.get('version', 'unknown'),
            'parameters': {
                'use_doc_orientation_classify': paddleocr_config.get('use_doc_orientation_classify'),
                'use_doc_unwarping': paddleocr_config.get('use_doc_unwarping'),
                'use_textline_orientation': paddleocr_config.get('use_textline_orientation')
            },
            'status': 'compatible'
        }
        
    except Exception as e:
        return {'error': str(e), 'status': 'incompatible'}