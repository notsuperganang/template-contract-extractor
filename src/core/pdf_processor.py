"""
PDF processing module for Telkom Contract Extractor
Handles PDF to image conversion and basic preprocessing
"""

import os
import tempfile
from pathlib import Path
from typing import List, Tuple, Optional, Union
import logging

import cv2
import numpy as np
from PIL import Image
import pdf2image

# Use absolute imports instead of relative
import sys
from pathlib import Path

# Add src to path for absolute imports
src_path = Path(__file__).parent.parent
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from utils.logger import LoggerMixin, log_function_call
from utils.config import config

class PDFProcessor(LoggerMixin):
    """
    Handles PDF document processing and conversion to images
    Optimized for CPU processing with configurable DPI and preprocessing
    """
    
    def __init__(self):
        self.dpi = config.get_setting('extraction.image_dpi', 300)
        self.preprocessing_config = config.get_setting('extraction.preprocessing', {})
        self.temp_dir = Path(config.get_setting('system.temp_dir', './temp'))
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        
        # Verify poppler installation
        self._verify_poppler()
    
    def _verify_poppler(self) -> None:
        """Verify that poppler-utils is installed"""
        try:
            from pdf2image.exceptions import PDFInfoNotInstalledError, PDFPageCountError
            # Test with a minimal call
            pdf2image.pdfinfo_from_path
            self.logger.info("Poppler-utils verified successfully")
        except ImportError as e:
            self.logger.error("pdf2image not properly installed")
            raise RuntimeError("pdf2image package not found") from e
        except Exception as e:
            self.logger.warning(f"Could not verify poppler installation: {e}")
    
    @log_function_call
    def convert_pdf_to_images(
        self, 
        pdf_path: Union[str, Path], 
        output_dir: Optional[Union[str, Path]] = None,
        page_range: Optional[Tuple[int, int]] = None
    ) -> List[Path]:
        """
        Convert PDF pages to high-quality images
        
        Args:
            pdf_path: Path to PDF file
            output_dir: Directory to save images (optional, uses temp if None)
            page_range: Tuple of (first_page, last_page) to convert (1-indexed)
        
        Returns:
            List of paths to converted image files
        
        Raises:
            FileNotFoundError: If PDF file doesn't exist
            RuntimeError: If conversion fails
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        if output_dir is None:
            output_dir = self.temp_dir / f"pdf_pages_{pdf_path.stem}"
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"Converting PDF to images: {pdf_path}")
        self.logger.info(f"Output directory: {output_dir}")
        self.logger.info(f"DPI: {self.dpi}")
        
        try:
            # Convert PDF to PIL Images
            convert_kwargs = {
                'dpi': self.dpi,
                'fmt': 'RGB',
                'thread_count': config.get_setting('system.cpu_threads', 4),
                'use_pdftocairo': True,  # Better quality on Linux
                'timeout': config.get_setting('performance.timeout_seconds', 300)
            }
            
            if page_range:
                convert_kwargs['first_page'] = page_range[0]
                convert_kwargs['last_page'] = page_range[1]
                self.logger.info(f"Converting pages {page_range[0]} to {page_range[1]}")
            
            pil_images = pdf2image.convert_from_path(str(pdf_path), **convert_kwargs)
            
            if not pil_images:
                raise RuntimeError("No pages were converted from PDF")
            
            self.logger.info(f"Successfully converted {len(pil_images)} pages")
            
            # Save images and collect paths
            image_paths = []
            for i, pil_image in enumerate(pil_images, start=1):
                
                # Apply preprocessing if enabled
                if self.preprocessing_config.get('enhance_contrast', False) or \
                   self.preprocessing_config.get('denoise', False):
                    pil_image = self._preprocess_image(pil_image)
                
                # Save image
                page_filename = f"page_{i:03d}.png"
                image_path = output_dir / page_filename
                
                pil_image.save(str(image_path), 'PNG', quality=95, optimize=True)
                image_paths.append(image_path)
                
                self.logger.debug(f"Saved page {i} to {image_path}")
            
            self.logger.info(f"All pages saved to: {output_dir}")
            return image_paths
            
        except pdf2image.exceptions.PDFInfoNotInstalledError:
            error_msg = "poppler-utils not installed. Install with: sudo pacman -S poppler"
            self.logger.error(error_msg)
            raise RuntimeError(error_msg)
        
        except pdf2image.exceptions.PDFPageCountError as e:
            error_msg = f"Could not determine page count: {e}"
            self.logger.error(error_msg)
            raise RuntimeError(error_msg)
        
        except Exception as e:
            error_msg = f"PDF conversion failed: {e}"
            self.logger.error(error_msg)
            raise RuntimeError(error_msg) from e
    
    def _preprocess_image(self, pil_image: Image.Image) -> Image.Image:
        """
        Apply preprocessing to improve OCR accuracy
        
        Args:
            pil_image: PIL Image to preprocess
        
        Returns:
            Preprocessed PIL Image
        """
        # Convert PIL to OpenCV format
        cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        
        # Enhance contrast
        if self.preprocessing_config.get('enhance_contrast', False):
            lab = cv2.cvtColor(cv_image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            l = clahe.apply(l)
            cv_image = cv2.merge([l, a, b])
            cv_image = cv2.cvtColor(cv_image, cv2.COLOR_LAB2BGR)
            self.logger.debug("Applied contrast enhancement")
        
        # Denoise
        if self.preprocessing_config.get('denoise', False):
            cv_image = cv2.medianBlur(cv_image, 3)
            self.logger.debug("Applied denoising")
        
        # Binarization (optional, usually not needed for color documents)
        if self.preprocessing_config.get('binarize', False):
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            _, cv_image = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            cv_image = cv2.cvtColor(cv_image, cv2.COLOR_GRAY2BGR)
            self.logger.debug("Applied binarization")
        
        # Rotation correction
        if self.preprocessing_config.get('rotation_correction', False):
            cv_image = self._correct_rotation(cv_image)
        
        # Convert back to PIL
        pil_image = Image.fromarray(cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB))
        return pil_image
    
    def _correct_rotation(self, cv_image: np.ndarray) -> np.ndarray:
        """
        Detect and correct image rotation
        
        Args:
            cv_image: OpenCV image array
        
        Returns:
            Rotation-corrected image
        """
        try:
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)
            lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)
            
            if lines is not None:
                angles = []
                for rho, theta in lines[:10]:  # Use first 10 lines
                    angle = theta * 180 / np.pi
                    # Convert to rotation angle
                    if angle > 45:
                        angle = angle - 90
                    angles.append(angle)
                
                if angles:
                    # Use median angle to avoid outliers
                    rotation_angle = np.median(angles)
                    
                    if abs(rotation_angle) > 0.5:  # Only rotate if significant
                        height, width = cv_image.shape[:2]
                        center = (width // 2, height // 2)
                        matrix = cv2.getRotationMatrix2D(center, rotation_angle, 1.0)
                        cv_image = cv2.warpAffine(cv_image, matrix, (width, height), 
                                                 flags=cv2.INTER_CUBIC, 
                                                 borderMode=cv2.BORDER_REPLICATE)
                        self.logger.debug(f"Corrected rotation by {rotation_angle:.2f} degrees")
            
        except Exception as e:
            self.logger.warning(f"Rotation correction failed: {e}")
        
        return cv_image
    
    @log_function_call  
    def get_pdf_info(self, pdf_path: Union[str, Path]) -> dict:
        """
        Get basic information about PDF file
        
        Args:
            pdf_path: Path to PDF file
        
        Returns:
            Dictionary with PDF information
        """
        pdf_path = Path(pdf_path)
        
        try:
            info = pdf2image.pdfinfo_from_path(str(pdf_path))
            
            pdf_info = {
                'file_path': str(pdf_path),
                'file_size_mb': pdf_path.stat().st_size / (1024 * 1024),
                'page_count': info.get('Pages', 0),
                'title': info.get('Title', ''),
                'author': info.get('Author', ''),
                'creator': info.get('Creator', ''),
                'producer': info.get('Producer', ''),
                'creation_date': info.get('CreationDate', ''),
                'modification_date': info.get('ModDate', ''),
                'page_size': info.get('Page size', ''),
                'page_rot': info.get('Page rot', ''),
                'encrypted': info.get('Encrypted', 'no') == 'yes'
            }
            
            self.logger.info(f"PDF Info: {pdf_info['page_count']} pages, {pdf_info['file_size_mb']:.1f}MB")
            return pdf_info
            
        except Exception as e:
            self.logger.error(f"Failed to get PDF info: {e}")
            return {'error': str(e)}
    
    def cleanup_temp_files(self, older_than_hours: int = 24) -> None:
        """
        Clean up temporary files older than specified hours
        
        Args:
            older_than_hours: Remove files older than this many hours
        """
        import time
        
        if not self.temp_dir.exists():
            return
        
        current_time = time.time()
        cutoff_time = current_time - (older_than_hours * 3600)
        cleaned_count = 0
        
        try:
            for file_path in self.temp_dir.rglob('*'):
                if file_path.is_file() and file_path.stat().st_mtime < cutoff_time:
                    file_path.unlink()
                    cleaned_count += 1
            
            # Remove empty directories
            for dir_path in self.temp_dir.rglob('*'):
                if dir_path.is_dir() and not any(dir_path.iterdir()):
                    dir_path.rmdir()
            
            if cleaned_count > 0:
                self.logger.info(f"Cleaned up {cleaned_count} temporary files")
                
        except Exception as e:
            self.logger.error(f"Failed to cleanup temp files: {e}")