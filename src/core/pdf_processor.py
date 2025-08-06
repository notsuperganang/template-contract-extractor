"""
PDF processing module for Telkom Contract Extractor
Handles PDF to image conversion and basic preprocessing
Enhanced with better error handling and diagnostics
"""

import os
import tempfile
from pathlib import Path
from typing import List, Tuple, Optional, Union, Dict, Any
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
    Enhanced error handling for robust PDF processing
    """
    
    def __init__(self):
        self.dpi = config.get_setting('extraction.image_dpi', 300)
        self.preprocessing_config = config.get_setting('extraction.preprocessing', {})
        self.temp_dir = Path(config.get_setting('system.temp_dir', './temp'))
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        
        # Verify poppler installation with better diagnostics
        self._verify_poppler()
    
    def _verify_poppler(self) -> None:
        """Verify that poppler-utils is installed with detailed diagnostics"""
        try:
            from pdf2image.exceptions import PDFInfoNotInstalledError, PDFPageCountError
            
            # Test with pdfinfo_from_path to check poppler installation
            test_commands = ['pdfinfo', 'pdftoppm', 'pdftocairo']
            
            import shutil
            missing_commands = []
            for cmd in test_commands:
                if not shutil.which(cmd):
                    missing_commands.append(cmd)
            
            if missing_commands:
                self.logger.warning(f"Missing poppler commands: {missing_commands}")
                self.logger.warning("Install poppler-utils: sudo pacman -S poppler (Arch) or sudo apt install poppler-utils (Ubuntu)")
            else:
                self.logger.info("✅ Poppler-utils verified successfully")
                
        except ImportError as e:
            self.logger.error("pdf2image not properly installed")
            raise RuntimeError("pdf2image package not found") from e
        except Exception as e:
            self.logger.warning(f"Could not fully verify poppler installation: {e}")
    
    @log_function_call
    def convert_pdf_to_images(
        self, 
        pdf_path: Union[str, Path], 
        output_dir: Optional[Union[str, Path]] = None,
        page_range: Optional[Tuple[int, int]] = None
    ) -> List[Path]:
        """
        Convert PDF pages to high-quality images with enhanced error handling
        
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
        
        # Check if file is readable
        try:
            with open(pdf_path, 'rb') as f:
                f.read(1)
        except PermissionError:
            raise RuntimeError(f"Permission denied reading PDF file: {pdf_path}")
        
        if output_dir is None:
            output_dir = self.temp_dir / f"pdf_pages_{pdf_path.stem}"
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"Converting PDF to images: {pdf_path}")
        self.logger.info(f"Output directory: {output_dir}")
        self.logger.info(f"DPI: {self.dpi}")
        
        # First, get PDF info for diagnostics
        try:
            pdf_info = pdf2image.pdfinfo_from_path(str(pdf_path))
            self.logger.info(f"PDF Info: {pdf_info.get('Pages', 'unknown')} pages")
            
            if pdf_info.get('Encrypted', 'no') == 'yes':
                raise RuntimeError("PDF is password protected and cannot be processed")
                
        except pdf2image.exceptions.PDFInfoNotInstalledError:
            self.logger.error("pdfinfo command not found. Install poppler-utils")
            raise RuntimeError("poppler-utils not installed. Install with: sudo pacman -S poppler")
        except Exception as e:
            self.logger.warning(f"Could not get PDF info: {e}")
        
        try:
            # Convert PDF to PIL Images with multiple fallback strategies
            # Start with same parameters that work in manual test
            
            pil_images = None
            conversion_method = "unknown"
            
            # Strategy 1: Use same minimal parameters as successful manual test
            try:
                convert_kwargs = {
                    'dpi': 200,  # Same as working manual test
                }
                
                if page_range:
                    convert_kwargs['first_page'] = page_range[0]
                    convert_kwargs['last_page'] = page_range[1]
                    self.logger.info(f"Converting pages {page_range[0]} to {page_range[1]}")
                
                pil_images = pdf2image.convert_from_path(str(pdf_path), **convert_kwargs)
                conversion_method = "manual_test_params"
                self.logger.info("Using same parameters as successful manual test")
                
            except Exception as e:
                self.logger.warning(f"Manual test params failed: {e}")
                
                # Strategy 2: Try with original DPI but minimal params
                try:
                    convert_kwargs = {
                        'dpi': self.dpi,  # Original DPI (300)
                    }
                    
                    if page_range:
                        convert_kwargs['first_page'] = page_range[0]
                        convert_kwargs['last_page'] = page_range[1]
                    
                    pil_images = pdf2image.convert_from_path(str(pdf_path), **convert_kwargs)
                    conversion_method = "original_dpi_minimal"
                    self.logger.info("Using original DPI with minimal parameters")
                    
                except Exception as e2:
                    self.logger.warning(f"Original DPI minimal failed: {e2}")
                    
                    # Strategy 3: Try with output folder (recommended by docs)
                    try:
                        convert_kwargs = {
                            'dpi': 200,
                            'output_folder': str(output_dir),
                            'thread_count': 1
                        }
                        
                        if page_range:
                            convert_kwargs['first_page'] = page_range[0]
                            convert_kwargs['last_page'] = page_range[1]
                        
                        pil_images = pdf2image.convert_from_path(str(pdf_path), **convert_kwargs)
                        conversion_method = "with_output_folder"
                        self.logger.info("Using output folder strategy")
                        
                    except Exception as e3:
                        self.logger.warning(f"Output folder strategy failed: {e3}")
                        
                        # Strategy 4: Ultra minimal - just the PDF path
                        try:
                            if page_range:
                                pil_images = pdf2image.convert_from_path(
                                    str(pdf_path), 
                                    first_page=page_range[0], 
                                    last_page=page_range[1]
                                )
                            else:
                                pil_images = pdf2image.convert_from_path(str(pdf_path))
                            
                            conversion_method = "ultra_minimal"
                            self.logger.info("Using ultra minimal parameters")
                            
                        except Exception as e4:
                            raise RuntimeError(f"All conversion strategies failed. Last error: {e4}")
            
            if not pil_images:
                raise RuntimeError("No pages were converted from PDF")
            
            self.logger.info(f"Successfully converted {len(pil_images)} pages using {conversion_method}")
                    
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
                
                # Save with error handling
                try:
                    pil_image.save(str(image_path), 'PNG', quality=95, optimize=True)
                    image_paths.append(image_path)
                    self.logger.debug(f"Saved page {i} to {image_path}")
                except Exception as e:
                    self.logger.error(f"Failed to save page {i}: {e}")
                    # Continue with other pages
            
            if not image_paths:
                raise RuntimeError("No pages were successfully saved")
            
            self.logger.info(f"Successfully saved {len(image_paths)} pages to: {output_dir}")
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
        Get basic information about PDF file with enhanced error handling
        
        Args:
            pdf_path: Path to PDF file
        
        Returns:
            Dictionary with PDF information
        """
        pdf_path = Path(pdf_path)
        
        try:
            # Basic file info
            if not pdf_path.exists():
                return {'error': f'File not found: {pdf_path}'}
            
            file_size_mb = pdf_path.stat().st_size / (1024 * 1024)
            
            # Get PDF metadata
            try:
                info = pdf2image.pdfinfo_from_path(str(pdf_path))
                
                pdf_info = {
                    'file_path': str(pdf_path),
                    'file_size_mb': file_size_mb,
                    'page_count': info.get('Pages', 0),
                    'title': info.get('Title', ''),
                    'author': info.get('Author', ''),
                    'creator': info.get('Creator', ''),
                    'producer': info.get('Producer', ''),
                    'creation_date': info.get('CreationDate', ''),
                    'modification_date': info.get('ModDate', ''),
                    'page_size': info.get('Page size', ''),
                    'page_rot': info.get('Page rot', ''),
                    'encrypted': info.get('Encrypted', 'no') == 'yes',
                    'pdf_version': info.get('PDF version', ''),
                    'can_process': info.get('Encrypted', 'no') != 'yes'  # Can process if not encrypted
                }
                
                self.logger.info(f"PDF Info: {pdf_info['page_count']} pages, {pdf_info['file_size_mb']:.1f}MB")
                
                if pdf_info['encrypted']:
                    self.logger.warning("PDF is password protected")
                
                return pdf_info
                
            except pdf2image.exceptions.PDFInfoNotInstalledError:
                return {
                    'file_path': str(pdf_path),
                    'file_size_mb': file_size_mb,
                    'error': 'poppler-utils not installed',
                    'can_process': False
                }
            
        except Exception as e:
            self.logger.error(f"Failed to get PDF info: {e}")
            return {'error': str(e), 'can_process': False}
    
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
    
    def diagnose_pdf_issues(self, pdf_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Diagnose potential issues with PDF processing
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Dictionary with diagnostic information
        """
        pdf_path = Path(pdf_path)
        
        diagnostics = {
            'file_exists': pdf_path.exists(),
            'file_readable': False,
            'file_size_mb': 0,
            'poppler_installed': True,
            'pdf_info_accessible': False,
            'recommendations': []
        }
        
        # Check file existence and readability
        if pdf_path.exists():
            try:
                with open(pdf_path, 'rb') as f:
                    f.read(1)
                diagnostics['file_readable'] = True
                diagnostics['file_size_mb'] = pdf_path.stat().st_size / (1024 * 1024)
            except Exception as e:
                diagnostics['recommendations'].append(f"File not readable: {e}")
        else:
            diagnostics['recommendations'].append("PDF file does not exist")
        
        # Check poppler installation
        import shutil
        required_commands = ['pdfinfo', 'pdftoppm']
        missing_commands = [cmd for cmd in required_commands if not shutil.which(cmd)]
        
        if missing_commands:
            diagnostics['poppler_installed'] = False
            diagnostics['recommendations'].append(f"Install poppler-utils. Missing commands: {missing_commands}")
        
        # Check PDF accessibility
        if diagnostics['file_readable']:
            try:
                info = pdf2image.pdfinfo_from_path(str(pdf_path))
                diagnostics['pdf_info_accessible'] = True
                if info.get('Encrypted', 'no') == 'yes':
                    diagnostics['recommendations'].append("PDF is password protected")
            except Exception as e:
                diagnostics['recommendations'].append(f"Cannot access PDF info: {e}")
        
        return diagnostics