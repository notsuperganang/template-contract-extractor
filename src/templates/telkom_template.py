"""
Telkom Contract Template Implementation
Specialized template for Telkom contract document processing
"""

import re
from typing import Dict, List, Any, Optional, Tuple, Union
import numpy as np
from PIL import Image
import cv2

import sys
from pathlib import Path

# Add src to path for absolute imports
src_path = Path(__file__).parent.parent
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from templates.base_template import BaseTemplate
from utils.logger import log_function_call

class TelkomTemplate(BaseTemplate):
    """
    Template for Telkom contract documents
    Handles detection, region extraction, and field mapping for Telkom contracts
    """
    
    def __init__(self):
        super().__init__('telkom_2024')
        
        # Telkom-specific identification patterns
        self.header_patterns = self.template_config['identification']['header_text']
        self.footer_patterns = self.template_config['identification']['footer_patterns']
        self.contract_pattern = self.template_config['identification']['contract_number_pattern']
        
        # Field configurations
        self.field_configs = self.template_config['fields']
        
        self.logger.info("Telkom template initialized successfully")
    
    @log_function_call
    def detect_compliance(self, image: Union[np.ndarray, Image.Image], ocr_results: Optional[List] = None) -> Tuple[bool, float]:
        """
        Detect if document is a Telkom contract
        
        Args:
            image: Document image
            ocr_results: Optional OCR results for faster detection
            
        Returns:
            Tuple of (is_compliant, confidence_score)
        """
        image = self.normalize_image(image)
        
        # If OCR results not provided, extract text from header region for quick check
        if ocr_results is None:
            header_region = self.crop_region(image, self.template_config['regions']['header'])
            ocr_results = self._quick_ocr_extraction(header_region)
        
        # Extract all text from OCR results
        full_text = self._extract_text_from_ocr(ocr_results)
        
        confidence_scores = []
        
        # 1. Check for Telkom header patterns
        header_confidence = self._check_header_patterns(full_text)
        confidence_scores.append(header_confidence)
        self.logger.debug(f"Header pattern confidence: {header_confidence:.2f}")
        
        # 2. Check for contract number pattern
        contract_confidence = self._check_contract_number(full_text)
        confidence_scores.append(contract_confidence)
        self.logger.debug(f"Contract number confidence: {contract_confidence:.2f}")
        
        # 3. Check for footer patterns (page numbering)
        footer_confidence = self._check_footer_patterns(full_text)
        confidence_scores.append(footer_confidence)
        self.logger.debug(f"Footer pattern confidence: {footer_confidence:.2f}")
        
        # 4. Check for service table structure
        table_confidence = self._check_service_table_structure(full_text)
        confidence_scores.append(table_confidence)
        self.logger.debug(f"Service table confidence: {table_confidence:.2f}")
        
        # 5. Check for customer information patterns
        customer_confidence = self._check_customer_patterns(full_text)
        confidence_scores.append(customer_confidence)
        self.logger.debug(f"Customer pattern confidence: {customer_confidence:.2f}")
        
        # Calculate overall confidence (weighted average)
        weights = [0.3, 0.25, 0.15, 0.2, 0.1]  # Header and contract number are most important
        overall_confidence = sum(score * weight for score, weight in zip(confidence_scores, weights))
        
        is_compliant = overall_confidence >= self.compliance_threshold
        
        self.logger.info(f"Template compliance check: {is_compliant} (confidence: {overall_confidence:.3f})")
        
        return is_compliant, overall_confidence
    
    def _quick_ocr_extraction(self, region: np.ndarray) -> List:
        """Quick OCR extraction for compliance check"""
        try:
            from utils.paddleocr_helper import create_paddleocr_instance
            ocr = create_paddleocr_instance()
            results = ocr.predict(region)
            return results if results else []
        except Exception as e:
            self.logger.warning(f"Quick OCR extraction failed: {e}")
            return []
    
    def _extract_text_from_ocr(self, ocr_results: List) -> str:
        """Extract all text from OCR results"""
        if not ocr_results:
            return ""
        
        text_parts = []
        try:
            # Handle PaddleOCR result format
            if isinstance(ocr_results[0], list):
                # Standard format: [[[bbox], text, confidence], ...]
                for result in ocr_results:
                    if len(result) >= 2:
                        text_parts.append(str(result[1]))
            else:
                # Alternative format handling
                for result in ocr_results:
                    if isinstance(result, (str, tuple, list)):
                        text_parts.append(str(result))
        except Exception as e:
            self.logger.warning(f"Error extracting text from OCR results: {e}")
            # Fallback: convert everything to string
            text_parts = [str(item) for item in ocr_results]
        
        return " ".join(text_parts)
    
    def _check_header_patterns(self, text: str) -> float:
        """Check for Telkom header patterns"""
        matches = 0
        total_patterns = len(self.header_patterns)
        
        for pattern in self.header_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                matches += 1
        
        return matches / total_patterns if total_patterns > 0 else 0.0
    
    def _check_contract_number(self, text: str) -> float:
        """Check for contract number pattern"""
        match = re.search(self.contract_pattern, text, re.IGNORECASE)
        return 1.0 if match else 0.0
    
    def _check_footer_patterns(self, text: str) -> float:
        """Check for footer patterns"""
        for pattern in self.footer_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return 1.0
        return 0.0
    
    def _check_service_table_structure(self, text: str) -> float:
        """Check for service table headers"""
        table_headers = self.template_config.get('service_table', {}).get('headers', [])
        if not table_headers:
            return 0.5  # No table config available
        
        found_headers = 0
        for header in table_headers:
            if re.search(re.escape(header), text, re.IGNORECASE):
                found_headers += 1
        
        return found_headers / len(table_headers)
    
    def _check_customer_patterns(self, text: str) -> float:
        """Check for customer information patterns"""
        customer_patterns = [
            r'nama\s*:?',
            r'alamat\s*:?', 
            r'npwp\s*:?',
            r'jabatan\s*:?'
        ]
        
        found_patterns = 0
        for pattern in customer_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                found_patterns += 1
        
        return found_patterns / len(customer_patterns)
    
    @log_function_call
    def get_regions(self, image_shape: Tuple[int, int]) -> Dict[str, Dict[str, float]]:
        """
        Get template regions for given image dimensions
        
        Args:
            image_shape: (height, width) of the image
            
        Returns:
            Dictionary mapping region names to bounding boxes
        """
        regions = {}
        template_regions = self.template_config['regions']
        
        height, width = image_shape
        
        for region_name, region_config in template_regions.items():
            regions[region_name] = {
                'top': region_config['top'],
                'bottom': region_config['bottom'],
                'left': region_config['left'],
                'right': region_config['right'],
                # Add absolute coordinates for convenience
                'abs_top': int(region_config['top'] * height),
                'abs_bottom': int(region_config['bottom'] * height),
                'abs_left': int(region_config['left'] * width),
                'abs_right': int(region_config['right'] * width)
            }
        
        self.logger.debug(f"Generated {len(regions)} regions for image shape {image_shape}")
        return regions
    
    @log_function_call
    def extract_fields(self, regions: Dict[str, np.ndarray], ocr_results: Dict[str, List]) -> Dict[str, Any]:
        """
        Extract specific fields from template regions
        
        Args:
            regions: Dictionary mapping region names to cropped images
            ocr_results: OCR results for each region
            
        Returns:
            Extracted field data matching the 11 required data points
        """
        extracted_data = {
            "informasi_pelanggan": {
                "nama_pelanggan": None,
                "alamat": None,
                "npwp": None,
                "perwakilan": {
                    "nama": None,
                    "jabatan": None
                },
                "kontak_person": None
            },
            "informasi_kontrak": {
                "nomor_kontrak": None,
                "jangka_waktu": {
                    "mulai": None,
                    "akhir": None
                }
            },
            "layanan_utama": {
                "connectivity_telkom": 0,
                "non_connectivity_telkom": 0,
                "bundling": 0
            },
            "rincian_layanan_tabel": [],
            "tata_cara_pembayaran": None,
            "kontak_person_telkom": None
        }
        
        # Extract customer information from customer_info region
        if 'customer_info' in regions and 'customer_info' in ocr_results:
            customer_text = self._extract_text_from_ocr(ocr_results['customer_info'])
            self._extract_customer_info(customer_text, extracted_data['informasi_pelanggan'])
        
        # Extract contract information from header region
        if 'header' in regions and 'header' in ocr_results:
            header_text = self._extract_text_from_ocr(ocr_results['header'])
            self._extract_contract_info(header_text, extracted_data['informasi_kontrak'])
        
        # Extract service table from service_table region
        if 'service_table' in regions and 'service_table' in ocr_results:
            self._extract_service_table(ocr_results['service_table'], extracted_data)
        
        # Extract payment terms and contact info from footer/other regions
        all_text = ""
        for region_name, ocr_result in ocr_results.items():
            all_text += " " + self._extract_text_from_ocr(ocr_result)
        
        self._extract_additional_info(all_text, extracted_data)
        
        self.logger.info(f"Field extraction completed. Found {sum(1 for v in self._flatten_dict(extracted_data).values() if v is not None)} non-null fields")
        
        return extracted_data
    
    def _extract_customer_info(self, text: str, customer_data: Dict[str, Any]) -> None:
        """Extract customer information from text"""
        # Extract customer name
        for pattern in self.field_configs['customer_name']['patterns']:
            match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
            if match:
                customer_data['nama_pelanggan'] = match.group(1).strip()
                break
        
        # Extract address
        for pattern in self.field_configs['customer_address']['patterns']:
            match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
            if match:
                customer_data['alamat'] = match.group(1).strip()
                break
        
        # Extract NPWP
        for pattern in self.field_configs['npwp']['patterns']:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                customer_data['npwp'] = match.group(1).strip()
                break
        
        # Extract representative info (try common patterns)
        rep_patterns = [
            r'perwakilan\s*:?\s*(.+?)(?:jabatan|telepon|email|$)',
            r'nama\s*perwakilan\s*:?\s*(.+?)(?:jabatan|telepon|email|$)',
            r'contact\s*person\s*:?\s*(.+?)(?:jabatan|telepon|email|$)'
        ]
        
        for pattern in rep_patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
            if match:
                customer_data['perwakilan']['nama'] = match.group(1).strip()
                break
        
        # Extract position
        position_patterns = [
            r'jabatan\s*:?\s*(.+?)(?:telepon|email|alamat|$)',
            r'position\s*:?\s*(.+?)(?:telepon|email|alamat|$)'
        ]
        
        for pattern in position_patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
            if match:
                customer_data['perwakilan']['jabatan'] = match.group(1).strip()
                break
    
    def _extract_contract_info(self, text: str, contract_data: Dict[str, Any]) -> None:
        """Extract contract information from text"""
        # Extract contract number
        for pattern in self.field_configs['contract_number']['patterns']:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                contract_data['nomor_kontrak'] = match.group(1).strip()
                break
        
        # Extract contract dates
        for pattern in self.field_configs['contract_start_date']['patterns']:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                date_str = match.group(1).strip()
                contract_data['jangka_waktu']['mulai'] = self._normalize_date(date_str)
                break
        
        for pattern in self.field_configs['contract_end_date']['patterns']:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                date_str = match.group(1).strip()
                contract_data['jangka_waktu']['akhir'] = self._normalize_date(date_str)
                break
    
    def _extract_service_table(self, ocr_results: List, extracted_data: Dict[str, Any]) -> None:
        """Extract service table information"""
        # This is a simplified version - full table extraction would need more sophisticated logic
        table_data = []
        service_counts = {"connectivity_telkom": 0, "non_connectivity_telkom": 0, "bundling": 0}
        
        try:
            text = self._extract_text_from_ocr(ocr_results)
            
            # Count service types based on keywords
            if re.search(r'astinet|internet|connectivity', text, re.IGNORECASE):
                service_counts["connectivity_telkom"] += 1
            
            if re.search(r'non.?connectivity|voice|phone', text, re.IGNORECASE):
                service_counts["non_connectivity_telkom"] += 1
            
            if re.search(r'bundling|bundle|paket', text, re.IGNORECASE):
                service_counts["bundling"] += 1
            
            # Extract table rows (simplified)
            lines = text.split('\n')
            for line in lines:
                if re.search(r'\d+.*rp\.?\s*\d+', line, re.IGNORECASE):
                    # This looks like a service line
                    row_data = {
                        "NO": "",
                        "LAYANAN": "",
                        "JUMLAH": "",
                        "ALAMAT_INSTALASI": "",
                        "PIC": "",
                        "LEBAR_PITA": "",
                        "INSTALASI": "",
                        "BULANAN": "",
                        "TAHUNAN": "",
                        "KET": ""
                    }
                    # Parse line to extract fields (simplified)
                    parts = line.split()
                    if len(parts) >= 2:
                        row_data["LAYANAN"] = " ".join(parts[:-1])
                        row_data["BULANAN"] = parts[-1]
                    
                    table_data.append(row_data)
            
        except Exception as e:
            self.logger.warning(f"Service table extraction failed: {e}")
        
        extracted_data["layanan_utama"] = service_counts
        extracted_data["rincian_layanan_tabel"] = table_data
    
    def _extract_additional_info(self, text: str, extracted_data: Dict[str, Any]) -> None:
        """Extract payment terms and contact information"""
        # Extract payment terms
        payment_patterns = [
            r'pembayaran\s*:?\s*(.+?)(?:contact|kontak|$)',
            r'tata\s*cara\s*pembayaran\s*:?\s*(.+?)(?:contact|kontak|$)',
            r'payment\s*terms?\s*:?\s*(.+?)(?:contact|kontak|$)'
        ]
        
        for pattern in payment_patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE | re.DOTALL)
            if match:
                extracted_data["tata_cara_pembayaran"] = match.group(1).strip()[:200]  # Limit length
                break
        
        # Extract Telkom contact
        telkom_patterns = [
            r'kontak\s*telkom\s*:?\s*(.+?)(?:pelanggan|$)',
            r'telkom\s*contact\s*:?\s*(.+?)(?:pelanggan|customer|$)',
            r'manager\s*:?\s*(.+?)(?:pelanggan|customer|$)'
        ]
        
        for pattern in telkom_patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
            if match:
                extracted_data["kontak_person_telkom"] = match.group(1).strip()
                break
    
    def _normalize_date(self, date_str: str) -> str:
        """Normalize date format to YYYY-MM-DD"""
        try:
            # Handle common Indonesian date formats
            date_str = date_str.replace('/', '-').replace('.', '-')
            
            # Pattern: DD-MM-YYYY or DD-MM-YY
            if re.match(r'\d{1,2}-\d{1,2}-\d{2,4}', date_str):
                parts = date_str.split('-')
                if len(parts) == 3:
                    day, month, year = parts
                    if len(year) == 2:
                        year = '20' + year  # Assume 20xx
                    return f"{year.zfill(4)}-{month.zfill(2)}-{day.zfill(2)}"
            
            return date_str  # Return as-is if can't parse
            
        except Exception as e:
            self.logger.warning(f"Date normalization failed for '{date_str}': {e}")
            return date_str
    
    def _flatten_dict(self, d: Dict, parent_key: str = '', sep: str = '.') -> Dict:
        """Flatten nested dictionary for counting non-null values"""
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
        return dict(items)