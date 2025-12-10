import os
import io
from typing import List, Dict, Tuple
import pdfplumber
import fitz  # PyMuPDF
from PIL import Image
from paddleocr import PaddleOCR


class PDFProcessor:
    """Handles extraction of text, tables, and images from PDF documents."""
    
    def __init__(self, extract_dir: str = "./extracted_data"):
        """
        Initialize PDF processor.
        
        Args:
            extract_dir: Directory to save extracted images
        """
        self.extract_dir = extract_dir
        self.images_dir = os.path.join(extract_dir, "images")
        os.makedirs(self.images_dir, exist_ok=True)
        
        # Initialize OCR engine
        try:
            self.ocr = PaddleOCR(use_angle_cls=True, lang='en')
        except Exception as e:
            print(f"Warning: OCR initialization failed: {e}")
            self.ocr = None
    
    def extract_text(self, pdf_path: str) -> List[Dict]:
        """
        Extract text content from PDF with page information.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            List of dicts with text and metadata
        """
        text_chunks = []
        
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                text = page.extract_text()
                if text and text.strip():
                    text_chunks.append({
                        'content': text.strip(),
                        'type': 'text',
                        'page': page_num,
                        'source': os.path.basename(pdf_path)
                    })
        
        print(f"  - Extracted text from {len(text_chunks)} pages")
        return text_chunks
    
    def extract_tables(self, pdf_path: str) -> List[Dict]:
        """
        Extract tables from PDF.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            List of dicts with table data and metadata
        """
        tables_data = []
        
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                tables = page.extract_tables()
                
                for table_idx, table in enumerate(tables):
                    if table and len(table) > 1:  # At least header + 1 row
                        # Convert to structured format
                        headers = table[0] if table[0] else [f"Col{i}" for i in range(len(table[0]))]
                        rows = table[1:]
                        
                        # Create text representation
                        table_text = self._format_table_as_text(headers, rows)
                        
                        tables_data.append({
                            'content': table_text,
                            'headers': headers,
                            'rows': rows,
                            'type': 'table',
                            'page': page_num,
                            'table_index': table_idx,
                            'source': os.path.basename(pdf_path)
                        })
        
        print(f"  - Extracted {len(tables_data)} tables")
        return tables_data
    
    def _format_table_as_text(self, headers: List, rows: List[List]) -> str:
        """Format table as readable text."""
        text_parts = ["Table:"]
        text_parts.append(" | ".join(str(h) if h else "" for h in headers))
        text_parts.append("-" * 50)
        
        for row in rows:
            text_parts.append(" | ".join(str(cell) if cell else "" for cell in row))
        
        return "\n".join(text_parts)
    
    def extract_images(self, pdf_path: str) -> List[Dict]:
        """
        Extract images from PDF and apply OCR.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            List of dicts with image paths, OCR text, and metadata
        """
        images_data = []
        
        pdf_doc = fitz.open(pdf_path)
        
        for page_num in range(len(pdf_doc)):
            page = pdf_doc[page_num]
            image_list = page.get_images(full=True)
            
            for img_idx, img in enumerate(image_list):
                try:
                    xref = img[0]
                    base_image = pdf_doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    image_ext = base_image["ext"]
                    
                    # Save image
                    image_filename = f"page_{page_num + 1}_img_{img_idx + 1}.{image_ext}"
                    image_path = os.path.join(self.images_dir, image_filename)
                    
                    with open(image_path, "wb") as f:
                        f.write(image_bytes)
                    
                    # Apply OCR
                    ocr_text = ""
                    if self.ocr:
                        try:
                            result = self.ocr.ocr(image_path)
                            if result and result[0]:
                                ocr_text = " ".join([line[1][0] for line in result[0]])
                        except Exception as e:
                            print(f"  - OCR failed for {image_filename}: {str(e)}")
                    
                    images_data.append({
                        'content': ocr_text,
                        'image_path': image_path,
                        'type': 'image',
                        'page': page_num + 1,
                        'image_index': img_idx,
                        'source': os.path.basename(pdf_path)
                    })
                    
                except Exception as e:
                    print(f"  - Failed to extract image on page {page_num + 1}: {e}")
        
        pdf_doc.close()
        print(f"  - Extracted {len(images_data)} images")
        return images_data
    
    def process_pdf(self, pdf_path: str) -> Tuple[List, List, List]:
        """
        Process entire PDF to extract all modalities.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Tuple of (text_chunks, tables, images)
        """
        print(f"\nProcessing PDF: {pdf_path}")
        print("="*60)
        
        print("Step 1: Extracting multi-modal content...")
        text_chunks = self.extract_text(pdf_path)
        tables = self.extract_tables(pdf_path)
        images = self.extract_images(pdf_path)
        
        print(f"\nExtraction Complete!")
        print(f"  Text chunks: {len(text_chunks)}")
        print(f"  Tables: {len(tables)}")
        print(f"  Images: {len(images)}")
        print("="*60)
        
        return text_chunks, tables, images
