import re
from typing import List, Dict


class DocumentChunker:
    """Handles semantic and structural chunking of text."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize chunker.
        
        Args:
            chunk_size: Maximum tokens per chunk
            chunk_overlap: Overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk_text(self, text_data: List[Dict]) -> List[Dict]:
        """
        Apply semantic chunking to text data.
        
        Args:
            text_data: List of text chunks with metadata
            
        Returns:
            List of semantically chunked text
        """
        chunked_data = []
        
        for item in text_data:
            text = item['content']
            page = item['page']
            source = item['source']
            
            # Split by paragraphs first
            paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
            
            current_chunk = ""
            for para in paragraphs:
                # If adding paragraph exceeds chunk size, save current and start new
                if len(current_chunk) + len(para) > self.chunk_size and current_chunk:
                    chunked_data.append({
                        'content': current_chunk.strip(),
                        'type': 'text',
                        'page': page,
                        'source': source
                    })
                    # Keep overlap
                    overlap_text = current_chunk[-self.chunk_overlap:] if len(current_chunk) > self.chunk_overlap else current_chunk
                    current_chunk = overlap_text + "\n\n" + para
                else:
                    current_chunk += "\n\n" + para if current_chunk else para
            
            # Add remaining chunk
            if current_chunk.strip():
                chunked_data.append({
                    'content': current_chunk.strip(),
                    'type': 'text',
                    'page': page,
                    'source': source
                })
        
        return chunked_data
    
    def chunk_tables(self, tables_data: List[Dict]) -> List[Dict]:
        """
        Process tables - keep whole tables as single chunks.
        
        Args:
            tables_data: List of table data with metadata
            
        Returns:
            Processed table chunks
        """
        # Tables are already in good chunk format
        return tables_data
    
    def chunk_images(self, images_data: List[Dict]) -> List[Dict]:
        """
        Process images - keep as individual chunks with OCR text.
        
        Args:
            images_data: List of image data with metadata
            
        Returns:
            Processed image chunks
        """
        # Filter out images with no OCR text
        return [img for img in images_data if img['content'].strip()]
