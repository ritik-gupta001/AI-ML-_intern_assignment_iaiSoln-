import os
from typing import List
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

# Try to import CLIP
CLIP_AVAILABLE = False
try:
    import torch
    import clip
    from PIL import Image as PILImage
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False
    print("Warning: CLIP not available. Image embeddings will use OCR text only.")


class EmbeddingManager:
    """Manages embedding generation for multi-modal data."""
    
    def __init__(self, openai_api_key: str = None):
        """
        Initialize embedding manager.
        
        Args:
            openai_api_key: OpenAI API key
        """
        self.api_key = openai_api_key or os.getenv('OPENAI_API_KEY')
        self.client = OpenAI(api_key=self.api_key)
        self.text_model = "text-embedding-3-large"
        self.embedding_dim = 3072
        
        # Initialize CLIP if available
        self.clip_model = None
        self.clip_preprocess = None
        if CLIP_AVAILABLE:
            try:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=self.device)
                print(f"CLIP model loaded on {self.device}")
            except Exception as e:
                print(f"Failed to load CLIP: {e}")
    
    def create_text_embedding(self, text: str) -> List[float]:
        """
        Create embedding for text using OpenAI.
        
        Args:
            text: Text content
            
        Returns:
            Embedding vector
        """
        try:
            response = self.client.embeddings.create(
                model=self.text_model,
                input=text[:8000]  # Limit input length
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"Error creating text embedding: {e}")
            return [0.0] * self.embedding_dim
    
    def create_image_embedding(self, image_path: str, ocr_text: str = "") -> List[float]:
        """
        Create embedding for image using CLIP or fall back to OCR text.
        
        Args:
            image_path: Path to image file
            ocr_text: OCR extracted text from image
            
        Returns:
            Embedding vector
        """
        # Try CLIP first if available
        if CLIP_AVAILABLE and self.clip_model and os.path.exists(image_path):
            try:
                from PIL import Image as PILImage
                image = PILImage.open(image_path).convert('RGB')
                image_input = self.clip_preprocess(image).unsqueeze(0).to(self.device)
                
                import torch
                with torch.no_grad():
                    image_features = self.clip_model.encode_image(image_input)
                    clip_embedding = image_features.cpu().numpy()[0].tolist()
                
                # Pad to match text embedding dimension
                if len(clip_embedding) < self.embedding_dim:
                    clip_embedding += [0.0] * (self.embedding_dim - len(clip_embedding))
                else:
                    clip_embedding = clip_embedding[:self.embedding_dim]
                
                return clip_embedding
            except Exception as e:
                print(f"CLIP embedding failed for {image_path}: {e}")
        
        # Fall back to OCR text embedding
        if ocr_text:
            return self.create_text_embedding(f"Image content: {ocr_text}")
        
        return [0.0] * self.embedding_dim
    
    def create_table_embedding(self, table_text: str) -> List[float]:
        """
        Create embedding for table using structured text representation.
        
        Args:
            table_text: Formatted table text
            
        Returns:
            Embedding vector
        """
        # Add context hint for better retrieval
        enhanced_text = f"Table data:\n{table_text}"
        return self.create_text_embedding(enhanced_text)
