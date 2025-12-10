"""RAG-based QA pipeline with context retrieval and answer generation."""

import os
from typing import Dict, List
from dotenv import load_dotenv
from openai import OpenAI
from ingestion.pdf_processor import PDFProcessor
from ingestion.chunker import DocumentChunker
from ingestion.embeddings import EmbeddingManager
from ingestion.vector_store import VectorStore

# Load environment variables
load_dotenv()


class QAPipeline:
    """End-to-end QA pipeline with document processing and retrieval."""
    
    def __init__(self, openai_api_key: str = None):
        """
        Initialize QA pipeline.
        
        Args:
            openai_api_key: OpenAI API key
        """
        self.api_key = openai_api_key or os.getenv('OPENAI_API_KEY')
        self.client = OpenAI(api_key=self.api_key)
        
        # Initialize components
        self.pdf_processor = PDFProcessor()
        self.chunker = DocumentChunker(chunk_size=1000, chunk_overlap=200)
        self.embedding_manager = EmbeddingManager(openai_api_key=self.api_key)
        self.vector_store = VectorStore(embedding_dim=3072)
        
        self.current_document = None
    
    def process_document(self, pdf_path: str) -> Dict:
        """
        Process PDF document and index in vector store.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Processing statistics
        """
        print(f"\nProcessing document: {pdf_path}")
        print("="*60)
        
        # Extract multi-modal content
        text_data, tables_data, images_data = self.pdf_processor.process_pdf(pdf_path)
        
        # Apply chunking
        print("\nStep 2: Chunking content...")
        text_chunks = self.chunker.chunk_text(text_data)
        table_chunks = self.chunker.chunk_tables(tables_data)
        image_chunks = self.chunker.chunk_images(images_data)
        
        print(f"  - Text chunks: {len(text_chunks)}")
        print(f"  - Table chunks: {len(table_chunks)}")
        print(f"  - Image chunks: {len(image_chunks)}")
        
        # Create embeddings
        print("\nStep 3: Creating embeddings...")
        all_chunks = []
        all_embeddings = []
        
        # Process text
        for chunk in text_chunks:
            embedding = self.embedding_manager.create_text_embedding(chunk['content'])
            all_chunks.append(chunk)
            all_embeddings.append(embedding)
        
        # Process tables
        for chunk in table_chunks:
            embedding = self.embedding_manager.create_table_embedding(chunk['content'])
            # DEBUG: Print first table structure
            if len(all_chunks) == 0 or all_chunks[0]['type'] != 'table':
                print(f"First table chunk keys: {chunk.keys()}")
                if 'headers' in chunk:
                    print(f"Headers present: {chunk['headers'][:3]}")  # First 3 headers
            all_chunks.append(chunk)
            all_embeddings.append(embedding)
        
        # Process images
        for chunk in image_chunks:
            embedding = self.embedding_manager.create_image_embedding(
                chunk.get('image_path', ''),
                chunk['content']
            )
            all_chunks.append(chunk)
            all_embeddings.append(embedding)
        
        print(f"  - Created {len(all_embeddings)} embeddings")
        
        # Index in vector store
        print("\nStep 4: Indexing in vector store...")
        self.vector_store.add_documents(all_chunks, all_embeddings)
        
        self.current_document = os.path.basename(pdf_path)
        
        print("\n" + "="*60)
        print("Processing Complete!")
        print("="*60)
        
        return {
            'document': self.current_document,
            'text_chunks': len(text_chunks),
            'table_chunks': len(table_chunks),
            'image_chunks': len(image_chunks),
            'total_indexed': len(all_chunks)
        }
    
    def answer_question(self, question: str, top_k: int = 5) -> Dict:
        """
        Answer question using RAG.
        
        Args:
            question: User question
            top_k: Number of context chunks to retrieve
            
        Returns:
            Dict with answer and sources
        """
        if not self.current_document:
            return {
                'answer': "No document has been processed yet. Please upload a document first.",
                'sources': [],
                'error': True
            }
        
        print(f"\nProcessing question: {question}")
        
        # Create query embedding
        query_embedding = self.embedding_manager.create_text_embedding(question)
        
        # Retrieve relevant chunks
        results = self.vector_store.search(query_embedding, top_k=top_k)
        
        if not results:
            return {
                'answer': "I couldn't find relevant information in the document to answer this question.",
                'sources': [],
                'error': False
            }
        
        # Prepare context from retrieved chunks
        context_parts = []
        sources = []
        
        for idx, (doc, score) in enumerate(results, 1):
            context_parts.append(f"[Context {idx}]\n{doc['content']}\n")
            
            source_item = {
                'content': doc['content'][:200] + "..." if len(doc['content']) > 200 else doc['content'],
                'type': doc['type'],
                'page': doc.get('page', 'N/A'),
                'source': doc.get('source', 'N/A'),
                'relevance_score': score
            }
            
            # Add table data in both HTML and structured format
            if doc['type'] == 'table':
                print(f"DEBUG: Retrieved table doc has keys: {doc.keys()}")
                if 'headers' in doc and 'rows' in doc:
                    print(f"DEBUG: Generating table formats for page {doc.get('page')}")
                    source_item['table_html'] = self._format_table_as_html(doc['headers'], doc['rows'])
                    source_item['headers'] = doc['headers']
                    source_item['rows'] = doc['rows']
                    # Also create readable plain text version
                    source_item['table_text'] = self._format_table_as_text(doc['headers'], doc['rows'])
                else:
                    print(f"DEBUG: Table missing headers or rows!")
            
            # Add image path and OCR text if available
            if doc['type'] == 'image':
                if 'image_path' in doc:
                    source_item['image_path'] = doc['image_path']
                if 'content' in doc:
                    source_item['ocr_text'] = doc['content']
            
            sources.append(source_item)
        
        context = "\n".join(context_parts)
        
        # Generate answer using GPT-4
        answer = self._generate_answer(question, context)
        
        return {
            'answer': answer,
            'sources': sources,
            'error': False
        }
    
    def _generate_answer(self, question: str, context: str) -> str:
        """
        Generate answer using GPT-4 with retrieved context.
        
        Args:
            question: User question
            context: Retrieved context
            
        Returns:
            Generated answer
        """
        system_prompt = """You are a helpful AI assistant that answers questions based on provided document context.

IMPORTANT GUIDELINES:
1. Answer ONLY based on the provided context
2. If the context doesn't contain enough information, say so clearly
3. Include specific details, numbers, and facts from the context
4. For tables, present data in a clear, organized format
5. Cite page numbers when providing information
6. Be concise but comprehensive

If the question asks about tables or specific data, format your response clearly."""

        user_prompt = f"""Context from document:
{context}

Question: {question}

Provide a clear, accurate answer based solely on the context above. If data is presented in tables, format it clearly in your response."""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4-turbo-preview",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                max_tokens=1000
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return f"Error generating answer: {str(e)}"
    
    def _format_table_as_html(self, headers: List, rows: List[List]) -> str:
        """
        Format table data as HTML.
        
        Args:
            headers: Table headers
            rows: Table rows
            
        Returns:
            HTML table string
        """
        import html
        
        html_parts = ['<table class="data-table">']
        
        # Check if headers are meaningful (not all empty/None)
        meaningful_headers = any(h and str(h).strip() for h in headers if h is not None)
        
        if meaningful_headers:
            # Add headers
            html_parts.append('<thead><tr>')
            for header in headers:
                safe_header = html.escape(str(header)) if header else ""
                html_parts.append(f'<th>{safe_header}</th>')
            html_parts.append('</tr></thead>')
        
        # Add rows (include header row if headers weren't meaningful)
        html_parts.append('<tbody>')
        if not meaningful_headers and headers:
            # Treat first row as header
            html_parts.append('<tr class="header-row">')
            for cell in headers:
                safe_cell = html.escape(str(cell)) if cell else ""
                html_parts.append(f'<td><strong>{safe_cell}</strong></td>')
            html_parts.append('</tr>')
        
        for row in rows:
            html_parts.append('<tr>')
            for cell in row:
                safe_cell = html.escape(str(cell)) if cell else ""
                html_parts.append(f'<td>{safe_cell}</td>')
            html_parts.append('</tr>')
        html_parts.append('</tbody>')
        
        html_parts.append('</table>')
        return ''.join(html_parts)
    
    def _format_table_as_text(self, headers: List, rows: List[List]) -> str:
        """Format table as readable plain text with borders."""
        lines = []
        
        # Prepare headers
        if headers and any(h and str(h).strip() for h in headers if h is not None):
            header_row = [str(h).strip() if h else "" for h in headers]
        elif headers:
            header_row = [str(h).strip() if h else "" for h in headers]
        else:
            header_row = []
        
        # Combine with rows
        all_rows = [header_row] + [[str(cell) if cell else "" for cell in row] for row in rows] if header_row else [[str(cell) if cell else "" for cell in row] for row in rows]
        
        if not all_rows:
            return "Empty table"
        
        # Calculate column widths
        num_cols = max(len(row) for row in all_rows)
        col_widths = [0] * num_cols
        
        for row in all_rows:
            for i, cell in enumerate(row):
                col_widths[i] = max(col_widths[i], len(str(cell)))
        
        # Build table
        separator = "+" + "+".join(["-" * (w + 2) for w in col_widths]) + "+"
        
        lines.append(separator)
        for i, row in enumerate(all_rows):
            padded_cells = [str(row[j]).ljust(col_widths[j]) if j < len(row) else " " * col_widths[j] for j in range(num_cols)]
            lines.append("| " + " | ".join(padded_cells) + " |")
            if i == 0 and header_row:  # Add separator after header
                lines.append(separator)
        lines.append(separator)
        
        return "\n".join(lines)
    
    def clear_data(self):
        """Clear all indexed data."""
        self.vector_store.clear()
        self.current_document = None
        print("All data cleared")
    
    def get_status(self) -> Dict:
        """Get current system status."""
        stats = self.vector_store.get_stats()
        return {
            'document_loaded': self.current_document,
            'total_chunks': stats['total_documents'],
            'chunks_by_type': stats['by_type']
        }
