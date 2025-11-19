from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter, TextSplitter
from transformers import AutoTokenizer
from typing import List
from langchain_experimental.text_splitter import SemanticChunker

class OllamaMxbaiHybridChunker(TextSplitter):
    def __init__(self, model_name="mxbai-embed-large", max_tokens=512):
        super().__init__()
        self.model_name = model_name
        self.max_tokens = max_tokens
        
        # 1. Use OLLAMA for the embeddings (Semantic Pass)
        # Ensure you have run `ollama pull mxbai-embed-large` first
        self.embeddings = OllamaEmbeddings(model=model_name)
        
        # 2. Use HF TOKENIZER for the math (Size Pass)
        # This downloads just the tiny tokenizer file (fast & lightweight)
        # mxbai-embed-large is available on HF as "mixedbread-ai/mxbai-embed-large-v1"
        hf_model_id = "mixedbread-ai/mxbai-embed-large-v1"
        self.tokenizer = AutoTokenizer.from_pretrained(hf_model_id)

    def get_token_length(self, text):
        # This runs locally and instantly
        return len(self.tokenizer.encode(text))

    def split_text(self, text: str) -> List[str]:
        # --- PASS 1: SEMANTIC CHUNKING (Powered by Ollama) ---
        semantic_splitter = SemanticChunker(
            self.embeddings, 
            breakpoint_threshold_type="percentile"
        )
        semantic_docs = semantic_splitter.create_documents([text])
        
        final_chunks = []

        # --- PASS 2: TOKEN ENFORCEMENT (Powered by HF Tokenizer) ---
        token_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.max_tokens - 30, # Buffer for special tokens
            chunk_overlap=50,
            length_function=self.get_token_length,
            separators=["\n\n", "\n", " ", ""]
        )

        for doc in semantic_docs:
            if self.get_token_length(doc.page_content) > self.max_tokens:
                sub_chunks = token_splitter.split_text(doc.page_content)
                final_chunks.extend(sub_chunks)
            else:
                final_chunks.append(doc.page_content)
                
        return final_chunks