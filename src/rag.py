from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import List
import hashlib
from utils.uniquefy import remove_dups

def generate_id(doc) -> str:
    content_hash = hashlib.md5(doc.page_content.encode("utf-8")).hexdigest()
    return content_hash

class RagChromaOllama:
    def __init__(self, vector_store_path: str, embedding_model: str, llm: str = "deepseek-r1"):
        self.vector_store = Chroma(
            embedding_function=OllamaEmbeddings(model=embedding_model),
            persist_directory=vector_store_path,
            collection_name="rag_knowledge_base",
        )
        self.language_model = OllamaLLM(model=llm)
        self.prompt = ChatPromptTemplate.from_template(
        """
        You are a specialized assistant designed to answer questions based ONLY on the provided context.
        Rules:
        1. You must answer the question strictly using the information provided in the 'Context' section below.
        2. Do not use your internal knowledge, previous training data, or internet information.
        3. If the answer is not explicitly stated in the context, you must reply with exactly: "I cannot answer this based on the provided context."
        4. Do not try to make up an answer or hallucinate details.
        With these information: {info}, answer my question: {question}. 
        """
        )
        self.chain = self.prompt | self.language_model | StrOutputParser()
        
    def answer(self, question: str, k: int = 5) -> str:
        results = self.vector_store.similarity_search(question, k=k)
        info = "\n".join([doc.page_content for doc in results])
        response = self.chain.invoke({
            "info": info, 
            "question": question
        })
        return response
    
    def add_documents(self, documents, ids: List[str] = None):
        documents = remove_dups(documents, generate_id)
        for doc in documents[:10]:
            print(f"Document: {doc.page_content[:100]} ~ ID: {generate_id(doc)}")
        if ids is None:
            ids = [generate_id(doc) for doc in documents]
        self.vector_store.add_documents(documents, ids=ids)