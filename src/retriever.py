from langchain_docling import DoclingLoader
from chunker import OllamaMxbaiHybridChunker
from rag import RagChromaOllama


# load documents and chunk
loader = DoclingLoader(
    file_path="static_datas/maintenance_report.xlsx",
    export_type="markdown",
)
chunker = OllamaMxbaiHybridChunker(max_tokens=512)

docs = loader.load()
chunks = chunker.split_documents(docs)


# write chunks into a file for inspection
# with open("output_whole.txt", "w", encoding="utf-8") as f:
#     for doc in docs:
#         f.write(doc.page_content)
#         f.write("\n\n")
        
# with open("output_chunk.txt", "w", encoding="utf-8") as f:
#     i = 1
#     for doc in docs:
#         f.write("="*60 + "\n")
#         f.write(f"CHUNK {i}\n")
#         f.write("="*60 + "\n")
#         i += 1
#         f.write(doc.page_content)
#         f.write("\n\n")


# setup rag
vector_store_location = "src/vector_store_rag"
embedding_model = "mxbai-embed-large"
llm_model = "deepseek-r1"
rag_model = RagChromaOllama(
    vector_store_path=vector_store_location,
    embedding_model=embedding_model,
    llm=llm_model,
)

rag_model.add_documents(chunks)
    
    
# chat loop
while True:
    user_input = input("Enter prompt: ")
    if (user_input == "q"):
        break
    
    answer = rag_model.answer(user_input, k=100)
    print("="*60)
    print("Answer: ")
    print(answer)
    