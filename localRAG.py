from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain_chroma import Chroma
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

def process_local_pdf_and_query(pdf_path: str, user_query: str):
    """
    Processes a local PDF and runs a RAG query entirely on your machine
    using local HuggingFace embeddings and an Ollama LLM.
    """
    
    # 1. LOAD THE PDF
    print("Extracting text from PDF...")
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    # 2. CHUNK THE TEXT 
    print("Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)

    # 3. EMBED AND STORE LOCALLY
    # Uses a highly efficient, free embedding model running locally on your CPU/GPU
    print("Generating local embeddings (using HuggingFace BGE-small)...")
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    
    print("Indexing chunks into an in-memory database...")
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 4. INITIALIZE LOCAL LLM VIA OLLAMA
    # Ensure 'ollama run llama3.2:1b' is already executed in your system terminal
    print("Connecting to local Ollama instance...")
    llm = Ollama(model="llama3.2:1b", temperature=0)

    # 5. CONSTRUCT THE PROMPT
    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, say that you don't know. "
        "Keep the answer concise and strictly based on the context.\n\n"
        "Context:\n{context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # 6. ASSEMBLE AND EXECUTE THE RAG PIPELINE
    print("Assembling local pipeline...")
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    print(f"\nRunning query local to your machine: '{user_query}'")
    response = rag_chain.invoke({"input": user_query})
    
    return response["answer"]

# ---- MAIN EXECUTION LOOP ----
if __name__ == "__main__":
    # Put your local PDF file in the same folder or paste the exact path here
    sample_pdf = "sample_document.pdf" 
    query = "What is the main topic or objective outlined in this PDF?"
    
    try:
        answer = process_local_pdf_and_query(sample_pdf, query)
        print("\n=== LOCAL AI GENERATED OUTPUT ===")
        print(answer)
        print("=================================")
        
    except Exception as e:
        print(f"\nAn error occurred: {e}")
        print("\nTroubleshooting tips:")
        print("1. Make sure you downloaded Ollama and ran 'ollama run llama3.2:1b'")
        print("2. Ensure the file 'sample_document.pdf' exists in this directory.")
