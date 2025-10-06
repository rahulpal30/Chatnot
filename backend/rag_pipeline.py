import os
from dotenv import load_dotenv
from langchain.document_loaders import PyPDFLoader, UnstructuredFileLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

def load_and_chunk_docs(folder_path):
    """Load PDFs/DOCX/TXT and split into chunks."""
    docs = []
    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)
        if file.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
        else:
            loader = UnstructuredFileLoader(file_path)
        docs.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    return splitter.split_documents(docs)

def build_vector_db(docs, persist_dir):
    """Create or load Chroma vector DB."""
    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
    vectordb = Chroma.from_documents(docs, embeddings, persist_directory=persist_dir)
    vectordb.persist()
    return vectordb

def get_rag_chain(vectordb):
    """Create Retrieval-Augmented QA chain."""
    llm = ChatOpenAI(model="gpt-4-turbo", temperature=0.2, openai_api_key=OPENAI_API_KEY)
    retriever = vectordb.as_retriever(search_kwargs={"k": 3})
    return RetrievalQA.from_chain_type(llm=llm, retriever=retriever, return_source_documents=True)

def initialize_rag():
    """Load both knowledge bases and prepare chains."""
    nec_docs = load_and_chunk_docs("data/nec_docs/")
    watt_docs = load_and_chunk_docs("data/wattmonk_docs/")

    nec_db = build_vector_db(nec_docs, "data/vectordb/nec_db")
    watt_db = build_vector_db(watt_docs, "data/vectordb/watt_db")

    nec_chain = get_rag_chain(nec_db)
    watt_chain = get_rag_chain(watt_db)

    return nec_chain, watt_chain
