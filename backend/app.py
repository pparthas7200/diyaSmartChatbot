from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
#from langchain_chroma import Chroma
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain.chains import RetrievalQA
from bs4 import BeautifulSoup
import requests, re
from langchain.vectorstores import Chroma
#from chromadb.config import Settings

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

class Query(BaseModel):
    question: str

# === Initialize components
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
#vectordb = Chroma(persist_directory="diya_db", embedding_function=embedding_model)


CHROMA_DIR = "diya_db"

vectordb = Chroma(
    persist_directory=CHROMA_DIR,
    embedding_function=embedding_model
)

llm = Ollama(model="mistral")

# === LangChain manual RAG pipeline
prompt = PromptTemplate.from_template("""
Answer the question using the context below. If the answer isn't in the context, say you don't know.

Context:
{context}

Question:
{question}
""")

retriever = vectordb.as_retriever()
#qa_chain = (
#    {"context": retriever, "question": lambda x: x["question"]}
#    | prompt
#    | llm
#)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectordb.as_retriever(),
    return_source_documents=False
)

@app.post("/chat")
async def chat(query: Query):
    #result = qa_chain.invoke({"question": query.question})
    #result = qa_chain.invoke(query.question)
    result = qa_chain.run(query.question)

    return {"answer": result}

@app.get("/ingest/diya")
async def ingest_diya():
    files = ["data/2025-AI-Insights-FLYER.pdf","data/2025-AI-Research-FLYER.pdf", "data/2025-Python-for-AI-FLYER.pdf"]
    all_docs = []
    for file in files:
        loader = PyPDFLoader(file)
        all_docs.extend(loader.load())
    chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100).split_documents(all_docs)
    vectordb.add_documents(chunks)
    vectordb.persist()
    return {"status": "DIYA data ingested"}

@app.get("/ingest/competitors")
async def ingest_competitors():
    competitor_sites = {
        "Udemy AI": "https://www.udemy.com/course/artificial-intelligence-az/",
        "edX Data Science": "https://www.edx.org/learn/data-science"
    }
    content = ""
    for name, url in competitor_sites.items():
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"})
            soup = BeautifulSoup(r.text, 'html.parser')
            blocks = soup.find_all(['p', 'h1', 'h2', 'h3', 'li'])
            content += f"\n### {name} ({url})\n"
            for b in blocks:
                t = re.sub(r'\s+', ' ', b.get_text()).strip()
                if 30 < len(t) < 500:
                    content += t + "\n"
        except:
            continue
    with open("competitor_data.md", "w", encoding="utf-8") as f:
        f.write(content)
    docs = TextLoader("competitor_data.md").load()
    chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100).split_documents(docs)
    vectordb.add_documents(chunks)
    vectordb.persist()
    return {"status": "Competitor data ingested"}
