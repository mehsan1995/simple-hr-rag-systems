from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings

from langchain_core.prompts import ChatPromptTemplate

import os

# =====================================================
# FASTAPI INIT
# =====================================================

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =====================================================
# LOAD DOCUMENTS
# =====================================================

print("Loading HR documents...")

all_docs = []

DATA_FOLDER = "data"

for file in os.listdir(DATA_FOLDER):

    if file.endswith(".pdf"):

        print(f"Reading: {file}")

        loader = PyPDFLoader(f"{DATA_FOLDER}/{file}")

        documents = loader.load()

        all_docs.extend(documents)

print(f"Total documents loaded: {len(all_docs)}")

# =====================================================
# SPLIT DOCUMENTS
# =====================================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

docs = splitter.split_documents(all_docs)

print(f"Total chunks created: {len(docs)}")

# =====================================================
# OLLAMA EMBEDDINGS (FULLY LOCAL)
# =====================================================

embeddings = OllamaEmbeddings(
    model="llama3"
)

print("Embeddings ready")

# =====================================================
# CREATE FAISS VECTOR DB
# =====================================================

vectorstore = FAISS.from_documents(
    docs,
    embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

print("FAISS index ready!")

# =====================================================
# LOAD OLLAMA MODEL
# =====================================================

llm = ChatOllama(
    model="llama3",
    temperature=0
)

print("LLM ready!")

# =====================================================
# PROMPT TEMPLATE
# =====================================================

prompt = ChatPromptTemplate.from_template("""
You are a professional HR assistant.

Answer ONLY from the provided HR policy context.

If the answer does not exist in the context, say:
"I could not find this information in the HR documents."

HR POLICY:
{context}

QUESTION:
{question}

ANSWER:
""")

# =====================================================
# REQUEST MODEL
# =====================================================

class ChatRequest(BaseModel):
    message: str

# =====================================================
# CHAT ENDPOINT
# =====================================================

@app.post("/chat")
def chat(req: ChatRequest):

    try:

        question = req.message

        # ---------------------------------------------
        # SEARCH RELEVANT DOCUMENTS
        # ---------------------------------------------

        relevant_docs = retriever.invoke(question)

        # ---------------------------------------------
        # BUILD CONTEXT
        # ---------------------------------------------

        context = "\n\n".join(
            [doc.page_content for doc in relevant_docs]
        )

        # ---------------------------------------------
        # CREATE FINAL PROMPT
        # ---------------------------------------------

        final_prompt = prompt.format(
            context=context,
            question=question
        )

        # ---------------------------------------------
        # ASK OLLAMA
        # ---------------------------------------------

        response = llm.invoke(final_prompt)

        # ---------------------------------------------
        # RETURN RESPONSE
        # ---------------------------------------------

        return {
            "success": True,
            "question": question,
            "reply": response.content,
            "sources": [
                {
                    "page": doc.metadata.get("page", 0)
                }
                for doc in relevant_docs
            ]
        }

    except Exception as ex:

        return {
            "success": False,
            "error": str(ex)
        }