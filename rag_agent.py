
import os
from pathlib import Path
from typing import TypedDict

from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, START, END

from pypdf import PdfReader


# MODEL CONFIGURATION

DB_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
COLLECTION = "knowledge_base"

CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "tinyllama")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")


# EMBEDDING MODEL

def get_embeddings():
    return OllamaEmbeddings(model=EMBED_MODEL)


# VECTOR DATABASE

def get_vectorstore():
    return Chroma(
        collection_name=COLLECTION,
        persist_directory=DB_DIR,
        embedding_function=get_embeddings(),
    )


# LOAD PDF AND TXT DOCUMENTS

def load_one_file(file_path: str):
    path = Path(file_path)
    docs = []

    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""

            if text.strip():
                docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": path.name,
                            "page": page_number
                        }
                    )
                )

    elif path.suffix.lower() == ".txt":
        text = path.read_text(
            encoding="utf-8",
            errors="ignore"
        )

        if text.strip():
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": path.name}
                )
            )

    else:
        raise ValueError(
            f"Unsupported file type: {path.suffix}"
        )

    return docs


# DOCUMENT INGESTION

def ingest_files(file_paths):
    documents = []

    for file_path in file_paths:
        documents.extend(load_one_file(file_path))

    if not documents:
        raise ValueError(
            "No readable text found in uploaded documents."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120
    )

    chunks = splitter.split_documents(documents)

    get_vectorstore().add_documents(chunks)

    return len(chunks)


# LANGGRAPH STATE

class AssistantState(TypedDict):
    question: str
    route: str
    context: str
    sources: list
    answer: str


# BUILD RAG WORKFLOW

def build_graph():

    llm = ChatOllama(
        model=CHAT_MODEL,
        temperature=0
    )

    vectorstore = get_vectorstore()

    # ANSWER PROMPT

    answer_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a document research assistant. "
            "Answer the user's question using ONLY the "
            "provided document context. "
            "Do not use outside knowledge. "
            "If the context does not contain the answer, "
            "clearly say that the uploaded documents do not "
            "contain enough information. "
            "Do not invent facts."
        ),
        (
            "human",
            "Question: {question}\n\n"
            "Retrieved document context:\n{context}"
        )
    ])

    answer_chain = answer_prompt | llm | StrOutputParser()

    # NODE 1: DECIDE

    def decide(state: AssistantState):
        # Always retrieve from uploaded documents
        return {"route": "RETRIEVE"}

    # NODE 2: RETRIEVE DOCUMENTS

    def retrieve(state: AssistantState):

        results = vectorstore.similarity_search_with_relevance_scores(
            state["question"],
            k=4
        )

        # Keep only relevant documents
        relevant_docs = [
            doc
            for doc, score in results
            if score >= 0.35
        ]

        context_parts = []
        sources = []

        for doc in relevant_docs:

            context_parts.append(doc.page_content)

            source = doc.metadata.get(
                "source",
                "Unknown file"
            )

            page = doc.metadata.get("page")

            label = (
                f"{source}, page {page}"
                if page
                else source
            )

            if label not in sources:
                sources.append(label)

        return {
            "context": "\n\n".join(context_parts),
            "sources": sources
        }

    # NODE 3: GENERATE ANSWER

    def generate(state: AssistantState):

        context = state.get("context", "").strip()

        # No relevant document found
        if not context:
            return {
                "answer": (
                    "The uploaded documents do not contain "
                    "enough information to answer this question."
                )
            }

        answer = answer_chain.invoke({
            "question": state["question"],
            "context": context
        })

        return {"answer": answer}

    # LANGGRAPH WORKFLOW

    workflow = StateGraph(AssistantState)

    workflow.add_node("decide", decide)

    workflow.add_node(
        "retrieve_documents",
        retrieve
    )

    workflow.add_node(
        "generate_answer",
        generate
    )

    workflow.add_edge(START, "decide")

    workflow.add_edge(
        "decide",
        "retrieve_documents"
    )

    workflow.add_edge(
        "retrieve_documents",
        "generate_answer"
    )

    workflow.add_edge(
        "generate_answer",
        END
    )

    return workflow.compile()
