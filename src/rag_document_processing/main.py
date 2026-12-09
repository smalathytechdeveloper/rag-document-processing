
from pathlib import Path
from contextlib import asynccontextmanager
from uuid import uuid4

import pymupdf4llm

from fastapi import FastAPI, UploadFile, File, HTTPException, Request


from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from rag_document_processing.config import settings
from rag_document_processing.schema.questions import QuestionRequest


UPLOAD_DIR = Path("uploads")
MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB

@asynccontextmanager
async def lifespan(app: FastAPI):

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    app.state.vector_store = InMemoryVectorStore(embeddings)

    app.state.llm = ChatGroq(
        model="openai/gpt-oss-20b",
        api_key=settings.groq_api_key,
        temperature=0.1,
        max_tokens=4096,
        reasoning_effort="low",
    )

    
    app.state.uploaded_documents = {}

    
    app.state.chat_histories = {}

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    yield


app = FastAPI(lifespan=lifespan)


async def process_document(
    pdf_path: Path,
    document_id: str,
    original_filename: str,
) -> list[Document]:

    markdown_text = pymupdf4llm.to_markdown(str(pdf_path))

    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]

    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
    )

    header_chunks = markdown_splitter.split_text(markdown_text)

    size_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    chunks = size_splitter.split_documents(header_chunks)

    for index, chunk in enumerate(chunks):

        chunk.metadata["document_id"] = document_id
        chunk.metadata["source"] = original_filename
        chunk.metadata["chunk_index"] = index

    return chunks



@app.post("/documents/upload")
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
):

    content = await file.read()

    document_id = str(uuid4())

    pdf_path = UPLOAD_DIR / f"{document_id}.pdf"

    try:
        pdf_path.write_bytes(content)

        # Extract and split the uploaded document
        chunks = await process_document(
            
            pdf_path,
            document_id,
            file.filename,
        )


        vector_store = request.app.state.vector_store
        vector_store.add_documents(chunks)

        # Register the uploaded document
        request.app.state.uploaded_documents[document_id] = {
            "filename": file.filename,
            "path": str(pdf_path),
            "chunks_count": len(chunks),
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing the document: {str(e)}",
        )
    
    finally:
        await file.close()

    return {
        "document_id": document_id,
        "filename": file.filename,
        "status": "processed",
        "chunks_created": len(chunks),
    }


@app.post("/documents/{document_id}/ask")
async def ask_question(
    document_id: str,
    input_question: QuestionRequest,
    request: Request,
):

    # Get shared resources
    vector_store = request.app.state.vector_store
    llm = request.app.state.llm

    uploaded_documents = request.app.state.uploaded_documents
    chat_histories = request.app.state.chat_histories

    # Verify that the document exists
    document = uploaded_documents.get(document_id)

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found",
        )

    question = input_question.question

    # Each document has its own conversation history
    history = chat_histories.setdefault(document_id, [])

    # Convert follow-up question into a standalone question
    context_updated = await contextualize_question(
        llm,
        question,
        history,
    )

    # Retrieve chunks belonging only to this document
    results = vector_store.similarity_search(
        context_updated,
        k=3,
        filter=lambda doc: doc.metadata.get("document_id") == document_id,
    )

    context = "\n\n".join(
        result.page_content for result in results
    )

    system_message = SystemMessage(
        content=f"""
        You are an assistant answering questions about an uploaded document.

        Answer using only the provided context.

        If the answer is not available in the context,
        clearly say that the document does not provide this information.

        Context:
        {context}
        """
    )

    human_message = HumanMessage(
        content=context_updated
    )

    response = await llm.ainvoke([
        system_message,
        human_message,
    ])

    # Store the original user question and assistant answer
    history.extend([
        {"role": "user", "content": question},
        {"role": "assistant", "content": response.content},
    ])

    return {
        "document_id": document_id,
        "filename": document["filename"],
        "answer": response.content,
        "sources": [
            {
                "content": result.page_content,
                "metadata": result.metadata,
            }
            for result in results
        ],
    }


async def contextualize_question(
    llm,
    question: str,
    history: list,
) -> str:

    # No history means this is the first question
    if not history:
        return question

    history_text = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in history
    )

    system_message = SystemMessage(
        content="""
        You are a question contextualization assistant.

        Rewrite the user's latest question into a standalone
        question using the conversation history.

        Rules:
        1. Resolve references such as "it", "that", "which one", etc.
        2. Preserve the original intent.
        3. Do not answer the question.
        4. Return only the contextualized question.
        """
    )

    human_message = HumanMessage(
        content=f"""
        Conversation history:
        {history_text}

        Latest question:
        {question}
        """
    )

    response = await llm.ainvoke([
        system_message,
        human_message,
    ])

    return response.content.strip()
