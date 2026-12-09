from pathlib import Path
from contextlib import asynccontextmanager
from langchain_core.messages import SystemMessage,HumanMessage
from langchain_huggingface import HuggingFaceEmbeddings
import pymupdf4llm
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from rag_document_processing.config import settings
from fastapi import FastAPI
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_groq import ChatGroq

from rag_document_processing.schema.questions import QuestionRequest

from rag_document_processing.schema.questions import QuestionRequest

@asynccontextmanager
async def lifespan(app: FastAPI):
    await initialize_rag()
    
    yield
    
app = FastAPI(lifespan=lifespan)

langchain_llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=settings.groq_api_key,
    temperature=0.1,
    max_tokens=4096,
    reasoning_effort="low"
)
vector_store = InMemoryVectorStore(HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
))
chat_histories = {}
async def initialize_rag():

    pdf_path = Path("Malathy Suresh_Net Full Stack_developer.pdf").resolve()

    markdown_text = pymupdf4llm.to_markdown(str(pdf_path))

    """ splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)


    chunks = splitter.split_documents(documents)
    print(f"Total chunks created: {len(chunks)}")

    for doc in documents:
        page_chunks = [c for c in chunks if c.metadata["page"] == doc.metadata["page"]]
        print(f"Page {doc.metadata['page']}: {len(page_chunks)} chunks") """



    # Step 3: Split using heading hierarchy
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
    for chunk in header_chunks:
        chunk.metadata["source"] = str(pdf_path)
        
    chunks = size_splitter.split_documents(header_chunks)

    print(f"Sections created: {len(header_chunks)}")
    """ texts = [chunk.page_content for chunk in chunks]

    vectors = embeddings.embed_documents(texts) """

    """ records = []

    for chunk, vector in zip(chunks, vectors):
        records.append({
            "content": chunk.page_content,
            "metadata": chunk.metadata,
            "embedding": vector
        })

    with open("embeddings.json", "w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False) """
        
    
    vector_store.add_documents(chunks)
    
@app.post("/ask_question")
async def ask_question(input_question: QuestionRequest):
    
    session_id = input_question.session_id
    question = input_question.question

   
    history = chat_histories.setdefault(session_id, [])         #setdefault is used to retrieve the value for the given key (session_id) from the chat_histories dictionary. If the key does not exist, it initializes it with an empty list and returns that list. This ensures that each session has its own separate history of messages.
                                                                #if session_id not in chat_histories:
                                                                 #       chat_histories[session_id] = []
    context_updated = await contextualize_question(
        question,
        history
    )


    results = vector_store.similarity_search(
        context_updated,
        k=3
    )

    context = "\n\n".join(
        result.page_content for result in results
    )

    system_message = SystemMessage(
        content=f"""
    You are an assistant answering questions about a candidate's resume.

    Answer the user's question using only the provided context.

    If the answer is not available in the context,
    clearly say that the resume does not provide this information.

    Context:
    {context}
    """
    )

    human_message = HumanMessage(
        content=context_updated
    )

    response = await langchain_llm.ainvoke([
        system_message,
        human_message
    ])
    
    history.extend([                                                    #extend instead of append to add multiple messages to the history list
        {"role": "user", "content": question},
        {"role": "assistant", "content": response.content}
    ])

    return {
    "answer": response.content,
    "sources": [
        {
            "content": result.page_content,
            "metadata": result.metadata
        }
        for result in results
    ]
}
    
async def contextualize_question(question: str, history: list) -> str:

    history_text = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in history
    )

    system_message = SystemMessage(
        content="""
        You are a question contextualization assistant.

        Your task is to rewrite the user's latest question
        into a single question using the conversation history.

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

    response = await langchain_llm.ainvoke([
        system_message,
        human_message
    ])

    return response.content.strip()