import os
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from rag.loader import DocumentLoader
from rag.splitter import DocumentSplitter
from rag.vectorstore import VectorStoreManager
from rag.retriever import DocumentRetriever
from rag.prompt import get_qa_prompt, get_summarize_prompt, get_suggest_questions_prompt

# Load environment variables
load_dotenv()

# Page Configuration
st.set_page_config(
    page_title="DocuMind RAG - Document QA Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Design Aesthetics
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Font styling */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main Container headers */
    .title-container {
        padding: 1.5rem 0;
        text-align: center;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        margin-bottom: 2rem;
    }
    
    .app-title {
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.5rem;
        margin: 0;
    }
    
    .app-subtitle {
        color: #9ca3af;
        font-size: 1rem;
        font-weight: 400;
        margin-top: 0.5rem;
    }

    /* Sidebar Styling */
    .sidebar-header {
        font-weight: 700;
        font-size: 1.2rem;
        color: #f3f4f6;
        margin-bottom: 1rem;
    }
    
    .sidebar-info-label {
        font-weight: 600;
        font-size: 0.85rem;
        color: #9ca3af;
        margin-top: 0.5rem;
    }
    
    .sidebar-info-val {
        font-weight: 400;
        font-size: 0.9rem;
        color: #e5e7eb;
        margin-bottom: 0.5rem;
    }

    /* Custom Message Bubbles */
    .chat-bubble-container {
        display: flex;
        flex-direction: column;
        margin-bottom: 1.2rem;
        animation: fadeIn 0.3s ease-out;
    }
    
    .chat-bubble-user {
        align-self: flex-end;
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
        color: #ffffff;
        padding: 12px 18px;
        border-radius: 18px 18px 2px 18px;
        max-width: 75%;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.2);
    }
    
    .chat-bubble-assistant {
        align-self: flex-start;
        background: rgba(255, 255, 255, 0.05);
        color: #f3f4f6;
        padding: 12px 18px;
        border-radius: 18px 18px 18px 2px;
        max-width: 75%;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
    }
    
    .source-badge {
        display: inline-block;
        background: rgba(245, 158, 11, 0.15);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.3);
        padding: 3px 8px;
        border-radius: 8px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-top: 8px;
    }

    /* Typing Indicator */
    .typing-indicator {
        display: flex;
        align-items: center;
        margin-top: 0.5rem;
        margin-bottom: 1.2rem;
        background: rgba(255, 255, 255, 0.05);
        padding: 12px 18px;
        border-radius: 18px 18px 18px 2px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        width: fit-content;
        animation: fadeIn 0.3s ease-out;
    }
    
    .typing-dot {
        width: 8px;
        height: 8px;
        background-color: #a1a1aa;
        border-radius: 50%;
        margin: 0 3px;
        animation: typing 1.4s infinite both;
    }
    
    .typing-dot:nth-child(2) { animation-delay: 0.2s; }
    .typing-dot:nth-child(3) { animation-delay: 0.4s; }

    @keyframes typing {
        0%, 80%, 100% { transform: scale(0.6); opacity: 0.4; }
        40% { transform: scale(1); opacity: 1; }
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "processed_filename" not in st.session_state:
    st.session_state.processed_filename = None
if "doc_metadata" not in st.session_state:
    st.session_state.doc_metadata = {}
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "summary" not in st.session_state:
    st.session_state.summary = None
if "suggested_questions" not in st.session_state:
    st.session_state.suggested_questions = []
if "first_chunks" not in st.session_state:
    st.session_state.first_chunks = []
if "temp_file_path" not in st.session_state:
    st.session_state.temp_file_path = None
if "show_typing" not in st.session_state:
    st.session_state.show_typing = False

# Ensure uploads directory exists
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Helper: Clear session state
def clear_chat():
    st.session_state.chat_history = []
    st.session_state.show_typing = False

def full_reset():
    clear_chat()
    st.session_state.processed_filename = None
    st.session_state.doc_metadata = {}
    st.session_state.vector_store = None
    st.session_state.summary = None
    st.session_state.suggested_questions = []
    st.session_state.first_chunks = []
    if st.session_state.temp_file_path and os.path.exists(st.session_state.temp_file_path):
        try:
            os.remove(st.session_state.temp_file_path)
        except Exception:
            pass
    st.session_state.temp_file_path = None

# Sidebar Content
st.sidebar.markdown('<div class="sidebar-header">🤖 App Settings</div>', unsafe_allow_html=True)

# Groq API Key Setup
api_key_env = os.getenv("GROQ_API_KEY")
if api_key_env:
    groq_api_key = api_key_env
    st.sidebar.success("Groq API Key detected in system environment.")
else:
    groq_api_key = st.sidebar.text_input(
        "Enter Groq API Key:",
        type="password",
        placeholder="gsk_...",
        help="Provide your Groq API key to activate the LLM features."
    )

st.sidebar.markdown("---")
st.sidebar.markdown('<div class="sidebar-header">📁 Upload Document</div>', unsafe_allow_html=True)

uploaded_file = st.sidebar.file_uploader(
    "Choose a file:",
    type=["pdf", "pptx", "ppt"],
    help="Support PDF, PPT, and PPTX documents."
)

# Document Processing logic
if uploaded_file is not None:
    # Check if this is a new file
    if uploaded_file.name != st.session_state.processed_filename:
        # Full reset for new file
        full_reset()
        
        # Validate extension
        filename = uploaded_file.name
        ext = os.path.splitext(filename)[1].lower()
        if ext not in [".pdf", ".pptx", ".ppt"]:
            st.sidebar.error("Only PDF and PPT/PPTX files are supported.")
        else:
            # Save file
            temp_path = os.path.join(UPLOAD_DIR, filename)
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            st.session_state.temp_file_path = temp_path
            
            # Extract and process document
            try:
                with st.spinner("Extracting text from document..."):
                    docs = DocumentLoader.load_document(temp_path)
                    
                # Check if text was successfully extracted to prevent FAISS crashes
                if not docs or all(not (doc.page_content or "").strip() for doc in docs):
                    st.sidebar.error("No readable text could be extracted from this document. Please upload a different file.")
                    full_reset()
                    st.stop()
                    
                with st.spinner("Splitting text into chunks..."):
                    splitter = DocumentSplitter(chunk_size=800, chunk_overlap=150)
                    chunks = splitter.split_documents(docs)
                    
                if not chunks:
                    st.sidebar.error("No text chunks could be generated from this document.")
                    full_reset()
                    st.stop()
                    
                with st.spinner("Building FAISS vector index..."):
                    vs_manager = VectorStoreManager()
                    vector_store = vs_manager.create_vector_store(chunks)
                    
                # Store in session state
                st.session_state.vector_store = vector_store
                st.session_state.processed_filename = filename
                st.session_state.first_chunks = [c.page_content for c in chunks[:6]]
                
                # Calculate Metadata
                total_chars = sum(len(doc.page_content) for doc in docs)
                file_type = "PDF Document" if ext == ".pdf" else "PowerPoint Presentation"
                unit_label = "Pages" if ext == ".pdf" else "Slides"
                total_units = len(docs)
                
                st.session_state.doc_metadata = {
                    "filename": filename,
                    "file_type": file_type,
                    "unit_label": unit_label,
                    "total_units": total_units,
                    "total_chunks": len(chunks),
                    "total_chars": total_chars
                }
                
                # Proactively generate suggested questions if API key is valid
                if groq_api_key:
                    try:
                        llm = ChatGroq(
                            groq_api_key=groq_api_key,
                            model_name="llama-3.1-8b-instant",
                            temperature=0.0
                        )
                        # Fetch context for question generation (first 5 chunks)
                        sample_context = "\n\n".join(st.session_state.first_chunks[:5])
                        suggest_prompt_template = get_suggest_questions_prompt()
                        prompt = suggest_prompt_template.format(context=sample_context)
                        
                        response = llm.invoke(prompt)
                        lines = response.content.strip().split("\n")
                        questions = []
                        for line in lines:
                            # Strip numbering (e.g. "1. Question?" -> "Question?")
                            cleaned = line.strip()
                            if cleaned and (cleaned[0].isdigit() or cleaned.startswith("-")):
                                parts = cleaned.split(".", 1)
                                if len(parts) > 1:
                                    cleaned = parts[1].strip()
                                else:
                                    cleaned = cleaned.lstrip("- ").strip()
                            if cleaned:
                                questions.append(cleaned)
                        st.session_state.suggested_questions = questions[:5]
                    except Exception as ex:
                        # Fail silently on suggestions, can regenerate later
                        st.session_state.suggested_questions = []
                
                st.sidebar.success("Document indexed successfully!")
            except Exception as e:
                st.sidebar.error(f"Failed to process document: {str(e)}")
                full_reset()
else:
    # If file was removed from uploader, reset everything
    if st.session_state.processed_filename is not None:
        full_reset()

# Show file metadata in Sidebar
if st.session_state.processed_filename and st.session_state.doc_metadata:
    meta = st.session_state.doc_metadata
    
    # Dynamically generate suggested questions if the API key is now available but questions haven't been generated yet
    if groq_api_key and not st.session_state.suggested_questions and st.session_state.first_chunks:
        try:
            llm = ChatGroq(
                groq_api_key=groq_api_key,
                model_name="llama-3.1-8b-instant",
                temperature=0.0
            )
            sample_context = "\n\n".join(st.session_state.first_chunks[:5])
            suggest_prompt_template = get_suggest_questions_prompt()
            prompt = suggest_prompt_template.format(context=sample_context)
            response = llm.invoke(prompt)
            lines = response.content.strip().split("\n")
            questions = []
            for line in lines:
                cleaned = line.strip()
                if cleaned and (cleaned[0].isdigit() or cleaned.startswith("-")):
                    parts = cleaned.split(".", 1)
                    if len(parts) > 1:
                        cleaned = parts[1].strip()
                    else:
                        cleaned = cleaned.lstrip("- ").strip()
                if cleaned:
                    questions.append(cleaned)
            st.session_state.suggested_questions = questions[:5]
        except Exception:
            pass

    st.sidebar.markdown("---")
    st.sidebar.markdown('<div class="sidebar-header">📊 Document Stats</div>', unsafe_allow_html=True)
    st.sidebar.markdown(f'<div class="sidebar-info-label">Filename</div><div class="sidebar-info-val">{meta["filename"]}</div>', unsafe_allow_html=True)
    st.sidebar.markdown(f'<div class="sidebar-info-label">Type</div><div class="sidebar-info-val">{meta["file_type"]}</div>', unsafe_allow_html=True)
    st.sidebar.markdown(f'<div class="sidebar-info-label">Count</div><div class="sidebar-info-val">{meta["total_units"]} {meta["unit_label"]}</div>', unsafe_allow_html=True)
    st.sidebar.markdown(f'<div class="sidebar-info-label">Indexed Chunks</div><div class="sidebar-info-val">{meta["total_chunks"]}</div>', unsafe_allow_html=True)
    
    # Document Summary Button
    st.sidebar.markdown("---")
    if st.sidebar.button("📝 Generate Summary", use_container_width=True):
        if not groq_api_key:
            st.sidebar.error("Please provide a Groq API Key first.")
        else:
            try:
                with st.spinner("Generating document summary..."):
                    llm = ChatGroq(
                        groq_api_key=groq_api_key,
                        model_name="llama-3.1-8b-instant",
                        temperature=0.0
                    )
                    # Use stored representative chunks for summary
                    sample_context = "\n\n".join(st.session_state.first_chunks)
                    
                    summarize_prompt_template = get_summarize_prompt()
                    prompt = summarize_prompt_template.format(context=sample_context)
                    
                    response = llm.invoke(prompt)
                    st.session_state.summary = response.content.strip()
            except Exception as e:
                st.sidebar.error("Something went wrong. Please try again.")

    # Show summary if generated
    if st.session_state.summary:
        st.sidebar.info(st.session_state.summary)

# Clear Chat Button
st.sidebar.markdown("---")
if st.sidebar.button("🧹 Clear Chat History", use_container_width=True):
    clear_chat()
    st.rerun()


# Main UI Header
st.markdown("""
<div class="title-container">
    <h1 class="app-title">🤖 DocuMind RAG</h1>
    <p class="app-subtitle">Premium Document Question-Answering Assistant</p>
</div>
""", unsafe_allow_html=True)

# Main Area Layout
# Render Chat History
chat_history_container = st.container()

with chat_history_container:
    for msg in st.session_state.chat_history:
        content_html = msg["content"].replace('\n', '<br>')
        if msg["role"] == "user":
            st.markdown(
                f'<div class="chat-bubble-container">'
                f'<div style="font-size:0.75rem; color:#9ca3af; margin-bottom:4px; text-align:right; margin-right:8px;">You</div>'
                f'<div class="chat-bubble-user">{content_html}</div>'
                f'</div>',
                unsafe_allow_html=True
            )
        else:
            source_html = f'<div class="source-badge">Source: {msg["sources"]}</div>' if msg.get("sources") else ""
            st.markdown(
                f'<div class="chat-bubble-container">'
                f'<div style="font-size:0.75rem; color:#9ca3af; margin-bottom:4px; margin-left:8px;">DocuMind Assistant</div>'
                f'<div class="chat-bubble-assistant">'
                f'<div>{content_html}</div>'
                f'{source_html}'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True
            )

# Render typing indicator if active
if st.session_state.show_typing:
    st.markdown("""
    <div class="typing-indicator">
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
    </div>
    """, unsafe_allow_html=True)

# Display Suggested Questions if available and chat is empty or short
if st.session_state.processed_filename and st.session_state.suggested_questions and len(st.session_state.chat_history) == 0:
    st.markdown("### 💡 Suggested Questions")
    
    # We display them as stream lit buttons arranged in a clean format
    for idx, question in enumerate(st.session_state.suggested_questions):
        if st.button(question, key=f"suggest_{idx}", use_container_width=True):
            # When clicked, execute QA pipeline directly with this question
            st.session_state.chat_history.append({"role": "user", "content": question})
            st.session_state.show_typing = True
            st.rerun()

# Chat Input at bottom
user_query = st.chat_input("Ask a question about the uploaded document...")

# Handle Input Trigger
if user_query:
    # Verify file is uploaded
    if not st.session_state.processed_filename:
        st.warning("Please upload a document first.")
    elif not groq_api_key:
        st.error("Please provide a Groq API Key in the sidebar first.")
    else:
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        st.session_state.show_typing = True
        st.rerun()

# Execution of RAG Pipeline (when show_typing is True and user just added message)
if st.session_state.show_typing and st.session_state.chat_history:
    last_msg = st.session_state.chat_history[-1]
    if last_msg["role"] == "user":
        query = last_msg["content"]
        
        # Default response values
        answer = "Sorry, this information is not available in the uploaded document."
        sources_str = ""
        
        try:
            # Run retrieval
            vs = st.session_state.vector_store
            # Setup retriever with a distance threshold (L2 <= 1.8)
            retriever = DocumentRetriever(vs, k=5, distance_threshold=1.8)
            relevant_chunks = retriever.retrieve(query)
            
            if relevant_chunks:
                # Format context
                context = "\n\n".join([chunk.page_content for chunk in relevant_chunks])
                
                # Set up ChatGroq
                llm = ChatGroq(
                    groq_api_key=groq_api_key,
                    model_name="llama-3.1-8b-instant",
                    temperature=0.0
                )
                
                # Format prompts
                qa_prompt_template = get_qa_prompt()
                prompt = qa_prompt_template.format(context=context, question=query)
                
                # Get Answer from LLM
                response = llm.invoke(prompt)
                raw_answer = response.content.strip()
                
                # Check if the LLM output indicates the answer is not found
                # To prevent external hallucination and enforce strictness
                fallback_msg = "Sorry, this information is not available in the uploaded document."
                if fallback_msg.lower() in raw_answer.lower() or "not available in the" in raw_answer.lower():
                    answer = fallback_msg
                else:
                    answer = raw_answer
                    # Extract sources (page or slide numbers)
                    source_identifiers = []
                    for chunk in relevant_chunks:
                        meta = chunk.metadata
                        if meta.get("file_type") == "pdf" and "page" in meta:
                            source_identifiers.append(f"Page {meta['page']}")
                        elif meta.get("file_type") == "pptx" and "slide" in meta:
                            source_identifiers.append(f"Slide {meta['slide']}")
                    
                    if source_identifiers:
                        # De-duplicate and sort
                        def sort_key(s):
                            try:
                                return int(s.split()[1])
                            except Exception:
                                return s
                        unique_sources = sorted(list(set(source_identifiers)), key=sort_key)
                        sources_str = ", ".join(unique_sources)
            else:
                # No chunks passed the similarity threshold
                answer = "Sorry, this information is not available in the uploaded document."
                
        except Exception as e:
            answer = "Something went wrong. Please try again."
            # Debug log to terminal/console if necessary
            print(f"RAG Error: {str(e)}")
            
        # Append answer to chat history
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "sources": sources_str
        })
        
        # Turn off typing animation and refresh
        st.session_state.show_typing = False
        st.rerun()
