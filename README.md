# DocuMind RAG - Document Question Answering Assistant

DocuMind RAG is a modern, Retrieval-Augmented Generation (RAG) Document Question Answering web application built with Streamlit and LangChain. It allows users to upload PDF or PowerPoint (`.ppt`, `.pptx`) documents and ask questions, receiving answers generated strictly from the document context.

## 🚀 Features

- **Multi-Format Uploads**: Support for PDF files and PowerPoint slides.
- **Strict Context constraint**: The assistant responds *only* using information present in the uploaded document. If information is not found or falls below the similarity threshold, it returns: *"Sorry, this information is not available in the uploaded document."*
- **Source References**: Every answer displays the associated PDF page numbers or PowerPoint slide numbers.
- **Interactive UI**:
  - Auto-suggested questions based on document content.
  - Interactive click-to-ask buttons.
  - Real-time summaries.
  - Custom dark glassmorphic styling, typing animations, and auto-scroll chat.
  - Clear Chat button to reset conversational contexts.
- **Fast Local Indexing**: Local vector embeddings generated via `sentence-transformers/all-MiniLM-L6-v2` and vector search using `FAISS`.
- **State-of-the-Art LLM**: Powered by Groq's Llama 3.1 (`llama-3.1-8b-instant`) model.

---

## 📁 Folder Structure

```
project/
├── app.py
├── rag/
│   ├── loader.py
│   ├── splitter.py
│   ├── embeddings.py
│   ├── vectorstore.py
│   ├── retriever.py
│   └── prompt.py
│
├── uploads/
│
├── requirements.txt
│
└── README.md
```

---

## 🛠️ Installation & Setup

Follow these steps to run the application locally on Windows:

### 1. Clone or Copy the Repository
Ensure all files are placed in your working directory.

### 2. Create a Virtual Environment (Recommended)
Open PowerShell or Command Prompt in the workspace directory and execute:
```powershell
python -m venv venv
```

### 3. Activate the Virtual Environment
- **PowerShell**:
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
- **Command Prompt**:
  ```cmd
  .\venv\Scripts\activate.bat
  ```

### 4. Install Dependencies
Install the required libraries:
```bash
pip install -r requirements.txt
```

### 5. Configure Groq API Key
You can configure the Groq API key in one of two ways:
1. **Option A (Environment File)**: Create a `.env` file in the root directory and add your key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```
2. **Option B (Streamlit Interface)**: Launch the app and input your API key directly in the sidebar password field.

---

## 🚀 How to Run the Application

Start the Streamlit application:
```bash
streamlit run app.py
```
After running, Streamlit will open the app automatically in your default web browser (typically at `http://localhost:8501`).

---

## 💡 How It Works under the hood

1. **Document Loading**: `rag/loader.py` reads uploaded `.pdf` or `.pptx`/`.ppt` files, extracting content slide-by-slide or page-by-page.
2. **Splitting & Metadata**: `rag/splitter.py` chunks text into overlapping passages while retaining page or slide number tracking in metadata.
3. **Embeddings & Vectorstore**: `rag/embeddings.py` creates normalized vector representations. `rag/vectorstore.py` builds a local FAISS index.
4. **Retrieval with Thresholding**: `rag/retriever.py` searches the index and applies an L2 distance threshold filter of `1.8` (allowing matches with lower semantic alignment to pass for LLM reasoning). Weak matches are immediately rejected.
5. **Answer Generation**: If matches pass the threshold, the relevant context is structured into the LLM system prompt in `rag/prompt.py`. Llama 3.1 answers strictly based on this context.

---

## 🌐 Deployment on Render

This project is pre-configured for easy deployment on [Render](https://render.com) using the provided `render.yaml` Blueprint file or custom manual configuration.

### Option 1: Docker-based Deployment (Recommended)
This is the recommended method because the Sentence Transformers embedding model is pre-downloaded and baked directly into the Docker image during the build phase. This results in faster startup times and eliminates runtime model download overhead.

1. **Blueprint Deployment**:
   - Go to your Render Dashboard.
   - Click **New** -> **Blueprint**.
   - Connect your GitHub/GitLab repository.
   - Render will automatically read `render.yaml` and prompt you to deploy the `documind-rag-docker` service.
   - Enter your `GROQ_API_KEY` in the environment variables when prompted.
   - Click **Approve**.

2. **Manual Web Service Deployment**:
   - Click **New** -> **Web Service**.
   - Connect your repository.
   - Choose **Docker** as the runtime.
   - Add the following environment variables:
     - `GROQ_API_KEY`: `your_groq_api_key`
     - `PORT`: `10000` (or leave empty; Render defaults to `10000` and injects the `PORT` env var automatically)

### Option 2: Native Python Deployment
If you prefer not to use Docker, you can deploy using Render's native Python environment.

1. **Blueprint Deployment**:
   - Connect your repository via the Render **Blueprints** dashboard.
   - Select the `documind-rag-native` service.
   - Provide your `GROQ_API_KEY` and click **Approve**.

2. **Manual Web Service Deployment**:
   - Click **New** -> **Web Service**.
   - Connect your repository.
   - Choose **Python** as the runtime.
   - Configure the following settings:
     - **Build Command**: `pip install -r requirements.txt`
     - **Start Command**: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
   - Add the following environment variables under the **Advanced** section:
     - `GROQ_API_KEY`: `your_groq_api_key`
     - `PYTHON_VERSION`: `3.10.12`

