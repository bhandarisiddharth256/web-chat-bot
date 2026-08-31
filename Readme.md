🌐 WebChat — Webpage RAG Chatbot

WebChat is a simple Retrieval-Augmented Generation (RAG) chatbot that lets a user provide a webpage URL and ask questions about its content.

The project is built as a small, easy-to-understand GenAI application using Python, LangChain, Streamlit, and Google's Gemini API.

✨ What the Project Does

The user:

Enters a webpage URL.

The application loads the webpage using LangChain's WebBaseLoader.

The webpage is split into smaller chunks.

Each chunk is converted into an embedding.

The embeddings are stored in an in-memory vector store.

When the user asks a question, relevant chunks are retrieved.

Previous conversation messages are used to understand follow-up questions.

A query-rewriting step converts follow-up questions into standalone search queries.

Gemini generates an answer using the retrieved webpage context.

🧠 RAG Pipeline

User enters URL
       ↓
WebBaseLoader
       ↓
Webpage Documents
       ↓
RecursiveCharacterTextSplitter
       ↓
Document Chunks
       ↓
Gemini Embeddings
       ↓
InMemoryVectorStore
       ↓
Retriever
       ↓
Relevant Chunks
       ↓
Conversation History
       ↓
Query Rewriting
       ↓
RAG Prompt
       ↓
Gemini
       ↓
Answer

🛠️ Tech Stack

Python

Streamlit — simple web interface

LangChain — RAG pipeline and LLM orchestration

Google Gemini — LLM and embeddings

WebBaseLoader — webpage loading

RecursiveCharacterTextSplitter — text chunking

InMemoryVectorStore — vector storage and retrieval

python-dotenv — environment variable management

📁 Project Structure

web_chat_bot/
│
├── app.py
├── requirements.txt
├── .env
└── README.md

The main application logic is intentionally kept inside a single app.py file so the complete RAG pipeline is easy to follow.

🔑 Setup

1. Clone the repository

git clone <your-repository-url>
cd web_chat_bot

2. Create a virtual environment

python -m venv venv

Activate it on Windows:

venv\Scripts\activate

3. Install dependencies

python -m pip install -r requirements.txt

4. Add your Gemini API key

Create a .env file:

GOOGLE_API_KEY=your_gemini_api_key

Do not commit the .env file to GitHub.

Add this to .gitignore:

.env
venv/
__pycache__/

▶️ Run the Application

python -m streamlit run app.py

Streamlit will provide a local URL. Open it in your browser.

💬 Example

Enter a webpage such as:

https://en.wikipedia.org/wiki/Retrieval-augmented_generation

Then ask:

What is this page about?

Follow up with:

What are its advantages?

The second question demonstrates conversation-aware retrieval because the chatbot can use the previous conversation to understand what "its" refers to.

🔄 Conversation History

The application stores the conversation using Streamlit session state.

LangChain's message objects are used to represent the conversation:

HumanMessage(...)
AIMessage(...)

The history is then passed to a query-rewriting prompt.

For example:

User: What is RAG?

Assistant: RAG combines retrieval with generation.

User: What are its advantages?

The query rewriter can turn the follow-up question into:

What are the advantages of RAG?

This rewritten query is then used for retrieval.

🛡️ Reducing Hallucinations

The final RAG prompt instructs Gemini to:

Use only the retrieved webpage context.

Avoid using outside knowledge.

Avoid making up information.

Say when the required information cannot be found in the webpage context.

This helps keep answers grounded in the retrieved content.

⚠️ Webpage Limitations

WebBaseLoader works best with webpages whose content is available directly in the HTML.

Some websites:

Render content heavily with JavaScript.

Block automated requests.

Require authentication.

Dynamically load their content.

For these websites, the loader may not retrieve the complete webpage.

If a webpage does not work, try a normal article, documentation page, or Wikipedia page first.

🚀 Future Improvements

The current version focuses on understanding the basic RAG pipeline. Possible improvements include:

Hybrid search using vector search + BM25

Reranking retrieved documents

Better source citations

Metadata filtering

Multiple webpage support

Persistent vector storage

Streaming responses

Better handling of dynamically rendered webpages

Evaluation of retrieval and answer quality

🎯 Learning Goals

This project demonstrates practical understanding of:

Document loading

Text chunking

Embeddings

Vector search

Retrieval

Prompt templates

RAG

Conversation history

HumanMessage and AIMessage

Query rewriting

Grounded generation

LangChain chains

Gemini API integration

📌 Project Scope

This project is intentionally kept small.

The goal is not to build a production-scale RAG platform, but to demonstrate how the main components of a real-world conversational RAG pipeline work together in a simple application.

