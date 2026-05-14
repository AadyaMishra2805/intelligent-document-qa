# intelligent-document-qa
AI-Powered Intelligent Q&A Assistant

An AI-powered document question-answering system that allows users to upload PDF documents and ask natural language questions to retrieve the most relevant answers using semantic search and NLP techniques.

Features
Upload PDF documents
Extract and preprocess document text
Semantic search using Sentence Transformers
FAISS vector similarity search
Ranked answer retrieval with confidence scores
Interactive Streamlit user interface
Intelligent chunk-based document retrieval
Fast and lightweight implementation
Tech Stack
Python
Streamlit
Sentence Transformers
FAISS
NumPy
PyPDF
Regular Expressions (Regex)
Project Workflow
Upload PDF document
Extract text from PDF
Clean and preprocess text
Create semantic text chunks
Generate embeddings using transformer models
Store embeddings in FAISS vector database
Convert user query into embedding
Retrieve most relevant chunks
Rank answers based on similarity confidence
Folder Structure
AI-QA-Assistant/
│
├── app.py
├── main.py
├── embeddings.py
├── ingestion.py
├── preprocessing.py
├── ranking.py
├── retrieval.py
├── requirements.txt
├── README.md
│
├── data/
│   └── sample.pdf
│
└── screenshots/
Installation

Clone the repository:

git clone https://github.com/your-username/ai-powered-intelligent-qa-assistant.git

Move into the project directory:

cd ai-powered-intelligent-qa-assistant

Install dependencies:

pip install -r requirements.txt
Run the Project

Start the Streamlit application:

streamlit run app.py
Sample Questions
What are the attendance rules?
Where can I access study material?
What is Section 6(a)?
Explain the leave policy.
What are the document requirements?
Future Improvements
Conversational memory
ChatGPT/OpenAI integration
OCR support for scanned PDFs
Multi-document retrieval
Hybrid keyword + semantic search
Answer summarization
Citation highlighting
Dark/Light theme toggle
Deployment on Streamlit Cloud
Learning Outcomes

This project demonstrates practical implementation of:

Natural Language Processing (NLP)
Semantic Search
Vector Databases
Retrieval-Augmented Generation (RAG) concepts
Embedding Models
Information Retrieval Systems
Streamlit Application Development
Author

Aadya Mishra
