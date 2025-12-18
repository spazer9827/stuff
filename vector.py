from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
import pandas as pd
import os

# Get absolute path to this file's directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# CSV file name (MATCHED)
CSV_FILE = "realistic_restaurant_reviews.csv"
csv_path = os.path.join(BASE_DIR, CSV_FILE)

# Load CSV
df = pd.read_csv(csv_path)

# 🔍 Detect text column automatically
print("CSV columns:", df.columns.tolist())

TEXT_COLUMN = df.columns[0]  # uses first column safely

# Create documents
documents = [
    Document(page_content=str(row[TEXT_COLUMN]))
    for _, row in df.iterrows()
]

# Create embeddings
embeddings = OllamaEmbeddings(
    model="mxbai-embed-large"
)

# Create vector store
vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

# Create retriever
retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)
