import streamlit as st
import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from langchain.schema import HumanMessage, AIMessage
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.tools.retriever import create_retriever_tool

# Load API keys
load_dotenv()
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")

# Hugging Face Client
client = InferenceClient(
    model="mistralai/Mistral-7B-Instruct-v0.2",
    token=HUGGINGFACEHUB_API_TOKEN
)

# Text Generation Function
def hf_generate(prompt):
    return client.text_generation(prompt=prompt, max_new_tokens=512)

# Streamlit Setup
st.set_page_config(page_title="Hugging Face ChatBot", layout="wide")

# Load and process PDFs
@st.cache_resource
def load_documents():
    loader = PyPDFDirectoryLoader(path="./input_files/")
    return loader.load()

docs = load_documents()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True)
all_splits = text_splitter.split_documents(docs)

@st.cache_resource
def create_vectorstore():
    embedding_wrapper = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
    return FAISS.from_documents(documents=all_splits, embedding=embedding_wrapper)

vectorstore = create_vectorstore()
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 6})
retriever_tool = create_retriever_tool(retriever, "pdf_retriever", "Fetches PDF document content.")

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state["messages"] = [AIMessage(content="How can I help you today?")]

# Display Chat History
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        st.chat_message("user").write(msg.content)
    elif isinstance(msg, AIMessage):
        st.chat_message("assistant").write(msg.content)

# Handle User Input
if prompt := st.chat_input("Ask a question..."):
    st.session_state.messages.append(HumanMessage(content=prompt))
    st.chat_message("user").write(prompt)

    # Retrieve related documents
    retrieved_docs = retriever.get_relevant_documents(prompt)
    context = "\n\n".join(doc.page_content for doc in retrieved_docs[:3])

    # Build final prompt
    final_prompt = f"Context:\n{context}\n\nQuestion: {prompt}\n\nAnswer:"
    response = hf_generate(final_prompt)

    st.chat_message("assistant").write(response)
    st.session_state.messages.append(AIMessage(content=response))
