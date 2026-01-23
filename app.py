import streamlit as st
import glob
import os
import google.generativeai as genai
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma


# Load environment variables from .env file
load_dotenv()

# --- PAGE SETUP ---
st.set_page_config(page_title="Medical RAG Bot", page_icon="🩺")
st.title("🩺 Cardiology & Treatment Assistant")
st.write("Ask questions about EKG, Cardiology, or Acute Coronary Syndromes.")

# --- API KEY SETUP ---
#Try to get key from .env first
api_key = os.getenv("GOOGLE_API_KEY")

with st.sidebar:
    st.header("Settings")
    
    if api_key:
        st.success("✅ API Key loaded from .env")
    else:
        # Fallback: specific input if .env is missing
        api_key = st.text_input("Enter Google API Key:", type="password")
        st.info("Get your key from [Google AI Studio](https://aistudio.google.com/)")
    
    # Reset button
    if st.button("Refresh/Rebuild Database"):
        if "vectorstore" in st.session_state:
            del st.session_state.vectorstore
        st.rerun()

if not api_key:
    st.warning("Please enter your API Key in the sidebar or add it to a .env file to continue.")
    st.stop()

# Configure the API
genai.configure(api_key=api_key)


# --- BACKEND FUNCTIONS ---
@st.cache_resource
def initialize_vector_store():
    """Reads PDFs from the 'Data' folder and builds the Vector Database."""
    
    # Finding PDFs in the Data folder
    pdf_files = glob.glob("Data/*.pdf")
    
    if not pdf_files:
        st.error("❌ No PDF files found in the 'Data' folder! Please check your file structure.")
        return None

    st.toast(f"Found {len(pdf_files)} PDFs. Processing...", icon="🔄")

    # Loading the Text
    all_pages = []
    for f in pdf_files:
        try:
            loader = PyPDFLoader(f)
            all_pages.extend(loader.load())
        except Exception as e:
            st.error(f"Error loading {f}: {e}")

    # Split the Text
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(all_pages)

    # Embed & Store
    # Using a local directory to persist the DB so we don't re-process every time
    persist_directory = "./chroma_db_data"
    
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    
    st.toast(f"Database ready! Loaded {len(splits)} chunks.", icon="✅")
    return vectorstore

# --- APP LOGIC ---
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = initialize_vector_store()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input
prompt = st.chat_input("Ask a medical question...")

if prompt and st.session_state.vectorstore:
    # Shows User Message
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Generates Response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("Thinking...")

        try:
            # Retrieves Context
            retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 3})
            docs = retriever.invoke(prompt)
            context_text = "\n\n".join([d.page_content for d in docs])

            # Asks Gemini
            model = genai.GenerativeModel('gemini-2.5-flash')
            full_prompt = f"""
            You are a helpful Cardiologist. Answer the question using ONLY the provided context below.
            If the answer is not in the context, say 'I cannot find this in the provided documents.'

            CONTEXT:
            {context_text}

            QUESTION:
            {prompt}
            """
            
            response = model.generate_content(full_prompt)
            answer = response.text

            # Show answer + sources
            final_output = f"{answer}\n\n---\n**Sources:**\n"
            for doc in docs:
                # Clean up path to just show filename
                source_name = os.path.basename(doc.metadata.get('source', 'Unknown'))
                page_num = doc.metadata.get('page', 'Unknown')
                final_output += f"- *{source_name} (Page {page_num})*\n"

            message_placeholder.markdown(final_output)
            st.session_state.messages.append({"role": "assistant", "content": final_output})

        except Exception as e:
            message_placeholder.error(f"Error: {e}")