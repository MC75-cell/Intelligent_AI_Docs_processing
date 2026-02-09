import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os
import openai
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain_community.embeddings import OpenAIEmbeddings
from langchain.prompts import PromptTemplate
#from langchain.llms import OpenAI as LangchainOpenAI
from langchain_community.llms import OpenAI


from dotenv import load_dotenv

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")
embeddings = OpenAIEmbeddings(api_key=openai.api_key)
def extract_pdf_text(pdf_docs):
    """
    Read uploaded PDF files and return concatenated text.

    Args:
        pdf_docs (list[UploadedFile]): list of uploaded files from Streamlit file_uploader

    Returns:
        str: The full concatenated text extracted from all PDF pages.
    """
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text
    return text

def split_text_into_chunks(text, chunk_size=50000, chunk_overlap=1000):
    """
    Split a long text into chunks using RecursiveCharacterTextSplitter.

    Args:
        text (str): The input raw text to split.
        chunk_size (int, optional): The target chunk size. Defaults to 50000.
        chunk_overlap (int, optional): The overlap size between chunks. Defaults to 1000.

    Returns:
        list[str]: List of text chunks.
    """
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = text_splitter.split_text(text)
    return chunks

def build_faiss_vector_store(text_chunks, index_dir="faiss_index"):
    """
    Create and persist a FAISS vector store from text chunks using OpenAI embeddings.

    Args:
        text_chunks (list[str]): Text chunks to embed.
        index_dir (str, optional): Directory name to save FAISS index. Defaults to "faiss_index".

    Side effects:
        - Saves the FAISS index locally at index_dir.
    """
    embeddings = OpenAIEmbeddings(api_key=openai.api_key)
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local(index_dir)

def create_qa_chain():
    """
    Create and return a question-answering chain (load_qa_chain) using an OpenAI LLM.

    Returns:
        chain: The loaded QA chain ready to be called with input_documents and question.
    """
    prompt_template = """
    Answer the question as detailed as possible from the provided context, make sure to provide all the details, if the answer is not in
    provided context just say, "answer is not available in the context", don't provide the wrong answer

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    llm = LangchainOpenAI(temperature=0, openai_api_key=openai.api_key)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = load_qa_chain(llm, chain_type="stuff", prompt=prompt)

    return chain

def handle_user_query(user_question, index_dir="faiss_index"):
    """
    Handle a user question: load the FAISS index, perform similarity search, run QA chain, and print/write the response.

    Args:
        user_question (str): The user's question string.
        index_dir (str, optional): Directory where FAISS index is saved. Defaults to "faiss_index".

    Side effects:
        - Prints the chain output to console and writes the answer via Streamlit.
    """
    embeddings = OpenAIEmbeddings(api_key=openai.api_key)
    new_db = FAISS.load_local(index_dir, embeddings,allow_dangerous_deserialization=True)
    docs = new_db.similarity_search(user_question)

    chain = create_qa_chain()

    response = chain(
        {"input_documents": docs, "question": user_question},
        return_only_outputs=True
    )

    print(response)
    st.write("Reply: ", response.get("output_text", response))

def run_app():
    """
    Main Streamlit app entrypoint. Displays UI for uploading PDFs, processing them into a FAISS index,
    and asking questions against the processed PDFs.
    """
    st.set_page_config("Multi PDF Chatbot", page_icon=":scroll:")
    st.header("Multi-PDF's - Chat Agent  ")

    user_question = st.text_input("Ask a Question from the PDF Files uploaded ")

    if user_question:
        handle_user_query(user_question)

    with st.sidebar:
        st.image("img/Robot.jpg")
        st.write("---")

        st.title("📁 PDF File's Section")
        pdf_docs = st.file_uploader("Upload your PDF Files & \n Click on the Submit & Process Button ", accept_multiple_files=True)
        if st.button("Submit & Process"):
            with st.spinner("Processing..."):
                raw_text = extract_pdf_text(pdf_docs)
                text_chunks = split_text_into_chunks(raw_text)
                build_faiss_vector_store(text_chunks)
                st.success("Done")

        st.write("---")
        st.image("img/gkj.jpg")

    st.markdown(
        """
        <div style="position: fixed; bottom: 0; left: 0; width: 100%; background-color: #0E1117; padding: 15px; text-align: center;">
        This agent will help us to do the similarity search and answer questions from uploaded PDFs.</div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    run_app()
