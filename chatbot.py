import streamlit as st
import os
from dotenv import load_dotenv
#from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
#from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

st.set_page_config(page_title="RAG based PDF ChatBot ")

st.title("📄 Free PDF Insight Bot")

from langchain_community.chat_models import ChatOllama

llm = ChatOllama(
    model="llama3",
    temperature=0,
    base_url="http://localhost:11434"
)

uploaded_file = st.file_uploader("Upload PDF file", type="pdf")

if uploaded_file:

    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())

    with st.spinner("Processing PDF..."):

        from langchain_community.document_loaders import PDFPlumberLoader

        loader = PDFPlumberLoader("temp.pdf")
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(documents)

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        vectorstore = FAISS.from_documents(chunks, embeddings)

        retriever = vectorstore.as_retriever()

    prompt = ChatPromptTemplate.from_template(
        """you are helpful assistant. Use the context to ans the question.
        Context = {context}
        Question = {question}
        Answer : """
    )

    rag_chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | llm
    )

    if "messages" not in st.session_state:
        st.session_state["messages"]=[]

    # for msg  in st.session_state:
    #     st.session_state.messages=[]

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_input:=st.chat_input("Ask about the PDF"):
        st.session_state.messages.append({"role":"user","content":user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            #Groq is extremely fast: the spinner will barely show!
            response = rag_chain.invoke(user_input)
            answer=response.content
            st.markdown(answer)
            st.session_state.messages.append({"role":"assistant","content":answer})
