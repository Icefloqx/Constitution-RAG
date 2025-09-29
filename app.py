#Import Libraries after installing modules from the terminal
import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate

#Set api environment
#Set api environment
from dotenv import load_dotenv
import os

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

#Create paths
DATA_PATH="/content/data"
CHROMA_PATH="/content/chroma_db"

#Load the document/pdf
loader=PyPDFDirectoryLoader("data")
raw_documents = loader.load()

#Split and chunk
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)
chunks = splitter.split_documents(raw_documents)

#Create embeddings
embeddings_model=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

#Generate a vector database
vector_store=Chroma(
    collection_name="sample_collection",
    embedding_function=embeddings_model,
)

#Add chunks into DB
def new_func(chunks, vector_store):
    vector_store.add_documents(documents=chunks)

new_func(chunks, vector_store)

#Retrieving
retriever=vector_store.as_retriever(search_kwargs={"k": 10})

#Call in the LLM
llm=ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.5
)

#Prompting the document
rag_prompt_template = PromptTemplate(
    input_variables=["question", "history", "knowledge"],
    template = """
You are an assistant that answers questions about the constitution of Kenya(2010).
Use the provided knowledge as your main reference.

Question: {question}
Conversation history: {history}
Knowledge:
{knowledge}

"""

)

#Chaining using a function
def ask_bot(question, history=None):
    history = history or []

    # Retrieve docs
    docs = retriever.invoke(question)
    knowledge = "\n\n".join([doc.page_content for doc in docs])

    # Format the prompt using the template
    rag_prompt = rag_prompt_template.format(
        question=question,
        history=history,
        knowledge=knowledge
    )

    # Collect response from the llm
    response = ""
    for chunk in llm.stream(rag_prompt):
        response += chunk.content
    return response

def chat_interface(user_input, history):
    response = ask_bot(user_input, history)
    history = history or []
    history.append((user_input, response))
    return history, history

# Launch Gradio Chatbot
import gradio as gr

with gr.Blocks() as demo:
    gr.Markdown("## Constitution of Kenya Chatbot")
    chatbot = gr.Chatbot()
    msg = gr.Textbox(placeholder="Ask me about the Constitution of Kenya...")
    clear = gr.Button("Clear Chat")

    state = gr.State([])

    def submit(user_input, history):
        return chat_interface(user_input, history)

    msg.submit(submit, [msg, state], [chatbot, state])
    clear.click(lambda: ([], []), None, [chatbot, state])

if __name__ == "__main__":
    demo.launch()