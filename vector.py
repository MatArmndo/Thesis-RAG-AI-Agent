from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import RecursiveUrlLoader
import re
from bs4 import BeautifulSoup

df = pd.read_csv("Products.csv") #reading the csv file  
 
embeddings = OllamaEmbeddings(model="mxbai-embed-large")
db_location ="./langchain_db"

add_documents = not os.path.exists(db_location) #check if the database already exists to avoid duplicates


#load pdf files using PyPDFLoader, and add it to the vector store.
loader = PyPDFLoader(
    file_path="Technology market - Fact sheets.pdf")
docs = loader.load()

# Split the loaded PDF documents into smaller chunks using recursive character text splitter then add it to the vector store
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
final_document = text_splitter.split_documents(docs)



# #Extractor method to parse HTML into a more human friendly format
def bs4_extractor(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    return re.sub(r"\n\n+", "\n\n", soup.text).strip()


# #Loads in HTML webpages using RecursiveLoader
link_loader = RecursiveUrlLoader("https://interaction-lab.wiki.utwente.nl/start",extractor=bs4_extractor) #specifying the url to load and the extractor method to parse the HTML into a more human friendly format
web_docs = link_loader.load()


# #Split the loaded Wiki link document into smaller chunks using recursive character text splitter then add it to the vector store
final_web_docs = text_splitter.split_documents(web_docs)

#Check if the database already exists. If it does, we skip adding documents to avoid duplicates. 
# If it doesn't, we create the documents and add them to the vector store.
if add_documents:
    documents = []
    ids = []

    for i, row in df.iterrows(): #parsing through each row
        document = Document(
            page_content = str(row["name"]) + " " + str(row["description"]), #Content of which field to use as content for the document
            metadata = {"extra_info": row["extra_information"], "remarks": row["remarks"]}, #Metadata to be stored with the document
            id = str(i)
        )
        ids.append(str(i))
        documents.append(document)
    
    #Creating id's for the pdf document chunks and adding them to the vector store as well
    for i, doc in enumerate(final_document):
        document = Document(
            page_content = doc.page_content,
            metadata = {"source": "pdf"},
            id = "p" + str(i)
        )
        ids.append("p" + str(i))
        documents.append(document)

    for i, doc in enumerate(final_web_docs):
        document = Document(
            page_content = doc.page_content,
            metadata = {"source": "web","url":doc.metadata.get("source","")},
            id = "w" + str(i)
        )
        ids.append("w" + str(i))
        documents.append(document)

#Create the vector store using chroma, specifying the collection name, 
# location to persist the database, and the embedding function to use.
vector_store = Chroma(
    collection_name ="Products",
    persist_directory=db_location,
    embedding_function=embeddings
)

# If the database does not exist, 
# we add the documents to the vector store. If it already exists,
#  we skip this step to avoid duplicates.
if add_documents:
    vector_store.add_documents(documents, ids=ids)

#creates retriever from the vector store for the LLM to retrieve the top 5 most relevant documents.
retriever = vector_store.as_retriever(
    search_kwargs={"k":5}
    )