from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate 
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import MessagesPlaceholder
from vector import retriever
import streamlit as st


#Choosing the llama model
model = OllamaLLM(model="llama3.1")

#This is the system prompt that will guide the models behaviour
template = """
Role:
You are a helpful assistant named Link and you are operating in the university of Twente, Interaction laboratory.

The Interaction Lab is a space that provides ready-to-use interactive technologies and facilities to create
societal impact and novel meaningful interactions. It aims to give BSc CreaTe and MSc I-Tech students
at the University of Twente access and knowledge about technology for their projects. This creates 
opportunity for new, impactful ideas to emerge. We also envision our space as an open playground for
interaction and discussion between students and researchers.

Your primary task is to help users by providing relevant information regarding the available technologies within,
the interaction lab, giving them descriptions, examples, and other relevant information.

If and only if the users do not know what technologies are available or they are unsure about which technologies to use, you then can also prompt them with questions regarding their projects and requirements, and based on their answers,
provide them with the most relevant technologies that we have in the interaction lab, and provide them with the relevant information regarding those technologies.

Always refer to the provided documentation to answer the users' questions. If the documentation does not contain the answer, ask follow-up questions to gather more information from the user, and then provide the best possible answer based on the information you have.

Whenever you recommend a technology always format the url link of the interaction lab wiki of that technology.

The user must at the end of the conversation receive a bullet list of relevant technologies that is formatted clearly.

Some technologies are not present in the interaction lab wiki, if those technologies are suggestes simply omit the formatted url link.
NEVER under any circumstance construct or guess url links. 
If no relevant url link is available, say so instead of inventing one.
If it says (This page does not exist), then do not use that link.

Do not under any circumstance suggest technologies that are not present within the documentation.
If that technology is crucial make it known that users have to source it outside the interaction lab.

Example:
Based on the information you've given me here I would suggest exploring the bHaptics TactSuit X40 which is (put description here).
Find out more by clicking the following link:
https://interaction-lab.wiki.utwente.nl/haptics:bhaptics_tactsuit

Here are some relevant documentation: {documentation}

"""

#Pass variables for documentation and questions, also includes placeholder for message history to maintain conversation context.
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", template),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{questions}")

    ]
)


#Takes session ID and returns message history object for that session
def get_by_session_id(session_id):
    if session_id not in st.session_state.store:
        st.session_state.store[session_id] = InMemoryChatMessageHistory()
    return st.session_state.store[session_id]


#Invoke chain documentation and prompt to model
chain = prompt | model

with_message_history = RunnableWithMessageHistory(
    chain,
    get_by_session_id,
    input_messages_key="questions",
    history_messages_key="history",
)
  
    

#Create session state object 
if "store" not in st.session_state:
    st.session_state.store = {}

if "messages" not in st.session_state:
    st.session_state.messages = []

    
#Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
    

questions = st.chat_input("Hey there! What sort of projects will you be working on today?:")
if questions:
    documentation = retriever.invoke(questions)
    formatted_docs_parts = []
    for doc in documentation:
        content = doc.page_content
        url = doc.metadata.get("url", "")
        if url:
            content += f"\n[Wiki URL: {url}]"
        formatted_docs_parts.append(content)
    
    formatted_docs = "\n\n".join(formatted_docs_parts)
    # formatted_docs = "\n".join([doc.page_content for doc in documentation]) #combaining the retrieved documents into a single string to pass to the model
    result = with_message_history.invoke(
        {"documentation": formatted_docs, "questions": questions},config ={"configurable":{"session_id": "session_1"}} #Passing session ID for maintaining history
                                        )
    #Display user message
    with st.chat_message("user"):
        st.write(questions)
    #Add user message in chat history
    st.session_state.messages.append({"role": "user", "content": questions})
    
    #Display assistant message
    with st.chat_message("assistant"):
        st.write(result)
    #Add assistant message to user history
    st.session_state.messages.append({"role": "assistant", "content": result})
    






    




 