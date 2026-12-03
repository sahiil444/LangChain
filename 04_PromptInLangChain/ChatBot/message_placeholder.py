from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

# chat template
chat_template = ChatPromptTemplate([
    ('system','You are a helpful customer support agent'),
    MessagesPlaceholder(variable_name='chat_history'), # to bind the chat with pervious chat history 
    ('human','{query}')
])

chat_history = []
# load chat history
with open('PromptInLangChain\ChatBot\chat_history.txt') as f:
    chat_history.extend(f.readlines())


# create prompt
prompt = chat_template.invoke({
    'chat_history':chat_history, 'query':'Where is my refund'
})

model = ChatGoogleGenerativeAI(model='gemini-3.6-flash')
result = model.invoke(prompt)
print(result.text)