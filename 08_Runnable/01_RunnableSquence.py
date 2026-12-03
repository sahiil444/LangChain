from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.6-flash")

parser = StrOutputParser()

prompt1 = PromptTemplate(
    template="give me a joke about {topic}",
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template="explain the joke {text}",
    input_variables=['text']
)

chain = RunnableSequence(prompt1 , model , parser , prompt2 , model , parser)
result = chain.invoke({
    "topic" : "Ai"
})

print(result)