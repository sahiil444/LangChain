from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

template = PromptTemplate(
    template="Greet this person in 5 different languages. name of the person is {name}",
    input_variables=['name']
)

input_name = input("enter name : ")

prompt = template.invoke({
    'name' : input_name
})

model = ChatGoogleGenerativeAI(model = 'gemini-3.6-flash')

result = model.invoke(prompt)

print(result.text)