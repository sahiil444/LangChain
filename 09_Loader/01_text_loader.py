from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import PromptTemplate

load_dotenv()

loader = TextLoader(
    file_path=r"C:\Users\moham\Desktop\LangChain-model\09_Loader\poem.txt",
    encoding='utf-8'
)

doc = loader.load()

model = ChatGoogleGenerativeAI(model='gemini-3.6-flash')

parser = StrOutputParser()

prompt = PromptTemplate(
    template='Write a summary for the following poem - \n {poem}',
    input_variables=['poem']
)

chain = prompt | model | parser 
result = chain.invoke({
    'poem' : doc[0].page_content
})

print(result)