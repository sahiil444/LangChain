from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv

# llm = HuggingFacePipeline.from_model_id(
#     model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
#     task="text-generation"
# )

# model = ChatHuggingFace(llm=llm)

load_dotenv()

model = ChatGoogleGenerativeAI(model = "gemini-3.6-flash")
parser = JsonOutputParser()

template = PromptTemplate(
    template="tell me about {topic} kohli in sort \n {format_instruction}",
    input_variables=['topic'],
    partial_variables={'format_instruction':parser.get_format_instructions()}
)

chain = template | model | parser
result = chain.invoke({
    'topic' : 'virat kohli'
})

print(result)
