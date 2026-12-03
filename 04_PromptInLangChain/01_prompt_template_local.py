from langchain_core.prompts import PromptTemplate
from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline

template = PromptTemplate(
    template="Greet this person in 5 different languages. name of the person is {name}",
    input_variables=['name']
)

input_name = input("enter name : ")

prompt = template.invoke({
    'name' : input_name
})

llm = HuggingFacePipeline.from_model_id(
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task = 'text-generation'
)

model = ChatHuggingFace(llm=llm)
result = model.invoke(prompt)

print(result.content)
