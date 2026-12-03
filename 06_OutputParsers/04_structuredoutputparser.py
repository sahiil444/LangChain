from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_classic.output_parsers.structured import StructuredOutputParser,ResponseSchema

load_dotenv()
model = ChatGoogleGenerativeAI(model='gemini-3.6-flash')

schema = [
    ResponseSchema(name="fact_1",description="fact 1 about topic"),
    ResponseSchema(name="fact_2",description="fact 2 about topic"),
    ResponseSchema(name="fact_3",description="fact 3 about topic")
]

parser = StructuredOutputParser.from_response_schemas(schema)

template = PromptTemplate(
    template="Give 3 fact about {topic} \n {format_instruction}",
    input_variables=['topic'],
    partial_variables={'format_instruction' : parser.get_format_instructions()}
)

chain = template | model | parser

result = chain.invoke({
    'topic' : 'black hole'
})

print(result)