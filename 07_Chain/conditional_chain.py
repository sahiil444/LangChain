from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableBranch,RunnableLambda
from langchain_core.output_parsers import StrOutputParser,PydanticOutputParser
from pydantic import BaseModel,Field
from typing import Literal


load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-3.6-flash")

class Feedback(BaseModel):
    sentiment : Literal["positive","negative"] = Field(description="Give the sentiment of the feedback")


parser = StrOutputParser()
parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt = PromptTemplate(
    template="Classify the sentiment of the following feedback text into postive or negative \n {feedback}\n {formate_instruction}",
    input_variables=['feedback'],
    partial_variables={'formate_instruction' : parser2.get_format_instructions()}
)

prompt2 = PromptTemplate(
    template='Write an appropriate response to this positive feedback \n {feedback}',
    input_variables=['feedback']
)

prompt3 = PromptTemplate(
    template='Write an appropriate response to this negative feedback \n {feedback}',
    input_variables=['feedback']
)


branch_chain = RunnableBranch(
    (lambda x : x.sentiment == "positive" , prompt2 | model | parser),
    (lambda x : x.sentiment == "negative" , prompt3 | model | parser),
    RunnableLambda(lambda x : "could not find sentiment")
)


chain = prompt | model | parser2 | branch_chain 


feedback = "The phone battery is terrible."
result = chain.invoke({
    'feedback' : feedback
})

print(result)
chain.get_graph().print_ascii()