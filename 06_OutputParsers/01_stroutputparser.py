from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

# llm = HuggingFaceEndpoint(
#     repo_id="Qwen/Qwen2.5-7B-Instruct",
#     task="text-generation",
#     provider="featherless-ai",
#     max_new_tokens=512,
# )

# model = ChatHuggingFace(llm=llm)
model = ChatGoogleGenerativeAI(model = "gemini-3.6-flash")

template1 = PromptTemplate(
    template="Write a detailed report on {topic}.",
    input_variables=["topic"]
)

template2 = PromptTemplate(
    template=(
        "Summarize the following report in exactly 5 lines. "
        "Include only the most important points.\n\n{text}"
    ),
    input_variables=["text"]
)


prompt1 = template1.invoke({
    "topic": "Black holes"
})

result1 = model.invoke(prompt1)

print("DETAILED REPORT:\n")
print(result1.text)


prompt2 = template2.invoke({
    "text": result1.text
})

result2 = model.invoke(prompt2)

print("\n5-LINE SUMMARY:\n")
print(result2.text)