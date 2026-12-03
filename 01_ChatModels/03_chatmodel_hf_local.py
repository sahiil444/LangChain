
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model = '')

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs={
        "temperature": 0.5,
        "max_new_tokens": 500
    }
)

model1 = ChatHuggingFace(llm=llm)
text = "Write a romantic and emotional 8-line English shayari in English for Ayusha, a girl with beautiful eyes who has been angry with me for two days. Express how much I miss her, praise her lovely eyes, say sorry lovingly, and ask her to forgive me with a cute, heart-touching rhyme. Write only the shayari."
result = model1.invoke(text)

print(result.content)