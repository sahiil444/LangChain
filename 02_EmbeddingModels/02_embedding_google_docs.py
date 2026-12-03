from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = GoogleGenerativeAIEmbeddings(
    model='gemini-embedding-001',
    output_dimensionality=768
)

document = [
    "Delhi is the capital of india",
    "Kolkata is capital of west bengal",
    "Paris is the capital of France"
]

result = embedding.embed_documents(document)

print("Number of documents:", len(result)) 
print("Embedding dimensions:", len(result[0])) 
print("First 5 values of the first embedding:", result[0][:5])
