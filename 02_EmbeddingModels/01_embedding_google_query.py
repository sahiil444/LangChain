from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = GoogleGenerativeAIEmbeddings(
    model='gemini-embedding-001',
    output_dimensionality=768
)

result = embedding.embed_query("Delhi is the capital of india.")
print("Embedding dimensions:", len(result)) 
print("First 5 values:", result[:5])