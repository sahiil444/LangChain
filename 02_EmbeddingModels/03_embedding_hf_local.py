from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(
    model_name= "sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={
        "truncate_dim": 300
    }
)
text = "Delhi is the capital of india."

vector = embedding.embed_query(text)
print("Embedding dimensions:", len(vector)) 
print("First 5 values:", vector[:5])