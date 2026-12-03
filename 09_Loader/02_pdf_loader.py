from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader(
    file_path='09_Loader\Session09_Assignment_Pydantic_FastAPI_v2 (1).pdf.pdf'
)

docs = loader.load()

print(docs[0].page_content)