from langchain_community.document_loaders import DirectoryLoader,PyPDFLoader

loader = DirectoryLoader(
    path="09_Loader\pdfs",
    glob = "*.pdf",
    loader_cls = PyPDFLoader
)

# docs = loader.load()
docs = loader.lazy_load()
for document in docs:
    print(document.metadata)

