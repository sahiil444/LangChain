from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_community.document_loaders import WebBaseLoader

load_dotenv()

loader = WebBaseLoader(
    web_path="https://www.amazon.in/DJI-Waterproof-Low-Light-Performance-Long-Lasting/dp/B0C783YNW7/?_encoding=UTF8&pd_rd_w=MhNmk&content-id=amzn1.sym.c5273760-d604-4e80-9cd7-837205817e89&pf_rd_p=c5273760-d604-4e80-9cd7-837205817e89&pf_rd_r=GCNZC8X2NGY0XDZJNMG4&pd_rd_wg=vx9Y1&pd_rd_r=7edd92ff-f6d0-4dcd-a9b4-0215be26e1c4&ref_=pd_hp_d_r_btf_unk&th=1"
)

docs = loader.load()

parser = StrOutputParser()

model = ChatGoogleGenerativeAI(model='gemini-3.6-flash')


prompt = PromptTemplate(
    template='Answer the following question \n {question} from the following text - \n {text}',
    input_variables=['question','text']
)

chian = prompt | model | parser
result = chian.invoke({
    'question' : "What is the prodcut that we are talking about?",
    'text' : docs[0].page_content
})

print(result)