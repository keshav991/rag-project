import os
from langchain_community.document_loaders import PyPDFLoader

pdf_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "GRU.pdf")
data = PyPDFLoader(pdf_path)
docs = data.load()
print(len(docs))