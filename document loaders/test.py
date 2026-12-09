from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
data = TextLoader("notes.txt")
docs = data.load()
splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)
print(docs[0].page_content)