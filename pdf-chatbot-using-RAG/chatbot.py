
from langchain_community.document_loaders import PyPDFLoader
loader = PyPDFLoader("python_new.pdf")
documents = loader.load()
print(len(documents))

from langchain_text_splitters import RecursiveCharacterTextSplitter
splitter = RecursiveCharacterTextSplitter(chunk_size = 500, chunk_overlap=50)
chunks = splitter.split_documents(documents)
print(len(chunks))

from langchain_huggingface import HuggingFaceEmbeddings
embeddings = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2")


from langchain_community.vectorstores import FAISS
vector_db = FAISS.from_documents(
    chunks,
    embeddings  
)

query = "what is python?"
docs = vector_db.similarity_search(query, k=3)
print(docs[0].page_content)

from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer

model_id = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=50,
    pad_token_id = tokenizer.eos_token_id,
    return_full_text=False
)
llm = HuggingFacePipeline(pipeline=pipe)
from langchain_classic.chains  import RetrievalQA

retriever = vector_db.as_retriever()

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type = "stuff",
    retriever=retriever
)

answer = qa_chain.invoke({"query": "how many saveral data types  python supports?"})
print(answer["result"])

