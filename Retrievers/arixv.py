
from langchain_arxiv import ArxivRetriever

# Create Retriever
retriever = ArxivRetriever(k=2)

# Query arXiv
docs = retriever.invoke("Machine Learning")

# Print results
for i, doc in enumerate(docs):
    print(f"\nResult {i+1}:")
    print(f"Title: {doc.metadata['title']}")
    print(f"Authors: {doc.metadata['authors']}")
    print(f"Summary: {doc.page_content[:500]}")
