"""
RAG Implementation with Tavily Search
This module implements web-based RAG using Tavily API for research
"""

import os
from typing import List, Dict, Any
from dataclasses import dataclass
import json

# Required installations:
# pip install tavily-python langchain-community langchain-openai chromadb langchain

from tavily import TavilyClient
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.schema import Document
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langsmith import traceable


@dataclass
class SearchResult:
    """Structure for Tavily search results"""
    title: str
    url: str
    content: str
    score: float


class TavilyRAG:
    """RAG system using Tavily for web search"""
    
    def __init__(
        self,
        tavily_api_key: str,
        openai_api_key: str,
        persist_directory: str = "./chroma_db_tavily"
    ):
        """
        Initialize Tavily RAG system
        
        Args:
            tavily_api_key: Tavily API key
            openai_api_key: OpenAI API key
            persist_directory: Directory to persist vector store
        """
        self.tavily_client = TavilyClient(api_key=tavily_api_key)
        self.embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
        self.llm = ChatOpenAI(
            model="gpt-4",
            temperature=0,
            openai_api_key=openai_api_key
        )
        self.persist_directory = persist_directory
        self.vectorstore = None
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
    
    @traceable(
        name="tavily_web_search",
        run_type="retriever",
        metadata={"component": "web_search", "source": "tavily"}
    )    
    def search_web(
        self,
        query: str,
        max_results: int = 5,
        search_depth: str = "advanced"
    ) -> List[SearchResult]:
        """
        Search web using Tavily
        
        Args:
            query: Search query
            max_results: Maximum number of results
            search_depth: 'basic' or 'advanced'
            
        Returns:
            List of SearchResult objects
        """
        try:
            # Perform Tavily search
            response = self.tavily_client.search(
                query=query,
                max_results=max_results,
                search_depth=search_depth,
                include_answer=True,
                include_raw_content=False
            )
            
            # Parse results
            search_results = []
            for result in response.get('results', []):
                search_results.append(SearchResult(
                    title=result.get('title', ''),
                    url=result.get('url', ''),
                    content=result.get('content', ''),
                    score=result.get('score', 0.0)
                ))
            
            print(f"✓ Found {len(search_results)} results from Tavily")
            return search_results
            
        except Exception as e:
            print(f"Error searching with Tavily: {e}")
            return []
    
    @traceable(
        name="create_vectorstore",
        run_type="embedding",
        metadata={"component": "vectorstore", "database": "chroma"}
    )
    def create_vectorstore(self, search_results: List[SearchResult]) -> None:
        """
        Create vector store from search results
        
        Args:
            search_results: List of SearchResult objects
        """
        # Convert to LangChain Documents
        documents = []
        for result in search_results:
            doc = Document(
                page_content=result.content,
                metadata={
                    "title": result.title,
                    "url": result.url,
                    "score": result.score,
                    "source": "web"
                }
            )
            documents.append(doc)
        
        # Split documents into chunks
        chunks = self.text_splitter.split_documents(documents)
        print(f"✓ Split into {len(chunks)} chunks")
        
        # Create vector store
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        print(f"✓ Created vector store with {len(chunks)} chunks")
    
    @traceable(
        name="tavily_rag_query",
        run_type="chain",
        metadata={"component": "rag_pipeline", "source": "web"}
    )
    def query(self, question: str, k: int = 4) -> Dict[str, Any]:
        """
        Query the RAG system
        
        Args:
            question: User question
            k: Number of relevant chunks to retrieve
            
        Returns:
            Dictionary with answer and sources
        """
        if not self.vectorstore:
            return {
                "answer": "No documents indexed. Please search first.",
                "sources": []
            }
        
        # Create custom prompt
        prompt_template = """You are a helpful research assistant. Use the following pieces of context from web sources to answer the question. 
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Always cite the sources you use by mentioning the URL.

Context:
{context}

Question: {question}

Answer with citations:"""

        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        # Create retrieval QA chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(search_kwargs={"k": k}),
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )
        
        # Get answer
        result = qa_chain.invoke({"query": question})
        
        # Extract sources
        sources = []
        for doc in result.get('source_documents', []):
            sources.append({
                "title": doc.metadata.get('title', 'Unknown'),
                "url": doc.metadata.get('url', ''),
                "content_snippet": doc.page_content[:200] + "..."
            })
        
        return {
            "answer": result['result'],
            "sources": sources
        }
    
    @traceable(
        name="search_and_query_pipeline",
        run_type="chain",
        metadata={"component": "full_pipeline", "source": "web"}
    )
    def search_and_query(
        self,
        search_query: str,
        question: str,
        max_results: int = 5
    ) -> Dict[str, Any]:
        """
        Convenience method: search web and answer question
        
        Args:
            search_query: Query for web search
            question: Question to answer
            max_results: Max search results
            
        Returns:
            Dictionary with answer and sources
        """
        print(f"\n🔍 Searching web for: '{search_query}'")
        search_results = self.search_web(search_query, max_results)
        
        if not search_results:
            return {
                "answer": "No results found from web search.",
                "sources": []
            }
        
        print(f"\n📚 Creating vector store...")
        self.create_vectorstore(search_results)
        
        print(f"\n💭 Answering question: '{question}'")
        result = self.query(question)
        
        return result


# Example usage
if __name__ == "__main__":
    # Initialize
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "your-tavily-key")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-openai-key")
    
    rag = TavilyRAG(
        tavily_api_key=TAVILY_API_KEY,
        openai_api_key=OPENAI_API_KEY
    )
    
    # Example 1: Search and query in one step
    result = rag.search_and_query(
        search_query="latest developments in RAG systems 2024",
        question="What are the recent improvements in RAG systems?",
        max_results=5
    )
    
    print("\n" + "="*80)
    print("ANSWER:")
    print("="*80)
    print(result['answer'])
    print("\n" + "="*80)
    print("SOURCES:")
    print("="*80)
    for i, source in enumerate(result['sources'], 1):
        print(f"\n{i}. {source['title']}")
        print(f"   URL: {source['url']}")
        print(f"   Snippet: {source['content_snippet']}")
    
    # Example 2: Separate search and multiple queries
    print("\n\n" + "="*80)
    print("EXAMPLE 2: Multiple questions on same search")
    print("="*80)
    
    search_results = rag.search_web("Python async programming best practices", max_results=5)
    rag.create_vectorstore(search_results)
    
    questions = [
        "What are the benefits of async programming in Python?",
        "What are common mistakes with asyncio?"
    ]
    
    for q in questions:
        print(f"\nQ: {q}")
        result = rag.query(q)
        print(f"A: {result['answer']}\n")