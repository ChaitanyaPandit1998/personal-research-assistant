"""
MCP Local File System RAG Implementation
This module implements RAG for local documents using MCP protocol
"""

import os
from typing import List, Dict, Any, Optional
from pathlib import Path
from dataclasses import dataclass
import json

# Required installations:
# pip install langchain-community langchain-openai chromadb pypdf python-docx
# pip install mcp

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.schema import Document
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    Docx2txtLoader,
    UnstructuredMarkdownLoader
)


@dataclass
class LocalDocument:
    """Structure for local documents"""
    filepath: str
    filename: str
    content: str
    file_type: str
    size: int


class MCPFileSystemRAG:
    """RAG system for local file system using MCP protocol concepts"""
    
    SUPPORTED_EXTENSIONS = {
        '.txt': TextLoader,
        '.pdf': PyPDFLoader,
        '.docx': Docx2txtLoader,
        '.md': UnstructuredMarkdownLoader,
    }
    
    def __init__(
        self,
        openai_api_key: str,
        base_directory: str = "./documents",
        persist_directory: str = "./chroma_db_local"
    ):
        """
        Initialize MCP File System RAG
        
        Args:
            openai_api_key: OpenAI API key
            base_directory: Root directory to search documents
            persist_directory: Directory to persist vector store
        """
        self.base_directory = Path(base_directory)
        print(f"Directory exists: {self.base_directory.exists()}")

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
        self.indexed_files = []
        
        # Create base directory if it doesn't exist
        self.base_directory.mkdir(parents=True, exist_ok=True)
        
    def list_files(
        self,
        directory: Optional[str] = None,
        recursive: bool = True
    ) -> List[Path]:
        """
        List all supported files in directory (MCP-style file listing)
        
        Args:
            directory: Specific directory to search (None = base_directory)
            recursive: Whether to search recursively
            
        Returns:
            List of file paths
        """
        search_dir = Path(directory) if directory else self.base_directory
        files = []
        
        if recursive:
            for ext in self.SUPPORTED_EXTENSIONS.keys():
                files.extend(search_dir.rglob(f"*{ext}"))
        else:
            for ext in self.SUPPORTED_EXTENSIONS.keys():
                files.extend(search_dir.glob(f"*{ext}"))
        
        return sorted(files)
    
    def read_file(self, filepath: str) -> Optional[LocalDocument]:
        """
        Read a single file (MCP-style file reading)
        
        Args:
            filepath: Path to file
            
        Returns:
            LocalDocument object or None
        """
        path = Path(filepath)
        
        if not path.exists():
            print(f"File not found: {filepath}")
            return None
        
        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            print(f"Unsupported file type: {ext}")
            return None
        
        try:
            loader_class = self.SUPPORTED_EXTENSIONS[ext]
            loader = loader_class(str(path))
            documents = loader.load()
            
            content = "\n".join([doc.page_content for doc in documents])
            
            return LocalDocument(
                filepath=str(path),
                filename=path.name,
                content=content,
                file_type=ext,
                size=path.stat().st_size
            )
        except Exception as e:
            print(f"Error reading file {filepath}: {e}")
            return None
    
    def index_directory(
        self,
        directory: Optional[str] = None,
        recursive: bool = True
    ) -> int:
        """
        Index all documents in a directory
        
        Args:
            directory: Directory to index (None = base_directory)
            recursive: Whether to search recursively
            
        Returns:
            Number of documents indexed
        """
        files = self.list_files(directory, recursive)
        print(f"Found {len(files)} files to index")
        
        all_documents = []
        self.indexed_files = []
        
        for filepath in files:
            print(f"Processing: {filepath.name}")
            local_doc = self.read_file(str(filepath))
            
            if local_doc:
                # Create LangChain Document
                doc = Document(
                    page_content=local_doc.content,
                    metadata={
                        "filepath": local_doc.filepath,
                        "filename": local_doc.filename,
                        "file_type": local_doc.file_type,
                        "size": local_doc.size,
                        "source": "local"
                    }
                )
                all_documents.append(doc)
                self.indexed_files.append(local_doc.filepath)
        
        if not all_documents:
            print("No documents to index")
            return 0
        
        # Split documents
        chunks = self.text_splitter.split_documents(all_documents)
        print(f"✓ Created {len(chunks)} chunks from {len(all_documents)} documents")
        
        # Create or update vector store
        if self.vectorstore is None:
            self.vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                persist_directory=self.persist_directory
            )
        else:
            self.vectorstore.add_documents(chunks)
        
        print(f"✓ Indexed {len(all_documents)} documents")
        return len(all_documents)
    
    def search_files(
        self,
        query: str,
        k: int = 4
    ) -> List[Dict[str, Any]]:
        """
        Search indexed documents semantically
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of relevant document chunks with metadata
        """
        if not self.vectorstore:
            print("No documents indexed. Indexing documents ...")
            self.index_directory(recursive=True)
        
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        
        search_results = []
        for doc, score in results:
            search_results.append({
                "content": doc.page_content,
                "filename": doc.metadata.get('filename', 'Unknown'),
                "filepath": doc.metadata.get('filepath', ''),
                "score": float(score)
            })
        
        return search_results
    
    def query(
        self,
        question: str,
        k: int = 4
    ) -> Dict[str, Any]:
        """
        Query local documents
        
        Args:
            question: User question
            k: Number of relevant chunks to retrieve
            
        Returns:
            Dictionary with answer and sources
        """
        if not self.vectorstore:
            print("No documents indexed. Indexing documents ...")
            self.index_directory(recursive=True)
        
        # Create custom prompt
        prompt_template = """You are a helpful assistant with access to the user's local documents. 
Use the following pieces of context from their personal files to answer the question.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Always mention which file(s) you're referring to.

Context from local files:
{context}

Question: {question}

Answer with file references:"""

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
        seen_files = set()
        for doc in result.get('source_documents', []):
            filename = doc.metadata.get('filename', 'Unknown')
            if filename not in seen_files:
                sources.append({
                    "filename": filename,
                    "filepath": doc.metadata.get('filepath', ''),
                    "file_type": doc.metadata.get('file_type', ''),
                    "content_snippet": doc.page_content[:200] + "..."
                })
                seen_files.add(filename)
        
        return {
            "answer": result['result'],
            "sources": sources,
            "indexed_files_count": len(self.indexed_files)
        }
    
    def get_file_info(self, filename: str) -> Optional[Dict[str, Any]]:
        """
        Get information about a specific file (MCP-style resource info)
        
        Args:
            filename: Name of the file
            
        Returns:
            File information dictionary
        """
        for filepath in self.indexed_files:
            if Path(filepath).name == filename:
                path = Path(filepath)
                return {
                    "filename": path.name,
                    "filepath": str(path),
                    "size": path.stat().st_size,
                    "extension": path.suffix,
                    "modified": path.stat().st_mtime
                }
        return None
    
    def list_indexed_files(self) -> List[str]:
        """
        List all currently indexed files
        
        Returns:
            List of indexed file paths
        """
        return self.indexed_files