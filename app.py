"""
Integrated Research Agent
Combines Tavily web search and MCP local file system for comprehensive research
"""

import os
from typing import Dict, Any, List, Optional
from enum import Enum

# Import both RAG systems
from utils.TavilyRAG import TavilyRAG
from utils.MCPFileSystemRAG import MCPFileSystemRAG

from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langsmith import traceable

class SourceType(Enum):
    """Types of information sources"""
    WEB = "web"
    LOCAL = "local"
    BOTH = "both"


class ResearchAgent:
    """
    Intelligent agent that decides when to use web search vs local files
    and synthesizes information from both sources
    """
    
    def __init__(
        self,
        tavily_api_key: str,
        openai_api_key: str,
        local_docs_dir: str = "./my_documents"
    ):
        """
        Initialize the research agent
        
        Args:
            tavily_api_key: Tavily API key
            openai_api_key: OpenAI API key
            local_docs_dir: Directory containing local documents
        """
        # Initialize both RAG systems
        self.web_rag = TavilyRAG(tavily_api_key, openai_api_key)
        self.local_rag = MCPFileSystemRAG(openai_api_key, local_docs_dir)
        
        self.llm = ChatOpenAI(
            model="gpt-4",
            temperature=0,
            openai_api_key=openai_api_key
        )
        
        # Router LLM to decide which source to use
        self.router_llm = ChatOpenAI(
            model="gpt-4",
            temperature=0,
            openai_api_key=openai_api_key
        )

    @traceable(
        name="route_query",
        run_type="llm",
        metadata={"component": "router", "purpose": "source_selection"}
    )
    def route_query(self, question: str) -> SourceType:
        """
        Determine which source(s) to use for answering the question
        
        Args:
            question: User's question
            
        Returns:
            SourceType indicating which source to use
        """
        routing_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a routing assistant that determines which information source to use.
            
Analyze the user's question and decide:
- "web": Use web search if the question asks about current events, latest information, general knowledge, or anything happening in the world
- "local": Use local documents if the question explicitly mentions "my documents", "my notes", "my files", or asks about personal/company information
- "both": Use both sources if the question asks to compare personal data with external information, or requires both perspectives

Return ONLY one word: "web", "local", or "both"."""),
            ("user", "Question: {question}")
        ])
        
        chain = routing_prompt | self.router_llm | StrOutputParser()
        decision = chain.invoke({"question": question}).strip().lower()
        
        if "local" in decision:
            return SourceType.LOCAL
        elif "both" in decision:
            return SourceType.BOTH
        else:
            return SourceType.WEB
    
    @traceable(
        name="query_web_source",
        run_type="retriever",
        metadata={"component": "web_search", "source": "tavily"}
    )
    def query_web(self, question: str) -> Dict[str, Any]:
        """Query web sources using Tavily"""
        print("🌐 Searching web sources...")
        result = self.web_rag.search_and_query(
            search_query=question,
            question=question,
            max_results=5
        )
        return result
    
    @traceable(
        name="query_local_source",
        run_type="retriever",
        metadata={"component": "local_files", "source": "mcp"}
    )
    def query_local(self, question: str) -> Dict[str, Any]:
        """Query local documents using MCP"""
        print("📁 Searching local documents...")
        result = self.local_rag.query(question)
        return result
        
    @traceable(
        name="synthesize_multi_source",
        run_type="llm",
        metadata={"component": "synthesis", "purpose": "multi_source_combination"}
    )
    def synthesize_results(
        self,
        question: str,
        web_result: Optional[Dict[str, Any]] = None,
        local_result: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Synthesize information from multiple sources
        
        Args:
            question: Original question
            web_result: Results from web search
            local_result: Results from local documents
            
        Returns:
            Synthesized answer with all sources
        """
        synthesis_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a research assistant synthesizing information from multiple sources.
            
Create a comprehensive answer that:
1. Combines relevant information from all provided sources
2. Clearly indicates which information comes from web sources vs local documents
3. Highlights any interesting connections or contrasts between the sources
4. Cites sources appropriately

Format your response with clear sections if using both web and local sources."""),
            ("user", """Question: {question}

Web Sources Answer:
{web_answer}

Local Documents Answer:
{local_answer}

Please synthesize a comprehensive answer.""")
        ])
        
        web_answer = web_result.get('answer', 'No web information available.') if web_result else 'Not searched.'
        local_answer = local_result.get('answer', 'No local information available.') if local_result else 'Not searched.'
        
        chain = synthesis_prompt | self.llm | StrOutputParser()
        synthesized_answer = chain.invoke({
            "question": question,
            "web_answer": web_answer,
            "local_answer": local_answer
        })
        
        # Combine sources
        all_sources = {
            "web_sources": web_result.get('sources', []) if web_result else [],
            "local_sources": local_result.get('sources', []) if local_result else []
        }
        
        return {
            "answer": synthesized_answer,
            "sources": all_sources,
            "used_web": web_result is not None,
            "used_local": local_result is not None
        }
    
    @traceable(
        name="research_query_pipeline",
        run_type="chain",
        metadata={"component": "full_pipeline", "purpose": "end_to_end_research"}
    )
    def research(self, question: str) -> Dict[str, Any]:
        """
        Main research method - routes query and synthesizes results
        
        Args:
            question: User's question
            
        Returns:
            Complete research results
        """
        print(f"\n{'='*80}")
        print(f"RESEARCH QUERY: {question}")
        print(f"{'='*80}\n")
        
        # Step 1: Route the query
        source_type = self.route_query(question)
        print(f"🤔 Decision: Use {source_type.value} source(s)\n")
        
        # Step 2: Query appropriate sources
        web_result = None
        local_result = None
        
        if source_type in [SourceType.WEB, SourceType.BOTH]:
            web_result = self.query_web(question)
        
        if source_type in [SourceType.LOCAL, SourceType.BOTH]:
            local_result = self.query_local(question)
        
        # Step 3: Synthesize if using multiple sources
        if source_type == SourceType.BOTH:
            print("\n🔄 Synthesizing information from multiple sources...")
            result = self.synthesize_results(question, web_result, local_result)
        elif source_type == SourceType.WEB:
            result = web_result
            result['used_web'] = True
            result['used_local'] = False
        else:  # LOCAL
            result = local_result
            result['used_web'] = False
            result['used_local'] = True
        
        return result
    
    @traceable(
        name="batch_research_pipeline",
        run_type="chain",
        metadata={"component": "batch_processing", "purpose": "multiple_queries"}
    )
    def batch_research(self, questions: List[str]) -> List[Dict[str, Any]]:
        """
        Research multiple questions
        
        Args:
            questions: List of questions
            
        Returns:
            List of research results
        """
        results = []
        for i, question in enumerate(questions, 1):
            print(f"\n\n{'#'*80}")
            print(f"QUESTION {i}/{len(questions)}")
            print(f"{'#'*80}")
            result = self.research(question)
            results.append(result)
        return results