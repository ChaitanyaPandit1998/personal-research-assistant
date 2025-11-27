from dotenv import load_dotenv
load_dotenv(dotenv_path=".env", override=True)
import os
from app import ResearchAgent

# Complete example with mock implementation
def main():
    """Example usage of the integrated research agent"""
    
    # Initialize (you'll need real API keys)
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "your-tavily-key")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-openai-key")
    
    agent = ResearchAgent(
        tavily_api_key=TAVILY_API_KEY,
        openai_api_key=OPENAI_API_KEY,
        local_docs_dir="/Users/chaitanya/Development/AI/personal-research-assistant-with-document-generation/my_documents"
    )
    
    # Example questions that would be routed differently
    questions = [
        # Should route to WEB
        # "What are the latest developments in machine learning ? Search web and the local files",
        
        # Should route to LOCAL
        "Summarize the main points from my project notes",
        
        # Should route to BOTH
        # "Compare my research findings with current industry trends in RAG systems"
    ]
    
    # Research each question
    for question in questions:
        result = agent.research(question)
        
        print(f"\n{'='*80}")
        print("FINAL ANSWER:")
        print(f"{'='*80}")
        print(result['answer'])
        
        print(f"\n{'='*80}")
        print("METADATA:")
        print(f"{'='*80}")
        print(f"Used Web: {result.get('used_web', False)}")
        print(f"Used Local: {result.get('used_local', False)}")
        
        if result.get('sources'):
            print(f"\n{'='*80}")
            print("SOURCES:")
            print(f"{'='*80}")
            
            sources = result['sources']
            if isinstance(sources, dict):
                if sources.get('web_sources'):
                    print("\nWeb Sources:")
                    for src in sources['web_sources']:
                        print(f"  • {src.get('title', 'Unknown')}: {src.get('url', '')}")
                
                if sources.get('local_sources'):
                    print("\nLocal Sources:")
                    for src in sources['local_sources']:
                        print(f"  • {src.get('filename', 'Unknown')}")
            else:
                for src in sources:
                    if 'url' in src:
                        print(f"  • [WEB] {src.get('title', 'Unknown')}")
                    else:
                        print(f"  • [LOCAL] {src.get('filename', 'Unknown')}")


if __name__ == "__main__":
    main()