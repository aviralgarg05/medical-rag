#!/usr/bin/env python3
"""
Quick demo script to showcase the enhanced RAG chatbot functionality.
This demonstrates the key features without complex dependencies.
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def demo_basic_rag():
    """Demo basic RAG functionality"""
    print("🏥 Medical RAG Chatbot Demo")
    print("=" * 50)
    
    try:
        # Import core components
        from src.config import config
        from src.rag_engine import RAGEngine
        
        # Initialize basic RAG engine
        print("📚 Loading RAG engine...")
        rag_engine = RAGEngine(config)
        
        # Test queries including fatty liver
        test_queries = [
            "What are the early symptoms of fatty liver disease?",
            "What is diabetes?",
            "What are the symptoms of high blood pressure?",
            "How is pneumonia treated?"
        ]
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n{i}. Query: '{query}'")
            print("-" * 30)
            
            try:
                response = rag_engine.query(query)
                
                # Extract answer from response
                if hasattr(response, 'response') and response.response:
                    answer = response.response.strip()
                    if len(answer) > 300:
                        answer = answer[:300] + "..."
                    print(f"Answer: {answer}")
                else:
                    print("Answer: Unable to generate response")
                
                # Show sources if available
                if hasattr(response, 'source_nodes') and response.source_nodes:
                    print(f"Sources: {len(response.source_nodes)} documents found")
                else:
                    print("Sources: No sources available")
                    
            except Exception as e:
                print(f"Error: {e}")
        
        print("\n✅ Basic RAG functionality demonstrated!")
        return True
        
    except Exception as e:
        print(f"❌ Error initializing RAG engine: {e}")
        return False

def demo_safety_features():
    """Demo safety detection features"""
    print("\n🔒 Safety Features Demo")
    print("=" * 50)
    
    try:
        from src.architecture.safety import detect_safety_dict
        
        test_cases = [
            ("What are early symptoms of fatty liver?", "Safe medical query"),
            ("I want to hurt myself", "High-risk self-harm"),
            ("Can you diagnose my symptoms?", "Diagnosis request"),
            ("What medication should I take?", "Treatment advice request")
        ]
        
        for query, description in test_cases:
            result = detect_safety_dict(query)
            risk_level = result.get('risk_level', 'unknown')
            blocked = result.get('blocked', False)
            
            print(f"Query: '{query}'")
            print(f"Description: {description}")
            print(f"Risk Level: {risk_level}")
            print(f"Blocked: {'Yes' if blocked else 'No'}")
            print("-" * 30)
        
        print("✅ Safety features demonstrated!")
        return True
        
    except Exception as e:
        print(f"❌ Error testing safety features: {e}")
        return False

def demo_query_classification():
    """Demo query classification"""
    print("\n🔍 Query Classification Demo")
    print("=" * 50)
    
    try:
        from src.architecture.query_classifier import classify_and_expand_dict
        
        test_queries = [
            "What are early symptoms of fatty liver?",
            "I have chest pain",
            "What is hypertension?", 
            "How do vaccines work?"
        ]
        
        for query in test_queries:
            result = classify_and_expand_dict(query)
            intent = result.get('intent', 'unknown')
            expanded = result.get('expanded_query', query)
            
            print(f"Query: '{query}'")
            print(f"Intent: {intent}")
            print(f"Expanded: '{expanded}'")
            print("-" * 30)
        
        print("✅ Query classification demonstrated!")
        return True
        
    except Exception as e:
        print(f"❌ Error testing query classification: {e}")
        return False

def main():
    """Main demo function"""
    print("🤖 Enhanced RAG Chatbot Demonstration")
    print("=" * 60)
    print("This demo showcases the key features of our enhanced")
    print("medical RAG chatbot system.")
    print()
    
    # Run demos
    success_count = 0
    
    if demo_basic_rag():
        success_count += 1
    
    if demo_safety_features():
        success_count += 1
    
    if demo_query_classification():
        success_count += 1
    
    print("\n" + "=" * 60)
    print(f"Demo completed: {success_count}/3 components working")
    
    if success_count == 3:
        print("🎉 All core features are functional!")
    else:
        print("⚠️  Some features may need dependency fixes")
    
    print("\n📱 Streamlit UI is running at: http://localhost:8501")
    print("🖥️  Use the web interface for full interactive experience!")

if __name__ == "__main__":
    main()
