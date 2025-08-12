from RAG import AdaptiveRAGSystem


#--------------------------------------------------------------#
def main():
        
    

    # Initialize system
    rag_system = AdaptiveRAGSystem()

    # Example queries
    test_queries = ["Considering the details in this invoice of the client Lee and Sons with tax id;929-86-0601, if the VAT percentage were to increase from 10% to 15% while keeping the net worth constant, what would be the new VAT amount and the updated gross worth for this invoice, and by how much would the total gross worth increase compared to the original gross worth stated?"]

    for query in test_queries:
        print(f"\n{'='*50}")
        print(f"Processing: {query}")
        print(f"{'='*50}")
        
        result = rag_system.process_query(query)
        
        print(f"\nFinal Answer:\n{result['final_answer']}")
        print(f"\nEvaluation Score: {result['evaluation']['overall_score']}/10")
        print(f"Iterations: {result['iterations']}")
        print(f"Strategy: {result['retrieval_strategy']}")

if __name__ == "__main__":
    main()