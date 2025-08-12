import os
import json
import re
from typing import List, Dict, Any, Optional, Tuple, Literal
from pydantic import BaseModel, Field
from enum import Enum
import chromadb
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain.tools import tool
from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv
import nltk
from nltk.corpus import wordnet
from collections import defaultdict, Counter
import math
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
from langchain_core.runnables import Runnable
from langchain.retrievers import EnsembleRetriever, BM25Retriever
from langchain.schema import Document


load_dotenv()

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

client = chromadb.PersistentClient(path="/kaggle/working/chroma_db")
collection = client.get_or_create_collection(name="collection_test")

# ==============================================================================
# CONFIGURATION & MODELS
# ==============================================================================
llm = ChatOpenAI(temperature=0, model="gpt-4o")
json_llm = ChatOpenAI(
    temperature=0, model="gpt-4o", 
    model_kwargs={"response_format": {"type": "json_object"}}
)
rag_llm =ChatOpenAI(model="o3")
embeddings_model = OpenAIEmbeddings(model='text-embedding-3-small')

class QueryComplexity(str, Enum):
    SIMPLE = "simple"
    MEDIUM = "medium"
    COMPLEX = "complex"

class QueryAnalysis(BaseModel):
    complexity: QueryComplexity = Field(..., description="Complexity level of the query")
    main_intent: str = Field(..., description="Primary intent of the query")
    sub_queries: List[str] = Field(default=[], description="Sub-queries if decomposition is needed")
    suggested_k: int = Field(..., description="Suggested number of documents to retrieve (1-20)")
    query_type: str = Field(..., description="Type of query (factual, conceptual, analytical)")
    reasoning: str = Field(..., description="Explanation of the analysis")

class QueryExpansion(BaseModel):
    original_query: str = Field(..., description="Original query")
    expanded_terms: List[str] = Field(..., description="Additional terms for expansion")
    semantic_variants: List[str] = Field(..., description="Semantic variants of query terms")
    context_terms: List[str] = Field(..., description="Context-specific terms")
    final_expanded_query: str = Field(..., description="Final expanded query")

class RetrievalResult(BaseModel):
    documents: List[Dict[str, Any]] = Field(..., description="Retrieved documents")
    total_found: int = Field(..., description="Total number of documents found")
    retrieval_strategy: str = Field(..., description="Strategy used for retrieval")
    bm25_scores: List[float] = Field(default=[], description="BM25 scores for documents")
    semantic_scores: List[float] = Field(default=[], description="Semantic similarity scores")
    combined_scores: List[float] = Field(default=[], description="Combined hybrid scores")

class ResponseEvaluation(BaseModel):
    completeness_score: int = Field(..., description="Score 1-10 for answer completeness")
    accuracy_score: int = Field(..., description="Score 1-10 for answer accuracy")
    relevance_score: int = Field(..., description="Score 1-10 for answer relevance")
    overall_score: int = Field(..., description="Overall score 1-10")
    feedback: str = Field(..., description="Detailed feedback and suggestions")
    needs_refinement: bool = Field(..., description="Whether the answer needs refinement")


# ==============================================================================
# HYBRID RETRIEVAL SYSTEM WITH LANGCHAIN ENSEMBLE RETRIEVER
# ==============================================================================
class HybridRetriever:
    def __init__(self, collection, embeddings_model):
        self.collection = collection
        self.embeddings_model = embeddings_model
        self.bm25_index = None
        self.documents = []
        self.metadatas = []
        self.langchain_documents = []
        self.bm25_retriever = None
        self.semantic_retriever = None
        self.ensemble_retriever = None
        self._build_retrievers()

    def _build_retrievers(self):
        """Build BM25 and semantic retrievers, then create ensemble"""
        try:
            print("Starting to build retrievers...")
            
            # Get all documents
            all_results = self.collection.get(include=["documents", "metadatas"])
            print(f"Retrieved {len(all_results.get('documents', []))} documents from collection")
            
            self.documents = all_results['documents']
            self.metadatas = all_results['metadatas']
            
            # Check if we have any documents
            if not self.documents:
                print("No documents found in collection!")
                return
            
            # Convert to LangChain Document format
            self.langchain_documents = []
            for i, (doc, metadata) in enumerate(zip(self.documents, self.metadatas)):
                if doc:  # Only add non-empty documents
                    langchain_doc = Document(
                        page_content=str(doc),  # Ensure string format
                        metadata=metadata or {}
                    )
                    self.langchain_documents.append(langchain_doc)
                else:
                    print(f"Warning: Empty document at index {i}")
            
            print(f"Created {len(self.langchain_documents)} LangChain documents")
            
            if not self.langchain_documents:
                print("No valid documents to build retrievers!")
                return
            
            # Build BM25 retriever
            print("Building BM25 retriever...")
            self.bm25_retriever = BM25Retriever.from_documents(self.langchain_documents)
            self.bm25_retriever.k = 10  # Set default k
            print("BM25 retriever built successfully")
            
            # Build semantic retriever wrapper
            print("Building semantic retriever...")
            self.semantic_retriever = SemanticRetrieverWrapper(
                collection=self.collection,
                embeddings_model=self.embeddings_model
            )
            print("Semantic retriever built successfully")
            
            # Create ensemble retriever
            print("Creating ensemble retriever...")
            self.ensemble_retriever = EnsembleRetriever(
                retrievers=[self.bm25_retriever, self.semantic_retriever],
                weights=[0.3, 0.7]  # Default: 30% BM25, 70% semantic
            )
            print("Ensemble retriever created successfully")
            
            print(f"Built ensemble retriever with {len(self.documents)} documents")
            
        except Exception as e:
            print(f"Error building retrievers: {e}")
            import traceback
            traceback.print_exc()  # Print full traceback for debugging
            self.ensemble_retriever = None

    def retrieve_hybrid(self, query: str, expanded_query: str, k: int = 5, 
                       alpha: float = 0.7, metadata_context: Optional[Dict] = None):
        """Hybrid retrieval using LangChain EnsembleRetriever"""
        
        if not self.ensemble_retriever:
            print("EnsembleRetriever not available, falling back to semantic search")
            print("Attempting to rebuild retrievers...")
            self._build_retrievers()  # Try to rebuild
            
            if not self.ensemble_retriever:
                print("Still no EnsembleRetriever, using semantic fallback")
                semantic_docs, semantic_scores = self._semantic_retrieval(query, k)
                return RetrievalResult(
                    documents=semantic_docs,
                    total_found=len(semantic_docs),
                    retrieval_strategy="semantic_fallback",
                    semantic_scores=semantic_scores
                )
        
        try:
            # Update ensemble weights based on alpha
            self.ensemble_retriever.weights = [1-alpha, alpha]
            
            # Set k for both retrievers
            if hasattr(self.bm25_retriever, 'k'):
                self.bm25_retriever.k = k * 2  # Get more candidates for better ensemble
            if hasattr(self.semantic_retriever, 'k'):
                self.semantic_retriever.k = k * 2
            
            # Get results from ensemble retriever
            langchain_results = self.ensemble_retriever.get_relevant_documents(
                query=expanded_query  # Use expanded query for BM25 benefit
            )
            
            # Limit to k results
            langchain_results = langchain_results[:k]
            
            # Convert back to our format
            combined_results = self._convert_langchain_results(langchain_results)
            
            # Apply metadata-based reranking if context provided
            if metadata_context:
                combined_results = self._metadata_rerank_results(combined_results, metadata_context)
            
            return RetrievalResult(
                documents=combined_results[:k],  # Ensure we return exactly k documents
                total_found=len(combined_results),
                retrieval_strategy=f"ensemble_alpha{alpha}_k{k}",
                combined_scores=[doc.get('combined_score', 0) for doc in combined_results[:k]]
            )
            
        except Exception as e:
            print(f"Error in ensemble retrieval: {e}")
            import traceback
            traceback.print_exc()
            # Fallback to semantic search
            semantic_docs, semantic_scores = self._semantic_retrieval(query, k)
            return RetrievalResult(
                documents=semantic_docs,
                total_found=len(semantic_docs),
                retrieval_strategy="semantic_fallback",
                semantic_scores=semantic_scores
            )

    def _convert_langchain_results(self, langchain_results: List[Document]) -> List[Dict]:
        """Convert LangChain Document results to our format"""
        converted_results = []
        
        for i, doc in enumerate(langchain_results):
            converted_doc = {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "rank": i + 1,
                "combined_score": 1.0 - (i * 0.1)  # Simple scoring based on rank
            }
            converted_results.append(converted_doc)
            
        return converted_results

    def _semantic_retrieval(self, query: str, k: int) -> Tuple[List[Dict], List[float]]:
        """Semantic retrieval using embeddings"""
        try:
            query_embedding = self.embeddings_model.embed_query(query)
            
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                include=["documents", "metadatas", "distances"]
            )
            
            documents = []
            scores = []
            
            for i, (doc, metadata, distance) in enumerate(zip(
                results['documents'][0], 
                results['metadatas'][0], 
                results['distances'][0]
            )):
                similarity = 1 - distance
                documents.append({
                    "content": doc,
                    "metadata": metadata or {},
                    "similarity_score": similarity,
                    "rank": i + 1
                })
                scores.append(similarity)
                
            return documents, scores
        except Exception as e:
            print(f"Error in semantic retrieval: {e}")
            return [], []

    def _metadata_rerank_results(self, results: List[Dict], metadata_context: Dict) -> List[Dict]:
        """Rerank results based on metadata VALUES context (not just keys)"""
        
        # Calculate metadata relevance scores based on VALUE matching
        for doc in results:
            metadata_score = 0
            doc_metadata = doc.get('metadata', {})
            
            # Check each metadata key in our context
            for key, expected_values in metadata_context.items():
                if key in doc_metadata:
                    doc_value = str(doc_metadata[key])
                    
                    # Exact match gets highest score
                    if doc_value in expected_values:
                        metadata_score += 1.0
                    else:
                        # Partial match for string values
                        for expected_val in expected_values:
                            if isinstance(expected_val, str) and len(expected_val) > 3:
                                if expected_val.lower() in doc_value.lower():
                                    metadata_score += 0.5
                                    break
                                elif doc_value.lower() in expected_val.lower():
                                    metadata_score += 0.3
                                    break
                    
                    # Special handling for hierarchical_path_readable
                    if key == "hierarchical_path_readable":
                        # Give extra weight to documents with similar path structure
                        for expected_val in expected_values:
                            if isinstance(expected_val, str) and ">" in expected_val:
                                path_parts = expected_val.split(">")
                                for part in path_parts:
                                    if part.strip().lower() in doc_value.lower():
                                        metadata_score += 0.2
            
            # Boost score based on metadata relevance
            current_score = doc.get('combined_score', 0)
            # Normalize metadata score and add as boost
            metadata_boost = min(metadata_score * 0.1, 0.3)  # Cap at 30% boost
            doc['combined_score'] = current_score + metadata_boost
            doc['metadata_boost'] = metadata_boost  # Track the boost for debugging
        
        # Re-sort by updated score
        results.sort(key=lambda x: x.get('combined_score', 0), reverse=True)
        
        return results
    

    def update_weights(self, alpha: float):
        """Update ensemble weights"""
        if self.ensemble_retriever:
            self.ensemble_retriever.weights = [1-alpha, alpha]


# ==============================================================================
# SEMANTIC RETRIEVER WRAPPER FOR LANGCHAIN COMPATIBILITY
# ==============================================================================
class SemanticRetrieverWrapper(Runnable):
    def __init__(self, collection, embeddings_model):
        self.collection = collection
        self.embeddings_model = embeddings_model
        self.k = 10  # Default number of documents to retrieve

    def invoke(self, query, config=None):
        """Retrieve documents based on semantic similarity."""
        try:
            query_embedding = self.embeddings_model.embed_query(query)
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=self.k,
                include=["documents", "metadatas", "distances"]
            )
            documents = [
                Document(
                    page_content=doc,
                    metadata=meta or {}
                )
                for doc, meta in zip(results["documents"][0], results["metadatas"][0])
            ]
            return documents
        except Exception as e:
            print(f"Error in semantic retrieval: {e}")
            return []

    def get_relevant_documents(self, query):
        """Compatibility method for retriever interface."""
        return self.invoke(query)
# ==============================================================================
# QUERY EXPANSION ENGINE
# ==============================================================================
class QueryExpansionEngine:
    def __init__(self, collection):
        self.collection = collection
        self.expansion_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a query expansion expert. Expand the user's query to improve retrieval results.

EXPANSION STRATEGIES:
1. Add synonyms and related terms
2. Include domain-specific terminology
3. Add context-aware terms based on the query type
4. Maintain query intent while broadening scope

GUIDELINES:
- Keep original query terms with highest weight
- Add 3-5 expansion terms maximum
- Consider the document domain and context
- Avoid over-expansion that might dilute intent

Your response must be valid JSON matching the schema."""),
            ("human", "Expand this query: {query}\n\nQuery type: {query_type}\nDomain context: {domain_context}\n\nSchema: {schema}")
        ])
        self.chain = self.expansion_prompt | json_llm | JsonOutputParser()

    def expand_query(self, query: str, query_type: str = "general") -> QueryExpansion:
        """Expand query using multiple strategies"""
        
        # Get domain context from collection
        domain_context = self._get_domain_context()
        
        # LLM-based expansion
        result = self.chain.invoke({
            "query": query,
            "query_type": query_type,
            "domain_context": domain_context,
            "schema": json.dumps(QueryExpansion.model_json_schema(), indent=2)
        })
        
        expansion = QueryExpansion(**result)
        
        # Add WordNet synonyms
        wordnet_synonyms = self._get_wordnet_synonyms(query)
        expansion.expanded_terms.extend(wordnet_synonyms)
        
        # Remove duplicates and limit terms
        expansion.expanded_terms = list(set(expansion.expanded_terms))[:5]
        expansion.semantic_variants = list(set(expansion.semantic_variants))[:3]
        expansion.context_terms = list(set(expansion.context_terms))[:3]
        
        return expansion



    def _get_domain_context(self) -> str:

        """Extract domain context from collection metadata using FIXED metadata keys"""
        # Fixed metadata keys that we know exist in the collection
        FIXED_METADATA_KEYS = [
            "document_source", 
            "document_title", 
            "hierarchical_path_readable", 
            "data_type", 
            "source_filename"
        ]
        
        try:
            # Get larger sample to better understand the domain
            sample_results = self.collection.get(limit=50, include=["metadatas"])
            metadata_values = {key: [] for key in FIXED_METADATA_KEYS}
            
            # Collect values for each fixed metadata key
            for metadata in sample_results['metadatas']:
                if metadata:
                    for key in FIXED_METADATA_KEYS:
                        if key in metadata and metadata[key]:
                            value = str(metadata[key])
                            # Filter out JSON strings and very long values
                            if not value.startswith('{') and len(value) < 100:
                                metadata_values[key].append(value)
            
            # Create context summary focusing on VALUE patterns
            context_parts = []
            for key, values in metadata_values.items():
                if values:  # Only include keys that have values
                    unique_values = list(set(values))[:5]  # Get top 5 unique values
                    # Create meaningful context from the values
                    if key == "document_source":
                        context_parts.append(f"Sources: {', '.join(unique_values)}")
                    elif key == "document_title":
                        context_parts.append(f"Document types: {', '.join(unique_values)}")
                    elif key == "hierarchical_path_readable":
                        context_parts.append(f"Content areas: {', '.join(unique_values)}")
                    elif key == "data_type":
                        context_parts.append(f"Data types: {', '.join(unique_values)}")
                    elif key == "source_filename":
                        # Extract file extensions to understand document types
                        extensions = [val.split('.')[-1] for val in unique_values if '.' in val]
                        if extensions:
                            context_parts.append(f"File types: {', '.join(set(extensions))}")
            
            return "; ".join(context_parts) if context_parts else "general domain"
            
        except Exception as e:
            print(f"Error extracting domain context: {e}")
            return "general domain"
        


    def _get_wordnet_synonyms(self, query: str) -> List[str]:
        """Get synonyms from WordNet"""
        synonyms = []
        words = query.lower().split()
        
        for word in words:
            for syn in wordnet.synsets(word):
                for lemma in syn.lemmas():
                    synonym = lemma.name().replace('_', ' ')
                    if synonym.lower() != word.lower() and len(synonym) > 2:
                        synonyms.append(synonym)
        
        return list(set(synonyms))[:3]  # Limit to 3 synonyms
    
# ==============================================================================
# QUERY ANALYZER AGENT (UPDATED)
# ==============================================================================
class SmartQueryAnalyzer:
    def __init__(self, collection):
        self.collection = collection
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert query analyzer for a RAG system. Analyze the user's query and provide structured analysis.

COMPLEXITY LEVELS:
- SIMPLE: Direct factual questions, single concept queries
- MEDIUM: Questions requiring synthesis of 2-3 concepts, comparisons
- COMPLEX: Multi-step reasoning, analysis across multiple documents, complex relationships

QUERY TYPES:
- factual: Direct fact-seeking questions
- conceptual: Understanding concepts and relationships
- analytical: Analysis, comparison, synthesis
- procedural: How-to questions, step-by-step processes

GUIDELINES FOR k (number of documents to retrieve):
- For SIMPLE queries: suggest k=3-5
- For MEDIUM queries: suggest k=5-10
- For COMPLEX queries: suggest k=10-20

Collection Statistics:
- Total documents: {total_docs}
- Available metadata fields: {metadata_fields}

Your response must be valid JSON matching the schema."""),
            ("human", "Analyze this query: {query}\n\nSchema: {schema}")
        ])
        self.chain = self.prompt | json_llm | JsonOutputParser()



    def analyze(self, query: str) -> QueryAnalysis:
        # Get collection statistics
        total_docs = self.collection.count()
        print("*********total docs number**********", total_docs)
        
        # Get metadata VALUE patterns instead of just field names
        sample_results = self.collection.get(limit=20, include=["metadatas"])
        
        # Fixed metadata keys - we know these exist
        FIXED_METADATA_KEYS = [
            "document_source", 
            "document_title", 
            "hierarchical_path_readable", 
            "data_type", 
            "source_filename"
        ]
        
        # Collect value patterns for context
        metadata_context = {}
        for metadata in sample_results['metadatas']:
            if metadata:
                for key in FIXED_METADATA_KEYS:
                    if key in metadata and metadata[key]:
                        if key not in metadata_context:
                            metadata_context[key] = []
                        value = str(metadata[key])
                        # Skip JSON strings and very long values
                        if not value.startswith('{') and len(value) < 100:
                            metadata_context[key].append(value)
        
        # Get unique values for each key (for context)
        for key in metadata_context:
            metadata_context[key] = list(set(metadata_context[key]))[:5]
        
        result = self.chain.invoke({
            "query": query,
            "total_docs": total_docs,
            "metadata_fields": FIXED_METADATA_KEYS,  # Pass fixed keys
            "schema": json.dumps(QueryAnalysis.model_json_schema(), indent=2)
        })
        
        analysis = QueryAnalysis(**result)
        
        # Smart k adjustment based on actual data
        if "main topics" in query.lower() or "overview" in query.lower():
            analysis.suggested_k = min(20, max(10, total_docs // 5))
        elif total_docs < 10:
            analysis.suggested_k = min(total_docs, analysis.suggested_k)
            
        return analysis
    

# ==============================================================================
# RAG TOOLS 
# ==============================================================================
def create_rag_tools(collection, embeddings_model):
    """Factory function to create RAG tools with BM25 and query expansion"""
    
    FIXED_METADATA_KEYS = [
        "document_source", 
        "document_title", 
        "hierarchical_path_readable", 
        "data_type", 
        "source_filename"
    ]

    # Initialize components
    query_expander = QueryExpansionEngine(collection)
    hybrid_retriever = HybridRetriever(collection, embeddings_model)
    
    @tool
    def expand_and_retrieve(query: str, k: int = 5, alpha: float = 0.7, 
                           query_type: str = "general") -> str:
        """Expand query and retrieve using hybrid BM25 + semantic search"""
        try:
            # Expand query
            expansion = query_expander.expand_query(query, query_type)
            print(f"Original query: {query}")
            print(f"Expanded query: {expansion.final_expanded_query}")
            
            # Retrieve using hybrid approach
            retrieval_result = hybrid_retriever.retrieve_hybrid(
                query=query,
                expanded_query=expansion.final_expanded_query,
                k=k,
                alpha=alpha
            )
            
            # Add expansion info to result
            result_dict = retrieval_result.model_dump()
            result_dict['query_expansion'] = expansion.model_dump()
            
            return json.dumps(result_dict, indent=2)
            
        except Exception as e:
            return f"Error in expand_and_retrieve: {str(e)}"

    @tool
    def metadata_context_retrieval(query: str, k: int = 5, 
                                  focus_metadata_keys: List[str] = None) -> str:
        """Retrieve with metadata context awareness using FIXED metadata keys"""
        try:
            # Use fixed metadata keys, but allow focusing on specific ones
            metadata_keys_to_use = focus_metadata_keys if focus_metadata_keys else FIXED_METADATA_KEYS
            
            # Validate that requested keys are in our fixed set
            valid_keys = [key for key in metadata_keys_to_use if key in FIXED_METADATA_KEYS]
            
            if not valid_keys:
                print("No valid metadata keys provided, using all fixed keys")
                valid_keys = FIXED_METADATA_KEYS
            
            # Get metadata VALUE context for the valid keys
            sample_results = collection.get(limit=100, include=["metadatas"])  # Larger sample
            metadata_context = {}
            
            for metadata in sample_results['metadatas']:
                if metadata:
                    for key in valid_keys:
                        if key in metadata and metadata[key]:
                            if key not in metadata_context:
                                metadata_context[key] = []
                            value = str(metadata[key])
                            # Skip JSON strings and very long values
                            if not value.startswith('{') and len(value) < 100:
                                metadata_context[key].append(value)
            
            # Get unique values for each key and limit to top 10 per key
            for key in metadata_context:
                unique_values = list(set(metadata_context[key]))
                # Sort by frequency (most common first)
                value_counts = {}
                for val in metadata_context[key]:
                    value_counts[val] = value_counts.get(val, 0) + 1
                sorted_values = sorted(unique_values, key=lambda x: value_counts.get(x, 0), reverse=True)
                metadata_context[key] = sorted_values[:10]  # Top 10 most common values
            
            print(f"Metadata context extracted for keys: {list(metadata_context.keys())}")
            
            # Expand query
            expansion = query_expander.expand_query(query, "general")
            
            # Retrieve with metadata context
            retrieval_result = hybrid_retriever.retrieve_hybrid(
                query=query,
                expanded_query=expansion.final_expanded_query,
                k=k,
                metadata_context=metadata_context  # Pass the VALUES, not just keys
            )
            
            result_dict = retrieval_result.model_dump()
            result_dict['metadata_context'] = metadata_context  # Include the actual values used
            result_dict['query_expansion'] = expansion.model_dump()
            result_dict['metadata_keys_used'] = valid_keys  # Show which keys were actually used
            
            return json.dumps(result_dict, indent=2)
            
        except Exception as e:
            return f"Error in metadata_context_retrieval: {str(e)}"

    @tool
    def query_decomposer(query: str) -> str:
        """Decompose complex queries into simpler sub-queries"""
        prompt = ChatPromptTemplate.from_template("""
        You are a query decomposition expert. Break down the complex query into simpler, more focused sub-queries.
        
        Original Query: {query}
        
        Guidelines:
        - Each sub-query should be independently answerable
        - Sub-queries should cover all aspects of the original query
        - Maintain logical order for dependent queries
        - Aim for 2-5 sub-queries maximum
        
        Return as JSON with format: {{"sub_queries": ["query1", "query2", ...], "reasoning": "explanation"}}
        """)
        chain = prompt | json_llm | JsonOutputParser()
        
        try:
            result = chain.invoke({"query": query})
            return json.dumps(result, indent=2)
        except Exception as e:
            return f"Error decomposing query: {str(e)}"
    
    return [expand_and_retrieve, metadata_context_retrieval, query_decomposer]
# ==============================================================================
# RESPONSE EVALUATOR
# ==============================================================================
class ResponseEvaluator:
    def __init__(self):
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert evaluator for RAG system responses. Evaluate the quality of the generated answer.

EVALUATION CRITERIA (Score 1-10 each):
1. COMPLETENESS: Does the answer address all parts of the question?
2. ACCURACY: Is the information factually correct based on the provided context?
3. RELEVANCE: How well does the answer match the user's intent?
4. OVERALL: General quality and usefulness of the response

SCORING GUIDE:
- 1-3: Poor (major issues, incomplete, inaccurate)
- 4-6: Fair (some issues, partially correct)
- 7-8: Good (minor issues, mostly correct)
- 9-10: Excellent (comprehensive, accurate, highly relevant)

FEEDBACK GUIDELINES:
- Identify specific strengths and weaknesses
- Suggest concrete improvements
- Consider if additional information is needed
- Evaluate if the answer matches the query complexity

Your response must be valid JSON matching the schema."""),
            ("human", """Evaluate this RAG response:

Original Query: {query}
Generated Answer: {answer}
Retrieved Context: {context}

Schema: {schema}""")
        ])
        self.chain = self.prompt | json_llm | JsonOutputParser()

    def evaluate(self, query: str, answer: str, context: str) -> ResponseEvaluation:
        result = self.chain.invoke({
            "query": query,
            "answer": answer,
            "context": context,
            "schema": json.dumps(ResponseEvaluation.model_json_schema(), indent=2)
        })
        return ResponseEvaluation(**result)

# ==============================================================================
# ANSWER GENERATOR
# ==============================================================================
class AnswerGenerator:
    def __init__(self):
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert assistant that generates comprehensive, accurate answers based on retrieved context.

GUIDELINES:
- Use ONLY the information provided in the context
- Be comprehensive but concise
- Structure your response clearly
- If the context doesn't contain enough information, state this clearly
- Cite specific parts of the context when possible
- Maintain a professional but accessible tone
- For complex queries, organize your answer logically

RESPONSE FORMAT:
- Start with a direct answer to the main question
- Provide supporting details from the context
- Include relevant examples or specifics when available
- End with any important caveats or limitations"""),
            ("human", """Based on the following context, answer the user's question.

User Question: {query}
Context: {context}

Answer:""")
        ])
        self.chain = self.prompt | rag_llm | StrOutputParser()

    def generate(self, query: str, context: str) -> str:
        return self.chain.invoke({
            "query": query,
            "context": context
        })
    
# ==============================================================================
# MAIN RAG SYSTEM (UPDATED)
# ==============================================================================

class AdaptiveRAGSystem:
    def __init__(self, collection_name: str = "collection_test", chroma_path: str = r"D:\stage ai\test\db_test"):
        # Initialize ChromaDB
        self.chroma_client = chromadb.PersistentClient(path=chroma_path)
        self.collection = self.chroma_client.get_collection(name=collection_name)
        
        # Initialize components
        self.query_analyzer = SmartQueryAnalyzer(self.collection)
        self.response_evaluator = ResponseEvaluator()
        self.answer_generator = AnswerGenerator()
        
        # Create RAG tools
        self.rag_tools = create_rag_tools(self.collection, embeddings_model)
        
        # Create agent
        self.agent_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an intelligent RAG agent with advanced retrieval capabilities including BM25 and query expansion.

WORKFLOW:
1. Analyze query complexity and type
2. Use query expansion and hybrid retrieval (BM25 + semantic)
3. Apply metadata context when relevant
4. Decompose complex queries if needed
5. Synthesize comprehensive answers

TOOLS AVAILABLE:
- expand_and_retrieve: Main hybrid retrieval with query expansion
- metadata_context_retrieval: Metadata-aware retrieval
- query_decomposer: Break complex queries into sub-queries

BEST PRACTICES:
- Use appropriate alpha values (0.7 for balanced, 0.8 for more semantic, 0.6 for more lexical)
- Adjust k based on query complexity
- Consider metadata context for domain-specific queries
- Decompose complex multi-part questions
- Use query expansion to improve recall"""),
            ("placeholder", "{chat_history}"),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}")
        ])
        
        self.agent = create_openai_functions_agent(llm, self.rag_tools, self.agent_prompt)
        self.agent_executor = AgentExecutor(agent=self.agent, tools=self.rag_tools, verbose=True)
        
    def process_query(self, query: str, max_iterations: int = 2) -> Dict[str, Any]:
        """Process a query through the complete RAG pipeline with iterative refinement"""
        
        # Step 1: Query Analysis
        print("🔍 Analyzing query...")
        analysis = self.query_analyzer.analyze(query)
        print(f"Query complexity: {analysis.complexity}")
        print(f"Query type: {analysis.query_type}")
        print(f"Suggested k: {analysis.suggested_k}")
        
        # Step 2: Determine retrieval strategy
        alpha = 0.7  # Default balanced
        if analysis.query_type == "factual":
            alpha = 0.6  # More lexical for factual queries
        elif analysis.query_type == "conceptual":
            alpha = 0.8  # More semantic for conceptual queries
        
        # Step 3: Information Retrieval
        print("\n📚 Retrieving information...")
        retrieval_result = self.agent_executor.invoke({
            "input": f"""Query: {query}
            
Analysis suggests:
- Complexity: {analysis.complexity}
- Query type: {analysis.query_type}
- Suggested k: {analysis.suggested_k}
- Sub-queries: {analysis.sub_queries}

Use expand_and_retrieve with k={analysis.suggested_k}, alpha={alpha}, query_type={analysis.query_type}. 
If the query is complex, consider decomposing it first.

Retrieve comprehensive information to answer the query."""
        })
        
        # Extract context from agent result
        context = retrieval_result.get('output', '')
        
        # Step 3: Answer Generation
        print("\n💭 Generating answer...")
        initial_answer = self.answer_generator.generate(query, context)
        
        current_answer = initial_answer
        current_context = context
        
        # Step 4: Iterative Refinement
        for iteration in range(max_iterations):
            print(f"\n📊 Evaluating answer (iteration {iteration + 1})...")
            
            evaluation = self.response_evaluator.evaluate(query, current_answer, current_context)
            print(f"Overall score: {evaluation.overall_score}/10")
            print(f"Needs refinement: {evaluation.needs_refinement}")
            
            if not evaluation.needs_refinement or evaluation.overall_score >= 8:
                break
            
            # Refinement needed
            print(f"\n🔄 Refining answer based on feedback...")
            print(f"Feedback: {evaluation.feedback}")
            
            # Adjust retrieval strategy based on feedback
            refinement_alpha = alpha
            if "factual" in evaluation.feedback.lower():
                refinement_alpha = 0.5  # More BM25 for factual needs
            elif "conceptual" in evaluation.feedback.lower():
                refinement_alpha = 0.9  # More semantic for conceptual needs
            
            # Get additional information based on evaluation feedback
            refinement_query = f"""Original query: {query}
            
Previous answer needs improvement. Feedback: {evaluation.feedback}

Use expand_and_retrieve with k={min(analysis.suggested_k + 5, 20)}, alpha={refinement_alpha}
to get additional relevant information addressing the identified gaps."""
            
            refinement_result = self.agent_executor.invoke({"input": refinement_query})
            additional_context = refinement_result.get('output', '')
            
            # Combine contexts and regenerate answer
            combined_context = f"{current_context}\n\nAdditional Context:\n{additional_context}"
            current_answer = self.answer_generator.generate(query, combined_context)
            current_context = combined_context
            
        print("********combined_context*****", current_context)
        
        # Final evaluation
        final_evaluation = self.response_evaluator.evaluate(query, current_answer, current_context)
        
        return {
            "query": query,
            "analysis": analysis.model_dump(),
            "final_answer": current_answer,
            "context_used": current_context,
            "evaluation": final_evaluation.model_dump(),
            "iterations": iteration + 1 if 'iteration' in locals() else 0,
            "retrieval_strategy": f"hybrid_alpha_{alpha}",
            "bm25_enabled": True,
            "query_expansion_enabled": True
        }

# ==============================================================================
# USAGE EXAMPLE
# ==============================================================================
def main():
    """Example usage of the enhanced RAG system"""
    
    # Initialize system
    rag_system = AdaptiveRAGSystem()
    
    # Example queries
    test_queries = ["Considering the details in this invoice no 62517865, if the VAT percentage were to increase from 10% to 15% while keeping the net worth constant, what would be the new VAT amount and the updated gross worth for this invoice, and by how much would the total gross worth increase compared to the original gross worth stated?"]
    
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