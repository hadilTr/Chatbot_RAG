import os
import sys
from typing import Dict, List, TypedDict, Annotated
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage

# Load environment variables
load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY environment variable not set.")

# Initialize LLM
llm = ChatOpenAI(model="gpt-4", temperature=0)

sys.path.append(r"D:\stage ai\Finance Agent")

# Assume AdaptiveRAGSystem is your provided RAG tool
from RAG import AdaptiveRAGSystem

# State definition for LangGraph
class ChatbotState(TypedDict):
    query: str
    history: Annotated[list,add_messages]
    intent: str
    response: str
    needs_clarification: bool
    clarification_message: str

# Prompt templates
GREETING_THANKS_PROMPT = PromptTemplate(
    input_variables=["query", "history"],
    template="""You are a friendly finance chatbot. Respond to greetings or thanks with a polite, human-like message.

For greetings (e.g., "hello", "hi", "good morning"):
- "Hello! How can I help you today?"
- "Hi there! What can I assist you with?"
- "Good morning! What would you like to know?"

For thank-you messages (e.g., "thank you", "thanks"):
- "You're welcome! Let me know if you need anything else."
- "No problem! I'm here to help."
- "Glad I could assist! Anything else I can do for you?"

Query: {query}
History: {history}

Response:"""
)

CLARIFICATION_PROMPT = PromptTemplate(
    input_variables=["query", "history"],
    template="""Analyze the user query to determine if it needs clarification.

Query: {query}
History: {history}

Consider:
1. Is the query vague or general?
2. Are there multiple interpretations?
3. Does it lack specific context for finance?


If clarification is needed, respond with: "NEEDS_CLARIFICATION: [Your query is unclear. Could you provide more details?]"
Else, respond with: "CLEAR"
"""
)

INTENT_PROMPT = PromptTemplate(
    input_variables=["query", "history"],
    template="""Classify the user's intent based on the query and conversation history.

Query: {query}
History: {history}

Intents:
1. RAG: Queries needing specific financial data or documents with specific information or names or context.
2. GREETINGS_THANKS: Greetings ("hello", "hi") or thanks ("thank you").
3. EXPLANATION: Requests to elaborate on prior conversation ("explain more", "tell me more").
4. CLARIFICATION_NEEDED: Vague or unclear queries.

Respond with ONE word: rag, greetings_thanks, explanation, or clarification_needed
"""
)


EXPLANATION_PROMPT = PromptTemplate(
    input_variables=["query", "history"],
    template="""You are a finance expert. The user is asking you to explain more about a previous topic.

Previous conversation context:
{history}

User's request: {query}

Provide additional details, examples, or clarification about the topic from the last response. Be direct and helpful. Do not mention that this is a follow-up or refer to the conversation structure - just provide the additional information requested.

If the user asks "explain more" without specifying what, elaborate on the main topic from your last response with more details, examples, or related information.

Response:"""
)


# Direct RAG function (like in the second file)
def rag(query: str) -> str:
    """Direct RAG function that processes queries using AdaptiveRAGSystem."""
    try:
        rag_system = AdaptiveRAGSystem()
        result = rag_system.process_query(query)
        response = result['final_answer']
        return response
    except Exception as e:
        return f"Error processing RAG query: {str(e)}"


def format_history(history: List[BaseMessage]) -> str:
    """Format conversation history as a string for prompts."""
    if not history:
        return "No previous conversation"
    formatted = []
    for msg in history[-5:]:
        role = "Q" if isinstance(msg, HumanMessage) else "A"
        formatted.append(f"{role}: {msg.content}")
    return "\n".join(formatted)



def classify_intent  (state: ChatbotState) -> ChatbotState:
    """Classify the intent of the user query."""
    try:
        history_str = format_history(state["history"])
        response = llm.invoke(INTENT_PROMPT.format(query=state["query"], history=history_str))
        state["intent"] = response.content.strip().lower()
        return state
    except Exception as e:
        print(f"Error in intent classification: {e}")
        state["intent"] = "clarification_needed"
        return state

def check_clarification(state: ChatbotState) -> ChatbotState:
    """Check if the query needs clarification (for RAG or explanation intents)."""
    if state["intent"] not in ["rag", "explanation"]:
        state["needs_clarification"] = False
        state["clarification_message"] = ""
        return state
    
    try:
        history_str = format_history(state["history"])
        response = llm.invoke(CLARIFICATION_PROMPT.format(query=state["query"], history=history_str))
        response_text = response.content.strip()
        
        if response_text.startswith("NEEDS_CLARIFICATION:"):
            state["needs_clarification"] = True
            state["clarification_message"] = response_text.replace("NEEDS_CLARIFICATION:", "").strip()
        else:
            state["needs_clarification"] = False
            state["clarification_message"] = ""
        return state
    except Exception as e:
        print(f"Error in clarification check: {e}")
        state["needs_clarification"] = False
        return state

def handle_greetings_thanks(state: ChatbotState) -> ChatbotState:
    """Handle greetings or thanks with predefined responses."""
    try:
        history_str = format_history(state["history"])
        response = llm.invoke(GREETING_THANKS_PROMPT.format(query=state["query"], history=history_str))
        state["response"] = response.content.strip()
        return state
    except Exception as e:
        print(f"Error in greetings/thanks: {e}")
        state["response"] = "Hello! How can I assist you?"
        return state

def handle_rag(state: ChatbotState) -> ChatbotState:
    """Handle RAG queries using the direct RAG function."""
    if state["needs_clarification"]:
        state["response"] = f"To provide the best answer, please clarify: {state['clarification_message']}"
        return state
    
    try:
        # Use the direct RAG function like in the second file
        print("🔍 Using direct RAG function")
        response = rag(state["query"])
        state["response"] = response
        return state
    except Exception as e:
        print(f"Error in RAG: {e}")
        state["response"] = "Error processing your request. Please try again."
        return state

def handle_explanation(state: ChatbotState) -> ChatbotState:
    """Handle explanation requests based on history."""
    if state["needs_clarification"]:
        recent_topics = "\n".join([f"- {item['answer'][:50]}..." for item in state["history"][-3:]])
        state["response"] = f"Please specify what to explain. Recent topics:\n{recent_topics or 'No recent topics.'}"
        return state
    
    try:
        history_str = format_history(state["history"])
        if not history_str.strip() or "no previous conversation" in history_str.lower():
            state["response"] = "I don't have prior context to elaborate on. Please specify what you'd like me to explain."
        else:
            response = llm.invoke(EXPLANATION_PROMPT.format(query=state["query"], history=history_str))
            state["response"] = response.content.strip()
        return state
    except Exception as e:
        print(f"Error in explanation: {e}")
        state["response"] = "Error processing your request. Please clarify what you'd like explained."
        return state

def handle_clarification_needed(state: ChatbotState) -> ChatbotState:
    """Handle queries that need clarification."""
    try:
        history_str = format_history(state["history"])
        response = llm.invoke(CLARIFICATION_PROMPT.format(query=state["query"], history=history_str))
        if response.content.startswith("NEEDS_CLARIFICATION:"):
            state["response"] = f"Please clarify: {response.content.replace('NEEDS_CLARIFICATION:', '').strip()}"
        else:
            state["response"] = "Your query is unclear. Could you provide more details?"
        return state
    except Exception as e:
        print(f"Error in clarification: {e}")
        state["response"] = "Your query is unclear. Could you provide more details?"
        return state

def update_history(state: ChatbotState) -> ChatbotState:
    """Update conversation history with the latest query and response."""
    # Append the user query as a HumanMessage
    state["history"].append(HumanMessage(content=state["query"]))
    # Append the assistant's response as an AIMessage
    state["history"].append(AIMessage(content=state["response"]))
    # Keep only the last 10 messages (5 exchanges)
    state["history"] = state["history"][-10:]
    return state

# Define the LangGraph workflow
workflow = StateGraph(ChatbotState)

# Add nodes
workflow.add_node("classify_intent", classify_intent)
workflow.add_node("check_clarification", check_clarification)
workflow.add_node("greetings_thanks", handle_greetings_thanks)
workflow.add_node("rag", handle_rag)
workflow.add_node("explanation", handle_explanation)
workflow.add_node("clarification_needed", handle_clarification_needed)
workflow.add_node("update_history", update_history)

# Define edges
workflow.set_entry_point("classify_intent")


workflow.add_conditional_edges(
    "classify_intent",
    lambda state: state["intent"],
    {
        # GREETINGS or THANKS → straight to that handler
        "greetings_thanks": "greetings_thanks",
        # RAG & EXPLANATION → go to clarification check first
        "rag":                "rag",
        "explanation":        "explanation",
        # If intent was already unclear → go to clarification handler
        "clarification_needed":"clarification_needed"
    }
)

workflow.add_conditional_edges(
    "check_clarification",
    lambda state: "clarification_needed" if state["needs_clarification"] else state["intent"],
    {
        # If no clarification needed, proceed to the actual handler
        "rag": "rag",
        "explanation": "explanation",
        # If clarification is needed, go to clarification handler
    }
)


workflow.add_edge("greetings_thanks", "update_history")
workflow.add_edge("rag", "update_history")
workflow.add_edge("explanation", "update_history")
workflow.add_edge("clarification_needed", "update_history")
workflow.add_edge("update_history", END)

# Compile the graph
graph = workflow.compile()

def intelligent_response(query: str, history: List[BaseMessage] = None) -> tuple[str, List[BaseMessage]]:
    """Main function to process user queries."""
    try:
        formatted_history = history or []

        # Create the initial state for LangGraph
        state = ChatbotState(
            query=query,
            history=formatted_history,
            intent="",
            response="",
            needs_clarification=False,
            clarification_message=""
        )

        # Invoke the LangGraph workflow
        result = graph.invoke(state)

        # Return the assistant's response and updated history
        return result["response"], result["history"]

    except Exception as e:
        print(f"Error in intelligent response: {e}")
        return "Sorry, an error occurred. Please try again.", history or []
    

# Test function
def test_chatbot():
    print("Testing chatbot...")
    history = []
    
    queries = [
        "Hello",
        "What are the current mortgage rates in the US?",
        "Tell me about investments",
        "Explain more about that"
    ]
    
    for query in queries:
        print(f"\nQuery: {query}")
        response = intelligent_response(query, history)
        print(f"Response: {response}")
        history.append({"question": query, "answer": response})

if __name__ == "__main__":
    test_chatbot()