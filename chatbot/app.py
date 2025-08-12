from datetime import timedelta
from flask import Flask, request, jsonify, session
from flask_cors import CORS
import traceback
import sys
import os
from typing import List, Dict
import uuid

# Add project path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Try to import LangGraph functions
try:
    from main import intelligent_response, classify_intent, ChatbotState, rag
    print("✅ Successfully imported intelligent_response and rag functions from LangGraph implementation")
except ImportError as e:
    print(f"❌ Error importing from LangGraph implementation: {e}")
    # Fallback stubs
    def intelligent_response(query, history=None):
        return "Fallback response: LangGraph unavailable.", history or []
    def classify_intent(state):
        state['intent'] = 'clarification_needed'
        return state
    def rag(query):
        return f"Fallback RAG response for: {query}"

# In-memory conversation histories per session ID
conversation_histories: Dict[str, List] = {}

app = Flask(__name__)
app.permanent_session_lifetime = timedelta(days=30)

CORS(app, supports_credentials=True)  # Enable credentials support for sessions
app.secret_key = 'your-secret-key-change-this-in-production'

def serialize_history(history: List) -> List[Dict[str, str]]:
    """Convert message objects to simple dicts for JSON."""
    out = []
    from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
    for msg in history:
        role = 'user' if isinstance(msg, HumanMessage) else 'assistant'
        out.append({
            'role': role,
            'content': msg.content
        })
    return out

@app.route('/', methods=['POST'])
def chat():
    session.permanent = True
    try:
        data = request.get_json(force=True)
        message = data.get('message', '').strip()
        if not message:
            return jsonify({'response': 'No message received.'}), 400

        # Method 1: Try to get session_id from request body first
        session_id = data.get('session_id')
        
        if not session_id:
            # Method 2: Try Flask session
            if 'session_id' not in session:
                session['session_id'] = str(uuid.uuid4())
            session_id = session['session_id']
        
        # Get or create conversation history for this session
        if session_id not in conversation_histories:
            conversation_histories[session_id] = []
        
        history = conversation_histories[session_id]
        
        print(f"🔍 Processing message for session: {session_id}")
        print(f"📝 Current history length: {len(history)}")
        
        # Invoke LangGraph chatbot
        response_text, updated_history = intelligent_response(message, history)
        conversation_histories[session_id] = updated_history

        # --- Print conversation history to terminal ---
        print(f"===== Conversation history for session {session_id} =====")
        from langchain_core.messages import HumanMessage, AIMessage
        for i, msg in enumerate(updated_history):
            role = 'User' if isinstance(msg, HumanMessage) else 'Bot'
            print(f"[{i+1}] [{role}] {msg.content}")
        print("===============================================\n")

        # Return response with session_id
        return jsonify({
            'response': response_text,
            'session_id': session_id,  # Send session_id back to frontend
            'history': serialize_history(updated_history),
            'history_length': len(updated_history)
        })

    except Exception as e:
        error_message = f"Server error: {str(e)}"
        print(f"❌ Error occurred: {error_message}")
        print(traceback.format_exc())
        return jsonify({'response': error_message}), 500

@app.route('/new_session', methods=['POST'])
def new_session():
    """Create a new session and clear history."""
    try:
        new_session_id = str(uuid.uuid4())
        conversation_histories[new_session_id] = []
        session['session_id'] = new_session_id
        
        print(f"🆕 Created new session: {new_session_id}")
        
        return jsonify({
            'session_id': new_session_id,
            'message': 'New session created successfully'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/get_history/<session_id>', methods=['GET'])
def get_history(session_id):
    """Get conversation history for a specific session."""
    try:
        history = conversation_histories.get(session_id, [])
        return jsonify({
            'session_id': session_id,
            'history': serialize_history(history),
            'history_length': len(history)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/clear_history', methods=['POST'])
def clear_history():
    """Clear conversation history for current session."""
    try:
        data = request.get_json(force=True)
        session_id = data.get('session_id') or session.get('session_id')
        
        if session_id and session_id in conversation_histories:
            conversation_histories[session_id] = []
            print(f"🗑️ Cleared history for session: {session_id}")
            return jsonify({
                'message': 'History cleared successfully',
                'session_id': session_id
            })
        else:
            return jsonify({'error': 'No active session found'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/sessions', methods=['GET'])
def list_sessions():
    """List all active sessions (for debugging)."""
    return jsonify({
        'active_sessions': list(conversation_histories.keys()),
        'total_sessions': len(conversation_histories)
    })

@app.route('/test', methods=['GET'])
def test():
    return jsonify({
        'status': 'Server is running!',
        'functions_available': {
            'intelligent_response': callable(intelligent_response),
            'rag': callable(rag)
        },
        'implementation': 'LangGraph',
        'active_sessions': len(conversation_histories)
    })

@app.route('/health', methods=['GET'])
def health():
    try:
        resp, _ = intelligent_response('Hello', [])
        return jsonify({
            'status': 'healthy',
            'test_response': resp,
            'active_sessions': len(conversation_histories)
        })
    except Exception as e:
        return jsonify({'status': 'unhealthy', 'error': str(e)}), 500

@app.route('/direct_rag', methods=['POST'])
def direct_rag():
    try:
        data = request.get_json(force=True)
        query = data.get('query', '').strip()
        if not query:
            return jsonify({'response': 'No query received.'}), 400
        response_text = rag(query)
        return jsonify({'response': response_text})
    except Exception as e:
        error_message = f"RAG error: {str(e)}"
        print(f"❌ RAG Error: {error_message}")
        return jsonify({'response': error_message}), 500

@app.route('/debug_intent', methods=['POST'])
def debug_intent():
    try:
        data = request.get_json(force=True)
        message = data.get('message', '').strip()
        if not message:
            return jsonify({'response': 'No message received.'}), 400
        # Create dummy history
        history = []
        # Test classify_intent
        state = ChatbotState(
            query=message,
            history=history,
            intent='',
            response='',
            needs_clarification=False,
            clarification_message=''
        )
        result = classify_intent(state)
        return jsonify({
            'message': message,
            'classified_intent': result['intent']
        })
    except Exception as e:
        error_message = f"Debug error: {str(e)}"
        print(f"❌ Debug Error: {error_message}")
        return jsonify({'error': error_message}), 500

if __name__ == '__main__':
    print("🚀 Starting Flask server with LangGraph implementation...")
    print("💡 Sessions will persist until server restart")
    app.run(host='127.0.0.1', port=5000, debug=True)