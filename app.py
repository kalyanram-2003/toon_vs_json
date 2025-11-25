import streamlit as st
import google.generativeai as genai
import json
from langsmith import Client
from langsmith.run_helpers import traceable, get_current_run_tree
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ---------- CONFIG ----------

# Page configuration
st.set_page_config(
    page_title="TOON vs JSON Token Comparison",
    page_icon="🔄",
    layout="wide"
)

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'token_stats' not in st.session_state:
    st.session_state.token_stats = {'json': [], 'toon': []}

# Get API keys from environment
gemini_api_key = os.getenv("GEMINI_API_KEY")
langsmith_api_key = os.getenv("LANGSMITH_API_KEY")
langsmith_project = os.getenv("LANGSMITH_PROJECT", "toon-json-comp")

# Initialize LangSmith if keys are available
langsmith_client = None
if langsmith_api_key:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = langsmith_api_key
    os.environ["LANGCHAIN_PROJECT"] = langsmith_project
    langsmith_client = Client(api_key=langsmith_api_key)

# Example pricing – adjust to match your real rates if needed
JSON_RATE_PER_TOKEN = 0.1530 / 1000  # $ per token
TOON_RATE_PER_TOKEN = 0.1050 / 1000  # $ per token

# ---------- UI HEADER ----------

st.title("🔄 TOON vs JSON Token Comparison")
st.markdown("**Compare token efficiency between traditional JSON and TOON format for your queries**")

st.divider()
if st.session_state.token_stats['json'] or st.session_state.token_stats['toon']:
    json_total = sum(st.session_state.token_stats['json'])
    toon_total = sum(st.session_state.token_stats['toon'])

    # Cost calculation
    json_cost = json_total * JSON_RATE_PER_TOKEN
    toon_cost = toon_total * TOON_RATE_PER_TOKEN
    cost_savings = json_cost - toon_cost

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    with col1:
        st.metric("📊 JSON Tokens", f"{json_total}")
    with col2:
        st.metric("📊 TOON Tokens", f"{toon_total}")
    with col3:
        if json_total > 0:
            savings = ((json_total - toon_total) / json_total) * 100
            st.metric("💰 Token Savings", f"{savings:.1f}%", delta=f"-{json_total - toon_total}")
    with col4:
        st.metric("💵 JSON Cost", f"${json_cost:.4f}")
    with col5:
        st.metric("💵 TOON Cost", f"${toon_cost:.4f}", delta=f"-${cost_savings:.4f}")
    with col6:
        if st.button("🔄 Reset"):
            st.session_state.token_stats = {'json': [], 'toon': []}
            st.session_state.messages = []
            st.rerun()
else:
    st.info("💡 Start asking questions to see token comparison statistics")

st.divider()

# ---------- FORMAT CONVERSION FUNCTIONS ----------

def query_to_json(query):
    """Convert user query to deeply nested JSON format with typical API structure"""
    return json.dumps({
        "api_request": {
            "metadata": {
                "timestamp": "2024-01-01T00:00:00Z",
                "version": "1.0",
                "request_id": "req_12345"
            },
            "user": {
                "id": "user_123",
                "session": {
                    "id": "session_456",
                    "type": "interactive"
                },
                "preferences": {
                    "language": "en",
                    "format": "detailed"
                }
            },
            "query": {
                "text": query,
                "context": {
                    "source": "web_interface",
                    "priority": "normal"
                }
            }
        }
    }, indent=2)

def query_to_toon(query):
    """Convert user query to TOON format - compact nested representation"""
    # TOON uses indentation for nesting, no quotes/braces/commas
    return f"""api_request
  metadata
    timestamp 2024-01-01T00:00:00Z
    version 1.0
    request_id req_12345
  user
    id user_123
    session
      id session_456
      type interactive
    preferences
      language en
      format detailed
  query
    text {query}
    context
      source web_interface
      priority normal"""

# ---------- GEMINI + LANGSMITH WRAPPERS ----------

@traceable(
    name="gemini_json_call",
    run_type="llm",
    metadata={
        "format": "json",
        "ls_provider": "google_genai",
        "ls_model_name": "gemini-2.5-flash-lite",
    },
)
def call_gemini_json(api_key, query):
    """Call Gemini API with JSON formatted query and report usage to LangSmith."""
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('gemini-2.5-flash-lite')

    json_formatted = query_to_json(query)
    full_prompt = f"Find the 'text' field under 'query' in the data below and provide a comprehensive answer to that question:\n\n{json_formatted}"

    response = model.generate_content(full_prompt)

    # Get token counts
    token_count = model.count_tokens(full_prompt)
    input_tokens = token_count.total_tokens
    output_tokens = model.count_tokens(response.text).total_tokens
    total_tokens = input_tokens + output_tokens

    usage_metadata = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "input_cost": input_tokens * JSON_RATE_PER_TOKEN,
        "output_cost": output_tokens * JSON_RATE_PER_TOKEN,
        "total_cost": total_tokens * JSON_RATE_PER_TOKEN,
    }

    # Attach usage + outputs to the current LangSmith run
    run_tree = get_current_run_tree()
    if run_tree:
        run_tree.set(
            outputs={"response": response.text},
            usage_metadata=usage_metadata,
            metadata={
                "format": "json",
                "ls_provider": "google_genai",
                "ls_model_name": "gemini-2.5-flash-lite",
            },
        )

    return {
        "response": response.text,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "formatted_query": json_formatted,
        "usage_metadata": usage_metadata,
    }

@traceable(
    name="gemini_toon_call",
    run_type="llm",
    metadata={
        "format": "toon",
        "ls_provider": "google_genai",
        "ls_model_name": "gemini-2.5-flash-lite",
    },
)
def call_gemini_toon(api_key, query):
    """Call Gemini API with TOON formatted query and report usage to LangSmith."""
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('gemini-2.5-flash-lite')

    toon_formatted = query_to_toon(query)
    full_prompt = f"Find the 'text' field under 'query' in the data below and provide a comprehensive answer to that question:\n\n{toon_formatted}"

    response = model.generate_content(full_prompt)

    # Token counts
    token_count = model.count_tokens(full_prompt)
    input_tokens = token_count.total_tokens
    output_tokens = model.count_tokens(response.text).total_tokens
    total_tokens = input_tokens + output_tokens

    usage_metadata = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "input_cost": input_tokens * TOON_RATE_PER_TOKEN,
        "output_cost": output_tokens * TOON_RATE_PER_TOKEN,
        "total_cost": total_tokens * TOON_RATE_PER_TOKEN,
    }

    # Attach usage + outputs to the current LangSmith run
    run_tree = get_current_run_tree()
    if run_tree:
        run_tree.set(
            outputs={"response": response.text},
            usage_metadata=usage_metadata,
            metadata={
                "format": "toon",
                "ls_provider": "google_genai",
                "ls_model_name": "gemini-2.5-flash-lite",
            },
        )

    return {
        "response": response.text,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "formatted_query": toon_formatted,
        "usage_metadata": usage_metadata,
    }

# ---------- CHAT HISTORY DISPLAY ----------

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "responses" in message:
            # Show formatted queries
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### 📄 JSON Format")
                st.code(message['formatted']['json'], language='json')
            with col2:
                st.markdown("#### 📝 TOON Format")
                st.code(message['formatted']['toon'], language='text')
            
            st.divider()
            
            # Show responses
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### Response (JSON)")
                st.info(message['responses']['json'])
                st.caption(f"**Tokens:** {message['tokens']['json']}")
            with col2:
                st.markdown("#### Response (TOON)")
                st.success(message['responses']['toon'])
                st.caption(f"**Tokens:** {message['tokens']['toon']}")

            savings = message['tokens']['json'] - message['tokens']['toon']
            savings_pct = (
                (savings / message['tokens']['json'] * 100)
                if message['tokens']['json'] > 0 else 0
            )
            st.metric("💰 Savings for this query", f"{savings} tokens ({savings_pct:.1f}%)")

# ---------- CHAT INPUT / MAIN LOGIC ----------

if prompt := st.chat_input("Enter your query to compare JSON vs TOON formatting..."):
    if not gemini_api_key:
        st.error("Please enter your Gemini API key in the environment (GEMINI_API_KEY).")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Comparing JSON vs TOON formats..."):
                try:
                    # Call with JSON format
                    json_result = call_gemini_json(gemini_api_key, prompt)

                    # Call with TOON format
                    toon_result = call_gemini_toon(gemini_api_key, prompt)

                    # Extract values
                    json_response = json_result["response"]
                    json_tokens = json_result["total_tokens"]
                    json_formatted = json_result["formatted_query"]
                    
                    toon_response = toon_result["response"]
                    toon_tokens = toon_result["total_tokens"]
                    toon_formatted = toon_result["formatted_query"]

                    # Store token stats
                    st.session_state.token_stats['json'].append(json_tokens)
                    st.session_state.token_stats['toon'].append(toon_tokens)

                    # Display formatted queries
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("#### 📄 JSON Format")
                        st.code(json_formatted, language='json')
                    with col2:
                        st.markdown("#### 📝 TOON Format")
                        st.code(toon_formatted, language='text')
                    
                    st.divider()

                    # Display responses side by side
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("#### Response (JSON)")
                        st.info(json_response)
                        st.caption(
                            f"**Tokens:** {json_tokens} "
                            f"(In: {json_result['input_tokens']}, "
                            f"Out: {json_result['output_tokens']})"
                        )
                    with col2:
                        st.markdown("#### Response (TOON)")
                        st.success(toon_response)
                        st.caption(
                            f"**Tokens:** {toon_tokens} "
                            f"(In: {toon_result['input_tokens']}, "
                            f"Out: {toon_result['output_tokens']})"
                        )

                    # Display savings
                    st.divider()
                    savings = json_tokens - toon_tokens
                    savings_pct = (savings / json_tokens * 100) if json_tokens > 0 else 0
                    st.metric(
                        "💰 Savings for this query",
                        f"{savings} tokens ({savings_pct:.1f}%)"
                    )

                    # Add to messages
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": f"Comparison complete for: {prompt}",
                        "responses": {"json": json_response, "toon": toon_response},
                        "tokens": {"json": json_tokens, "toon": toon_tokens},
                        "formatted": {"json": json_formatted, "toon": toon_formatted}
                    })

                    if langsmith_client:
                        st.success(
                            f"✅ Token usage tracked in LangSmith project '{langsmith_project}'"
                        )

                    st.rerun()

                except Exception as e:
                    st.error(f"Error: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())