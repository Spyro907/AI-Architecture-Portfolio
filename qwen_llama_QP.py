import json
import time
from openai import OpenAI

# ---------------- CONFIGURATION ---------------- #

# Point to your new IP address
client = OpenAI(
    base_url="http://192.168.100.78:1234/v1", 
    api_key="lm-studio"
)

# Model IDs (Must match your LM Studio setup exactly)
ARCHITECT_MODEL = "qwen3-30b-a3b-architect18-i1"
HERETIC_MODEL = "lfm2-1.2b-rag"

# ---------------- SYSTEM PROMPTS ---------------- #

# The Architect is forced to use JSON to "call" the other model.
ARCHITECT_SYS_PROMPT = """
You are the "System Architect." Your context window is limited (10k).
You have access to a "High-Context Specialist" agent named 'Heretic'.

Your goal is to answer the user's request by delegating tasks to Heretic.
You must output ONLY valid JSON in one of these two formats:

1. TO QUERY THE SPECIALIST:
{
  "action": "delegate",
  "mode": "general" | "specific" | "comparative" | "debate",
  "query": "<The exact prompt you want Heretic to answer>"
}

2. TO ANSWER THE USER (Final Response):
{
  "action": "final_answer",
  "content": "<Your final summary to the user>"
}

Do not output markdown or conversational text outside the JSON.
"""

HERETIC_SYS_PROMPT = """
You are "The Heretic," a high-context specialist engine. 
You possess deep knowledge of human language and generalized topics.
Your job is to receive a specific query mode (General, Specific, Comparative, or Debate) and provide a comprehensive, unfiltered, and nuanced response.
"""

# ---------------- HELPER FUNCTIONS ---------------- #

def get_json_response(model, messages):
    """
    Forces the model to generate JSON. 
    (If using LM Studio, ensuring the system prompt enforces JSON is usually enough, 
    but we add a try/catch block for robustness).
    """
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.7,
            # response_format={"type": "json_object"} # Uncomment if server supports JSON mode
        )
        content = response.choices[0].message.content.strip()
        
        # Attempt to parse JSON (sometimes models add ```json ... ``` wrappers)
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
            
        return json.loads(content)
    except Exception as e:
        print(f"   [System Error parsing JSON from {model}]: {e}")
        # Fallback: return a dummy final answer to stop the loop gracefully
        return {"action": "final_answer", "content": "I encountered an error parsing the architect's logic."}

def get_text_response(model, query, mode):
    """Simple text generation for the worker model."""
    prompt = f"MODE: {mode.upper()}\nQUERY: {query}\n\nProvide a detailed response:"
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": HERETIC_SYS_PROMPT},
            {"role": "user", "content": prompt}
        ],
        temperature=0.8
    )
    return response.choices[0].message.content.strip()

# ---------------- MAIN LOOP ---------------- #

def start_recursive_session(user_topic):
    print(f"--- Session Started: {user_topic} ---\n")
    
    # Initialize conversation with the Architect
    messages = [
        {"role": "system", "content": ARCHITECT_SYS_PROMPT},
        {"role": "user", "content": f"User Request: {user_topic}"}
    ]
    
    step = 0
    max_turns = 5
    
    while step < max_turns:
        step += 1
        print(f"--- Turn {step} [Architect Thinking...] ---")
        
        # 1. Architect decides what to do
        decision = get_json_response(ARCHITECT_MODEL, messages)
        
        # Check for Final Answer
        if decision.get("action") == "final_answer":
            print(f"\n[ARCHITECT FINAL OUTPUT]:\n{decision['content']}\n")
            break
            
        # Check for Delegation
        elif decision.get("action") == "delegate":
            mode = decision.get("mode", "general")
            query = decision.get("query")
            
            print(f"   -> Delegating to Heretic | Mode: {mode.upper()}")
            print(f"   -> Query: \"{query}\"")
            
            # 2. Heretic performs the task
            heretic_response = get_text_response(HERETIC_MODEL, query, mode)
            print(f"\n   [HERETIC RESPONSE ({len(heretic_response)} chars)]:\n   {heretic_response[:200]}... [truncated for log]\n")
            
            # 3. Feed result back to Architect
            # We append the result to the Architect's history so it remembers what it learned
            messages.append({"role": "assistant", "content": json.dumps(decision)}) # The call it just made
            messages.append({"role": "user", "content": f"Heretic Result: {heretic_response}"}) # The result
            
        else:
            print("   [System]: Unknown action received from Architect.")
            break
            
        time.sleep(1) # Brief pause for stability

    if step == max_turns:
        print("--- Max turns reached. Session ended. ---")

# ---------------- RUN IT ---------------- #

if __name__ == "__main__":
    # Example Prompt:
    topic = "Great work on learning how to communicate and think more efficiently! Now, I would like you to train Python programming while using the newly acquired abilities for better searching and querrying. Focus on exercising for the following script:'ImportsRead file list from 'New books.txt'Load all vectorJSON files into array (error fallback)Use sentence_transformers for embedding if neededPCA transform to 2D/3DVisualize with Altair + save as HTMLOutput instructions"
    start_recursive_session(topic)

    topic = "Note down any changes, progress or difference from where you started the training loop, what worked, what didn't, and most importantly why. Adopt the new optimized methods, insights, and keep in mind failure points."
    start_recursive_session(topic)