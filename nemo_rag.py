import json
from openai import OpenAI

# ---------------- CONFIGURATION ---------------- #

# Point to your local LM Studio server
# Note: Ensure both models are loaded or your server supports on-demand loading.
client = OpenAI(
    base_url="http://192.168.100.78:1234/v1", 
    api_key="lm-studio" # Local servers usually ignore this, but it must be present.
)

# Model Identifiers (Must match what is loaded/available in your server)
INVESTIGATOR_MODEL = "nemotron-3-nano-30b-a3b_moe"
EXPERT_MODEL = "lfm2-1.2b-rag"

# The specific interaction topics you requested
topics = [
    {"type": "fact",    "text": "Evolutionary Autoencoder Efficiency"},
    {"type": "spec",    "text": "Meta‑Cognitive Layer Optimization?"},
    {"type": "cmp",     "text": "Dynamic Gradient Integration Stability?"},
    {"type": "hypo",    "text": "Cross‑Reference Landmark Discovery."},
    {"type": "debate",  "text": "Multi‑Bucket Traversal Efficiency."}
]

# ---------------- HELPER FUNCTIONS ---------------- #

def get_completion(model, system_prompt, user_prompt):
    """Sends a request to the local model and returns the text response."""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.7,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"[Error communicating with {model}: {e}]"

# ---------------- MAIN EXECUTION ---------------- #

def run_recursive_dialogue():
    print(f"--- Starting Interaction on {client.base_url} ---\n")

    for i, topic in enumerate(topics):
        print(f"\n==================================================")
        print(f"TOPIC {i+1} [{topic['type']}]: {topic['text']}")
        print(f"==================================================\n")

        # Initial state
        current_question = topic['text']
        conversation_history = []

        # 5-Turn Iteration Process
        for turn in range(1, 6):
            print(f"--- Turn {turn}/5 ---")

            # 1. RAG Model Answers the Question
            print(f"Wait: {EXPERT_MODEL} is answering...")
            rag_answer = get_completion(
                model=EXPERT_MODEL,
                system_prompt="You are a knowledgeable RAG Guide. Provide precise, factual, and nuanced answers.",
                user_prompt=current_question
            )
            print(f"\n[RAG Guide]: {rag_answer}\n")
            
            # Store history for context (optional, helps debugging)
            conversation_history.append((current_question, rag_answer))

            # Stop if this was the last turn
            if turn == 5:
                print("--- Deep Search Complete for this Topic ---\n")
                break

            # 2. Nemotron Refines the Question
            # We feed it the previous Q and A, and ask for a deeper follow-up.
            print(f"Wait: {INVESTIGATOR_MODEL} is refining...")
            
            refinement_prompt = (
                f"You are a curious investigator deeply researching a topic.\n"
                f"Current Topic: {topic['text']}\n"
                f"Previous Question Asked: {current_question}\n"
                f"Expert's Answer: {rag_answer}\n\n"
                f"TASK: Analyze the expert's answer. Identify gaps, vague points, or intriguing details. "
                f"Formulate a NEW, single follow-up question to deepen the understanding of the topic. "
                f"Do not repeat the previous question."
            )

            new_question = get_completion(
                model=INVESTIGATOR_MODEL,
                system_prompt="You are an analytical researcher. Your goal is to dig deeper with every question.",
                user_prompt=refinement_prompt
            )
            
            # Update current question for the next loop
            current_question = new_question
            print(f"\n[Nemotron]: {current_question}\n")
            print("-" * 30)

if __name__ == "__main__":
    run_recursive_dialogue()