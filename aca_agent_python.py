import math
import heapq
import json
import os
import time
import requests

# =================================================================
# 0. CONFIGURATION AND CONSTANTS
# =================================================================

TARGET_MOOD_SCORE = 0.4
MAX_RETRIES = 5

GEMINI_API_KEY = "AIzaSyCGSdksLMM0XIn5dWzaVLVlzi4RlYQxZbI"
MODEL_NAME = 'gemini-2.5-flash-preview-09-2025'
API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL_NAME}:generateContent?key={GEMINI_API_KEY}"

KNOWLEDGE_BASE = [
    {'mood_cat': 'Sad/Anxious', 'topic': 'Work', 'action': 'Validate'},
    {'mood_cat': 'Sad/Anxious', 'topic': 'School', 'action': 'Validate'},
    {'mood_cat': 'Sad/Anxious', 'topic': 'General', 'action': 'Distract'},
    {'mood_cat': 'Happy', 'topic': 'General', 'action': 'Celebrate'},
    {'mood_cat': 'Neutral/Tired', 'topic': 'General', 'action': 'Inquire'},
    {'mood_cat': 'Calm/Neutral', 'topic': 'Work', 'action': 'Advise'},
    {'mood_cat': 'Calm/Neutral', 'topic': 'School', 'action': 'Advise'},
]

ACTIONS = {
    'Validate': "That sounds genuinely rough. It's completely understandable to feel stress about that.",
    'Distract': "Let's talk about something totally different. What's one small win you had today?",
    'Celebrate': "That's fantastic news! Tell me more about what happened!",
    'Inquire': "Thanks for checking in! How are things generally feeling for you right now?",
    'Advise': "What is the biggest specific hurdle you're facing right now? Maybe we can break it down.",
    'Neutral': "I see. I appreciate you sharing that with me."
}

ACTION_IMPACT = {
    'Validate': 0.2, 'Distract': 0.3, 'Celebrate': 0.1, 
    'Inquire': 0.1, 'Advise': 0.4, 'Neutral': 0.0,
}
NEXT_ACTIONS = ['Advise', 'Distract', 'Inquire']

# =================================================================
# 1. PHASE 1: TEXT ANALYSIS (Gemini API)
# =================================================================

def analyze_text_with_gemini(text):
    if GEMINI_API_KEY == "YOUR_GEMINI_API_KEY_HERE":
        raise Exception("API Key not set. Cannot perform LLM analysis.")

    print(f"\n--- PHASE 1: Sending request to {MODEL_NAME} for analysis...")

    system_prompt = (
        "You are a world-class sentiment and topic analyzer. Analyze the provided user text and "
        "return a JSON object with sentimentScore (-1.0 to 1.0) and topic ('Work', 'School', or 'General')."
    )

    payload = {
        "contents": [{"parts": [{"text": text}]}],
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "sentimentScore": {"type": "NUMBER"},
                    "topic": {"type": "STRING", "enum": ["Work", "School", "General"]}
                },
                "required": ["sentimentScore", "topic"]
            }
        }
    }

    headers = {'Content-Type': 'application/json'}
    delay = 1

    for attempt in range(MAX_RETRIES):
        try:
            response = requests.post(API_URL, headers=headers, data=json.dumps(payload))
            response.raise_for_status()

            result = response.json()
            json_text = result.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text')

            if not json_text:
                raise Exception("API response lacked expected JSON content.")

            parsed_json = json.loads(json_text)
            sentiment_score = parsed_json['sentimentScore']
            topic = parsed_json['topic']

            if sentiment_score > 0.5:
                mood_cat = 'Happy'
            elif 0.1 < sentiment_score <= 0.5:
                mood_cat = 'Calm/Neutral'
            elif -0.5 <= sentiment_score <= 0.1:
                mood_cat = 'Neutral/Tired'
            else:
                mood_cat = 'Sad/Anxious'

            return {'mood_score': sentiment_score, 'mood_cat': mood_cat, 'topic': topic}

        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                print(f"Error on attempt {attempt+1}: {e}. Retrying...")
                time.sleep(delay)
                delay *= 2
            else:
                print(f"Error: {e}")
                return {'mood_score': 0.0, 'mood_cat': 'Neutral/Tired', 'topic': 'General'}

# =================================================================
# 2. PHASE 2: INFERENCE (Forward Chaining)
# =================================================================

def forward_chaining(state):
    inferred_action = 'Neutral'
    mood_cat = state['mood_cat']
    topic = state['topic']

    print("\n--- PHASE 2: Inference (Forward Chaining) ---")
    print(f"   [FACTS]: Mood: {mood_cat}, Topic: {topic}")

    for rule in KNOWLEDGE_BASE:
        if rule['mood_cat'] == mood_cat and rule['topic'] == topic:
            inferred_action = rule['action']
            print(f"   [RULE MATCH]: Matched ({mood_cat} ^ {topic}) => {inferred_action}")
            break

    return inferred_action

# =================================================================
# 3. PHASE 3: PLANNING (A* Search)
# =================================================================

class PlanningNode:
    def __init__(self, action, current_score, g_cost, parent=None):
        self.action = action
        self.current_score = current_score 
        self.g_cost = g_cost 
        self.parent = parent
        self.h_cost = abs(TARGET_MOOD_SCORE - self.current_score)
        self.f_cost = self.g_cost + self.h_cost
    def __lt__(self, other):
        return self.f_cost < other.f_cost

def a_star_plan(initial_score, desired_action):
    print("\n--- PHASE 3: Planning (A* Search) ---")
    MAX_DEPTH = 2
    best_plan = [desired_action]
    first_action_impact = ACTION_IMPACT.get(desired_action, 0.1)
    score_after_step1 = min(1.0, initial_score + first_action_impact)
    root = PlanningNode(desired_action, score_after_step1, 1)
    open_list = [root]
    heapq.heapify(open_list)

    while open_list:
        node = heapq.heappop(open_list)
        if node.g_cost == MAX_DEPTH:
            best_plan = [node.parent.action, node.action] if node.parent else [node.action]
            break
        for next_action in NEXT_ACTIONS:
            next_score = min(1.0, node.current_score + ACTION_IMPACT.get(next_action, 0.1))
            heapq.heappush(open_list, PlanningNode(next_action, next_score, node.g_cost+1, node))
    print(f"   [RESULT]: Optimal Plan: {' -> '.join(best_plan)}")
    return best_plan

# =================================================================
# 4. AGENT EXECUTION LOOP
# =================================================================

def run_agent(user_input):
    print("=" * 60)
    print(f"USER INPUT: \"{user_input}\"")

    state = analyze_text_with_gemini(user_input)
    print(f"\n--- PHASE 1 COMPLETED ---")
    print(f"   Mood: {state['mood_cat']} (Score: {state['mood_score']:.2f}) | Topic: {state['topic']}")

    desired_action = forward_chaining(state)
    optimal_plan = a_star_plan(state['mood_score'], desired_action)

    response_action = optimal_plan[0]
    agent_response = ACTIONS[response_action]

    print("\n--- PHASE 4: Agent Response ---")
    print(f"[ACTION]: {response_action}")
    print(f"[RESPONSE]: {agent_response}")
    print("=" * 60)

# =================================================================
# 5. MAIN LOOP — Real-Time Chat Mode
# =================================================================

if __name__ == "__main__":
    print("🤖 Mood-Sensing AI Agent (Real-Time Mode)")
    print("Type 'exit' anytime to quit.\n")

    context = {
        'last_mood': None,
        'last_topic': None,
        'last_score': 0.0
    }

    while True:
        user_input = input("You: ")
        if user_input.lower() in ['exit', 'quit']:
            print("👋 Goodbye! Take care of yourself.")
            break

        if not user_input.strip():
            print("(Please type something!)")
            continue

        # Handle short / vague replies using memory
        short_responses = ["okay", "ok", "hmm", "yeah", "fine", "alright", "good"]
        if user_input.lower().strip() in short_responses and context['last_mood']:
            print("\n(Reusing previous emotional context for continuity...)\n")
            state = {
                'mood_score': context['last_score'],
                'mood_cat': context['last_mood'],
                'topic': context['last_topic']
            }
        else:
            # Normal Gemini analysis
            state = analyze_text_with_gemini(user_input)
            context['last_mood'] = state['mood_cat']
            context['last_topic'] = state['topic']
            context['last_score'] = state['mood_score']

        # Inference + Planning
        desired_action = forward_chaining(state)
        optimal_plan = a_star_plan(state['mood_score'], desired_action)
        response_action = optimal_plan[0]
        agent_response = ACTIONS[response_action]

        print("\n--- PHASE 4: Agent Response ---")
        print(f"[ACTION]: {response_action}")
        print(f"[RESPONSE]: {agent_response}")
        print("=" * 60)
