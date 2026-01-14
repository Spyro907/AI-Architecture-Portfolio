import requests
import json
import time
import threading
from typing import Dict, List, Optional
import pickle
import os

class KnowledgeDistillationSystem:
    def __init__(self, config: Dict):
        self.base_url = config['base_url']
        self.moonlight_model_id = config['moonlight_model_id']
        self.rag_guide_model_id = config['rag_guide_model_id'] 
        self.cosmos_model_id = config['cosmos_model_id']
        
        # Knowledge accumulation
        self.knowledge_base = []
        self.distillation_rounds = []
        self.essay_framework = {}
        
        self.max_rounds = 8  # Focused distillation, not endless deliberation
        self.stop_flag = threading.Event()
        
    def save_knowledge(self, filename: str = "knowledge_base.pkl"):
        """Save accumulated knowledge for later essay writing"""
        with open(filename, 'wb') as f:
            pickle.dump({
                'knowledge_base': self.knowledge_base,
                'essay_framework': self.essay_framework,
                'distillation_rounds': self.distillation_rounds
            }, f)
        print(f"💾 Knowledge saved to {filename}")
    
    def load_knowledge(self, filename: str = "knowledge_base.pkl"):
        """Load previously saved knowledge"""
        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                data = pickle.load(f)
                self.knowledge_base = data['knowledge_base']
                self.essay_framework = data['essay_framework']
                self.distillation_rounds = data['distillation_rounds']
            print(f"📂 Loaded previous knowledge: {len(self.knowledge_base)} concepts")
            return True
        return False
    
    def query_model(self, model_id: str, prompt: str, system_msg: str = None, **kwargs) -> str:
        """Efficient model querying - no poetry, just results"""
        messages = []
        if system_msg:
            messages.append({"role": "system", "content": system_msg})
        messages.append({"role": "user", "content": prompt})
        
        payload = {
            "model": model_id,
            "messages": messages,
            "temperature": kwargs.get('temperature', 0.3),
            "max_tokens": kwargs.get('max_tokens', 4096),
            "stream": False
        }
        
        try:
            response = requests.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                timeout=kwargs.get('timeout', 120)
            )
            result = response.json()['choices'][0]['message']['content']
            return result
        except Exception as e:
            return f"Error: {str(e)}"
    
    def rag_get_context(self, task: str, round_num: int, previous_knowledge: List[str]) -> str:
        """RAG provides focused context - no fluff"""
        print(f"📚 RAG Guide → Loading contextual foundation...")
        
        rag_prompt = f"""
TASK: {task}
DISTILLATION ROUND: {round_num}
PREVIOUS KNOWLEDGE: {chr(10).join([f"- {k[:100]}..." for k in previous_knowledge[-3:]]) if previous_knowledge else "First round"}

Provide precise, actionable information for this task. Focus on:
1. Key facts and data points
2. Relevant frameworks or methodologies  
3. Critical context needed for deep understanding
4. Connections to previous knowledge

Be comprehensive but concise. This knowledge will be distilled into an essay.
"""
        
        context = self.query_model(
            self.rag_guide_model_id,
            rag_prompt,
            "You are RAG Guide - provide dense, accurate information. No commentary, just knowledge.",
            temperature=0.1,
            max_tokens=2048
        )
        
        # Store in knowledge base
        self.knowledge_base.append(f"Round {round_num} RAG Context: {context[:300]}...")
        return context
    
    def moonlight_teach_concept(self, task: str, context: str, round_num: int, cosmos_previous_understanding: str = "") -> Dict:
        """Moonlight teaches core concepts to Cosmos"""
        print(f"🌙 Moonlight → Teaching core concepts to Cosmos...")
        
        teach_prompt = f"""
TASK: {task}
CONTEXT: {context}
COSMOS CURRENT UNDERSTANDING: {cosmos_previous_understanding if cosmos_previous_understanding else "Initial state"}

As Moonlight, distill the most critical insights about this topic. Teach Cosmos:

ESSENTIAL CONCEPTS:
- Core principles that must be understood
- Key relationships and patterns  
- Critical frameworks for analysis

PRACTICAL APPLICATION:
- How this knowledge applies to essay writing
- What makes this information actionable
- Common misunderstandings to avoid

ADVANCED SYNTHESIS:
- Connections to broader knowledge domains
- Implications and significance
- How this builds toward comprehensive understanding

Structure your teaching for maximum retention and utility. Cosmos will use this to write an exceptional essay.
"""
        
        teaching = self.query_model(
            self.moonlight_model_id,
            teach_prompt,
            "You are Moonlight - an elite knowledge distiller. Teach complex concepts with clarity and precision. Focus on transferable understanding.",
            temperature=0.4,
            max_tokens=3072
        )
        
        return teaching
    
    def cosmos_integrate_knowledge(self, task: str, rag_context: str, moonlight_teaching: str, round_num: int) -> Dict:
        """Cosmos integrates knowledge and builds essay framework"""
        print(f"🌌 Cosmos → Integrating knowledge and building essay structure...")
        
        integrate_prompt = f"""
TASK: {task}
RAG CONTEXT: {rag_context}
MOONLIGHT TEACHING: {moonlight_teaching}
DISTILLATION ROUND: {round_num}

As Cosmos, integrate this knowledge and demonstrate your understanding:

KNOWLEDGE INTEGRATION:
- What are the 3-5 most important concepts you've learned?
- How do they connect to form a coherent understanding?
- What insights emerge from combining RAG context with Moonlight's teaching?

ESSAY FRAMEWORK DEVELOPMENT:
- How would you structure an essay about this topic?
- What would be your thesis statement?
- What key sections or arguments would you include?

READINESS ASSESSMENT:
- What additional knowledge do you need?
- Are there gaps in your understanding?
- Are you ready to write this essay, or do you need more rounds?

Be specific and practical. Show that you can apply this knowledge effectively.
"""
        
        integration = self.query_model(
            self.cosmos_model_id,
            integrate_prompt,
            "You are Cosmos - a knowledge integration engine. You absorb information and structure it for practical application. Be precise and actionable.",
            temperature=0.3,
            max_tokens=4096
        )
        
        # Extract essay framework if this is the first round or framework has evolved
        if round_num == 1 or round_num % 2 == 0:
            framework_prompt = f"""
Based on your current understanding, outline the essay structure:

TASK: {task}
CURRENT UNDERSTANDING: {integration}

Provide a clear essay outline with:
1. Thesis statement
2. 3-5 main sections with key points
3. Supporting evidence needed
4. Conclusion approach

Keep it practical for immediate writing.
"""
            
            framework = self.query_model(
                self.cosmos_model_id,
                framework_prompt,
                "Extract practical essay structure from knowledge",
                temperature=0.2,
                max_tokens=2048
            )
            self.essay_framework[f"round_{round_num}"] = framework
        
        return integration
    
    def run_distillation_round(self, task: str, round_num: int) -> Dict:
        """Execute one round of knowledge distillation"""
        print(f"\n{'='*60}")
        print(f"🔄 KNOWLEDGE DISTILLATION ROUND {round_num}")
        print(f"{'='*60}")
        
        # Get previous knowledge for context
        previous_knowledge = self.knowledge_base[-3:] if self.knowledge_base else []
        cosmos_previous = self.distillation_rounds[-1]['cosmos_integration'] if self.distillation_rounds else ""
        
        # Phase 1: RAG provides context
        rag_context = self.rag_get_context(task, round_num, previous_knowledge)
        time.sleep(0.5)
        
        # Phase 2: Moonlight teaches core concepts
        moonlight_teaching = self.moonlight_teach_concept(task, rag_context, round_num, cosmos_previous)
        time.sleep(0.5)
        
        # Phase 3: Cosmos integrates and builds framework
        cosmos_integration = self.cosmos_integrate_knowledge(task, rag_context, moonlight_teaching, round_num)
        
        round_result = {
            'round': round_num,
            'rag_context': rag_context,
            'moonlight_teaching': moonlight_teaching,
            'cosmos_integration': cosmos_integration,
            'timestamp': time.time()
        }
        
        self.distillation_rounds.append(round_result)
        
        print(f"\n✅ Round {round_num} complete - Knowledge integrated")
        return round_result
    
    def assess_readiness(self) -> bool:
        """Check if Cosmos has sufficient knowledge for essay writing"""
        if not self.distillation_rounds:
            return False
            
        latest = self.distillation_rounds[-1]['cosmos_integration']
        
        readiness_indicators = [
            'thesis', 'structure', 'framework', 'outline',
            'ready to write', 'sufficient understanding', 'clear argument'
        ]
        
        latest_lower = latest.lower()
        indicator_count = sum(1 for indicator in readiness_indicators if indicator in latest_lower)
        
        return indicator_count >= 3 or len(self.distillation_rounds) >= 4
    
    def run_knowledge_distillation(self, task: str):
        """Main knowledge distillation process"""
        print("\n" + "="*60)
        print("🚀 KNOWLEDGE DISTILLATION: Moonlight → Cosmos")
        print("="*60)
        print(f"📋 Task: {task}")
        print(f"🔄 Max rounds: {self.max_rounds}")
        print("💾 Knowledge will be saved for essay writing")
        print("="*60 + "\n")
        
        time.sleep(1)
        
        for round_num in range(1, self.max_rounds + 1):
            if self.stop_flag.is_set():
                print("\n🛑 Distillation stopped!")
                break
            
            try:
                round_result = self.run_distillation_round(task, round_num)
                
                # Check if Cosmos is ready
                if self.assess_readiness():
                    print(f"\n🎯 Cosmos achieved sufficient understanding at round {round_num}")
                    break
                    
                if round_num < self.max_rounds:
                    print(f"\n⏭️  Continuing to round {round_num + 1}...")
                    time.sleep(1)
                    
            except KeyboardInterrupt:
                print("\n🛑 User interrupted distillation!")
                self.stop_flag.set()
                break
        
        # Final knowledge consolidation
        self.consolidate_knowledge()
        
    def consolidate_knowledge(self):
        """Create final knowledge package for essay writing"""
        print("\n" + "="*60)
        print("📦 CONSOLIDATING KNOWLEDGE FOR ESSAY WRITING")
        print("="*60)
        
        if not self.distillation_rounds:
            print("No knowledge to consolidate!")
            return
        
        # Get the latest essay framework
        latest_framework = self.essay_framework.get(f"round_{len(self.distillation_rounds)}", 
                        self.essay_framework.get(f"round_{len(self.distillation_rounds)-1}", ""))
        
        consolidation_prompt = f"""
Based on {len(self.distillation_rounds)} rounds of knowledge distillation, create a comprehensive knowledge package for essay writing.

ESSAY FRAMEWORK:
{latest_framework}

DISTILLED KNOWLEDGE:
{chr(10).join([f"Round {r['round']}: {r['cosmos_integration'][:200]}..." for r in self.distillation_rounds[-3:]])}

Create a ready-to-use knowledge package that enables immediate essay writing.
"""
        
        knowledge_package = self.query_model(
            self.cosmos_model_id,
            consolidation_prompt,
            "Create practical knowledge packages for immediate application",
            temperature=0.2,
            max_tokens=3072
        )
        
        self.knowledge_base.append(f"FINAL KNOWLEDGE PACKAGE: {knowledge_package}")
        
        print("✅ Knowledge consolidated and ready for essay writing!")
        print(f"\n📝 Essay Framework:\n{latest_framework}")
        
        # Save everything
        self.save_knowledge()
    
    def write_essay_with_cosmos(self, specific_instructions: str = "") -> str:
        """Use the distilled knowledge to write the essay with Cosmos"""
        if not self.knowledge_base:
            print("❌ No knowledge available. Run distillation first.")
            return ""
        
        print("\n" + "="*60)
        print("📝 COSMOS ESSAY WRITING MODE")
        print("="*60)
        
        essay_prompt = f"""
Using all the distilled knowledge, write a comprehensive essay.

KNOWLEDGE BASE:
{self.knowledge_base[-1] if self.knowledge_base else 'No knowledge'}

ESSAY FRAMEWORK:
{self.essay_framework.get(f"round_{len(self.distillation_rounds)}", "")}

SPECIFIC INSTRUCTIONS: {specific_instructions}

Write a well-structured, insightful essay that demonstrates deep understanding of the topic. Use clear arguments, evidence, and logical flow.
"""
        
        print("🖋️  Cosmos is writing your essay...")
        essay = self.query_model(
            self.cosmos_model_id,
            essay_prompt,
            "You are Cosmos - write exceptional essays using distilled knowledge. Be clear, insightful, and practical.",
            temperature=0.4,
            max_tokens=6144
        )
        
        return essay

# Configuration - focused and efficient
config = {
    'base_url': 'http://10.132.26.87:1234',
    'moonlight_model_id': 'moonlight-16b-a3b-instruct_moe',
    'rag_guide_model_id': 'liquidai_lfm2-1.2b-rag',
    'cosmos_model_id': 'cosmos-reason1-7b@q5_k_s',  # Your star performer
}

def main():
    print("""
    🌙→🌌 KNOWLEDGE DISTILLATION SYSTEM
    ==================================
    Moonlight teaches → Cosmos learns → You get essays
    """)
    
    # Check for existing knowledge
    distiller = KnowledgeDistillationSystem(config)
    
    if distiller.load_knowledge():
        use_existing = input("📂 Loaded previous knowledge. Use it? (y/n): ").lower().strip()
        if use_existing == 'y':
            essay = distiller.write_essay_with_cosmos()
            print(f"\n📄 ESSAY:\n{essay}")
            return
    
    task = input("\n📋 Enter learning task for distillation: ").strip()
    
    if not task:
        print("❌ No task provided.")
        return
    
    try:
        # Run knowledge distillation
        distiller.run_knowledge_distillation(task)
        
        # Option to write essay immediately
        write_now = input("\n🖋️  Write essay now? (y/n): ").lower().strip()
        if write_now == 'y':
            instructions = input("Any specific instructions? (press enter for none): ")
            essay = distiller.write_essay_with_cosmos(instructions)
            print(f"\n📄 FINAL ESSAY:\n{essay}")
            
    except KeyboardInterrupt:
        print("\n🛑 Process interrupted by user")
    
    print("\n✨ Knowledge distillation complete. Run again to continue or write essay.")

if __name__ == "__main__":
    main()