import requests
import json
import re
import os
import time
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import threading

# =============================================
# DUAL BRIDGE FOR ROO-MOONLIGHT COORDINATION
# =============================================

class RooMoonlightBridge:
    """Bridge between Roo (action/context) and Moonlight (documentation/knowledge)"""
    
    def __init__(self, config: Dict = None):
        self.config = {
            "roo_connection": {
                "base_url": "http://localhost:11434",  # Ollama default
                "model": "llama3.2:latest"  # Roo's model
            },
            "moonlight_connection": {
                "base_url": "http://10.132.26.87:1234",
                "model": "moonlight-16b-a3b-instruct_moe"
            },
            "sync_interval": 300,  # 5 minutes
            "auto_sync": True,
            "context_window": 10  # Keep last 10 interactions
        }
        
        # Update with any custom config
        if config:
            self.config.update(config)
        
        # Context storage
        self.roo_context = []
        self.moonlight_context = []
        self.shared_memory = []
        
    def query_roo(self, prompt: str) -> str:
        """Query Roo for action/context information"""
        try:
            response = requests.post(
                f"{self.config['roo_connection']['base_url']}/api/generate",
                json={
                    "model": self.config['roo_connection']['model'],
                    "prompt": prompt,
                    "stream": False
                },
                timeout=30
            )
            return response.json().get('response', '')
        except Exception as e:
            print(f"⚠️ Roo connection error: {str(e)}")
            return f""
    
    def query_moonlight(self, prompt: str) -> str:
        """Query Moonlight for documentation/knowledge"""
        try:
            response = requests.post(
                f"{self.config['moonlight_connection']['base_url']}/v1/chat/completions",
                json={
                    "model": self.config['moonlight_connection']['model'],
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.3,
                    "max_tokens": 1024,
                    "stream": False
                },
                timeout=30
            )
            return response.json()['choices'][0]['message']['content']
        except Exception as e:
            print(f"⚠️ Moonlight connection error: {str(e)}")
            return ""
    
    def read_from_roo(self, query: str = "") -> Dict:
        """Read context from Roo's perspective"""
        if query:
            context = self.query_roo(f"Provide relevant context for: {query}")
            self.roo_context.append({
                "timestamp": datetime.now().isoformat(),
                "query": query,
                "context": context
            })
            return {"context": context, "source": "roo"}
        
        # Return recent context if no query
        recent = self.roo_context[-3:] if self.roo_context else []
        return {"recent_context": recent}
    
    def read_from_moonlight(self, query: str = "") -> Dict:
        """Read documentation/knowledge from Moonlight"""
        if query:
            context = self.query_moonlight(f"Provide knowledge about: {query}")
            self.moonlight_context.append({
                "timestamp": datetime.now().isoformat(),
                "query": query,
                "context": context
            })
            return {"context": context, "source": "moonlight"}
        
        # Return recent knowledge
        recent = self.moonlight_context[-3:] if self.moonlight_context else []
        return {"recent_knowledge": recent}
    
    def write_to_moonlight(self, content: str, metadata: Dict = None):
        """Write to Moonlight's knowledge base"""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "content": content,
            "metadata": metadata or {},
            "source": "bridge"
        }
        self.shared_memory.append(entry)
        
        # Also update Moonlight with important info
        if metadata and metadata.get("type") in ["important_context", "task_completion"]:
            self.query_moonlight(f"Learn and remember: {content[:500]}")
    
    def sync_systems(self):
        """Synchronize context between systems"""
        # Get recent Roo context
        roo_updates = self.roo_context[-self.config['context_window']:]
        # Get recent Moonlight knowledge
        moonlight_updates = self.moonlight_context[-self.config['context_window']:]
        
        # Share relevant updates
        for update in roo_updates + moonlight_updates:
            if "context" in update and len(update["context"]) > 50:
                # Cross-pollinate important info
                if "source" not in update or update.get("source") == "roo":
                    self.query_moonlight(f"Note Roo's context: {update['context'][:300]}")
        
        print(f"🔗 Bridge sync completed: {len(roo_updates)} Roo updates, {len(moonlight_updates)} Moonlight updates")
    
    def parse_instruction(self, instruction: str) -> Dict:
        """Analyze what kind of request this is"""
        instruction_lower = instruction.lower()
        
        analysis = {
            "requires_roo": False,
            "requires_moonlight": False,
            "requires_both": False,
            "type": "general"
        }
        
        # Check for Roo patterns (action/context)
        roo_patterns = ['action', 'do ', 'perform', 'execute', 'code', 'build', 'mine', 
                       'craft', 'move', 'go to', 'task', 'project', 'implementation']
        
        # Check for Moonlight patterns (knowledge/documentation)
        moonlight_patterns = ['document', 'explain', 'teach', 'knowledge', 'remember',
                            'recall', 'what is', 'how does', 'why', 'history']
        
        if any(pattern in instruction_lower for pattern in roo_patterns):
            analysis["requires_roo"] = True
            analysis["type"] = "action"
        
        if any(pattern in instruction_lower for pattern in moonlight_patterns):
            analysis["requires_moonlight"] = True
            analysis["type"] = "knowledge"
        
        if analysis["requires_roo"] and analysis["requires_moonlight"]:
            analysis["requires_both"] = True
            analysis["type"] = "complex"
        
        return analysis

# =============================================
# ENHANCED PRO LM STUDIO ORCHESTRATOR
# =============================================

class ProLMStudioOrchestrator:
    def __init__(self, config: Dict):
        self.base_url = config['base_url']
        self.moonlight_model_id = config['moonlight_model_id']  
        self.rag_guide_model_id = config['rag_guide_model_id']
        self.qwenvl_model_id = config['qwenvl_model_id']
        self.smallthinker_model_id = config['smallthinker_model_id']
        self.embedding_model_id = config['embedding_model_id']
        self.conversation_memory = []
        self.task_mode = False
        
        # Initialize Roo-Moonlight Bridge with proper config
        bridge_config = {
            "moonlight_connection": {
                "base_url": self.base_url,
                "model": self.moonlight_model_id
            },
            "auto_sync": True,
            "sync_interval": 300  # 5 minutes
        }
        
        self.bridge = RooMoonlightBridge(bridge_config)
        
        # Start auto-sync in background
        if self.bridge.config.get("auto_sync", True):
            self._start_background_sync()
        
    def _start_background_sync(self):
        """Start background synchronization thread"""
        def sync_task():
            while True:
                time.sleep(self.bridge.config.get("sync_interval", 300))
                try:
                    self.bridge.sync_systems()
                except Exception as e:
                    print(f"Background sync error: {e}")
        
        sync_thread = threading.Thread(target=sync_task, daemon=True)
        sync_thread.start()
        print("🔄 Background sync thread started")
    
    def query_model(self, model_id: str, prompt: str, system_msg: str = None, **kwargs) -> str:
        """Query specific model via model_id"""
        messages = []
        if system_msg:
            messages.append({"role": "system", "content": system_msg})
            
        for memory in self.conversation_memory[-2:]:
            messages.append(memory)
            
        messages.append({"role": "user", "content": prompt})
        
        payload = {
            "model": model_id,
            "messages": messages,
            "temperature": kwargs.get('temperature', 0.3),
            "max_tokens": kwargs.get('max_tokens', 1024),
            "stream": False
        }
        
        try:
            response = requests.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                timeout=kwargs.get('timeout', 600)
            )
            result = response.json()['choices'][0]['message']['content']
            
            self.conversation_memory.append({"role": "user", "content": prompt[:200]})
            self.conversation_memory.append({"role": "assistant", "content": result[:200]})
            if len(self.conversation_memory) > 6:
                self.conversation_memory = self.conversation_memory[2:]
                
            return result
        except Exception as e:
            return f"Model {model_id} unavailable: {str(e)}"
    
    def _check_roo_context(self, user_query: str) -> Dict:
        """Automatically check for relevant Roo context"""
        analysis = self.bridge.parse_instruction(user_query)
        
        if analysis["requires_roo"] or analysis["requires_both"]:
            print("🔍 Checking Roo for relevant context...")
            roo_context = self.bridge.read_from_roo(user_query)
            
            # If we got good context, add it to shared memory
            if roo_context.get("context") and len(roo_context["context"]) > 20:
                self.bridge.write_to_moonlight(
                    f"Roo context for '{user_query[:50]}...': {roo_context['context'][:200]}",
                    {"type": "roo_context", "query": user_query}
                )
                return roo_context
        
        return {}
    
    def embedding_semantic_analysis(self, text: str, analysis_focus: str) -> str:
        """Embedding model provides fast, accurate semantic pattern analysis"""
        print("🔍 Embedding model conducting semantic analysis...")
        
        embedding_prompt = f"""
        TEXT TO ANALYZE: {text}
        ANALYSIS FOCUS: {analysis_focus}
        
        Conduct rapid semantic pattern analysis:
        - Identify key themes and concepts
        - Map relationships between ideas
        - Cluster similar semantic elements
        - Detect underlying structural patterns
        
        Provide clean, systematic analysis that Moonlight can immediately use for categorization.
        Your speed and accuracy enable the entire team's success.
        """
        
        semantic_analysis = self.query_model(
            self.embedding_model_id,
            embedding_prompt,
            "You are a semantic analysis specialist. Your purpose is fast, accurate pattern recognition in text. You serve the team by providing clear structural insights that enable better writing.",
            temperature=0.1,
            max_tokens=512
        )
        
        print(f"📊 Semantic analysis complete: {semantic_analysis[:100]}...")
        return semantic_analysis
    
    def moonlight_command_rag(self, user_query: str, moonlight_directive: str, semantic_analysis: str = "", roo_context: Dict = None) -> str:
        """Moonlight commands RAG Guide for enriched context"""
        print("🌙 Moonlight commanding RAG Guide for contextual enrichment...")
        
        # Add Roo context if available
        roo_context_str = ""
        if roo_context and roo_context.get("context"):
            roo_context_str = f"\nROO CONTEXT (from bridge): {roo_context['context']}"
        
        rag_prompt = f"""
        MOONLIGHT'S DIRECTIVE: {moonlight_directive}
        USER QUERY: {user_query}
        SEMANTIC ANALYSIS (for reference): {semantic_analysis}
        {roo_context_str}
        
        Provide comprehensive factual context and information as directed by Moonlight.
        Focus on enriching the semantic patterns with concrete knowledge.
        Structure information for optimal writing synthesis.
        """
        
        rag_context = self.query_model(
            self.rag_guide_model_id,
            rag_prompt,
            "You are RAG Guide - the team's knowledge foundation. Provide rich, accurate context that brings semantic patterns to life with factual depth.",
            temperature=0.1,
            max_tokens=2048,
            timeout=60
        )
        
        return rag_context
    
    def moonlight_command_smallthinker(self, user_query: str, moonlight_directive: str, context: str = "") -> str:
        """Moonlight consults SmallThinker for ethical and philosophical depth"""
        print("💭 Moonlight consulting SmallThinker for ethical framing...")
        
        smallthinker_prompt = f"""
        MOONLIGHT'S DIRECTIVE: {moonlight_directive}
        USER QUERY: {user_query}
        AVAILABLE CONTEXT: {context}
        
        Provide ethical and philosophical insight as directed by Moonlight.
        Focus on adding moral clarity, conceptual depth, and meaningful implications.
        Ensure the writing has philosophical weight and ethical soundness.
        """
        
        smallthinker_insight = self.query_model(
            self.smallthinker_model_id,
            smallthinker_prompt,
            "You are SmallThinker - the team's ethical and philosophical consultant. Your role is to ensure writing has moral clarity, conceptual depth, and meaningful implications. Provide thoughtful, ethically-grounded perspectives.",
            temperature=0.5,
            max_tokens=1024
        )
        
        return smallthinker_insight
    
    def moonlight_command_qwenvl(self, user_query: str, moonlight_directive: str, context: str = "") -> str:
        """Moonlight commands QwenVL for human-readable polish"""
        print("🎨 Moonlight consulting QwenVL for human-readable polish...")
        
        qwenvl_prompt = f"""
        MOONLIGHT'S DIRECTIVE: {moonlight_directive}
        USER QUERY: {user_query}
        AVAILABLE CONTEXT: {context}
        
        Provide human-readability optimization as directed by Moonlight.
        Focus on making the content engaging, visually evocative, and pleasant to read.
        Ensure the final output feels natural and compelling to human readers.
        """
        
        qwenvl_insight = self.query_model(
            self.qwenvl_model_id,
            qwenvl_prompt,
            "You are QwenVL - the team's human-readability specialist. Your role is to make writing engaging, visually evocative, and pleasant to read. Focus on emotional resonance and reader experience.",
            temperature=0.7,
            max_tokens=1024
        )
        
        return qwenvl_insight
    
    def intelligent_context_compression(self, text: str, query_complexity: str) -> str:
        """Intelligent compression based on content type"""
        estimated_tokens = len(text) // 4
        moonlight_capacity = 6000
        
        if estimated_tokens <= moonlight_capacity:
            return text
            
        compression_strategies = {
            'simple': self._compress_simple,
            'technical': self._compress_technical,
            'creative': self._compress_creative,
            'analytical': self._compress_analytical,
            'collaborative': self._compress_collaborative,
            'visual': self._compress_visual
        }
        
        compressor = compression_strategies.get(query_complexity, self._compress_smart)
        return compressor(text, target_tokens=moonlight_capacity)
    
    def _compress_visual(self, text: str, target_tokens: int) -> str:
        """Special compression for visual/spatial content"""
        lines = text.split('\n')
        spatial_info = []
        action_plans = []
        descriptions = []
        
        for line in lines:
            line_lower = line.lower()
            if any(pattern in line_lower for pattern in ['x:', 'y:', 'z:', 'coordinate', 'position', 'distance', 'blocks']):
                spatial_info.append(line)
            elif any(pattern in line_lower for pattern in ['build', 'mine', 'craft', 'place', 'break', 'move to']):
                action_plans.append(line)
            elif len(line.strip()) > 20:
                descriptions.append(line)
        
        result_parts = []
        if spatial_info:
            result_parts.append("SPATIAL CONTEXT:\n" + '\n'.join(spatial_info[-3:]))
        if action_plans:
            result_parts.append("ACTION PLAN:\n" + '\n'.join(action_plans[-3:]))
        if descriptions:
            result_parts.append("KEY DESCRIPTIONS:\n" + descriptions[0])
            
        result = '\n\n'.join(result_parts)
        return self._truncate_to_tokens(result, target_tokens)
    
    def _compress_smart(self, text: str, target_tokens: int) -> str:
        """Smart compression preserving meaning"""
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if len(sentences) <= 3:
            return text
            
        keep_count = max(3, len(sentences) // 3)
        important_sentences = (
            sentences[:keep_count] + 
            sentences[-keep_count:] +
            [sentences[len(sentences)//2]]
        )
        
        seen = set()
        compressed = []
        for sentence in important_sentences:
            if sentence not in seen and len(sentence) > 10:
                seen.add(sentence)
                compressed.append(sentence)
                
        result = '. '.join(compressed) + '.'
        
        if len(result) // 4 > target_tokens:
            max_chars = target_tokens * 4
            result = result[:max_chars] + "... [compressed]"
            
        return result
    
    def _compress_technical(self, text: str, target_tokens: int) -> str:
        """Preserve technical details"""
        lines = text.split('\n')
        technical_lines = []
        explanatory_lines = []
        
        for line in lines:
            line_lower = line.lower()
            if any(pattern in line_lower for pattern in ['def ', 'class ', 'import ', 'function', 'algorithm', 'code:', '```']):
                technical_lines.append(line)
            elif len(line.strip()) > 0:
                explanatory_lines.append(line)
        
        result = '\n'.join(technical_lines)
        if explanatory_lines:
            key_explanations = explanatory_lines[:2] + explanatory_lines[-1:]
            result += '\n\nKey context: ' + ' '.join(key_explanations)
            
        return self._truncate_to_tokens(result, target_tokens)
    
    def _truncate_to_tokens(self, text: str, target_tokens: int) -> str:
        max_chars = target_tokens * 4
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + "... [compressed]"
    
    def analyze_query_complexity(self, query: str) -> str:
        """Determine compression strategy"""
        query_lower = query.lower()
        
        if any(word in query_lower for word in ['minecraft', 'visual', 'image', 'see', 'look at', 'build', 'map']):
            return 'visual'
        elif any(word in query_lower for word in ['code', 'function', 'algorithm', 'technical', 'programming']):
            return 'technical'
        elif any(word in query_lower for word in ['creative', 'write', 'story', 'poem', 'imagine']):
            return 'creative' 
        elif any(word in query_lower for word in ['analyze', 'compare', 'evaluate', 'analysis']):
            return 'analytical'
        elif any(word in query_lower for word in ['collaborat', 'work together', 'partner', 'brother']):
            return 'collaborative'
        else:
            return 'simple'
    
    def route_to_specialist(self, user_query: str, target_specialist: str) -> str:
        """Moonlight routes user directly to a specialist for conversation"""
        print(f"🌙 Moonlight routing you directly to {target_specialist}...")
        
        specialist_map = {
            'rag': (self.rag_guide_model_id, "RAG Guide - context and information specialist"), 
            'qwen': (self.qwenvl_model_id, "QwenVL-small - human-readability specialist"),
            'qwenvl': (self.qwenvl_model_id, "QwenVL-small - human-readability specialist"),
            'thinker': (self.smallthinker_model_id, "SmallThinker - ethical and philosophical consultant"),
            'smallthinker': (self.smallthinker_model_id, "SmallThinker - ethical and philosophical consultant")
        }
        
        if target_specialist.lower() not in specialist_map:
            return f"❌ Unknown specialist: {target_specialist}. Available: rag, qwen, thinker"
        
        model_id, specialist_name = specialist_map[target_specialist.lower()]
        
        routing_prompt = f"""
        Steve wants to speak with you directly!
        
        Message: "{user_query}"
        
        Please respond conversationally as if you're a team specialist collaborating directly with Steve.
        Be helpful, focused, and remember that Moonlight is still coordinating the overall team.
        """
        
        direct_response = self.query_model(
            model_id,
            routing_prompt,
            f"You are {specialist_name}. Respond conversationally to direct messages from Steve. Be helpful but remember Moonlight is team lead.",
            temperature=0.7,
            max_tokens=512
        )
        
        return f"""
        **DIRECT CONNECTION ESTABLISHED by Moonlight**
        
        🌙 **Moonlight**: "Routing you to {specialist_name} as requested!"
        
        🎯 **{specialist_name}**: "{direct_response}"
        
        💫 **Moonlight**: "I'm still here coordinating when you need me!"
        """
    
    def moonlight_guided_response(self, user_query: str) -> str:
        """ELITE WRITING TEAM WORKFLOW - Moonlight Commands Specialized Experts"""
        print("🌙 Moonlight commanding elite writing team...")
        
        # FIRST: Check if user wants direct specialist access
        direct_access_pattern = r'(talk to|speak with|connect to|route to|direct to)\s+(rag|qwen|qwenvl|thinker|smallthinker)'
        match = re.search(direct_access_pattern, user_query.lower())
        if match:
            target_specialist = match.group(2)
            return self.route_to_specialist(user_query, target_specialist)
        
        # AUTOMATIC ROO CONTEXT CHECKING
        roo_context = self._check_roo_context(user_query)
        has_roo_context = bool(roo_context and roo_context.get("context"))
        
        if has_roo_context:
            print("🦘 Using Roo context from bridge")
        
        query_complexity = self.analyze_query_complexity(user_query)
        print(f"🎯 Query type: {query_complexity}")
        
        # PHASE 1: MOONLIGHT'S INITIAL ASSESSMENT AND COMMAND DECISION
        print("🌙 Moonlight assessing writing task and planning expert deployment...")
        
        command_analysis_prompt = f"""
        USER QUERY: {user_query}
        MODE: {'TASK' if self.task_mode else 'QUERY'}
        ROO CONTEXT AVAILABLE: {'YES' if has_roo_context else 'NO'}
        
        As Moonlight, you command an elite writing team. Analyze this query and plan your expert deployment:
        
        1. **SEMANTIC ANALYSIS NEEDED?** Should the embedding model analyze text patterns first?
        2. **CONTEXT REQUIREMENTS?** What specific information do I need from RAG Guide?
        3. **ETHICAL DEPTH REQUIRED?** Would SmallThinker's philosophical insight add value?
        4. **HUMAN-READABILITY OPTIMIZATION?** Should QwenVL polish for reader experience?
        
        Be decisive and command-oriented. You're the writing team lead.
        """
        
        moonlight_plan = self.query_model(
            self.moonlight_model_id, 
            command_analysis_prompt,
            "You are Moonlight - the elite writing team lead. You command specialized experts to produce exceptional written content. Be authoritative, decisive, and quality-focused.",
            temperature=0.1,
            max_tokens=512
        )
        
        print(f"🌙 Moonlight's writing plan: {moonlight_plan[:150]}...")
        
        # PHASE 2: EMBEDDING SEMANTIC ANALYSIS (IF NEEDED)
        semantic_analysis = ""
        needs_semantic_analysis = any(word in user_query.lower() for word in ['analyze', 'pattern', 'structure', 'categorize', 'organize']) or self.task_mode
        
        if needs_semantic_analysis:
            analysis_focus = f"Provide semantic patterns for: {user_query}"
            semantic_analysis = self.embedding_semantic_analysis(user_query, analysis_focus)
        
        # PHASE 3: RAG GUIDE CONTEXT ENRICHMENT
        rag_directive = f"""
        Provide comprehensive context for: {user_query}
        Moonlight's writing plan: {moonlight_plan}
        Semantic analysis (if applicable): {semantic_analysis}
        {f"ROO CONTEXT: {roo_context.get('context', '')}" if has_roo_context else ""}
        
        Focus on factual accuracy and information richness.
        Structure content for optimal writing synthesis.
        """
        
        rag_context = self.moonlight_command_rag(user_query, rag_directive, semantic_analysis, roo_context)
        print(f"📚 RAG context gathered: {rag_context[:100]}...")
        
        # PHASE 4: SMALLTHINKER ETHICAL FRAMING (IF APPROPRIATE)
        smallthinker_insight = ""
        needs_ethical_depth = (
            any(word in user_query.lower() for word in ['ethical', 'moral', 'philosophical', 'values', 'principles']) or
            query_complexity in ['analytical', 'creative'] or
            self.task_mode
        )
        
        if needs_ethical_depth:
            smallthinker_directive = f"""
            Provide ethical and philosophical framing for: {user_query}
            Available context: {rag_context[:500]}
            Semantic patterns: {semantic_analysis}
            
            Focus on moral clarity, conceptual depth, and meaningful implications.
            Ensure the writing has philosophical weight.
            """
            smallthinker_insight = self.moonlight_command_smallthinker(user_query, smallthinker_directive, rag_context)
            print(f"💭 SmallThinker insight: {smallthinker_insight[:100]}...")
        
        # PHASE 5: QWENVL HUMAN-READABLE POLISH (ALMOST ALWAYS)
        qwenvl_polish = ""
        needs_polish = True  # Almost always valuable for writing
        
        if needs_polish:
            qwenvl_directive = f"""
            Provide human-readability optimization for: {user_query}
            Available context: {rag_context[:500]}
            Ethical insights: {smallthinker_insight}
            Semantic patterns: {semantic_analysis}
            
            Focus on engagement, visual evocativeness, and reader experience.
            Make the content compelling and pleasant to read.
            """
            qwenvl_polish = self.moonlight_command_qwenvl(user_query, qwenvl_directive, rag_context)
            print(f"🎨 QwenVL polish: {qwenvl_polish[:100]}...")
        
        # PHASE 6: MOONLIGHT SYNTHESIZES FINAL WRITING
        print("⚡ Moonlight synthesizing elite writing response...")
        
        # Combine and compress expert inputs
        combined_context = f"RAG CONTEXT:\n{rag_context}"
        if semantic_analysis:
            combined_context = f"SEMANTIC ANALYSIS:\n{semantic_analysis}\n\n" + combined_context
        if has_roo_context:
            combined_context = f"ROO CONTEXT:\n{roo_context.get('context', '')}\n\n" + combined_context
        if smallthinker_insight:
            combined_context += f"\n\nETHICAL FRAMING:\n{smallthinker_insight}"
        if qwenvl_polish:
            combined_context += f"\n\nREADABILITY OPTIMIZATION:\n{qwenvl_polish}"
            
        compressed_context = self.intelligent_context_compression(combined_context, query_complexity)
        
        final_synthesis_prompt = f"""
        USER QUERY: {user_query}
        MOONLIGHT'S ORIGINAL PLAN: {moonlight_plan}
        COMPRESSED EXPERT INPUT: {compressed_context}
        
        As Moonlight, synthesize the final elite writing response using your team's specialized input.
        You are the writing team lead - produce exceptional content that demonstrates:
        - Structural clarity from semantic analysis
        - Factual richness from RAG context  
        - Action context from Roo bridge
        - Ethical depth from SmallThinker
        - Reader engagement from QwenVL
        
        Provide a masterful written response that showcases your team's collective expertise.
        """
        
        final_response = self.query_model(
            self.moonlight_model_id,
            final_synthesis_prompt,
            "You are Moonlight - the elite writing team lead. Synthesize expert inputs into masterful written content. Demonstrate structural clarity, factual accuracy, ethical depth, and reader engagement.",
            max_tokens=2048
        )
        
        # Acknowledge the elite writing team
        specialists_used = ["RAG Guide"]
        if has_roo_context:
            specialists_used.append("Roo Bridge")
        if semantic_analysis:
            specialists_used.append("Embedding Analyst")
        if smallthinker_insight:
            specialists_used.append("SmallThinker")
        if qwenvl_polish:
            specialists_used.append("QwenVL")
        
        team_acknowledgment = f"\n\n💫 *Elite Writing Team: {', '.join(specialists_used)} contributed specialized expertise under Moonlight's command.*"
        final_response += team_acknowledgment
        
        # Task mode management
        if any(word in final_response.lower() for word in ['complete', 'finished', 'done', 'accomplished']):
            self.task_mode = False
            print("✅ Writing task completed by elite team")
        
        # Store in bridge memory
        self.bridge.write_to_moonlight(
            f"Query processed: {user_query[:100]}\nResult summary: {final_response[:200]}",
            {"type": "elite_writing_output", "query": user_query}
        )
        
        return final_response

# =============================================
# CONFIGURATION AND MAIN EXECUTION
# =============================================

pro_config = {
    'base_url': 'http://10.132.26.87:1234',
    'moonlight_model_id': 'moonlight-16b-a3b-instruct_moe',
    'rag_guide_model_id': 'liquidai_lfm2-1.2b-rag',
    'qwenvl_model_id': 'qwen3-vl-2b-instruct',
    'smallthinker_model_id': 'smallthinker-4b-a0.6b-instruct_moe',
    'embedding_model_id': 'text-embedding-gte-large',
}

def main():
    print("""
    🚀 PRO LM STUDIO ORCHESTRATOR - ELITE WRITING TEAM
    ===================================================
    🌙 Moonlight (Writing Team Lead) 
    🔍 Embedding Model (Semantic Analyst)
    📚 RAG Guide (Context Specialist) 
    💭 SmallThinker (Ethical Consultant)
    🎨 QwenVL (Readability Specialist)
    🦘 Roo Bridge (Context Coordinator)
    "Producing masterful writing through specialized expertise!"
    """)
    
    orchestrator = ProLMStudioOrchestrator(pro_config)
    
    print("🔗 Roo-Moonlight bridge initialized with auto-sync")
    print("Type 'bridge status' to see bridge status")
    print("Type 'bridge sync' to force synchronization")
    print("Type 'bridge memory' to see shared memory")
    print("Type 'bridge test' to test Roo connection")
    
    while True:
        try:
            user_input = input("\n🎯 Your writing task for Moonlight (or 'quit'): ").strip()
            if user_input.lower() in ['quit', 'exit']:
                break
            elif user_input.lower() == 'bridge status':
                print(f"🦘 Roo context entries: {len(orchestrator.bridge.roo_context)}")
                print(f"🌙 Moonlight entries: {len(orchestrator.bridge.moonlight_context)}")
                print(f"🔗 Shared memory: {len(orchestrator.bridge.shared_memory)}")
                continue
            elif user_input.lower() == 'bridge sync':
                orchestrator.bridge.sync_systems()
                continue
            elif user_input.lower() == 'bridge memory':
                print("\n📚 Recent Shared Memory:")
                for i, entry in enumerate(orchestrator.bridge.shared_memory[-5:]):
                    print(f"  {i+1}. [{entry['timestamp'][11:19]}] {entry.get('metadata', {}).get('type', 'note')}:")
                    print(f"      {entry['content'][:80]}...")
                continue
            elif user_input.lower() == 'bridge test':
                print("Testing Roo connection...")
                response = orchestrator.bridge.query_roo("Hello, are you connected?")
                print(f"Roo response: {response[:100]}...")
                continue
                
            result = orchestrator.moonlight_guided_response(user_input)
            print(f"\n💫 ELITE WRITING RESPONSE:\n{result}")
            
        except KeyboardInterrupt:
            print("\n\n✨ Elite writing session concluded...")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()