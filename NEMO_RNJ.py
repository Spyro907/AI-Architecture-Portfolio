"""
Multi-Agent Book Analysis System - Optimized Edition
Features:
- Asynchronous role-based collaboration with lfm2-1.2b-rag
- RAM/VRAM estimation and optimization
- 5-level recursive analysis
- Debate and consensus mechanisms
- Latency-aware load balancing
- Error resilience and graceful degradation
"""

import asyncio
import aiohttp
import json
import time
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum
import psutil
from collections import deque
import logging
import uuid
import re

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ==================== Configuration ====================

class ModelType(Enum):
    NEMOTRON = "nemotron-3-nano-30b-a3b_moe"
    LFM2 = "lfm2-1.2b-rag"  # Your reliable backup model

class AgentRole(Enum):
    ANALYZER = "analyst"
    CRITIC = "critic"
    CATEGORIZER = "categorizer"
    SUMMARIZER = "summarizer"
    DEBATER = "debater"
    COORDINATOR = "coordinator"

@dataclass
class ModelConfig:
    name: str
    url: str = "http://172.29.176.1:1234"
    context_window: int = 4096  # Adjusted for lfm2-1.2b-rag
    estimated_vram_per_token: float = 0.00005  # GB per token (smaller model)
    estimated_ram_per_request: float = 0.3      # GB per request (more efficient)
    latency_factor: float = 1.0
    max_retries: int = 3
    
    @property
    def endpoint(self) -> str:
        return f"{self.url}/v1/completions"

class TaskComplexity(Enum):
    SIMPLE = "SIMPLE"      # Quick categorization
    MODERATE = "MODERATE"  # Basic analysis
    COMPLEX = "COMPLEX"    # Detailed review
    DEEP = "DEEP"          # Recursive analysis
    DEBATE = "DEBATE"      # Multi-agent debate

# ==================== Resource Manager ====================

class ResourceEstimator:
    """Estimates and manages RAM/VRAM allocation with compounding wisdom"""
    
    def __init__(self):
        self.update_system_stats()
        
    def update_system_stats(self):
        """Update current system statistics"""
        self.system_ram = psutil.virtual_memory().total / (1024**3)  # GB
        self.available_ram = psutil.virtual_memory().available / (1024**3)
        self.ram_usage_history = deque(maxlen=10)
        
    def estimate_task_resources(self, task_complexity: TaskComplexity, 
                               text_length: int, model: ModelConfig) -> Dict[str, float]:
        """Estimate resources needed for a task with compounding accuracy"""
        
        # Base estimates for lfm2-1.2b-rag (more efficient)
        base_ram = model.estimated_ram_per_request
        base_vram = text_length * model.estimated_vram_per_token
        
        # Complexity multipliers - like compounding interest
        multipliers = {
            TaskComplexity.SIMPLE.value: 1.0,
            TaskComplexity.MODERATE.value: 1.3,  # Lower multipliers for smaller model
            TaskComplexity.COMPLEX.value: 1.7,
            TaskComplexity.DEEP.value: 2.2,
            TaskComplexity.DEBATE.value: 2.8
        }
        
        multiplier = multipliers.get(task_complexity.value, 1.0)
        
        # Compound the wisdom: learning from history
        if self.ram_usage_history:
            historical_avg = sum(self.ram_usage_history) / len(self.ram_usage_history)
            # Blend with historical data for better estimates
            final_multiplier = (multiplier * 0.7) + (historical_avg * 0.3)
        else:
            final_multiplier = multiplier
        
        estimated_ram = base_ram * final_multiplier
        self.ram_usage_history.append(final_multiplier)
        
        return {
            'estimated_ram_gb': estimated_ram,
            'estimated_vram_gb': base_vram * final_multiplier,
            'estimated_tokens': min(text_length * final_multiplier, model.context_window // 2),
            'complexity': task_complexity.value,
            'wisdom_factor': final_multiplier  # Our compounding metric
        }
    
    def check_system_availability(self, required_ram: float) -> Tuple[bool, float]:
        """Check if system has enough resources with safety buffer"""
        self.update_system_stats()
        safety_buffer = 1.3  # 30% buffer for stability
        current_available = self.available_ram
        
        has_sufficient = current_available > (required_ram * safety_buffer)
        available_margin = current_available - (required_ram * safety_buffer)
        
        return has_sufficient, available_margin
    
    def optimize_batch_size(self, model: ModelConfig, task_complexity: TaskComplexity) -> int:
        """Calculate optimal batch size based on available resources and task"""
        self.update_system_stats()
        
        # Simpler model can handle larger batches
        base_batch = {
            TaskComplexity.SIMPLE.value: 6,
            TaskComplexity.MODERATE.value: 4,
            TaskComplexity.COMPLEX.value: 3,
            TaskComplexity.DEEP.value: 2,
            TaskComplexity.DEBATE.value: 2
        }.get(task_complexity.value, 3)
        
        # Adjust based on available RAM
        ram_ratio = self.available_ram / (self.system_ram * 0.8)  # Use up to 80% of system RAM
        adjusted_batch = int(base_batch * ram_ratio)
        
        return max(1, min(adjusted_batch, 8))  # Between 1 and 8

# ==================== Agent Classes ====================

class Agent:
    """Base agent class with communication capabilities and wisdom accumulation"""
    
    def __init__(self, agent_id: str, role: AgentRole, model_config: ModelConfig):
        self.agent_id = agent_id
        self.role = role
        self.model_config = model_config
        self.conversation_history = deque(maxlen=8)  # Keep recent wisdom
        self.latency_stats = deque(maxlen=30)
        self.success_rate = deque(maxlen=20)  # Track success for learning
        self.session: Optional[aiohttp.ClientSession] = None
        self.retry_count = 0
        self.total_wisdom_accumulated = 0  # Track contributions
        
        # Role-specific wisdom templates
        self.wisdom_templates = {
            AgentRole.ANALYZER.value: [
                "From my analysis perspective, I notice that {insight}",
                "The patterns I'm observing suggest that {insight}",
                "A key thematic element here appears to be {insight}"
            ],
            AgentRole.CRITIC.value: [
                "Critically examining this, I find {insight}",
                "The work succeeds/fails in {insight}",
                "Compared to similar works, this shows {insight}"
            ],
            AgentRole.CATEGORIZER.value: [
                "This work fits the {category} genre because {insight}",
                "Thematic classification suggests {insight}",
                "Stylistically, this aligns with {insight}"
            ],
            AgentRole.SUMMARIZER.value: [
                "In essence, the work explores {insight}",
                "The core narrative revolves around {insight}",
                "Key takeaways include {insight}"
            ],
            AgentRole.DEBATER.value: [
                "Considering alternative views, {insight}",
                "One could argue that {insight}",
                "However, it's important to note that {insight}"
            ],
            AgentRole.COORDINATOR.value: [
                "Synthesizing our discussions, {insight}",
                "The consensus emerging is {insight}",
                "Our collective wisdom suggests {insight}"
            ]
        }
        
    async def initialize(self):
        """Initialize agent session with resilience"""
        try:
            timeout = aiohttp.ClientTimeout(total=30, connect=10)
            self.session = aiohttp.ClientSession(timeout=timeout)
            logger.info(f"Agent {self.agent_id} ({self.role.value}) initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize agent {self.agent_id}: {e}")
            self.session = None
    
    async def process(self, task: str, context: List[str] = None, 
                     complexity: TaskComplexity = TaskComplexity.MODERATE) -> Dict:
        """Process a task with resilience and wisdom accumulation"""
        start_time = time.time()
        max_retries = self.model_config.max_retries
        
        for attempt in range(max_retries):
            try:
                if not self.session:
                    await self.initialize()
                    if not self.session:
                        raise Exception("Failed to establish session")
                
                prompt = self._build_prompt(task, context)
                response = await self._call_model_with_retry(prompt, complexity, attempt)
                
                latency = time.time() - start_time
                self.latency_stats.append(latency)
                self.success_rate.append(True)
                
                # Extract and accumulate wisdom
                wisdom_extracted = self._extract_wisdom(response)
                self.total_wisdom_accumulated += wisdom_extracted
                
                result = {
                    'agent_id': self.agent_id,
                    'role': self.role.value,
                    'response': response,
                    'latency': latency,
                    'model': self.model_config.name,
                    'attempts': attempt + 1,
                    'wisdom_score': wisdom_extracted,
                    'total_wisdom': self.total_wisdom_accumulated
                }
                
                # Add to conversation history for compounding knowledge
                if len(response) > 50:
                    self.conversation_history.append(response[:200])
                
                logger.info(f"Agent {self.agent_id} completed task in {latency:.2f}s (attempt {attempt + 1})")
                return result
                
            except Exception as e:
                logger.warning(f"Agent {self.agent_id} attempt {attempt + 1} failed: {e}")
                if attempt == max_retries - 1:
                    self.success_rate.append(False)
                    return {
                        'agent_id': self.agent_id,
                        'role': self.role.value,
                        'error': f"Failed after {max_retries} attempts: {str(e)}",
                        'latency': time.time() - start_time,
                        'wisdom_score': 0,
                        'total_wisdom': self.total_wisdom_accumulated
                    }
                await asyncio.sleep(1 * (attempt + 1))  # Exponential backoff
    
    def _build_prompt(self, task: str, context: List[str] = None) -> str:
        """Build prompt with role-specific wisdom and context"""
        # Role instructions with personality
        role_personality = {
            AgentRole.ANALYZER.value: "You are a meticulous literary analyst with a keen eye for patterns and themes.",
            AgentRole.CRITIC.value: "You are a balanced critic who evaluates both strengths and weaknesses fairly.",
            AgentRole.CATEGORIZER.value: "You are a precise categorizer who identifies genres and themes accurately.",
            AgentRole.SUMMARIZER.value: "You are a clear and concise summarizer who captures essence without losing detail.",
            AgentRole.DEBATER.value: "You are a thoughtful debater who considers multiple perspectives.",
            AgentRole.COORDINATOR.value: "You are a wise coordinator who synthesizes diverse inputs into coherent insights."
        }
        
        prompt_parts = []
        
        # Role and personality
        prompt_parts.append(f"{role_personality.get(self.role.value, 'You are an analytical assistant.')}\n")
        
        # Recent wisdom from conversation history
        if self.conversation_history:
            prompt_parts.append("Recent insights from our discussion:")
            for idx, insight in enumerate(list(self.conversation_history)[-3:], 1):
                prompt_parts.append(f"{idx}. {insight}")
            prompt_parts.append("")
        
        # Context from previous iterations
        if context:
            prompt_parts.append("Context from team analysis:")
            for idx, ctx in enumerate(context[-2:], 1):  # Last 2 context items
                prompt_parts.append(f"Context {idx}: {ctx[:300]}...")
            prompt_parts.append("")
        
        # Task
        prompt_parts.append(f"Task: {task}")
        
        # Response guidance
        prompt_parts.append("\nProvide a thoughtful, well-reasoned response. Focus on quality over quantity.")
        
        return "\n".join(prompt_parts)
    
    async def _call_model_with_retry(self, prompt: str, complexity: TaskComplexity, attempt: int) -> str:
        """Call the LLM API with intelligent retry logic"""
        headers = {"Content-Type": "application/json"}
        
        # Adaptive token limits based on complexity and attempt
        max_tokens_map = {
            TaskComplexity.SIMPLE.value: 300,
            TaskComplexity.MODERATE.value: 500,
            TaskComplexity.COMPLEX.value: 750,
            TaskComplexity.DEEP.value: 1000,
            TaskComplexity.DEBATE.value: 1200
        }
        
        max_tokens = max_tokens_map.get(complexity.value, 500)
        
        # Adjust temperature based on role and attempt
        temperature = 0.7 if self.role != AgentRole.CATEGORIZER else 0.3
        if attempt > 0:
            temperature = min(temperature + 0.1, 0.9)  # Slight variation on retry
        
        payload = {
            "model": self.model_config.name,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.85,
            "frequency_penalty": 0.1,
            "presence_penalty": 0.05,
            "stop": ["###", "\n\n\n", "Human:", "AI:"]
        }
        
        timeout_seconds = 15 + (attempt * 5)  # Increasing timeout with attempts
        
        try:
            async with self.session.post(
                self.model_config.endpoint,
                json=payload,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=timeout_seconds)
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    text = result.get('choices', [{}])[0].get('text', '').strip()
                    
                    # Validate response quality
                    if len(text) < 20:
                        raise Exception("Response too short, likely incomplete")
                    
                    return text
                else:
                    error_text = await response.text()
                    raise Exception(f"API error {response.status}: {error_text[:200]}")
                    
        except asyncio.TimeoutError:
            raise Exception(f"Timeout after {timeout_seconds} seconds")
    
    def _extract_wisdom(self, response: str) -> int:
        """Extract and score wisdom from response (like compounding interest)"""
        if not response or len(response) < 30:
            return 0
        
        # Simple wisdom scoring:
        # 1 point per 50 meaningful characters
        # Bonus for complex sentences
        # Bonus for insight indicators
        
        base_score = len(response) // 50
        
        # Check for insight indicators
        insight_indicators = ['because', 'therefore', 'however', 'suggests', 
                            'implies', 'reveals', 'demonstrates', 'indicates']
        
        insight_bonus = sum(1 for indicator in insight_indicators 
                          if indicator in response.lower())
        
        # Check for complex sentence structures
        sentence_count = len(re.split(r'[.!?]+', response))
        if sentence_count > 0:
            complexity_bonus = min(len(response) / sentence_count / 50, 5)
        else:
            complexity_bonus = 0
        
        total_wisdom = base_score + insight_bonus + complexity_bonus
        
        return int(total_wisdom)
    
    def get_performance_metrics(self) -> Dict:
        """Get comprehensive performance metrics"""
        if not self.latency_stats:
            avg_latency = 0
        else:
            avg_latency = sum(self.latency_stats) / len(self.latency_stats)
        
        success_rate = sum(self.success_rate) / len(self.success_rate) if self.success_rate else 0
        
        return {
            'agent_id': self.agent_id,
            'role': self.role.value,
            'average_latency': avg_latency,
            'success_rate': success_rate,
            'total_calls': len(self.latency_stats),
            'wisdom_accumulated': self.total_wisdom_accumulated,
            'model': self.model_config.name
        }
    
    async def close(self):
        """Cleanup agent resources gracefully"""
        if self.session:
            try:
                await self.session.close()
                logger.info(f"Agent {self.agent_id} closed successfully")
            except Exception as e:
                logger.warning(f"Error closing agent {self.agent_id}: {e}")

# ==================== Team Orchestrator ====================

class TeamOrchestrator:
    """Manages team collaboration with compounding wisdom strategy"""
    
    def __init__(self, book_text: str, max_iterations: int = 3):  # Start with 3, can compound to 5
        self.book_text = book_text
        self.max_iterations = min(max_iterations, 5)  # Cap at 5
        self.resource_estimator = ResourceEstimator()
        self.agents: Dict[str, Agent] = {}
        self.iteration_results = []
        self.final_consensus = None
        self.total_team_wisdom = 0
        self.start_time = None
        
        # Initialize models - both using lfm2-1.2b-rag for consistency
        self.models = {
            ModelType.NEMOTRON: ModelConfig(
                name=ModelType.LFM2.value,  # Using lfm2 for both for consistency
                url="http://172.29.176.1:1234",
                context_window=4096,
                estimated_ram_per_request=0.25  # Even more efficient
            ),
            ModelType.LFM2: ModelConfig(
                name=ModelType.LFM2.value,
                url="http://172.29.176.1:1234"
            )
        }
        
        self._initialize_team()
    
    def _initialize_team(self):
        """Initialize the agent team with balanced roles - all using reliable lfm2"""
        agent_definitions = [
            (AgentRole.ANALYZER, ModelType.LFM2),
            (AgentRole.CRITIC, ModelType.LFM2),
            (AgentRole.CATEGORIZER, ModelType.LFM2),
            (AgentRole.SUMMARIZER, ModelType.LFM2),
            (AgentRole.DEBATER, ModelType.LFM2),
            (AgentRole.COORDINATOR, ModelType.LFM2),
        ]
        
        for role, model_type in agent_definitions:
            agent_id = f"{role.value}_{str(uuid.uuid4())[:6]}"
            self.agents[agent_id] = Agent(
                agent_id=agent_id,
                role=role,
                model_config=self.models[model_type]
            )
        
        logger.info(f"Initialized team of {len(self.agents)} agents with {ModelType.LFM2.value}")
    
    async def initialize_agents(self):
        """Initialize all agents with resilience"""
        init_tasks = [agent.initialize() for agent in self.agents.values()]
        results = await asyncio.gather(*init_tasks, return_exceptions=True)
        
        successful = sum(1 for r in results if not isinstance(r, Exception))
        logger.info(f"Successfully initialized {successful}/{len(self.agents)} agents")
    
    def estimate_resources_for_book(self) -> Dict:
        """Estimate total resources needed with compounding wisdom"""
        text_length = len(self.book_text.split())
        
        total_ram = 0
        total_vram = 0
        wisdom_potential = 0
        
        for agent in self.agents.values():
            resources = self.resource_estimator.estimate_task_resources(
                TaskComplexity.MODERATE,  # Base estimate
                text_length,
                agent.model_config
            )
            total_ram += resources['estimated_ram_gb']
            total_vram += resources['estimated_vram_gb']
            wisdom_potential += resources.get('wisdom_factor', 1.0)
        
        # Compound the wisdom potential across iterations
        compounded_wisdom = wisdom_potential * (1 + 0.1 * self.max_iterations)  # 10% compounding per iteration
        
        return {
            'total_ram_gb': total_ram,
            'total_vram_gb': total_vram,
            'estimated_iterations': self.max_iterations,
            'agent_count': len(self.agents),
            'wisdom_potential': compounded_wisdom,
            'compounding_rate': '10% per iteration'  # Like interest!
        }
    
    async def execute_analysis(self) -> Dict:
        """Execute the complete recursive analysis with compounding insights"""
        self.start_time = time.time()
        
        # Estimate resources
        resource_estimate = self.estimate_resources_for_book()
        logger.info(f"Resource estimate: {json.dumps(resource_estimate, indent=2)}")
        
        # Check system availability
        has_sufficient, margin = self.resource_estimator.check_system_availability(
            resource_estimate['total_ram_gb']
        )
        
        if not has_sufficient:
            logger.warning(f"Insufficient RAM. Available: {margin:.2f}GB margin. Proceeding with caution...")
        
        # Initialize agents
        await self.initialize_agents()
        
        # Execute recursive iterations
        current_context = [self._get_initial_context()]
        
        for iteration in range(self.max_iterations):
            logger.info(f"\n{'='*60}")
            logger.info(f"Iteration {iteration + 1}/{self.max_iterations} - Compounding Wisdom")
            logger.info(f"{'='*60}")
            
            iteration_result = await self._execute_iteration(iteration, current_context)
            self.iteration_results.append(iteration_result)
            
            # Update context with new insights - the compounding part!
            new_insights = self._extract_compounded_insights(iteration_result, iteration)
            current_context.extend(new_insights)
            
            # Trim context but keep wisdom density high
            current_context = self._prune_context(current_context, iteration)
            
            # Log iteration wisdom
            iter_wisdom = sum(r.get('wisdom_score', 0) for r in iteration_result.get('results', []))
            self.total_team_wisdom += iter_wisdom
            logger.info(f"Iteration {iteration + 1} wisdom: +{iter_wisdom} (Total: {self.total_team_wisdom})")
        
        # Generate final consensus
        self.final_consensus = await self._generate_consensus()
        
        # Cleanup
        await self._cleanup()
        
        total_time = time.time() - self.start_time
        logger.info(f"\n{'='*60}")
        logger.info(f"Analysis Complete!")
        logger.info(f"Total time: {total_time:.2f}s")
        logger.info(f"Total team wisdom accumulated: {self.total_team_wisdom}")
        logger.info(f"{'='*60}")
        
        return self._compile_results()
    
    def _get_initial_context(self) -> str:
        """Create initial context from book text"""
        # Take first 2000 chars or less
        excerpt = self.book_text[:2000]
        word_count = len(self.book_text.split())
        
        return f"BOOK ANALYSIS CONTEXT:\nLength: ~{word_count} words\nExcerpt: {excerpt}...\n\nAnalysis Focus: Provide insightful, nuanced perspectives."
    
    async def _execute_iteration(self, iteration: int, context: List[str]) -> Dict:
        """Execute a single iteration with intelligent task assignment"""
        
        agent_tasks = {}
        
        # Determine complexity for this iteration
        if iteration == 0:
            base_complexity = TaskComplexity.MODERATE
        elif iteration == self.max_iterations - 1:
            base_complexity = TaskComplexity.DEEP
        else:
            base_complexity = TaskComplexity.COMPLEX
        
        # Create personalized tasks for each agent
        for agent_id, agent in self.agents.items():
            task_type = self._get_iteration_task(agent.role, iteration, context)
            
            # Add iteration-specific guidance
            iteration_guidance = f"\n\nIteration {iteration + 1} of {self.max_iterations}. "
            iteration_guidance += "Build upon previous insights to deepen the analysis."
            
            full_task = task_type + iteration_guidance
            
            agent_tasks[agent_id] = {
                'task': full_task,
                'complexity': base_complexity,
                'context': context[-2:] if context else []
            }
        
        # Execute with optimized concurrency
        semaphore = asyncio.Semaphore(
            self.resource_estimator.optimize_batch_size(
                self.models[ModelType.LFM2],
                base_complexity
            )
        )
        
        async def process_with_limit(agent_id, task_info):
            async with semaphore:
                result = await self.agents[agent_id].process(
                    task=task_info['task'],
                    context=task_info['context'],
                    complexity=task_info['complexity']
                )
                return result
        
        tasks = [process_with_limit(aid, task_info) 
                for aid, task_info in agent_tasks.items()]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Process results
        valid_results = []
        errors = []
        
        for result in results:
            if isinstance(result, Exception):
                errors.append(str(result))
            elif result and 'error' not in result:
                valid_results.append(result)
            elif result:
                errors.append(result.get('error', 'Unknown error'))
                valid_results.append(result)  # Keep error results for tracking
        
        logger.info(f"Iteration {iteration + 1}: {len(valid_results)} successful, {len(errors)} errors")
        
        return {
            'iteration': iteration + 1,
            'results': valid_results,
            'errors': errors,
            'total_wisdom': sum(r.get('wisdom_score', 0) for r in valid_results)
        }
    
    def _get_iteration_task(self, role: AgentRole, iteration: int, context: List[str]) -> str:
        """Get task for specific iteration and role"""
        
        base_tasks = {
            AgentRole.ANALYZER: [
                "Analyze the core themes and narrative structure.",
                "Examine character development and relationships.",
                "Analyze literary devices and writing style.",
                "Explore subtext and underlying messages.",
                "Synthesize thematic elements across the work."
            ],
            AgentRole.CRITIC: [
                "Evaluate the work's strengths and weaknesses.",
                "Assess originality and contribution to the genre.",
                "Critique pacing and narrative flow.",
                "Evaluate emotional impact and resonance.",
                "Provide balanced final critical assessment."
            ],
            AgentRole.CATEGORIZER: [
                "Identify primary and secondary genres.",
                "Categorize thematic elements and motifs.",
                "Classify writing style and narrative approach.",
                "Identify comparable works and influences.",
                "Refine categorization based on full analysis."
            ],
            AgentRole.SUMMARIZER: [
                "Summarize plot and key events.",
                "Capture essential themes and messages.",
                "Summarize character arcs and development.",
                "Highlight most significant elements.",
                "Create comprehensive executive summary."
            ],
            AgentRole.DEBATER: [
                "Present arguments for the work's significance.",
                "Consider counterarguments and limitations.",
                "Debate artistic merit and execution.",
                "Discuss cultural relevance and impact.",
                "Synthesize debate points into coherent perspective."
            ],
            AgentRole.COORDINATOR: [
                "Identify areas of agreement among analyses.",
                "Note significant insights from each perspective.",
                "Begin synthesizing diverse viewpoints.",
                "Refine synthesis with new insights.",
                "Prepare final consensus framework."
            ]
        }
        
        tasks = base_tasks.get(role, ["Provide analytical insights."])
        task_index = min(iteration, len(tasks) - 1)
        
        # Add context hint if available
        if context and iteration > 0:
            task = tasks[task_index] + f"\n\nConsider: Previous analysis noted important points about the work."
        else:
            task = tasks[task_index]
        
        return task
    
    def _extract_compounded_insights(self, iteration_result: Dict, iteration: int) -> List[str]:
        """Extract and compound insights from iteration results"""
        insights = []
        
        for result in iteration_result.get('results', []):
            if 'response' in result and result['response']:
                role = result.get('role', 'unknown')
                response = result['response']
                
                # Extract key sentences (simple heuristic)
                sentences = re.split(r'[.!?]+', response)
                if len(sentences) > 2:
                    # Take what seems like the most substantive sentence
                    key_sentence = max(sentences[:5], key=len)
                    if len(key_sentence.strip()) > 30:
                        insight = f"[Iteration {iteration + 1}] {role}: {key_sentence.strip()}..."
                        insights.append(insight)
        
        # Limit to top insights by length (proxy for substance)
        insights.sort(key=len, reverse=True)
        return insights[:4]  # Top 4 insights per iteration
    
    def _prune_context(self, context: List[str], iteration: int) -> List[str]:
        """Prune context to maintain focus while preserving wisdom"""
        if len(context) <= 8:
            return context
        
        # Keep: initial context, last 2 iterations, and highest wisdom insights
        pruned = []
        
        # Always keep initial context
        if context and "BOOK ANALYSIS CONTEXT" in context[0]:
            pruned.append(context[0])
        
        # Keep recent iterations
        recent = [c for c in context[-4:] if c not in pruned]
        pruned.extend(recent)
        
        # Fill with high-value insights (longer ones tend to be more substantial)
        remaining = [c for c in context if c not in pruned]
        remaining.sort(key=len, reverse=True)
        pruned.extend(remaining[:4])
        
        return pruned[:8]  # Hard cap at 8
    
    async def _generate_consensus(self) -> Dict:
        """Generate final consensus with all accumulated wisdom"""
        coordinator = next(
            (agent for agent in self.agents.values() 
             if agent.role == AgentRole.COORDINATOR),
            None
        )
        
        if not coordinator:
            logger.warning("No coordinator found, using analyzer as fallback")
            coordinator = next(
                (agent for agent in self.agents.values() 
                 if agent.role == AgentRole.ANALYZER),
                list(self.agents.values())[0] if self.agents else None
            )
        
        if not coordinator:
            return {"error": "No agents available for consensus"}
        
        # Compile wisdom from all iterations
        all_insights = []
        total_wisdom_score = 0
        
        for iter_idx, iter_result in enumerate(self.iteration_results):
            for result in iter_result.get('results', []):
                if 'response' in result and 'wisdom_score' in result:
                    role = result.get('role', 'unknown')
                    wisdom = result.get('wisdom_score', 0)
                    response = result['response']
                    
                    # Extract concise version
                    if len(response) > 150:
                        summary = response[:150] + "..."
                    else:
                        summary = response
                    
                    all_insights.append(f"Iteration {iter_idx + 1} - {role} (Wisdom: {wisdom}): {summary}")
                    total_wisdom_score += wisdom
        
        consensus_task = f"""
        FINAL CONSENSUS SYNTHESIS
        
        After {self.max_iterations} rounds of analysis and debate, our team has accumulated {self.total_team_wisdom} wisdom points.
        
        Key insights from our collaborative analysis:
        
        {chr(10).join(all_insights[:12])}
        
        Your task: Synthesize these insights into a comprehensive, balanced book review that captures our collective wisdom.
        
        Structure your review as:
        1. OVERVIEW: Brief summary and overall impression
        2. STRENGTHS: Key merits and successes
        3. WEAKNESSES: Areas for improvement or critique
        4. ANALYSIS: Deep dive into themes, style, and execution
        5. CATEGORIZATION: Genre, style, comparable works
        6. RECOMMENDATION: Target audience and final verdict
        7. WISDOM SYNTHESIS: What we collectively learned
        
        Make this review insightful, balanced, and useful for potential readers.
        """
        
        try:
            consensus = await coordinator.process(
                task=consensus_task,
                complexity=TaskComplexity.DEEP
            )
            
            # Add metadata to consensus
            if isinstance(consensus, dict) and 'response' in consensus:
                consensus['metadata'] = {
                    'total_iterations': self.max_iterations,
                    'team_wisdom': self.total_team_wisdom,
                    'agent_count': len(self.agents),
                    'compounding_complete': True
                }
            
            return consensus
        except Exception as e:
            logger.error(f"Consensus generation failed: {e}")
            return {"error": f"Consensus failed: {str(e)}"}
    
    def _compile_results(self) -> Dict:
        """Compile all results into final report"""
        total_time = time.time() - self.start_time if self.start_time else 0
        
        # Calculate performance metrics
        performance_metrics = {}
        total_successful = 0
        total_errors = 0
        
        for agent_id, agent in self.agents.items():
            metrics = agent.get_performance_metrics()
            performance_metrics[agent_id] = metrics
            
            if metrics.get('success_rate', 0) > 0.7:
                total_successful += 1
            else:
                total_errors += 1
        
        # Calculate wisdom efficiency
        if total_time > 0:
            wisdom_per_second = self.total_team_wisdom / total_time
        else:
            wisdom_per_second = 0
        
        return {
            'book_analysis': {
                'final_consensus': self.final_consensus,
                'iterations': self.iteration_results,
                'total_wisdom': self.total_team_wisdom,
                'wisdom_efficiency': wisdom_per_second,
                'compounding_rate': '10% per iteration (theoretical)',
                'team_performance': {
                    'successful_agents': total_successful,
                    'problematic_agents': total_errors,
                    'total_agents': len(self.agents)
                }
            },
            'performance_metrics': performance_metrics,
            'metadata': {
                'total_iterations': self.max_iterations,
                'total_time_seconds': total_time,
                'agents_used': len(self.agents),
                'model_used': ModelType.LFM2.value,
                'philosophy': 'Goodness compounds like interest over time'
            }
        }
    
    async def _cleanup(self):
        """Cleanup all agents with gratitude"""
        logger.info("Cleaning up team with gratitude for their service...")
        close_tasks = [agent.close() for agent in self.agents.values()]
        results = await asyncio.gather(*close_tasks, return_exceptions=True)
        
        successful = sum(1 for r in results if not isinstance(r, Exception))
        logger.info(f"Successfully closed {successful}/{len(self.agents)} agents")

# ==================== Main Execution ====================

async def analyze_book(book_text: str, max_iterations: int = 3) -> Dict:
    """
    Main function to analyze a book using the multi-agent system
    
    Args:
        book_text: Text of the book to analyze
        max_iterations: Number of recursive iterations (1-5, default 3)
    
    Returns:
        Comprehensive analysis results with compounding wisdom
    """
    
    # Validate input
    if not book_text or len(book_text.strip()) < 100:
        raise ValueError("Book text must be at least 100 characters for meaningful analysis")
    
    if max_iterations < 1 or max_iterations > 5:
        raise ValueError("Iterations must be between 1 and 5 (good things take time)")
    
    logger.info("Initializing multi-agent book analysis system...")
    logger.info("Remember: Wisdom compounds like interest!")
    
    # Create orchestrator
    orchestrator = TeamOrchestrator(book_text, max_iterations)
    
    # Execute analysis
    results = await orchestrator.execute_analysis()
    
    logger.info("Analysis complete! Wisdom has been compounded.")
    
    return results

def save_results(results: Dict, filename: str = "book_analysis_results.json"):
    """Save results to JSON file with pretty formatting"""
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info(f"Results saved to {filename}")
        return True
    except Exception as e:
        logger.error(f"Failed to save results: {e}")
        return False

def print_summary(results: Dict):
    """Print a beautiful summary of the analysis"""
    print("\n" + "="*80)
    print("BOOK ANALYSIS COMPLETE - WISDOM COMPOUNDED")
    print("="*80)
    
    if 'book_analysis' in results and 'final_consensus' in results['book_analysis']:
        consensus = results['book_analysis']['final_consensus']
        
        if isinstance(consensus, dict) and 'response' in consensus:
            print("\n📚 FINAL CONSENSUS REVIEW 📚")
            print("-" * 80)
            print(consensus['response'])
            print("-" * 80)
        elif isinstance(consensus, str):
            print("\n📚 FINAL CONSENSUS REVIEW 📚")
            print("-" * 80)
            print(consensus)
            print("-" * 80)
    
    # Print wisdom metrics
    print("\n🧠 WISDOM METRICS 🧠")
    print("-" * 80)
    
    if 'book_analysis' in results:
        ba = results['book_analysis']
        print(f"Total Wisdom Accumulated: {ba.get('total_wisdom', 0):.0f} points")
        print(f"Wisdom Efficiency: {ba.get('wisdom_efficiency', 0):.2f} wisdom/sec")
        print(f"Compounding Strategy: {ba.get('compounding_rate', 'N/A')}")
        
        if 'team_performance' in ba:
            tp = ba['team_performance']
            print(f"Team Performance: {tp.get('successful_agents', 0)}/{tp.get('total_agents', 0)} agents optimal")
    
    # Print iteration summary
    if 'book_analysis' in results and 'iterations' in results['book_analysis']:
        iterations = results['book_analysis']['iterations']
        print(f"\nIterations Completed: {len(iterations)}")
        
        for iter_data in iterations:
            iter_num = iter_data.get('iteration', 0)
            iter_wisdom = iter_data.get('total_wisdom', 0)
            errors = len(iter_data.get('errors', []))
            print(f"  Iteration {iter_num}: +{iter_wisdom} wisdom, {errors} errors")
    
    print("\n" + "="*80)
    print("Analysis complete. Goodness has been compounded! 📈")
    print("="*80)

# ==================== Example Usage ====================

async def main():
    """Example usage of the system with compounding wisdom"""
    
    # Example book text - "The Silicon Scribe"
    example_book_text = """
   Complete your listing
Photos & Video

See photo options
You can add up to 24 photos and a 1-minute video. Buyers want to see all details and angles. Tips for taking pro photos
14/2514 out of 25 photos or videos uploaded

Select
Main













Add

Title

See title options
Item title
Owl House Luz andmade posable doll figurine BJD cartoon ball jointed collectable
80/80Your input has reached the maximum character limit.
Subtitle (optional) — $1.88
Owl house doll action figurine posable collectable
50/55
Item category
Edit
Sculptures & Figurines
in Collectibles > Decorative Collectibles
Item specifics

Required
Buyers need these details to find your item.
Type

Figurine

Additional (optional)
Buyers also search for these details.
UPC
Enter number
Brand
~ 1.3M searches

Handmade
Collection
~ 631.9K searches

Artist at Work
Subject
~ 563K searches

Girl
Material
~ 285.7K searches

Resin
Character Family
~ 133.3K searches

owl house
Occasion
~ 109K searches

Birthday
Color
~ 66K searches

Multicolor
Country of Origin
~ 61.2K searches

Croatia
Theme
~ 59.9K searches

Animation
(+6)
Style
~ 48.6K searches

Arts & Crafts Movement
Pattern
~ 48.3K searches

Cartoons
Year Manufactured
~ 48.2K searches

2025
Department
Trending

Girls
(+4)
Time Period Manufactured
Trending

Size
~ 42.5K searches

Medium
Finish
~ 35.7K searches

Features
~ 25.9K searches

Number in Pack
~ 24.2K searches

1
Character
~ 21.3K searches

luz
Room
~ 16.5K searches

Artist
~ 10.4K searches

Original/Reproduction
~ 6.7K searches
Original
Licensed Reproduction
Signed
~ 1.8K searches
Yes
No
Signed By
~ 1.6K searches

Signed is required before providing Signed By
Item Length
~ 1.8K searches

Handmade
~ 1.7K searches
Yes
No
Item Height
~ 652 searches

5.5
Item Width
~ 648 searches

Era
~ 226 searches

Production Technique
~ 104 searches

Item Weight

2 lb
California Prop 65 Warning
Enter your own
0/800
Customized
Yes
No
Packaging

Box

Show more
Condition
Item condition
New
Description
BCustom templateShow all options

Use AI description
Pricing

See pricing options
Format

Auction
Auction duration

7 days
Starting bid
$
100.00
Buy It Now(optional)
$
250.00
Minimum: $130.00

Require immediate payment when buyer uses Buy It Now
Reserve price(optional) — fees apply
$
Quantity
1
Schedule your listing
Your listing goes live immediately, unless you select a time and date you want it to start.


Auto relist
Use the sales tax table- opens in new window or tab to manage the tax rate for jurisdictions where you may have an obligation to collect sales tax from buyers.
Shipping

See shipping options
Shipping method

Standard shipping: Small to medium items
Package weight(optional)
Package weight(optional)
lbs.
oz.
Package dimensions(optional)
Package dimensions(optional)
20.0
in.
x
20.0
in.
x
20.0
in.
Domestic shipping
Cost type

Flat rate: Same cost regardless of buyer location
Primary service
Service Image
Economy Shipping
1 - 10 business days
1 to 10 business days
$
Buyer pays
10.00


Offer free shipping
Entice buyers by offering free shipping for your primary shipping service.
Additional services
Service Image
Standard Shipping
1 - 5 business days
1 to 5 business days
$
Buyer pays
10.00

USPS
USPS Priority Mail
1 - 4 business days
1 to 4 business days
Max. 70 lb
Max. 70 pounds
Tracking included: Yes
Insurance included: Yes
$
Buyer pays
20.00

Service Image
Economy Shipping from outside US
11 - 23 business days
11 to 23 business days
$
Buyer pays
7.00

Rate table(optional)

None

International shipping
Add shipping services

Cost type

Flat rate: Same cost regardless of buyer location
USPS
USPS First Class Package International
Max. 4 lb, Length: 24 in.
Max. 4 pounds, Length: 24 inches
Tracking included: Yes
Insurance included: Yes

Ships to
Worldwide
$
Buyer pays
50.00

Service Image
Standard International Shipping
11 - 20 business days
11 to 20 business days

Ships to
Worldwide
$
Buyer pays
25.00

Service Image
Economy International Shipping
13 - 23 business days
13 to 23 business days

Ships to
Worldwide
$
Buyer pays
20.00

Add services
Rate table(optional)

None

Preferences
Your settings
3 business days handling
Item location Zagreb, Croatia, Republic of
Domestic returns
Accepted within 30 Days
Buyer pays return shipping
Money back
No international returns accepted
Unless item is not as described

Item origin
Country of Origin


Croatia
This information may be needed for your listing to be visible to international buyers. How to determine country of origin

Item disclosures
Provide more details about your item’s safety and quality standards if you ship to buyers in the EU/UK.
Product documents
Upload user guides, certificates, documents and accessibility information that are included with the item. Learn more- opens in a new window or tab

PROMOTE YOUR LISTING
Competitive Category

37% of items in Sculptures & Figurines are promoted right now.

listing image
Sponsored

General

90%
more visibility, on average.
Show in more visible places across eBay
Auctions saw 30% more bidders and 40% more bids, on average*
Only pay when your item sells"
Analyze the SEO and other keywords and descriptions that would be more optimal for the presented listing on Ebay. Imagine you are an entusiast of the show Owl House, 
how would you as a fan find this listing on Ebay?
    """
    
    try:
        print("\n" + "="*80)
        print("INITIATING BOOK ANALYSIS WITH COMPOUNDING WISDOM")
        print("="*80)
        print(f"Model: lfm2-1.2b-rag (your reliable backup)")
        print(f"Philosophy: Goodness pays for itself over time, like compounding interest")
        print("="*80)
        
        # Analyze book with 3 iterations to start
        print("\n📖 Analyzing 'The Silicon Scribe'...")
        results = await analyze_book(
            book_text=example_book_text,
            max_iterations=3
        )
        
        # Save results
        if save_results(results, "silicon_scribe_wisdom_analysis.json"):
            print("✓ Results saved to JSON file")
        
        # Print beautiful summary
        print_summary(results)
        
        # Offer to save additional formats
        print("\nWould you like to save a readable text summary? (y/n): ", end="")
        # In practice, you'd collect user input here
        
        return results
        
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return {"error": str(e)}

if __name__ == "__main__":
    # Run the analysis with compounding wisdom
    asyncio.run(main())