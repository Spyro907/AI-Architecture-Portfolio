"""
Bridge for RAG Guide to interface with Roo Code and Moonlight
Filename: rag_roo_moonlight_bridge.py
"""

import json
import os
import sys
from typing import Dict, List, Any, Optional
import requests
from datetime import datetime

class DualBridge:
    """Bridge connecting RAG Guide to both Roo Code and Moonlight"""
    
    def __init__(self, config_path: str = "bridge_config.json"):
        self.config = self._load_config(config_path)
        self.roo_endpoint = self.config.get("roo_code_endpoint", "http://localhost:8000")
        self.moonlight_endpoint = self.config.get("moonlight_endpoint", "http://localhost:8080")
        self.rag_context = {
            "roo_context": "",
            "moonlight_context": "",
            "recent_operations": [],
            "last_sync": None
        }
        
    def _load_config(self, config_path: str) -> Dict:
        """Load bridge configuration"""
        default_config = {
            "roo_code_endpoint": "http://localhost:8000/api",
            "moonlight_endpoint": "http://localhost:8080/api",
            "context_window_size": 4000,
            "sync_interval": 30,
            "max_chunk_size": 2000
        }
        
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                user_config = json.load(f)
                default_config.update(user_config)
        
        # Save config for reference
        with open(config_path, 'w') as f:
            json.dump(default_config, f, indent=2)
            
        return default_config
    
    def chunk_context(self, text: str, max_size: int = 2000) -> List[str]:
        """Split large context into manageable chunks"""
        words = text.split()
        chunks = []
        current_chunk = []
        current_size = 0
        
        for word in words:
            if current_size + len(word) + 1 > max_size:
                chunks.append(' '.join(current_chunk))
                current_chunk = [word]
                current_size = len(word)
            else:
                current_chunk.append(word)
                current_size += len(word) + 1
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks
    
    def read_from_roo(self, query: Optional[str] = None) -> Dict:
        """Read context from Roo Code"""
        try:
            if query:
                # Query-specific context from Roo
                response = requests.post(
                    f"{self.roo_endpoint}/query",
                    json={"query": query, "max_tokens": 1500}
                )
            else:
                # Get general context from Roo
                response = requests.get(f"{self.roo_endpoint}/context")
            
            if response.status_code == 200:
                roo_data = response.json()
                self.rag_context["roo_context"] = roo_data.get("context", "")
                return {
                    "success": True,
                    "context": self.rag_context["roo_context"],
                    "source": "roo_code"
                }
        except Exception as e:
            print(f"Error reading from Roo: {e}")
        
        return {"success": False, "context": "", "source": "roo_code"}
    
    def read_from_moonlight(self, query: Optional[str] = None) -> Dict:
        """Read context from Moonlight"""
        try:
            if query:
                # Query Moonlight for specific information
                response = requests.post(
                    f"{self.moonlight_endpoint}/search",
                    json={"search_term": query, "limit": 1000}
                )
            else:
                # Get recent entries from Moonlight
                response = requests.get(f"{self.moonlight_endpoint}/recent")
            
            if response.status_code == 200:
                moonlight_data = response.json()
                self.rag_context["moonlight_context"] = json.dumps(moonlight_data)
                return {
                    "success": True,
                    "context": self.rag_context["moonlight_context"],
                    "source": "moonlight"
                }
        except Exception as e:
            print(f"Error reading from Moonlight: {e}")
        
        return {"success": False, "context": "", "source": "moonlight"}
    
    def write_to_moonlight(self, content: str, metadata: Optional[Dict] = None) -> Dict:
        """Write content to Moonlight"""
        try:
            payload = {
                "content": content,
                "timestamp": datetime.now().isoformat(),
                "source": "rag_guide",
                "metadata": metadata or {}
            }
            
            response = requests.post(
                f"{self.moonlight_endpoint}/write",
                json=payload,
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code in [200, 201]:
                self.rag_context["recent_operations"].append({
                    "action": "write_to_moonlight",
                    "timestamp": datetime.now().isoformat(),
                    "content_preview": content[:100] + "..."
                })
                return {"success": True, "message": "Content written to Moonlight"}
                
        except Exception as e:
            print(f"Error writing to Moonlight: {e}")
        
        return {"success": False, "message": "Failed to write to Moonlight"}
    
    def query_roo_with_context(self, query: str, include_moonlight: bool = True) -> Dict:
        """Query Roo Code with combined context"""
        # Get context from both sources
        roo_context = self.read_from_roo(query)
        moonlight_context = self.read_from_moonlight(query) if include_moonlight else {"context": ""}
        
        # Prepare combined context
        combined_context = f"""
        Roo Code Context: {roo_context.get('context', '')}
        
        Moonlight Context: {moonlight_context.get('context', '')}
        
        User Query: {query}
        """
        
        # Chunk if necessary
        if len(combined_context) > self.config["context_window_size"]:
            chunks = self.chunk_context(combined_context, self.config["max_chunk_size"])
            responses = []
            for chunk in chunks:
                # Send chunked queries to Roo
                chunk_response = self._send_to_roo_chunked(chunk, query)
                responses.append(chunk_response)
            return self._consolidate_responses(responses)
        else:
            return self._send_to_roo(combined_context)
    
    def _send_to_roo(self, context: str) -> Dict:
        """Send context to Roo for processing"""
        try:
            response = requests.post(
                f"{self.roo_endpoint}/process",
                json={
                    "context": context,
                    "action": "analyze_and_respond",
                    "max_output": 2000
                }
            )
            
            if response.status_code == 200:
                result = response.json()
                # Also write this interaction to Moonlight
                self.write_to_moonlight(
                    f"Roo Analysis: {result.get('response', '')}",
                    {"type": "roo_analysis", "query": context[:100]}
                )
                return result
                
        except Exception as e:
            print(f"Error sending to Roo: {e}")
        
        return {"success": False, "response": "Error processing with Roo"}
    
    def _send_to_roo_chunked(self, chunk: str, original_query: str) -> Dict:
        """Send chunked context to Roo"""
        return self._send_to_roo(f"Context Chunk: {chunk}\nOriginal Query: {original_query}")
    
    def _consolidate_responses(self, responses: List[Dict]) -> Dict:
        """Consolidate multiple chunked responses"""
        consolidated = {
            "success": True,
            "response": "",
            "sources": ["roo_code", "moonlight"],
            "chunks_processed": len(responses)
        }
        
        for resp in responses:
            if resp.get("success"):
                consolidated["response"] += resp.get("response", "") + "\n\n"
        
        return consolidated
    
    def orchestrate_workflow(self, instruction: str) -> Dict:
        """Orchestrate a complete workflow between RAG Guide, Roo Code, and Moonlight"""
        workflow_steps = [
            {"action": "parse_instruction", "agent": "rag_guide"},
            {"action": "gather_context", "agent": "dual_bridge"},
            {"action": "analyze", "agent": "roo_code"},
            {"action": "document", "agent": "moonlight"},
            {"action": "synthesize", "agent": "rag_guide"}
        ]
        
        results = []
        
        # Step 1: Parse instruction
        parsed = self.parse_instruction(instruction)
        results.append(parsed)
        
        # Step 2: Gather context from both sources
        context_results = self.gather_context(parsed.get("keywords", []))
        results.append(context_results)
        
        # Step 3: Send to Roo for analysis
        roo_analysis = self.query_roo_with_context(
            f"Instruction: {instruction}\nContext: {context_results.get('combined_context', '')}"
        )
        results.append(roo_analysis)
        
        # Step 4: Document everything in Moonlight
        documentation = {
            "instruction": instruction,
            "parsed_instruction": parsed,
            "gathered_context": context_results,
            "roo_analysis": roo_analysis.get("response", "")[:500] + "..."
        }
        
        write_result = self.write_to_moonlight(
            json.dumps(documentation, indent=2),
            {"type": "workflow_documentation", "workflow": "rag_roo_moonlight"}
        )
        results.append(write_result)
        
        # Step 5: Return synthesized result
        return {
            "success": True,
            "workflow": "rag_roo_moonlight_orchestration",
            "steps_completed": len(results),
            "roo_analysis": roo_analysis.get("response", ""),
            "moonlight_reference": write_result.get("message", ""),
            "all_results": results
        }
    
    def parse_instruction(self, instruction: str) -> Dict:
        """Parse instruction to extract keywords and intent"""
        # Simple keyword extraction - could be enhanced
        keywords = instruction.lower().split()
        filtered_keywords = [kw for kw in keywords if len(kw) > 3]
        
        return {
            "original": instruction,
            "keywords": filtered_keywords[:10],
            "estimated_complexity": "high" if len(instruction) > 100 else "medium",
            "requires_roo": any(kw in instruction.lower() for kw in ['code', 'analyze', 'complex', 'process']),
            "requires_moonlight": any(kw in instruction.lower() for kw in ['document', 'record', 'log', 'store'])
        }
    
    def gather_context(self, keywords: List[str]) -> Dict:
        """Gather context based on keywords"""
        roo_results = []
        moonlight_results = []
        
        for keyword in keywords[:5]:  # Limit to top 5 keywords
            roo_result = self.read_from_roo(keyword)
            moonlight_result = self.read_from_moonlight(keyword)
            
            if roo_result.get("success"):
                roo_results.append(roo_result.get("context", ""))
            if moonlight_result.get("success"):
                moonlight_results.append(moonlight_result.get("context", ""))
        
        return {
            "keywords_searched": keywords[:5],
            "roo_context": "\n".join(roo_results)[:1500],
            "moonlight_context": "\n".join(moonlight_results)[:1500],
            "combined_context": f"Roo: {' '.join(roo_results)[:1000]}\nMoonlight: {' '.join(moonlight_results)[:1000]}"
        }


# Quick-start function
def create_bridge_connection():
    """Quick setup function for the bridge"""
    bridge = DualBridge()
    
    print("=" * 60)
    print("RAG Guide - Roo Code - Moonlight Bridge")
    print("=" * 60)
    print("\nBridge initialized with:")
    print(f"  • Roo Code endpoint: {bridge.roo_endpoint}")
    print(f"  • Moonlight endpoint: {bridge.moonlight_endpoint}")
    print(f"  • Context window: {bridge.config['context_window_size']} chars")
    print(f"  • Max chunk size: {bridge.config['max_chunk_size']} chars")
    print("\nAvailable methods:")
    print("  • read_from_roo(query) - Read from Roo Code")
    print("  • read_from_moonlight(query) - Read from Moonlight")
    print("  • write_to_moonlight(content) - Write to Moonlight")
    print("  • query_roo_with_context(query) - Query Roo with combined context")
    print("  • orchestrate_workflow(instruction) - Full orchestration")
    print("\nExample usage:")
    print("  bridge = DualBridge()")
    print("  result = bridge.orchestrate_workflow('Analyze the code and document findings')")
    print("=" * 60)
    
    return bridge


if __name__ == "__main__":
    # Create and test the bridge
    bridge = create_bridge_connection()
    
    # Save example usage
    example_usage = '''
# Example integration in your orchestrator:
from rag_roo_moonlight_bridge import DualBridge

class EnhancedOrchestrator:
    def __init__(self):
        self.bridge = DualBridge()
        self.rag_guide = YourRAGGuideInstance()
        
    def process_request(self, user_input: str):
        # Use bridge to gather context from both systems
        context = self.bridge.gather_context([user_input])
        
        # Process with RAG Guide using enhanced context
        rag_response = self.rag_guide.process(
            context=context["combined_context"],
            query=user_input
        )
        
        # Send to Roo for deep analysis if needed
        if self.bridge.parse_instruction(user_input)["requires_roo"]:
            roo_analysis = self.bridge.query_roo_with_context(user_input)
            rag_response["roo_analysis"] = roo_analysis
        
        # Document in Moonlight
        self.bridge.write_to_moonlight(
            f"Request: {user_input}\\nResponse: {rag_response}",
            {"type": "orchestration", "source": "enhanced_bridge"}
        )
        
        return rag_response
'''
    
    with open("bridge_example_usage.py", "w") as f:
        f.write(example_usage)
    
    print("Example usage saved to 'bridge_example_usage.py'")