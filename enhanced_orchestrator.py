# File: enhanced_orchestrator.py
"""
Enhanced orchestrator using the dual bridge
"""

from rag_roo_moonlight_bridge import DualBridge

class EnhancedOrchestrator:
    def __init__(self, rag_guide_instance):
        self.rag_guide = rag_guide_instance
        self.bridge = DualBridge()
        self.workflow_history = []
        
    def smart_route(self, user_input: str):
        """Intelligently route requests based on content"""
        analysis = self.bridge.parse_instruction(user_input)
        
        if analysis["requires_roo"] and len(user_input) > 500:
            # Large/complex request - use full bridge workflow
            return self.bridge.orchestrate_workflow(user_input)
        elif analysis["requires_moonlight"]:
            # Documentation-focused request
            context = self.bridge.read_from_moonlight(user_input)
            result = self.rag_guide.process(context.get("context", ""), user_input)
            self.bridge.write_to_moonlight(
                f"Query: {user_input}\\nResult: {result}",
                {"type": "rag_documentation"}
            )
            return result
        else:
            # Standard RAG Guide processing with optional context enhancement
            roo_context = self.bridge.read_from_roo(user_input)
            combined_input = f"{roo_context.get('context', '')}\\n\\nUser: {user_input}"
            return self.rag_guide.process(combined_input)
    
    def continuous_sync(self):
        """Background synchronization between systems"""
        import threading
        import time
        
        def sync_task():
            while True:
                time.sleep(self.bridge.config["sync_interval"])
                try:
                    # Sync recent activity
                    self.bridge.read_from_roo()
                    self.bridge.read_from_moonlight()
                    print(f"Sync completed at {datetime.now().isoformat()}")
                except Exception as e:
                    print(f"Sync error: {e}")
        
        if self.bridge.config["auto_sync"]:
            sync_thread = threading.Thread(target=sync_task, daemon=True)
            sync_thread.start()