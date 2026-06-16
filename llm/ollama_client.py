"""
Local LLM integration with Ollama (Gemma3 model)
"""

import requests
import json
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
import time


@dataclass
class LLMConfig:
    """Configuration for local Ollama LLM"""
    base_url: str = "http://localhost:11434"
    model: str = "gemma3"
    temperature: float = 0.7
    max_tokens: int = 256
    stream: bool = False
    top_p: float = 0.9


class OllamaClient:
    """
    Client for local Ollama LLM server
    
    Requires Ollama installed and running:
    curl -fsSL https://ollama.com/install.sh | sh
    ollama pull gemma3
    ollama serve
    """
    
    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        self.conversation_history = []
        self._available = None
        
        # Check connection
        self._check_connection()
    
    def _check_connection(self) -> bool:
        """Verify Ollama server is running"""
        try:
            response = requests.get(f"{self.config.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [m.get('name', '') for m in models]
                
                if self.config.model not in str(model_names):
                    print(f"⚠️ Model {self.config.model} not found. Pulling...")
                    self._pull_model()
                else:
                    print(f"✅ Connected to Ollama. Model: {self.config.model}")
                self._available = True
                return True
            else:
                print("⚠️ Ollama server not responding")
                self._available = False
                return False
        except Exception as e:
            print(f"❌ Cannot connect to Ollama: {e}")
            print("   Start Ollama with: ollama serve")
            self._available = False
            return False
    
    def _pull_model(self):
        """Pull the specified model"""
        try:
            response = requests.post(
                f"{self.config.base_url}/api/pull",
                json={"name": self.config.model}
            )
            if response.status_code == 200:
                print(f"✅ Model {self.config.model} downloaded successfully")
            else:
                print(f"❌ Failed to pull model: {response.text}")
        except Exception as e:
            print(f"❌ Error pulling model: {e}")
    
    def generate_response(self,
                         intent: Dict[str, Any],
                         confidence: float,
                         user_context: Optional[str] = None) -> str:
        """
        Generate personalized response based on decoded intent
        
        Args:
            intent: Decoded intent from EEG
            confidence: Model confidence (0-1)
            user_context: Optional user context
            
        Returns:
            Natural language response
        """
        if not self._available:
            return self._get_fallback_response(intent, confidence)
        
        # Build prompt
        prompt = self._build_prompt(intent, confidence, user_context)
        
        # Prepare API request
        payload = {
            "model": self.config.model,
            "prompt": prompt,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": self.config.stream,
            "top_p": self.config.top_p
        }
        
        try:
            start_time = time.time()
            response = requests.post(
                f"{self.config.base_url}/api/generate",
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                response_text = result.get('response', '')
                
                # Store in conversation history
                self.conversation_history.append({
                    'intent': intent,
                    'response': response_text,
                    'timestamp': time.time()
                })
                
                # Trim history if needed
                if len(self.conversation_history) > 10:
                    self.conversation_history.pop(0)
                
                return response_text
            else:
                return self._get_fallback_response(intent, confidence)
                
        except Exception as e:
            print(f"LLM error: {e}")
            return self._get_fallback_response(intent, confidence)
    
    def _build_prompt(self, intent: Dict[str, Any], 
                      confidence: float,
                      user_context: Optional[str]) -> str:
        """Build prompt for LLM"""
        
        class_id = intent.get('class_id', 0)
        
        # Intent mapping for EEGIS dataset
        intent_messages = {
            0: "I am resting.",
            1: "I need help.",
            2: "I need to use the bathroom.",
            3: "I am in pain.",
            4: "Thank you.",
            5: "I am hungry.",
            6: "No.",
            7: "I am thirsty.",
            8: "Yes."
        }
        
        base_message = intent_messages.get(class_id, "I have something to communicate.")
        
        prompt = f"""You are an assistive communication assistant for a person with severe speech impairment.

The person has been trying to communicate. Based on their brain activity, we decoded:

INTENT: {base_message}
CONFIDENCE: {confidence:.0%}

Please generate a natural, first-person response that accurately conveys this message to a caregiver.
Be concise, respectful, and clear. Use complete sentences.

{'Additional context: ' + user_context if user_context else ''}

Response:"""
        
        return prompt
    
    def _get_fallback_response(self, intent: Dict[str, Any], confidence: float) -> str:
        """Fallback responses if LLM unavailable"""
        class_id = intent.get('class_id', 0)
        subcategory = intent.get('subcategory', '')
        
        fallbacks = {
            0: "I'm resting.",
            1: "I need help. Please assist me.",
            2: "I need to use the bathroom.",
            3: "I'm in pain. Please help.",
            4: "Thank you for your help.",
            5: "I'm hungry. Could I have something to eat?",
            6: "No, that's not correct.",
            7: "I'm thirsty. Can I have a drink?",
            8: "Yes, that's correct."
        }
        
        response = fallbacks.get(class_id, f"I need to communicate: {subcategory}")
        
        # Add confidence qualifier
        if confidence > 0.85:
            response += " (I'm very sure about this.)"
        elif confidence < 0.6:
            response += " (I'm not entirely certain.)"
        
        return response
    
    def chat(self, message: str) -> str:
        """
        General chat with LLM
        
        Args:
            message: User message
            
        Returns:
            LLM response
        """
        payload = {
            "model": self.config.model,
            "prompt": message,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": False
        }
        
        try:
            response = requests.post(
                f"{self.config.base_url}/api/generate",
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                return response.json().get('response', '')
        except Exception as e:
            print(f"Chat error: {e}")
        
        return "Sorry, I'm having trouble responding right now."
    
    def clear_history(self):
        """Clear conversation history"""
        self.conversation_history = []
    
    @property
    def is_available(self) -> bool:
        return self._available if self._available is not None else False