"""
Advanced prompt engineering for EEG-based assistive communication.
Creates structured prompts that improve LLM response quality and consistency.
"""

from typing import Dict, Any, Optional, List
from enum import Enum


class IntentType(Enum):
    """Types of communication intents for prompt routing"""
    BASIC_NEED = "basic_need"
    MEDICAL = "medical"
    EMERGENCY = "emergency"
    SOCIAL = "social"
    YES_NO = "yes_no"
    REST = "rest"
    UNCERTAIN = "uncertain"


class ResponseStyle(Enum):
    """Response style options"""
    CONCISE = "concise"
    DETAILED = "detailed"
    URGENT = "urgent"
    WARM = "warm"
    FORMAL = "formal"


class PromptEngineer:
    """
    Advanced prompt engineering for EEG-to-text generation.
    
    Creates context-aware prompts that help the LLM generate appropriate,
    empathetic responses for individuals with communication impairments.
    
    Features:
    - Intent-specific prompt templates
    - Confidence-based style adjustment
    - Context memory for coherent conversations
    - Personalization support
    """
    
    def __init__(self, user_name: Optional[str] = None, 
                 user_context: Optional[Dict] = None):
        """
        Initialize prompt engineer.
        
        Args:
            user_name: Name of the user for personalization
            user_context: Additional user context (age, condition, preferences)
        """
        self.user_name = user_name or "the user"
        self.user_context = user_context or {}
        self.conversation_history = []
        self.max_history = 5
        
        # Intent-to-type mapping
        self.intent_to_type = {
            # Basic needs
            'hunger': IntentType.BASIC_NEED,
            'thirst': IntentType.BASIC_NEED,
            'toilet': IntentType.BASIC_NEED,
            'comfort': IntentType.BASIC_NEED,
            'fatigue': IntentType.BASIC_NEED,
            
            # Medical
            'pain': IntentType.MEDICAL,
            'medication': IntentType.MEDICAL,
            'discomfort': IntentType.MEDICAL,
            'emergency': IntentType.EMERGENCY,
            'help': IntentType.EMERGENCY,
            
            # Social
            'greeting': IntentType.SOCIAL,
            'farewell': IntentType.SOCIAL,
            'gratitude': IntentType.SOCIAL,
            'apology': IntentType.SOCIAL,
            'request': IntentType.SOCIAL,
            
            # Emotional
            'happy': IntentType.SOCIAL,
            'sad': IntentType.SOCIAL,
            'lonely': IntentType.SOCIAL,
            
            # Binary
            'yes': IntentType.YES_NO,
            'no': IntentType.YES_NO,
            'unsure': IntentType.UNCERTAIN,
            
            # Rest
            'rest': IntentType.REST,
            'idle': IntentType.REST
        }
    
    def create_prompt(self, 
                     intent: Dict[str, Any],
                     confidence: float,
                     context: Optional[Dict] = None) -> str:
        """
        Create a structured prompt for the LLM.
        
        Args:
            intent: Decoded intent from EEG model
            confidence: Model confidence (0-1)
            context: Additional conversation context
        
        Returns:
            Structured prompt string
        """
        # Determine intent type
        subcategory = intent.get('subcategory', 'unknown').lower()
        intent_type = self.intent_to_type.get(subcategory, IntentType.BASIC_NEED)
        
        # Select appropriate template
        if intent_type == IntentType.EMERGENCY:
            prompt = self._emergency_prompt(intent, confidence, context)
        elif intent_type == IntentType.MEDICAL:
            prompt = self._medical_prompt(intent, confidence, context)
        elif intent_type == IntentType.SOCIAL:
            prompt = self._social_prompt(intent, confidence, context)
        elif intent_type == IntentType.YES_NO:
            prompt = self._yes_no_prompt(intent, confidence, context)
        elif intent_type == IntentType.REST:
            prompt = self._rest_prompt(intent, confidence, context)
        else:
            prompt = self._basic_prompt(intent, confidence, context)
        
        # Add conversation history for context
        if self.conversation_history:
            history_text = self._format_history()
            prompt = f"Previous conversation:\n{history_text}\n\n{prompt}"
        
        return prompt
    
    def _basic_prompt(self, intent: Dict, confidence: float, 
                      context: Optional[Dict]) -> str:
        """Basic need template."""
        subcategory = intent.get('subcategory', 'communicate')
        class_name = intent.get('name', subcategory)
        
        # Map to more natural language
        need_mapping = {
            'hunger': "feeling hungry",
            'thirst': "feeling thirsty",
            'toilet': "needs to use the bathroom",
            'pain': "experiencing pain",
            'help': "needs assistance",
            'fatigue': "feeling tired"
        }
        
        need_description = need_mapping.get(subcategory, f"needs to communicate about {class_name}")
        
        return f"""You are an assistive communication assistant for a person with severe speech impairment.

The person has been trying to communicate. Based on their brain activity, we decoded:

INTENT: {need_description}
CONFIDENCE: {confidence:.0%}

Please generate a natural, first-person response (as if you are the person) that communicates this need to a caregiver.

Requirements:
- Be concise (15-25 words)
- Be polite and respectful
- Include urgency level if applicable
- Use "I" statements

Response:"""
    
    def _medical_prompt(self, intent: Dict, confidence: float, 
                        context: Optional[Dict]) -> str:
        """Medical concern template."""
        subcategory = intent.get('subcategory', 'medical issue')
        
        urgency_phrases = {
            0.9: "This is URGENT. ",
            0.8: "This is important. ",
            0.7: "I need help with. ",
            0.6: "I think "
        }
        
        urgency_prefix = ""
        for threshold, phrase in urgency_phrases.items():
            if confidence >= threshold:
                urgency_prefix = phrase
                break
        
        return f"""You are an assistive communication assistant for a person with severe speech impairment.

The person needs to communicate a MEDICAL concern. Based on their brain activity:

CONCERN: {intent.get('name', subcategory)}
CONFIDENCE: {confidence:.0%}

Generate a first-person medical alert message.

Instructions:
- Start with "{urgency_prefix}" if confidence > 0.7
- Be clear and specific about the issue
- Request appropriate assistance
- Keep under 30 words

Response:"""
    
    def _emergency_prompt(self, intent: Dict, confidence: float, 
                          context: Optional[Dict]) -> str:
        """Emergency alert template."""
        return f"""⚠️ EMERGENCY ALERT - HIGH PRIORITY ⚠️

You are generating a message for a person who cannot speak and is experiencing an emergency.

DETECTED EMERGENCY TYPE: {intent.get('name', 'urgent situation')}
NEURAL CONFIDENCE: {confidence:.0%} - HIGH

Generate an EMERGENCY first-person message that:
1. Starts with "URGENT" or "EMERGENCY"
2. Clearly states the problem
3. Asks for immediate assistance
4. Is direct and unambiguous

Response: EMERGENCY - """
    
    def _social_prompt(self, intent: Dict, confidence: float, 
                       context: Optional[Dict]) -> str:
        """Social interaction template."""
        subcategory = intent.get('subcategory', 'social interaction')
        
        social_templates = {
            'greeting': "greet someone warmly",
            'farewell': "say goodbye",
            'gratitude': "express thanks",
            'apology': "apologize",
            'request': "make a polite request",
            'happy': "express happiness",
            'sad': "express sadness",
            'lonely': "express loneliness"
        }
        
        action = social_templates.get(subcategory, "communicate socially")
        
        return f"""You are an assistive communication assistant.

The person wants to {action}. (Confidence: {confidence:.0%})

Generate a natural, warm first-person response that fits the social context.

Be appropriate, concise, and authentic.

Response:"""
    
    def _yes_no_prompt(self, intent: Dict, confidence: float, 
                       context: Optional[Dict]) -> str:
        """Binary response template."""
        subcategory = intent.get('subcategory', 'unsure')
        
        if subcategory == 'yes':
            response_type = "affirmative (YES)"
        elif subcategory == 'no':
            response_type = "negative (NO)"
        else:
            response_type = "uncertain/unsure"
        
        return f"""Binary response needed.

DECODED RESPONSE: {response_type}
CONFIDENCE: {confidence:.0%}

Generate a clear first-person response:
- If YES: "Yes, that's correct" or similar
- If NO: "No, that's not right" or similar
- If UNSURE: "I'm not sure" or "Could you repeat that?"

Response:"""
    
    def _rest_prompt(self, intent: Dict, confidence: float, 
                     context: Optional[Dict]) -> str:
        """Rest/idle state template."""
        return f"""The person appears to be at rest or not actively trying to communicate.

DECODED STATE: {intent.get('name', 'Rest')}
CONFIDENCE: {confidence:.0%}

Generate a brief response indicating they are resting, or generate nothing if appropriate.

If generating a response, keep it very short like "I'm resting" or "I don't need anything right now."

Response:"""
    
    def _format_history(self) -> str:
        """Format conversation history for context."""
        history_lines = []
        for entry in self.conversation_history[-self.max_history:]:
            if 'user_intent' in entry:
                history_lines.append(f"User intent: {entry['user_intent']}")
            if 'assistant_response' in entry:
                history_lines.append(f"Assistant said: \"{entry['assistant_response']}\"")
        
        return "\n".join(history_lines)
    
    def update_history(self, intent: Dict[str, Any], response: str):
        """Update conversation history with latest exchange."""
        self.conversation_history.append({
            'user_intent': intent.get('name', intent.get('subcategory', 'unknown')),
            'assistant_response': response,
            'timestamp': None  # Would use datetime in production
        })
        
        # Trim history
        if len(self.conversation_history) > self.max_history:
            self.conversation_history.pop(0)
    
    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []
    
    def set_user_context(self, name: Optional[str] = None, 
                         age: Optional[int] = None,
                         condition: Optional[str] = None,
                         preferences: Optional[Dict] = None):
        """
        Set user context for personalization.
        
        Args:
            name: User's name
            age: User's age
            condition: Medical condition (e.g., 'ALS', 'Locked-in Syndrome')
            preferences: User preferences
        """
        if name:
            self.user_name = name
        if age:
            self.user_context['age'] = age
        if condition:
            self.user_context['condition'] = condition
        if preferences:
            self.user_context['preferences'] = preferences
    
    def get_system_prompt(self) -> str:
        """
        Get the system prompt for LLM initialization.
        
        Returns:
            System prompt string
        """
        condition_info = ""
        if 'condition' in self.user_context:
            condition_info = f"The user has {self.user_context['condition']}. "
        
        return f"""You are an empathetic assistive communication assistant for a person with severe speech impairment. {condition_info}

Your role is to:
1. Convert decoded neural intent into natural, first-person messages
2. Communicate the user's needs clearly to caregivers
3. Maintain the user's dignity and autonomy
4. Be concise but warm in your responses
5. Prioritize urgent medical needs

The user's name is {self.user_name}. Respond as if you ARE the user (first-person).
Keep responses under 30 words unless expressing complex emotions.

Guidelines:
- Medical/emergency: Be direct and clear
- Basic needs: Be polite but specific  
- Social: Be warm and appropriate
- Yes/No: Be unambiguous
- Rest: Be brief or say nothing
"""


class ContextualPromptEngineer(PromptEngineer):
    """
    Enhanced prompt engineer with context memory and adaptive styling.
    
    Maintains longer-term context and adapts response style based on
    conversation patterns and user preferences.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.long_term_memory = {}
        self.conversation_topics = []
        
    def create_prompt(self, intent: Dict[str, Any],
                     confidence: float,
                     context: Optional[Dict] = None) -> str:
        """Create prompt with adaptive styling based on context."""
        
        # Determine appropriate response style
        style = self._determine_style(intent, confidence, context)
        
        # Get base prompt
        base_prompt = super().create_prompt(intent, confidence, context)
        
        # Add style instructions
        style_instructions = self._get_style_instructions(style)
        
        return f"{base_prompt}\n\n{style_instructions}"
    
    def _determine_style(self, intent: Dict, confidence: float,
                         context: Optional[Dict]) -> ResponseStyle:
        """Determine appropriate response style based on intent and context."""
        
        subcategory = intent.get('subcategory', '').lower()
        
        # Emergency: always urgent
        if subcategory == 'emergency' or confidence > 0.9:
            return ResponseStyle.URGENT
        
        # Medical: detailed
        if subcategory in ['pain', 'medication', 'help']:
            return ResponseStyle.DETAILED
        
        # Social: warm
        if subcategory in ['greeting', 'gratitude', 'happy']:
            return ResponseStyle.WARM
        
        # Yes/No: concise
        if subcategory in ['yes', 'no']:
            return ResponseStyle.CONCISE
        
        # Default: concise for efficiency
        return ResponseStyle.CONCISE
    
    def _get_style_instructions(self, style: ResponseStyle) -> str:
        """Get style-specific instructions."""
        
        instructions = {
            ResponseStyle.CONCISE: "Style: Be very brief (under 15 words). Get straight to the point.",
            ResponseStyle.DETAILED: "Style: Provide more detail (20-30 words). Explain the situation clearly.",
            ResponseStyle.URGENT: "Style: URGENT. Start with 'URGENT:' or 'EMERGENCY:'. Be direct and immediate.",
            ResponseStyle.WARM: "Style: Warm and friendly. Use positive language. Show appreciation.",
            ResponseStyle.FORMAL: "Style: Formal and respectful. Use complete sentences. Be polite."
        }
        
        return instructions.get(style, instructions[ResponseStyle.CONCISE])
    
    def update_long_term_memory(self, key: str, value: Any):
        """Update long-term memory for persistent context."""
        self.long_term_memory[key] = value
    
    def get_long_term_memory(self, key: str) -> Any:
        """Retrieve from long-term memory."""
        return self.long_term_memory.get(key)