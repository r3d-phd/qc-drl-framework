"""
OpenRouter Client Utility

A utility module for interacting with AI models via the OpenRouter API.
This enables the multi-agent strategy by providing a simple interface
to call different specialized models for different tasks.

Usage:
    from src.utils.openrouter_client import OpenRouterClient
    
    client = OpenRouterClient()
    
    # Use the Chief Scientist for reasoning
    response = client.reason("What is the optimal reward shaping for quantum gate synthesis?")
    
    # Use the Lead Developer for coding
    code = client.code("Write a Python function to calculate quantum gate fidelity.")
    
    # Use the Lead Writer for academic writing
    text = client.write("Draft an abstract for a paper on safe quantum control with DRL.")
"""

import os
import json
from typing import Optional, Dict, Any, List
import requests


class OpenRouterClient:
    """Client for interacting with OpenRouter API."""
    
    BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
    
    # Model roster for different roles
    MODELS = {
        # Chief Scientist - Advanced Reasoning
        "reason": "openai/o1",
        "reason_alt": "deepseek/deepseek-r1",
        
        # Lead Developer - Code Generation
        "code": "mistralai/codestral-2508",
        "code_free": "qwen/qwen3-coder:free",
        
        # Lead Writer - Academic Writing
        "write": "qwen/qwen3-235b-a22b",
        "write_alt": "anthropic/claude-3.5-sonnet",
        
        # Research Assistant - Routine Tasks
        "assist": "google/gemma-3n-e2b-it:free",
        "assist_alt": "mistralai/devstral-2512:free",
        
        # Specialist - Deep Research
        "research": "perplexity/sonar-deep-research",
    }
    
    def __init__(self, api_key: Optional[str] = None):
        """Initialize the OpenRouter client.
        
        Args:
            api_key: OpenRouter API key. If not provided, reads from
                     OPENROUTER_API_KEY environment variable.
        """
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenRouter API key not found. Set OPENROUTER_API_KEY environment "
                "variable or pass api_key to the constructor."
            )
        
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/r3d-phd/qc-drl-framework",
            "X-Title": "QC-DRL-Framework"
        }
    
    def _call(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """Make a call to the OpenRouter API.
        
        Args:
            model: The model ID to use.
            messages: List of message dicts with 'role' and 'content'.
            temperature: Sampling temperature (0.0 to 1.0).
            max_tokens: Maximum tokens to generate.
            **kwargs: Additional parameters to pass to the API.
            
        Returns:
            The generated text response.
        """
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        
        if max_tokens:
            payload["max_tokens"] = max_tokens
        
        payload.update(kwargs)
        
        response = requests.post(
            self.BASE_URL,
            headers=self.headers,
            json=payload,
            timeout=120
        )
        
        if response.status_code != 200:
            raise RuntimeError(
                f"OpenRouter API error: {response.status_code} - {response.text}"
            )
        
        result = response.json()
        return result["choices"][0]["message"]["content"]
    
    def reason(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        use_alt: bool = False
    ) -> str:
        """Use the Chief Scientist for advanced reasoning tasks.
        
        Args:
            prompt: The reasoning task or question.
            system_prompt: Optional system prompt to guide the model.
            use_alt: If True, use the alternative reasoning model.
            
        Returns:
            The reasoned response.
        """
        model = self.MODELS["reason_alt"] if use_alt else self.MODELS["reason"]
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        return self._call(model, messages, temperature=0.5)
    
    def code(
        self,
        prompt: str,
        language: str = "python",
        use_free: bool = False
    ) -> str:
        """Use the Lead Developer for code generation.
        
        Args:
            prompt: The coding task or specification.
            language: The programming language (default: python).
            use_free: If True, use the free coding model.
            
        Returns:
            The generated code.
        """
        model = self.MODELS["code_free"] if use_free else self.MODELS["code"]
        
        system_prompt = (
            f"You are an expert {language} developer specializing in quantum computing "
            f"and deep reinforcement learning. Write clean, well-documented, and "
            f"efficient code. Include type hints and docstrings."
        )
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]
        
        return self._call(model, messages, temperature=0.3)
    
    def write(
        self,
        prompt: str,
        style: str = "academic",
        use_alt: bool = False
    ) -> str:
        """Use the Lead Writer for academic writing.
        
        Args:
            prompt: The writing task or topic.
            style: The writing style (academic, technical, informal).
            use_alt: If True, use the alternative writing model.
            
        Returns:
            The generated text.
        """
        model = self.MODELS["write_alt"] if use_alt else self.MODELS["write"]
        
        style_guides = {
            "academic": (
                "You are an expert academic writer specializing in quantum computing "
                "and machine learning. Write in a formal, precise, and scholarly tone. "
                "Use proper citations where appropriate. Avoid bullet points; use "
                "complete paragraphs."
            ),
            "technical": (
                "You are a technical writer creating documentation for a quantum "
                "computing software project. Be precise, clear, and include code "
                "examples where helpful."
            ),
            "informal": (
                "You are explaining complex quantum computing concepts to a general "
                "audience. Use clear, accessible language and helpful analogies."
            )
        }
        
        system_prompt = style_guides.get(style, style_guides["academic"])
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]
        
        return self._call(model, messages, temperature=0.7)
    
    def assist(
        self,
        prompt: str,
        task_type: str = "summarize"
    ) -> str:
        """Use the Research Assistant for routine tasks.
        
        Args:
            prompt: The task to perform.
            task_type: Type of task (summarize, extract, format, find).
            
        Returns:
            The task result.
        """
        model = self.MODELS["assist"]
        
        task_prompts = {
            "summarize": "Summarize the following content concisely:",
            "extract": "Extract the key information from the following:",
            "format": "Format the following content as requested:",
            "find": "Find and list the relevant items from the following:"
        }
        
        full_prompt = f"{task_prompts.get(task_type, '')} {prompt}"
        
        messages = [{"role": "user", "content": full_prompt}]
        
        return self._call(model, messages, temperature=0.3)
    
    def research(self, query: str) -> str:
        """Use the Deep Research specialist for literature synthesis.
        
        Args:
            query: The research question or topic.
            
        Returns:
            A synthesized research response with sources.
        """
        model = self.MODELS["research"]
        
        system_prompt = (
            "You are a research specialist conducting a deep literature review. "
            "Search for and synthesize information from multiple academic sources. "
            "Provide a comprehensive answer with proper citations."
        )
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query}
        ]
        
        return self._call(model, messages, temperature=0.5)
    
    def custom(
        self,
        model_id: str,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> str:
        """Call any model with custom parameters.
        
        Args:
            model_id: The full model ID (e.g., "openai/gpt-4o").
            prompt: The user prompt.
            system_prompt: Optional system prompt.
            **kwargs: Additional API parameters.
            
        Returns:
            The model's response.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        return self._call(model_id, messages, **kwargs)


# Example usage
if __name__ == "__main__":
    client = OpenRouterClient()
    
    # Test the Research Assistant (free model)
    print("Testing Research Assistant...")
    result = client.assist(
        "Quantum computing uses qubits instead of classical bits.",
        task_type="summarize"
    )
    print(f"Result: {result[:200]}...")
