import os
import google.generativeai as genai
from core.interfaces import GenerationModel
from typing import Optional
import re
import time

class GeminiModel(GenerationModel):
    """
    A concrete implementation of GenerationModel that wraps Google's Gemini models.
    """
    def __init__(self, model_name: str = "gemini-1.5-flash", api_key: Optional[str] = None):
        self.model_name = model_name
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        self.model = None
        
        # Metrics tracking
        self.last_latency = 0.0
        self.last_input_tokens = 0
        self.last_output_tokens = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_latency = 0.0
        
        if self.api_key:
            genai.configure(api_key=self.api_key)
            print(f"GeminiModel initialized with model: {self.model_name}.")
        else:
            print("Warning: GOOGLE_API_KEY not found in environment. Please provide it in .env or as an argument.")

    def load(self):
        """
        Load the model (initializes the GenerativeModel instance).
        """
        if not self.api_key:
            raise ValueError("GOOGLE_API_KEY must be set to load GeminiModel.")
        
        if not self.model:
            self.model = genai.GenerativeModel(self.model_name)
            print(f"Loaded {self.model_name} successfully.")

    def generate(self, prompt: str, context: Optional[str] = None) -> str:
        """
        Generate code using the Gemini model.
        """
        if not self.model:
            self.load()

        task_instruction = (
            f"{prompt}\n\n"
            "STRICT REQUIREMENTS:\n"
            "- Output ONLY the C++ function implementation.\n"
            "- Ensure all pragmas (like #pragma omp) are on their OWN SEPARATE LINES.\n"
            "- Use proper indentation and newlines.\n"
            "- DO NOT include explanations or markdown blocks (unless requested by the task, but usually code only).\n"
            "- Code must be complete and compilable.\n"
            "- Use OpenMP or CUDA as specified in the prompt.\n"
        )

        if context:
            task_instruction += f"\n\nAdditional context from Knowledge Graph:\n{context}"

        # Gemini 1.5 Flash is good at following instructions.
        # We can pass the instruction directly.
        start_time = time.time()
        try:
            response = self.model.generate_content(
                task_instruction,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.3,
                    top_p=0.95,
                )
            )
            self.last_latency = time.time() - start_time
            self.total_latency += self.last_latency

            # Extract usage metadata
            if hasattr(response, 'usage_metadata'):
                self.last_input_tokens = response.usage_metadata.prompt_token_count
                self.last_output_tokens = response.usage_metadata.candidates_token_count
                self.total_input_tokens += self.last_input_tokens
                self.total_output_tokens += self.last_output_tokens
            
            # Check finish reason
            if response.candidates:
                candidate = response.candidates[0]
                reason = candidate.finish_reason
                # FinishReason is an enum, 1 is STOP, 2 is MAX_TOKENS, etc.
                try:
                    reason_name = reason.name if hasattr(reason, 'name') else str(reason)
                except:
                    reason_name = str(reason)
                
                print(f"DEBUG: Gemini finish reason: {reason_name}")
                if reason_name != "STOP" and reason != 1:
                    print(f"Warning: Gemini finished with reason {reason_name}")
                
                # Check for safety ratings
                if hasattr(candidate, 'safety_ratings'):
                    for rating in candidate.safety_ratings:
                        if rating.probability > 1: # 1 is NEGLIGIBLE
                            print(f"DEBUG: Safety rating: {rating.category} = {rating.probability}")

            generated_text = response.text.strip()
            print(f"DEBUG: Raw response length: {len(generated_text)}")
            if len(generated_text) > 200:
                print(f"DEBUG: Start of response: {generated_text[:100]!r}")
                print(f"DEBUG: End of response: {generated_text[-100:]!r}")
            else:
                print(f"DEBUG: Full response: {generated_text!r}")

            print(f"Gemini generated {len(generated_text)} chars ({self.last_output_tokens} tokens).")
            return self._extract_code_block(generated_text)
        except Exception as e:
            self.last_latency = time.time() - start_time
            print(f"Error generating code with Gemini: {e}")
            return f"// Error: {str(e)}"

    def _extract_code_block(self, text: str) -> str:
        """
        Extract code from fenced code blocks (```cpp ... ``` or ``` ... ```).
        Falls back gracefully if no fenced block is found.
        """
        pattern = r"```(?:cpp|c\+\+|c|cuda)?\s*\n(.*?)```"
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()

        if "```" in text:
            parts = text.split("```")
            if len(parts) >= 3:
                # Take the content between the first set of fences
                after_fence = parts[1]
                lines = after_fence.splitlines()
                if lines and lines[0].strip().lower() in ("cpp", "c++", "c", "cuda", ""):
                    lines = lines[1:]
                return "\n".join(lines).strip()

        # Heuristic fallback: same as HPCCoder
        lines = text.splitlines()
        code_start_index = 0
        code_indicators = {"#include", "using", "int", "void", "double", "float", "template", "__global__", "/*", "//", "size_t", "extern", "struct", "class", "namespace"}
        
        for i, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            if any(stripped.startswith(ind) for ind in code_indicators) or (stripped.endswith("{") and "(" in stripped):
                code_start_index = i
                break
        
        return "\n".join(lines[code_start_index:]).strip()
