from core.interfaces import GenerationModel
import torch
from typing import Optional
from transformers import pipeline
import time

class HPCCoder(GenerationModel):
    """
    A concrete implementation of GenerationModel that wraps the hpc-coder-v2 model
    using Hugging Face transformers. It uses the required instruct template.
    """
    def __init__(self, model_name: str = "hpcgroup/hpc-coder-v2-1.3b", device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.model_name = model_name
        self.device = device
        self.generator = None
        
        # Metrics tracking
        self.last_latency = 0.0
        self.last_input_tokens = 0
        self.last_output_tokens = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_latency = 0.0
        
        print(f"HPCCoder initialized with model: {self.model_name} (ready for lazy load).")

    def load(self):
        """
        Load the model into memory/VRAM.
        """
        if self.generator:
            return

        print(f"Loading model weights into {self.device}...")
        try:
            self.generator = pipeline(
                "text-generation",
                model=self.model_name,
                device=self.device,
                dtype=torch.float16 if self.device == "cuda" else torch.float32,
                trust_remote_code=True
            )
            print("Loaded HPCCoder successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")
            self.generator = None

    def unload(self):
        """
        Unload the model and clear cache.
        """
        if not self.generator:
            return

        print(f"Unloading HPCCoder from {self.device}...")
        # Delete the pipeline object
        del self.generator
        self.generator = None

        # Force garbage collection and clear CUDA cache
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("HPCCoder unloaded.")

    def generate(self, prompt: str, context: Optional[str] = None) -> str:
        """
        Generate code using the HPC-coder model and the instruct template.
        """
        if not self.generator:
            self.load()
            if not self.generator:
                return "// Error: Model not loaded properly."

        task_instruction = (
            f"{prompt}\n\n"
            "STRICT REQUIREMENTS:\n"
            "- Output ONLY the C++ function implementation.\n"
            "- Ensure all pragmas (like #pragma omp) are on their OWN SEPARATE LINES.\n"
            "- Use proper indentation and newlines.\n"
            "- DO NOT include explanations or markdown blocks.\n"
            "- Code must be complete and compilable.\n"
            "- Use OpenMP correctly for the given task.\n"
        )

        if context:
            task_instruction += f"\n\nAdditional context:\n{context}"

        # Format using the required instruct template
        formatted_prompt = (
            "Below is an instruction that describes a task. Write a response that completes the request.\n\n"
            "### Instruction:\n"
            f"{task_instruction}\n\n"
            "### Response:\n"
        )

        # Generate the text
        # These generation parameters could be made configurable later
        start_time = time.time()
        response = self.generator(
            formatted_prompt,
            max_new_tokens=4096,
            temperature=0.3,
            top_p=0.95,
            do_sample=True,
            return_full_text=False,
            clean_up_tokenization_spaces=False
        )
        self.last_latency = time.time() - start_time
        self.total_latency += self.last_latency

        raw_generated = response[0]['generated_text']
        
        # Token counts using the pipeline's tokenizer
        if hasattr(self.generator, 'tokenizer'):
            input_tokens = self.generator.tokenizer.encode(formatted_prompt)
            output_tokens = self.generator.tokenizer.encode(raw_generated)
            self.last_input_tokens = len(input_tokens)
            self.last_output_tokens = len(output_tokens)
            self.total_input_tokens += self.last_input_tokens
            self.total_output_tokens += self.last_output_tokens

        generated_code = raw_generated.strip()
        # Handle special tokenizer characters for spaces and newlines
        generated_code = generated_code.replace("Ġ", " ").replace("Ċ", "\n").strip()
        generated_code = self._extract_code_block(generated_code)
        
        print(f"HPCCoder generated {len(generated_code)} chars ({self.last_output_tokens} tokens) in {self.last_latency:.2f}s.")
        return generated_code

    def _extract_code_block(self, text: str) -> str:
        """
        Extract code from fenced code blocks (```cpp ... ``` or ``` ... ```).
        Falls back gracefully if no fenced block is found.
        """
        import re

        pattern = r"```(?:cpp|c\+\+|c)?\s*\n(.*?)```"
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()

        if "```" in text:
            after_fence = text.split("```", 1)[1]
            lines = after_fence.splitlines()
            if lines and lines[0].strip().lower() in ("cpp", "c++", "c", ""):
                lines = lines[1:]
            return "\n".join(lines).strip()

        # Heuristic: strip preceding conversational lines if no fence is found
        lines = text.splitlines()
        code_start_index = 0
        code_indicators = {"#include", "using", "int", "void", "double", "float", "template", "__global__", "/*", "//", "size_t", "extern", "struct", "class", "namespace"}
        
        for i, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            # If line starts with a common C++ keyword or symbol, assume code starts here
            if any(stripped.startswith(ind) for ind in code_indicators) or (stripped.endswith("{") and "(" in stripped):
                code_start_index = i
                break
        
        return "\n".join(lines[code_start_index:]).strip()