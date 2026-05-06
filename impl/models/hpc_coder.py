from core.interfaces import GenerationModel
import torch
from typing import Optional
from transformers import pipeline

class HPCCoder(GenerationModel):
    """
    A concrete implementation of GenerationModel that wraps the hpc-coder-v2 model
    using Hugging Face transformers. It uses the required instruct template.
    """
    def __init__(self, model_name: str = "hpcgroup/hpc-coder-v2-1.3b", device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.model_name = model_name
        self.device = device
        print(f"Initializing HPCCoder with model: {self.model_name} on device: {self.device}...")

        # Load the pipeline for text generation.
        # For a 1.3b model this requires a few GBs of RAM/VRAM.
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
            print(f"Warning: Failed to load the model. Ensure transformers and torch are installed properly. Error: {e}")
            self.generator = None

    def generate(self, prompt: str, context: Optional[str] = None) -> str:
        """
        Generate code using the HPC-coder model and the instruct template.
        """
        if not self.generator:
            return "// Error: Model not loaded properly."

        task_instruction = (
            f"{prompt}\n\n"
            "STRICT REQUIREMENTS:\n"
            "- Output ONLY C/C++ code\n"
            "- DO NOT include explanations\n"
            "- DO NOT include markdown (no ```)\n"
            "- Start directly with #include\n"
            "- Code must be complete and compilable\n"
            "- Use OpenMP correctly\n"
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
        response = self.generator(
            formatted_prompt,
            max_new_tokens=4096,
            max_length=None,
            temperature=0.3,
            top_p=0.95,
            do_sample=True,
            return_full_text=False,
            clean_up_tokenization_spaces=True
        )

        generated_code = response[0]['generated_text'].strip()
        generated_code = generated_code.replace("Ġ", " ").replace("Ċ", "\n").strip()
        generated_code = self._extract_code_block(generated_code)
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

        return text