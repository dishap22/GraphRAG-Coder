from core.interfaces import GenerationModel
import torch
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

    def generate(self, prompt: str, context: str) -> str:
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
            max_new_tokens=1024,
            max_length=None,
            temperature=0.3,
            top_p=0.95,
            do_sample=True,
            return_full_text=False,
            clean_up_tokenization_spaces=True
        )

        generated_code = response[0]['generated_text'].strip()

        # if "```" in generated_code:
        #     parts = generated_code.split("```")
        #     for i in range(len(parts)):
        #         if "cpp" in parts[i]:
        #             generated_code = parts[i+1]
        #             break
        #     else:
        #         if len(parts) > 1:
        #             generated_code = parts[1]
        # elif "#include" in generated_code:
        #     generated_code = generated_code[generated_code.index("#include"):]

        generated_code = generated_code.replace("cpp", "").replace("Ġ", " ").replace("Ċ", "\n").strip()
        return generated_code
