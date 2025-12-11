"""
LLM Reasoning Module for Document Classification
Uses Google Gemma 2B for explaining First/Following classifications
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path

class GemmaReasoner:
    """Local Gemma 2B LLM for classification reasoning"""

    def __init__(self, model_name="google/gemma-2b-it"):
        """
        Initialize Gemma 2B for instruction-following tasks
        Using the 'it' (instruction-tuned) variant for better reasoning
        """
        print(f"🧠 Loading Gemma 2B reasoning model...")
        print(f"   Model: {model_name}")
        print(f"   Device: CPU (compatible with your system)")

        self.device = 'cpu'
        self.model_name = model_name

        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,  # Use float32 for CPU
            device_map="cpu",
            low_cpu_mem_usage=True
        )
        self.model.eval()

        print(f"✅ Gemma 2B loaded successfully!")

    def generate_reasoning(self, document_text, predicted_label, confidence, top_neighbors=None, max_tokens=300):
        """
        Generate explanation for why a document is classified as First or Following

        Args:
            document_text: The document content (preferably first 1000 chars)
            predicted_label: "First" or "Following"
            confidence: Classification confidence score
            top_neighbors: Optional list of similar training documents
            max_tokens: Maximum tokens to generate

        Returns:
            String explanation from the LLM
        """
        # Truncate document text to avoid context length issues (use first 1000 chars)
        doc_snippet = document_text[:1000] if len(document_text) > 1000 else document_text

        # Build neighbor context if available
        neighbor_context = ""
        if top_neighbors and len(top_neighbors) > 0:
            neighbor_context = f"\n\nThe classification system found these similar training documents:\n"
            for i, neighbor in enumerate(top_neighbors[:3], 1):
                neighbor_context += f"{i}. {neighbor}\n"

        # Create the prompt
        prompt = f"""You are an expert document classifier analyzing invoice and receipt documents.

Your task is to explain WHY a document was classified as a "{predicted_label}" page (confidence: {confidence:.2%}).

**Document Classification Context:**
- "First" pages are typically the initial page of a document/invoice containing:
  - Document headers and titles
  - Invoice numbers or document IDs
  - Date information prominently displayed
  - Sender/company information at the top
  - Beginning of itemized lists or main content

- "Following" pages are continuation pages containing:
  - Continued itemized lists or tables
  - Subtotals or running calculations
  - Footer text like "Page 2 of 3" or "Continued..."
  - Less header information, more body content
  - References to previous page content

**Document Text (first 1000 characters):**
{doc_snippet}{neighbor_context}

**Your Task:**
Analyze the document text above and explain in 2-3 clear sentences WHY this document is classified as a "{predicted_label}" page. Point to specific evidence in the text (like invoice numbers, headers, continuation markers, etc.).

**Explanation:**"""

        # Tokenize and generate
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1500)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Generate with reasonable parameters
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )

        # Decode and extract only the generated part
        full_output = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract just the explanation part (after the prompt)
        if "**Explanation:**" in full_output:
            reasoning = full_output.split("**Explanation:**")[-1].strip()
        else:
            reasoning = full_output[len(prompt):].strip()

        return reasoning

    def batch_generate_reasoning(self, documents_data, max_tokens=300):
        """
        Generate reasoning for multiple documents

        Args:
            documents_data: List of dicts with keys: text, label, confidence, neighbors
            max_tokens: Maximum tokens per explanation

        Returns:
            List of reasoning strings
        """
        reasonings = []

        for i, doc_data in enumerate(documents_data):
            print(f"   Generating reasoning for document {i+1}/{len(documents_data)}...")

            reasoning = self.generate_reasoning(
                document_text=doc_data['text'],
                predicted_label=doc_data['label'],
                confidence=doc_data['confidence'],
                top_neighbors=doc_data.get('neighbors'),
                max_tokens=max_tokens
            )
            reasonings.append(reasoning)

        return reasonings


# Singleton instance to avoid reloading
_gemma_reasoner_instance = None

def get_gemma_reasoner():
    """Get or create singleton GemmaReasoner instance"""
    global _gemma_reasoner_instance

    if _gemma_reasoner_instance is None:
        _gemma_reasoner_instance = GemmaReasoner()

    return _gemma_reasoner_instance


def explain_classification(document_text, predicted_label, confidence, top_neighbors=None):
    """
    Convenience function to generate explanation for a single document

    Args:
        document_text: The document content
        predicted_label: "First" or "Following"
        confidence: Classification confidence score
        top_neighbors: Optional list of similar documents

    Returns:
        String explanation from Gemma 2B
    """
    reasoner = get_gemma_reasoner()
    return reasoner.generate_reasoning(
        document_text=document_text,
        predicted_label=predicted_label,
        confidence=confidence,
        top_neighbors=top_neighbors
    )
