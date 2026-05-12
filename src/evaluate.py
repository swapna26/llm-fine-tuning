"""
Evaluate Base vs Fine-Tuned Model
==================================
Loads the base model and the fine-tuned model (base + LoRA adapter),
runs the same test prompts through both, and prints a side-by-side
comparison to demonstrate the improvement from fine-tuning.

Usage:
  uv run python -m src.evaluate
"""

import json
from pathlib import Path

from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler


# Test questions (different from training data to test generalization)
TEST_QUESTIONS = [
    "What is the difference between procurement and purchasing?",
    "How do you evaluate supplier performance?",
    "What is a three-way match?",
    "Explain the procurement approval process.",
    "What are the risks in sole source procurement?",
]

SYSTEM_PROMPT = (
    "You are a procurement domain expert with deep knowledge of "
    "procurement policies, approval processes, supplier management, "
    "contract lifecycle, and public sector procurement regulations."
)


def build_prompt(tokenizer, question: str) -> str:
    """Build a chat-formatted prompt using the tokenizer's chat template."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def run_evaluation(model, tokenizer, questions: list[str], label: str) -> list[str]:
    """Generate answers for all questions using the given model."""
    answers = []
    for i, question in enumerate(questions, 1):
        prompt = build_prompt(tokenizer, question)
        response = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=256,
            sampler=make_sampler(temp=0.1),
            verbose=False,
        )
        answers.append(response)
        print(f"  [{label}] {i}/{len(questions)} done")
    return answers


def score_response(response: str, question: str) -> dict:
    """Simple scoring based on response quality indicators."""
    score = 0
    reasons = []

    # Length check — procurement answers should be substantive
    word_count = len(response.split())
    if word_count >= 30:
        score += 1
        reasons.append("sufficient length")
    else:
        reasons.append("too short")

    # Domain relevance — check for procurement-related terms
    procurement_terms = [
        "procurement", "supplier", "contract", "purchase", "vendor",
        "bid", "tender", "sourcing", "compliance", "evaluation",
        "approval", "cost", "audit", "policy", "performance",
    ]
    term_hits = sum(1 for t in procurement_terms if t.lower() in response.lower())
    if term_hits >= 3:
        score += 1
        reasons.append(f"{term_hits} domain terms")
    else:
        reasons.append(f"only {term_hits} domain terms")

    # Coherence check — response shouldn't repeat itself excessively
    sentences = response.split(".")
    unique_sentences = set(s.strip().lower() for s in sentences if s.strip())
    if len(unique_sentences) >= len(sentences) * 0.5:
        score += 1
        reasons.append("coherent")
    else:
        reasons.append("repetitive")

    return {"score": score, "max_score": 3, "reasons": reasons}


def main():
    project_root = Path(__file__).parent.parent
    adapter_path = project_root / "adapters"
    model_name = "mlx-community/Llama-3.2-3B-Instruct-4bit"

    if not (adapter_path / "adapters.safetensors").exists():
        print("No adapter weights found. Run training first:")
        print("  uv run python -m src.train")
        return

    # Load base model (no adapter)
    print("Loading base model...")
    base_model, base_tokenizer = load(model_name)

    print("Generating base model responses...")
    base_answers = run_evaluation(base_model, base_tokenizer, TEST_QUESTIONS, "BASE")

    # Free base model memory
    del base_model

    # Load fine-tuned model (base + adapter)
    print("\nLoading fine-tuned model (base + LoRA adapter)...")
    ft_model, ft_tokenizer = load(model_name, adapter_path=str(adapter_path))

    print("Generating fine-tuned model responses...")
    ft_answers = run_evaluation(ft_model, ft_tokenizer, TEST_QUESTIONS, "FINE-TUNED")

    # Compare results
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS: Base vs Fine-Tuned")
    print("=" * 70)

    base_total_score = 0
    ft_total_score = 0

    for i, question in enumerate(TEST_QUESTIONS):
        base_score = score_response(base_answers[i], question)
        ft_score = score_response(ft_answers[i], question)
        base_total_score += base_score["score"]
        ft_total_score += ft_score["score"]

        print(f"\n{'─' * 70}")
        print(f"Q{i+1}: {question}")
        print(f"{'─' * 70}")

        print(f"\n  [BASE MODEL] (score: {base_score['score']}/{base_score['max_score']})")
        print(f"  {', '.join(base_score['reasons'])}")
        # Print first 200 chars of response
        preview = base_answers[i][:200].replace("\n", " ")
        print(f"  \"{preview}...\"")

        print(f"\n  [FINE-TUNED] (score: {ft_score['score']}/{ft_score['max_score']})")
        print(f"  {', '.join(ft_score['reasons'])}")
        preview = ft_answers[i][:200].replace("\n", " ")
        print(f"  \"{preview}...\"")

    max_possible = len(TEST_QUESTIONS) * 3
    print(f"\n{'=' * 70}")
    print(f"SUMMARY")
    print(f"{'=' * 70}")
    print(f"  Base model total score:       {base_total_score}/{max_possible}")
    print(f"  Fine-tuned model total score: {ft_total_score}/{max_possible}")
    improvement = ft_total_score - base_total_score
    if improvement > 0:
        print(f"  Improvement: +{improvement} points")
    elif improvement == 0:
        print(f"  No difference in scores")
    else:
        print(f"  Regression: {improvement} points")
    print(f"{'=' * 70}")

    # Save detailed results
    results = {
        "model": model_name,
        "adapter_path": str(adapter_path),
        "questions": TEST_QUESTIONS,
        "base_answers": base_answers,
        "fine_tuned_answers": ft_answers,
        "base_total_score": base_total_score,
        "fine_tuned_total_score": ft_total_score,
        "max_possible_score": max_possible,
    }
    results_path = project_root / "data" / "evaluation_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDetailed results saved to: {results_path}")


if __name__ == "__main__":
    main()
