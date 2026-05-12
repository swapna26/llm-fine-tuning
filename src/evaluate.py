"""
Evaluate Base vs Fine-Tuned Model
==================================
Loads the base model and the fine-tuned model (base + LoRA adapter),
runs the same test prompts through both, and prints a side-by-side
comparison with quantified before/after metrics.

Metrics measured:
  - Factual Accuracy: % of required facts present in the response
  - Domain Term Density: procurement terms per 100 words
  - Response Precision: how well the answer addresses the specific question
  - Coherence: unique vs repeated sentences ratio
  - Overall Quality: weighted combination (1-5 scale)

Usage:
  uv run python -m src.evaluate
"""

import json
from pathlib import Path

from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler


# Test questions with required facts for factual accuracy scoring.
# These are different from training data to test generalization.
TEST_QUESTIONS = [
    {
        "question": "What is the difference between procurement and purchasing?",
        "required_facts": [
            "procurement", "purchasing", "strategic", "sourcing",
            "supplier", "process", "operational",
        ],
    },
    {
        "question": "How do you evaluate supplier performance?",
        "required_facts": [
            "quality", "delivery", "cost", "performance",
            "evaluation", "criteria", "scorecard", "review",
        ],
    },
    {
        "question": "What is a three-way match?",
        "required_facts": [
            "invoice", "purchase order", "receiving", "match",
            "verify", "payment",
        ],
    },
    {
        "question": "Explain the procurement approval process.",
        "required_facts": [
            "approval", "request", "budget", "authority",
            "threshold", "review", "authorize",
        ],
    },
    {
        "question": "What are the risks in sole source procurement?",
        "required_facts": [
            "competition", "price", "risk", "sole source",
            "transparency", "dependency", "justification",
        ],
    },
]

# Procurement domain terms for density scoring
DOMAIN_TERMS = [
    "procurement", "supplier", "vendor", "contract", "purchase",
    "bid", "tender", "sourcing", "compliance", "evaluation",
    "approval", "audit", "policy", "performance", "requisition",
    "invoice", "rfp", "rfq", "stakeholder", "negotiation",
    "budget", "threshold", "lifecycle", "award", "selection",
    "due diligence", "cost", "delivery", "specification", "scope",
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


def run_evaluation(model, tokenizer, questions: list[dict], label: str) -> list[str]:
    """Generate answers for all questions using the given model."""
    answers = []
    for i, q in enumerate(questions, 1):
        prompt = build_prompt(tokenizer, q["question"])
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


def score_response(response: str, question_data: dict) -> dict:
    """Score a response with multiple quantified metrics.

    Returns dict with:
      - factual_accuracy: % of required facts found (0-100)
      - domain_density: domain terms per 100 words
      - precision: how well the answer targets the question (0-100)
      - coherence: unique sentence ratio (0-100)
      - quality: overall weighted score (1-5)
    """
    response_lower = response.lower()
    words = response.split()
    word_count = len(words)

    # 1. Factual Accuracy — % of required facts present
    required = question_data["required_facts"]
    facts_found = sum(1 for fact in required if fact.lower() in response_lower)
    factual_accuracy = round((facts_found / len(required)) * 100, 1)

    # 2. Domain Term Density — procurement terms per 100 words
    term_hits = sum(1 for t in DOMAIN_TERMS if t.lower() in response_lower)
    domain_density = round((term_hits / max(word_count, 1)) * 100, 1)

    # 3. Response Precision — does the answer address the specific question?
    # Extract key terms from the question itself
    question_words = question_data["question"].lower().split()
    # Filter out common words
    stop_words = {
        "what", "is", "the", "a", "an", "how", "do", "you", "are", "in",
        "of", "and", "to", "explain", "describe", "does", "can", "why",
    }
    question_key_terms = [w.strip("?.,") for w in question_words if w.strip("?.,") not in stop_words and len(w) > 2]
    if question_key_terms:
        q_hits = sum(1 for t in question_key_terms if t in response_lower)
        precision = round((q_hits / len(question_key_terms)) * 100, 1)
    else:
        precision = 0.0

    # 4. Coherence — unique sentence ratio (catches repetition/hallucination)
    sentences = [s.strip() for s in response.split(".") if s.strip()]
    if sentences:
        unique = set(s.lower() for s in sentences)
        coherence = round((len(unique) / len(sentences)) * 100, 1)
    else:
        coherence = 0.0

    # 5. Overall Quality (1-5) — weighted combination
    # factual_accuracy: 40%, domain_density: 20%, precision: 25%, coherence: 15%
    normalized_density = min(domain_density / 15, 1.0)  # 15 terms/100 words = perfect
    combined = (
        (factual_accuracy / 100) * 0.40
        + normalized_density * 0.20
        + (precision / 100) * 0.25
        + (coherence / 100) * 0.15
    )
    quality = max(1, min(5, round(combined * 5)))

    return {
        "factual_accuracy": factual_accuracy,
        "facts_found": facts_found,
        "facts_total": len(required),
        "domain_density": domain_density,
        "domain_terms_found": term_hits,
        "precision": precision,
        "coherence": coherence,
        "quality": quality,
        "word_count": word_count,
    }


def print_summary_table(base_scores: list[dict], ft_scores: list[dict]):
    """Print a clean before/after comparison table."""
    # Calculate averages
    def avg(scores, key):
        return round(sum(s[key] for s in scores) / len(scores), 1)

    metrics = [
        ("Factual Accuracy (%)", "factual_accuracy"),
        ("Domain Term Density", "domain_density"),
        ("Response Precision (%)", "precision"),
        ("Coherence (%)", "coherence"),
        ("Overall Quality (1-5)", "quality"),
        ("Avg Word Count", "word_count"),
    ]

    print(f"\n{'=' * 70}")
    print("BEFORE / AFTER COMPARISON")
    print(f"{'=' * 70}")
    print(f"  {'Metric':<25} {'Base Model':>12} {'Fine-Tuned':>12} {'Change':>10}")
    print(f"  {'─' * 25} {'─' * 12} {'─' * 12} {'─' * 10}")

    for label, key in metrics:
        base_val = avg(base_scores, key)
        ft_val = avg(ft_scores, key)
        diff = round(ft_val - base_val, 1)
        sign = "+" if diff > 0 else ""
        print(f"  {label:<25} {base_val:>12} {ft_val:>12} {sign + str(diff):>10}")

    print(f"{'=' * 70}")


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

    # Score all responses
    base_scores = []
    ft_scores = []

    print("\n" + "=" * 70)
    print("DETAILED RESULTS: Base vs Fine-Tuned")
    print("=" * 70)

    for i, q_data in enumerate(TEST_QUESTIONS):
        base_score = score_response(base_answers[i], q_data)
        ft_score = score_response(ft_answers[i], q_data)
        base_scores.append(base_score)
        ft_scores.append(ft_score)

        print(f"\n{'─' * 70}")
        print(f"Q{i+1}: {q_data['question']}")
        print(f"{'─' * 70}")

        print(f"\n  [BASE MODEL]")
        print(f"    Factual Accuracy: {base_score['factual_accuracy']}% ({base_score['facts_found']}/{base_score['facts_total']} facts)")
        print(f"    Domain Density:   {base_score['domain_density']} terms/100 words ({base_score['domain_terms_found']} terms)")
        print(f"    Precision:        {base_score['precision']}%")
        print(f"    Coherence:        {base_score['coherence']}%")
        print(f"    Quality:          {base_score['quality']}/5")
        preview = base_answers[i][:200].replace("\n", " ")
        print(f"    \"{preview}...\"")

        print(f"\n  [FINE-TUNED]")
        print(f"    Factual Accuracy: {ft_score['factual_accuracy']}% ({ft_score['facts_found']}/{ft_score['facts_total']} facts)")
        print(f"    Domain Density:   {ft_score['domain_density']} terms/100 words ({ft_score['domain_terms_found']} terms)")
        print(f"    Precision:        {ft_score['precision']}%")
        print(f"    Coherence:        {ft_score['coherence']}%")
        print(f"    Quality:          {ft_score['quality']}/5")
        preview = ft_answers[i][:200].replace("\n", " ")
        print(f"    \"{preview}...\"")

    # Print summary table
    print_summary_table(base_scores, ft_scores)

    # Save detailed results
    results = {
        "model": model_name,
        "adapter_path": str(adapter_path),
        "questions": [q["question"] for q in TEST_QUESTIONS],
        "base_answers": base_answers,
        "fine_tuned_answers": ft_answers,
        "base_scores": base_scores,
        "fine_tuned_scores": ft_scores,
        "summary": {
            "base_avg_factual_accuracy": round(sum(s["factual_accuracy"] for s in base_scores) / len(base_scores), 1),
            "ft_avg_factual_accuracy": round(sum(s["factual_accuracy"] for s in ft_scores) / len(ft_scores), 1),
            "base_avg_quality": round(sum(s["quality"] for s in base_scores) / len(base_scores), 1),
            "ft_avg_quality": round(sum(s["quality"] for s in ft_scores) / len(ft_scores), 1),
        },
    }
    results_path = project_root / "data" / "evaluation_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDetailed results saved to: {results_path}")


if __name__ == "__main__":
    main()
