"""
FinSight RAG — RAGAS Evaluation Script
Evaluates the full RAG pipeline on the golden 50-question dataset.
Metrics: faithfulness, answer_relevancy, context_recall, context_precision
"""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dotenv import load_dotenv
load_dotenv()

try:
    from loguru import logger
except ImportError:
    import logging as _logging
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = _logging.getLogger(__name__)
from datasets import Dataset


async def run_evaluation():
    """Run RAGAS evaluation on golden QA dataset."""
    # Load golden dataset
    golden_path = Path(__file__).parent / "golden_qa.json"
    with open(golden_path) as f:
        golden_qa = json.load(f)["questions"]

    logger.info(f"Running RAGAS evaluation on {len(golden_qa)} questions...")

    # Initialize services
    from embeddings.chroma_store import ChromaStore
    from retrieval.hybrid_retriever import HybridRetriever
    from llm.chains import FinSightChain
    from llm.query_classifier import QueryClassifier
    from llm.prompts import format_context

    store = ChromaStore()
    retriever = HybridRetriever(chroma_store=store)
    chain = FinSightChain()
    classifier = QueryClassifier()

    # Build RAGAS dataset
    questions = []
    answers = []
    contexts = []
    ground_truths = []

    for qa in golden_qa:
        question = qa["question"]
        logger.info(f"Evaluating: {question[:60]}...")

        try:
            # Classify and retrieve
            classification = classifier.classify(question)
            chunks = retriever.retrieve(
                query=question,
                tickers=qa.get("tickers"),
                years=qa.get("years"),
                filing_types=qa.get("filing_types"),
            )

            if not chunks:
                logger.warning(f"No chunks for: {question[:40]}")
                continue

            # Generate answer
            result = chain.invoke(
                query=question,
                chunks=chunks,
                query_type=classification.query_type,
            )

            questions.append(question)
            answers.append(result["answer"])
            contexts.append([c.get("text", "") for c in chunks[:5]])
            ground_truths.append([qa.get("ground_truth", "")])

        except Exception as e:
            logger.error(f"Evaluation failed for Q{qa['id']}: {e}")
            continue

    if not questions:
        logger.error("No questions evaluated successfully!")
        return

    # Create RAGAS Dataset
    ragas_data = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truths": ground_truths,
    })

    # Run RAGAS
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_recall,
        context_precision,
    )
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    import os

    llm = ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"))
    embeddings = OpenAIEmbeddings(api_key=os.getenv("OPENAI_API_KEY"))

    result = evaluate(
        ragas_data,
        metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
        llm=llm,
        embeddings=embeddings,
    )

    # Display results
    print("\n" + "=" * 60)
    print("📊 RAGAS EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Questions evaluated: {len(questions)}")
    print(f"  Faithfulness:        {result['faithfulness']:.3f} (target: >= 0.85)")
    print(f"  Answer Relevancy:    {result['answer_relevancy']:.3f} (target: >= 0.80)")
    print(f"  Context Recall:      {result['context_recall']:.3f} (target: >= 0.80)")
    print(f"  Context Precision:   {result['context_precision']:.3f} (target: >= 0.70)")
    print("=" * 60)

    # Save CSV report
    df = result.to_pandas()
    output_path = Path(__file__).parent / "ragas_results.csv"
    df.to_csv(output_path, index=False)
    logger.success(f"Results saved to: {output_path}")
    return result


if __name__ == "__main__":
    asyncio.run(run_evaluation())
