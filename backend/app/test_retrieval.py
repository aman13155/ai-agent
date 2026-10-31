
from app.services.retrieval import retrieval_service

questions = [
    "How many days of paid annual leave do employees receive?",
    "What is the company policy for working remotely?",
    "How long does a customer refund take?"
]

for question in questions:
    print("\n" + "=" * 70)
    print("QUESTION:", question)

    results = retrieval_service.search(question, top_k=3)

    for result in results:
        print(
            f"\n{result['document_id']} | "
            f"{result['title']} | "
            f"Similarity: {result['similarity']}"
        )
        print(result["content"])
