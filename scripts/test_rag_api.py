
import requests
import json
import time

API_URL = "http://127.0.0.1:8000"

def test_rag(question):
    print("\n" + "=" * 60)
    print("SELF-HEALING RAG - QUESTION TEST")
    print("=" * 60)

    print(f"\nQuestion: {question}")
    print("\nSending request to RAG pipeline...")

    start = time.time()

    try:
        response = requests.post(
            f"{API_URL}/ask",
            json={"question": question},
            timeout=300
        )

        elapsed = time.time() - start

        print(f"\nHTTP Status: {response.status_code}")
        print(f"Request time: {elapsed:.2f} seconds")

        if response.ok:
            result = response.json()

            print("\nANSWER:")
            print(result.get("answer"))

            print("\nPIPELINE DETAILS:")
            print("Outcome:", result.get("outcome"))
            print("Answerable:", result.get("answerable"))
            print("Index:", result.get("index_name"))
            print("Processing time:", result.get("total_ms"), "ms")

            print("\nCITATIONS:")
            for citation in result.get("citations", []):
                print(
                    f"[{citation['number']}] "
                    f"{citation['source']} | "
                    f"Chunk: {citation['chunk_id']}"
                )

            print("\nRECOVERY ATTEMPTS:")
            print(json.dumps(result.get("attempts", []), indent=2))

            print("\n[PASS] RAG API returned an answer")

        else:
            print("\n[FAIL] RAG API returned an error")
            print(response.text)

    except requests.exceptions.RequestException as error:
        print("\n[ERROR]", error)


if __name__ == "__main__":
    test_rag("What does Retrieval-Augmented Generation combine?")
