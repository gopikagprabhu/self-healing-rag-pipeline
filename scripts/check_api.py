
import requests
import json

BASE_URL = "http://127.0.0.1:8000"

def check_endpoint(name, method, endpoint, params=None):
    print(f"\n{'=' * 55}")
    print(f"Checking: {name}")
    print(f"{'=' * 55}")

    try:
        response = requests.request(
            method,
            f"{BASE_URL}{endpoint}",
            params=params,
            timeout=30
        )

        print(f"HTTP Status: {response.status_code}")

        try:
            data = response.json()
            print(json.dumps(data, indent=4))
        except ValueError:
            print(response.text)

        if response.ok:
            print(f"\n[PASS] {name}")
        else:
            print(f"\n[FAIL] {name}")

        return response.ok

    except requests.exceptions.RequestException as error:
        print(f"\n[ERROR] {error}")
        return False


def main():
    print("\nSELF-HEALING RAG - API AUTOMATED CHECK")
    print("=" * 55)

    results = {}

    results["Health"] = check_endpoint(
        "API Health",
        "GET",
        "/health"
    )

    results["Indexes"] = check_endpoint(
        "Index Information",
        "GET",
        "/monitor/indexes"
    )

    results["Monitoring Summary"] = check_endpoint(
        "Monitoring Summary",
        "GET",
        "/monitor/summary",
        params={"window": 50}
    )

    results["Recent Questions"] = check_endpoint(
        "Recent Questions",
        "GET",
        "/monitor/questions",
        params={"limit": 10}
    )

    results["Recovery Actions"] = check_endpoint(
        "Recovery Actions",
        "GET",
        "/monitor/actions"
    )

    print("\n" + "=" * 55)
    print("FINAL API TEST REPORT")
    print("=" * 55)

    for name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"{name:<25} {status}")

    passed_count = sum(results.values())
    print(f"\nSuccessful checks: {passed_count}/{len(results)}")


if __name__ == "__main__":
    main()
