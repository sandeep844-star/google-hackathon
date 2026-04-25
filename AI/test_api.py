import requests
import json

url = "http://127.0.0.1:8080/verify"
payload = {"text": "Narendra Modi the prime minister of India is dead"}
headers = {"Content-Type": "application/json"}

try:
    response = requests.post(url, json=payload, headers=headers)
    print("Status Code:", response.status_code)
    print("Response Body:")
    print(json.dumps(response.json(), indent=2))
except Exception as e:
    print("Error:", e)
