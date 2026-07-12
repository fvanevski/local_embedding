from fastapi.testclient import TestClient
from unittest.mock import MagicMock, AsyncMock, patch
from local_embedding import app
import httpx

client = TestClient(app)

if __name__ == "__main__":
    # Manually running potential test logic since we might not have pytest installed extensively or want a quick check
    print("Running manual verification...")
    
    # 1. Test Chat Completions
    print("Testing /v1/chat/completions...")
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {"content-type": "application/json"}
    async def async_iter_bytes():
        yield b'{"mock": "response"}'
    mock_response.aiter_bytes = async_iter_bytes
    mock_response.aclose = AsyncMock()

    with patch("httpx.AsyncClient.send", new_callable=AsyncMock) as mock_send:
        mock_send.return_value = mock_response
        
        res = client.post("/v1/chat/completions", json={"test": "data"})
        print(f"Status: {res.status_code}")
        print(f"Content: {res.content}")
        if res.status_code == 200 and b"mock" in res.content:
            print("Chat completions test PASSED")
        else:
            print("Chat completions test FAILED")

    # 2. Test Models
    print("\nTesting /v1/models...")
    mock_response_get = MagicMock()
    mock_response_get.status_code = 200
    mock_response_get.json.return_value = {"data": [{"id": "remote-model", "object": "model", "owned_by": "remote"}]}
    
    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_response_get
        res = client.get("/v1/models")
        print(f"Status: {res.status_code}")
        print(f"Content: {res.json()}")
        data = res.json().get("data", [])
        if res.status_code == 200 and any(m.get("id") == "remote-model" for m in data):
            print("List models test PASSED")
        else:
            print("List models test FAILED")

    # 3. Test Embeddings (float)
    print("\nTesting /v1/embeddings (float)...")
    res = client.post("/v1/embeddings", json={"input": "Hello world", "encoding_format": "float"})
    print(f"Status: {res.status_code}")
    if res.status_code == 200:
        data = res.json()
        embedding = data["data"][0]["embedding"]
        print(f"Dimensions: {len(embedding)}")
        print(f"First 3 values: {embedding[:3]}")
        print("Embeddings (float) test PASSED")
    else:
        print(f"Content: {res.content}")
        print("Embeddings (float) test FAILED")

    # 4. Test Embeddings (base64)
    print("\nTesting /v1/embeddings (base64)...")
    res = client.post("/v1/embeddings", json={"input": "Hello world", "encoding_format": "base64"})
    print(f"Status: {res.status_code}")
    if res.status_code == 200:
        data = res.json()
        embedding_b64 = data["data"][0]["embedding"]
        print(f"Base64 prefix: {embedding_b64[:30]}...")
        import base64
        import numpy as np
        decoded_bytes = base64.b64decode(embedding_b64)
        decoded_floats = np.frombuffer(decoded_bytes, dtype=np.float32)
        print(f"Decoded Dimensions: {len(decoded_floats)}")
        print(f"Decoded First 3 values: {decoded_floats[:3]}")
        if len(decoded_floats) > 0:
            print("Embeddings (base64) test PASSED")
        else:
            print("Embeddings (base64) test FAILED")
    else:
        print(f"Content: {res.content}")
        print("Embeddings (base64) test FAILED")
