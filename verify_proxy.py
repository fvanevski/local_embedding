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
