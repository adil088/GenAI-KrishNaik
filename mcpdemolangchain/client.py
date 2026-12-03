from langchain_mcp_adapters.client import MultiServerMCPClient;
from langchain.agents import create_agent;
from langchain_google_genai.chat_models import GoogleAPIError, GoogleRateLimitError;
import os;

from dotenv import load_dotenv;
load_dotenv();

import asyncio;

async def main():
    client = MultiServerMCPClient(
        {
        "math": {
            "command": "python",
            "args": ["mathserver.py"], # Ensure correct absolute path
            "transport": "stdio"
        },
        "weather": {
            "url": "http://localhost:8000/mcp", #Ensure server is running here
            "transport": "streamable-http"
        }
        
    }
    )

    from langchain.chat_models import init_chat_model;
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("Set GOOGLE_API_KEY in the environment or mcpdemolangchain/.env.");

    tools = await client.get_tools();
    model = init_chat_model("gemini-3.8-flash", model_provider="google_genai");
    fallback_model = init_chat_model("gemini-3.5-flash-lite", model_provider="google_genai");
    model = model.with_fallbacks(
        [fallback_model],
        exceptions_to_handle=(GoogleAPIError, GoogleRateLimitError)
    );
    agent = create_agent(
        model=model,
        tools=tools
    )

    math_response = await agent.ainvoke({
        "messages": [{"role": "user", "content": "What is the sum of 5 and 10?"}]
    })

    print("Math Response:", math_response["messages"][-1].content);

asyncio.run(main());