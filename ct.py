import os
from dotenv import load_dotenv
from openai import OpenAI
load_dotenv()
print("BASE_URL:", os.getenv("VALIDATOR_BASE_URL"))
print("MODEL   :", os.getenv("VALIDATOR_MODEL"))

client = OpenAI(
    api_key=os.getenv("VALIDATOR_API_KEY"),
    base_url=os.getenv("VALIDATOR_BASE_URL"),
)
resp = client.chat.completions.create(
    model=os.getenv("VALIDATOR_MODEL"),
    messages=[{"role": "user", "content": "Reply with exactly: OK"}],
    max_tokens=16,
    temperature=0,
)
print("status: OK")
print("reply:", resp.choices[0].message.content)
print("usage:", resp.usage)