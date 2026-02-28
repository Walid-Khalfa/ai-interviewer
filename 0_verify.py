import os
from langchain_google_genai import ChatGoogleGenerativeAI

# Verify API key is set
if not os.environ.get("GOOGLE_API_KEY"):
    print("Error: GOOGLE_API_KEY environment variable is not set!")
    print("Please set it with: set GOOGLE_API_KEY=your_api_key")
    exit(1)

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)

response = model.invoke("Say 'Ready to go live!' in a fun way")
print(response.content)
