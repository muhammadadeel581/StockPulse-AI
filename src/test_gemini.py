from dotenv import load_dotenv
from crewai import LLM

load_dotenv()
llm = LLM(model="gemini/gemini-3.6-flash")
print(llm.call("Reply with only: Gemini connected"))