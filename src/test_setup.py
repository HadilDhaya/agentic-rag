from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
print(llm.invoke("Réponds seulement : OK").content)

res = TavilySearch(max_results=2).invoke({"query": "LangGraph"})
for r in res["results"]:
    print(r["title"], "-", r["url"])