from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_tavily import TavilySearch

load_dotenv(override=True)

tavily = TavilySearch(max_results=3)


@tool
def search_web(query: str) -> str:
    """Cherche sur le Web des informations externes ou récentes (actualités, concurrents, technologies)."""
    try:
        response = tavily.invoke({"query": query})
        results = response.get("results", [])
    except Exception as e:
        return f"Erreur de recherche Web : {e}"
    if not results:
        return "Aucun résultat Web."
    return "\n\n".join(
        f"[Source: {r['url']}]\n{r['title']}\n{r['content'][:600]}" for r in results)


if __name__ == "__main__":
    print(search_web.invoke({"query": input("Question : ")}))