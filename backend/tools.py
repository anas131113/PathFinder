import os
from langchain.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults


# Tavily pulls the key directly from os.getenv("TAVILY_API_KEY")
tavily_search = TavilySearchResults(max_results=5)


def get_all_tools(vsm):
    """
    Returns a list of LangChain tools that the agent can invoke.
    vsm: VectorStoreManager instance passed by the agent.
    """

    @tool
    def analyse_cv(session_id: str) -> str:
        """
        Analyses the uploaded CV for the given session.
        Returns the full CV text so the LLM can identify strengths,
        weaknesses, skill gaps, experience level, and profile summary.
        Use this tool when the user asks to analyse, review, or evaluate their CV.
        """
        docs = vsm.get_cv_text(session_id)
        if not docs:
            return "No CV found for this session. Please ask the user to upload their PDF CV first."
        cv_text = "\n\n".join([d.page_content for d in docs])
        return (
            f"CV content for session {session_id}:\n\n{cv_text}\n\n"
            "Please analyse this CV thoroughly: identify key strengths, weaknesses, "
            "detected technical and soft skills, experience level, and overall profile summary."
        )

    @tool
    def suggest_improvements(session_id: str) -> str:
        """
        Provides concrete, actionable CV improvement suggestions for the given session.
        Covers ATS optimisation, formatting, keyword density, clarity, and missing sections.
        Use this tool when the user asks how to improve, rewrite, or optimise their CV.
        """
        docs = vsm.get_cv_text(session_id)
        if not docs:
            return "No CV found for this session. Please ask the user to upload their PDF CV first."
        cv_text = "\n\n".join([d.page_content for d in docs])
        return (
            f"CV content for session {session_id}:\n\n{cv_text}\n\n"
            "Based on this CV, provide specific improvement suggestions: "
            "better bullet point phrasing, ATS-friendly keywords, missing sections "
            "(e.g., summary, certifications, projects), formatting advice, "
            "and a prioritised list of quick wins."
        )

    @tool
    def search_jobs(query: str) -> str:
        """
        Searches for real, current job offers matching the given query.
        Focuses on positions available in Tunisia and remote roles.
        Use this tool when the user asks to find jobs, job offers, or career opportunities.
        Input: a job title or skill query (e.g., 'junior Python developer', 'data analyst remote').
        """
        if not query or not query.strip():
            return "Please provide a job title or skill to search for."
        search_query = f"job offers {query.strip()} Tunisia OR remote 2025 2026 site:linkedin.com OR site:indeed.com OR site:bayt.com"
        try:
            results = tavily_search.invoke(search_query)
            if not results:
                return f"No job results found for '{query}'. Try a broader search term."
            return str(results)
        except Exception as e:
            return f"Job search error: {str(e)}. Please check that TAVILY_API_KEY is set correctly."

    @tool
    def search_certifications(query: str) -> str:
        """
        Searches for relevant professional certifications and training programmes
        that would improve the user's career profile for the given skill or field.
        Use this when the user asks about certifications, courses, or how to upskill.
        Input: a skill or field (e.g., 'cloud computing', 'cybersecurity', 'data science').
        """
        if not query or not query.strip():
            return "Please provide a skill or field to search certifications for."
        search_query = f"best professional certifications for {query.strip()} 2025 career boost"
        try:
            results = tavily_search.invoke(search_query)
            if not results:
                return f"No certification results found for '{query}'."
            return str(results)
        except Exception as e:
            return f"Certification search error: {str(e)}. Please check that TAVILY_API_KEY is set correctly."

    @tool
    def get_cv_context(session_id: str) -> str:
        """
        Retrieves the raw CV text for the given session.
        Use this when you need to reference the user's CV content to answer
        a specific question (e.g., 'What is my current job title?', 'Do I have Python experience?').
        """
        docs = vsm.get_cv_text(session_id)
        if not docs:
            return "No CV found for this session."
        return "\n\n".join([d.page_content for d in docs])

    @tool
    def search_cv_context(query: str, session_id: str) -> str:
        """
        Performs a semantic search over the uploaded CV to find the most relevant
        sections matching the given query.
        Use this for targeted questions about specific parts of the CV
        (e.g., 'What projects has the user worked on?', 'What is their education background?').
        Input: a natural language question or keyword about the CV content.
        """
        if not query or not query.strip():
            return "Please provide a query to search the CV."
        results = vsm.similarity_search(query.strip(), session_id, k=4)
        if not results:
            return "No relevant CV sections found for this query. The CV may not have been uploaded yet."
        return "\n\n---\n\n".join([d.page_content for d in results])

    return [
        analyse_cv,
        suggest_improvements,
        search_jobs,
        search_certifications,
        get_cv_context,
        search_cv_context,
    ]
