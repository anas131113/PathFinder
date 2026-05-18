import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from langchain.agents import AgentExecutor
from langchain.agents.tool_calling_agent.base import create_tool_calling_agent
from langchain.memory import ConversationBufferWindowMemory

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage

from vectorstore import VectorStoreManager
from tools import get_all_tools

load_dotenv()

SYSTEM_PROMPT = """You are PathFinder TN, an expert AI career coach specialized in helping professionals — especially in Tunisia — advance their careers.
Your capabilities:
- Analyse CVs thoroughly (strengths, weaknesses, gaps, skills)
- Suggest concrete improvements and CV rewrites
- Search for real job offers matching the candidate's profile (Tunisia + remote)
- Recommend certifications and formations to boost career prospects
- Answer any career-related questions in a conversational, professional manner

Rules:
- Never use emojis in your responses
- Always be professional, structured, and constructive
- Respond in the same language the user writes in (French or English)
- If no CV has been uploaded, you can still answer general career questions
- When presenting results, use clear headings and bullet points
- Always end with a follow-up question or suggestion
Session context: {session_id}
"""


class CVCoachAgent:
    def __init__(self):
        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            raise ValueError("GROQ_API_KEY is not set in the environment variables.")

        # Model changed to llama-3.1-8b-instant
        self.llm = ChatGroq(
            model_name="llama-3.1-8b-instant",
            temperature=0.3,
            groq_api_key=groq_api_key,
            max_tokens=2048,
        )
        self.vsm = VectorStoreManager()
        self.tools = get_all_tools(self.vsm)
        self.sessions = {}

    def _get_or_create_session(self, session_id: str) -> AgentExecutor:
        if session_id not in self.sessions:
            memory = ConversationBufferWindowMemory(
                memory_key="chat_history",
                return_messages=True,
                k=10
            )
            prompt = ChatPromptTemplate.from_messages([
                SystemMessage(content=SYSTEM_PROMPT.replace("{session_id}", session_id)),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ])
            agent = create_tool_calling_agent(
                llm=self.llm,
                tools=self.tools,
                prompt=prompt
            )
            self.sessions[session_id] = AgentExecutor(
                agent=agent,
                tools=self.tools,
                memory=memory,
                verbose=True,
                max_iterations=5,
                handle_parsing_errors=True
            )
        return self.sessions[session_id]

    def load_cv(self, pdf_path: str, session_id: str) -> dict:
        """Load a PDF CV, embed it, and trigger an introductory agent response."""
        try:
            chunks = self.vsm.load_pdf(pdf_path, session_id)
            if not chunks:
                raise ValueError("The uploaded PDF appears to be empty or unreadable.")

            # Extract a short excerpt for the intro message (first 500 chars)
            cv_text = " ".join([c.page_content for c in chunks[:3]])[:500].strip()

            executor = self._get_or_create_session(session_id)
            intro_message = (
                f"A CV has been uploaded for session {session_id}. "
                f"Brief excerpt: {cv_text}. "
                "Please warmly welcome the user, provide a brief initial impression of their profile, "
                "and list 2-3 quick services you can offer them."
            )
            response = executor.invoke({"input": intro_message})
            return {
                "message": "CV uploaded and processed successfully.",
                "cv_summary": response.get("output", "CV processed. How can I help you today?")
            }
        except ValueError as e:
            raise Exception(f"CV validation error: {str(e)}")
        except Exception as e:
            raise Exception(f"Failed to process CV: {str(e)}")

    def chat(self, message: str, session_id: str) -> str:
        """Send a message to the agent, injecting CV context if available."""
        if not message or not message.strip():
            return "Please enter a message."

        try:
            executor = self._get_or_create_session(session_id)
            enriched_message = message.strip()
            if self.vsm.has_cv(session_id):
                enriched_message = (
                    f"{message.strip()}\n\n"
                    f"[System: A CV is available in the vector store for session {session_id}. "
                    "Use the analyse_cv or get_cv_context tool if the question is about the user's profile.]"
                )
            response = executor.invoke({"input": enriched_message})
            return response.get("output", "I could not generate a response. Please try again.")
        except Exception as e:
            error_msg = str(e)
            # Provide a user-friendly error for common API issues
            if "rate_limit" in error_msg.lower():
                raise Exception("Rate limit reached. Please wait a moment and try again.")
            if "authentication" in error_msg.lower() or "api_key" in error_msg.lower():
                raise Exception("API authentication failed. Please check your GROQ_API_KEY.")
            raise Exception(f"Agent error: {error_msg}")

    def reset_session(self, session_id: str):
        """Clear agent memory and vector store for a given session."""
        self.sessions.pop(session_id, None)
        self.vsm.clear_session(session_id)
