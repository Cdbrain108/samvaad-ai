"""
Scripture Retrieval Tool for CrewAI Agents in Samvaad AI
"""

from typing import Type
from crewai.tools import BaseTool
from pydantic import BaseModel, Field
import sys
from pathlib import Path

# Add project root to sys.path so we can import backend routers and RAG engine
ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class ScriptureSearchInput(BaseModel):
    query: str = Field(description="Spiritual topic, devotee question, or scriptural keyword in Hindi or English (e.g., 'नाम जप का फल', 'मन की चंचलता', 'कर्म योग', 'श्रीमद्भगवद्गीता')")
    top_k: int = Field(default=2, description="Number of relevant verses/dialogues to retrieve (default: 2)")


class ScriptureSearchTool(BaseTool):
    name: str = "Scripture Search Tool"
    description: str = (
        "Searches the Samvaad AI Vedic & Vaishnava scripture knowledge base (161k verses across 27 scriptures "
        "including Bhagavad Gita, Srimad Bhagavatam, Chaitanya Charitamrita, Ramcharitmanas, and Premanand Maharaj teachings). "
        "Returns verified shlokas, dohas, Hindi translations, and spiritual context."
    )
    args_schema: Type[BaseModel] = ScriptureSearchInput

    def _run(self, query: str, top_k: int = 2) -> str:
        try:
            try:
                from backend.services.scripture_context import retrieve_scripture_candidates
            except ImportError:
                from backend.routers.generate import retrieve_scripture_candidates
            candidates = retrieve_scripture_candidates(query=query, top_k=top_k)
            if not candidates:
                return f"No direct scripture match found for query: '{query}'. Proceed with Maharaj Ji's experiential guidance."

            formatted_results = []
            for i, c in enumerate(candidates, 1):
                ref = c.get("reference", "Unknown Reference")
                orig = c.get("original_text", "").strip()
                meaning = c.get("hindi_meaning", "").strip()
                dialogue = c.get("dialogue", {})
                speaker = dialogue.get("speaker", "")
                addressee = dialogue.get("addressee", "")
                grade = c.get("relevance_grade", "VERIFIED")
                score = float(c.get("score", 0.0) or 0.0)
                intro = c.get("dialogue_intro", "")
                ctx = f" (Speaker: {speaker}, Listener: {addressee})" if speaker else ""

                entry = (
                    f"--- Verified Scripture Hit #{i} [{ref}] (Grade: {grade}, Score: {score:.2f}){ctx} ---\n"
                    f"{intro + chr(10) if intro else ''}"
                    f"Original Sanskrit/Braj: {orig}\n"
                    f"Hindi Meaning: {meaning}\n"
                )
                formatted_results.append(entry)

            return "\n".join(formatted_results)
        except Exception as e:
            return f"Error querying scripture database: {str(e)}. Proceeding with direct satsang wisdom."
