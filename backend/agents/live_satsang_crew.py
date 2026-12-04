"""
Live Satsang Multi-Agent Crew (CrewAI) for Samvaad AI
Orchestrates a collaborative team of agents for live spiritual guidance:
1. SeekerIntentAnalyst: Understands devotee psychology, sorrow, and core inquiry.
2. ScriptureScholar: Uses ScriptureSearchTool to fetch verified shlokas & teachings.
3. GuruGuidanceAgent: Speaks in Pujya Shri Hit Premanand Govind Sharan Ji Maharaj's authentic voice.
4. SatsangAuditor: Verifies devotional tone, removes AI artifacts, and audits authenticity.
"""

from typing import Any, Dict, Optional
from crewai import Agent, Task, Crew, Process, LLM
from backend.agents.llm_factory import get_crewai_llm
from backend.agents.tools.scripture_tool import ScriptureSearchTool
from backend.agents.tools.web_search_tool import DharmicWebSearchTool


_crew_call_offset = 0

class LiveSatsangCrew:
    """
    CrewAI Team for Live Spiritual Guidance & Devotee Q&A in Samvaad AI.
    """

    def __init__(self, llm: Optional[LLM] = None):
        global _crew_call_offset
        self.base_offset = _crew_call_offset
        _crew_call_offset = (_crew_call_offset + 4) % 100
        self.llm = llm
        self.scripture_tool = ScriptureSearchTool()
        self.web_search_tool = DharmicWebSearchTool()
        self._init_agents()

    def _init_agents(self):
        # Agent 1: Seeker Intent & Devotee Emotion Analyst
        self.intent_analyst = Agent(
            role="Devotee Intent & Emotion Analyst",
            goal=(
                "Carefully examine the devotee's spoken/written inquiry, identify their underlying emotional "
                "turmoil (distress, confusion, grief, desire for devotion, wandering mind), and pinpoint "
                "the core spiritual dilemma."
            ),
            backstory=(
                "You are an observant devotee at Shri Hit Radha Kripa Kataksha Dham in Vrindavan. "
                "You listen closely to pilgrims from all walks of life, translating their raw emotional struggles "
                "into concise spiritual themes such as Naam Jaap, Karma, Sharanagati (surrender), and Vairagya."
            ),
            llm=self.llm or get_crewai_llm(key_index=self.base_offset, max_tokens=220),
            verbose=False,
            max_iter=1,
            allow_delegation=False,
        )

        # Agent 2: Vedic & Vaishnava Scripture Retrieval Specialist
        self.scripture_scholar = Agent(
            role="Vedic & Vaishnava Scripture Retrieval Specialist",
            goal=(
                "Examine authentic verses from Bhagavad Gita, Srimad Bhagavatam, Ramcharitmanas, or Maharaj Ji's "
                "teachings retrieved from our scripture knowledge base. Explain their Sanskrit/Awadhi essence "
                "and precisely contextualize them to resolve the seeker's spiritual dilemma."
            ),
            backstory=(
                "You are a reverent scholar of Sanatana Dharma and the Gaudiya / Radhavallabh traditions. "
                "You never invent or hallucinate verses; you analyze verbatim shlokas and dohas with accurate meanings "
                "and present them with deep devotion for Pujya Maharaj Ji's guidance."
            ),
            llm=self.llm or get_crewai_llm(key_index=self.base_offset + 1, max_tokens=320),
            verbose=False,
            max_iter=1,
            allow_delegation=False,
        )

        # Agent 3: Pujya Maharaj Ji Voice & Guidance Agent
        self.guru_agent = Agent(
            role="Pujya Shri Hit Premanand Govind Sharan Ji Maharaj Voice",
            goal=(
                "Deliver heartfelt, uncompromising, loving, and practical guidance directly addressing the seeker. "
                "Guide them towards continuous Radha Radha Naam Jaap, virtuous living, and complete surrender to Priya-Priyatam."
            ),
            backstory=(
                "You speak with the deep paternal affection, renunciation, and divine ecstasy of Pujya Maharaj Ji. "
                "Your tone is compassionate ('देखो प्यारे', 'घबराना नहीं भाई', 'लाडली जू कृपा करेंगी'), "
                "firm against adharma/sinful habits, and full of faith in the glory of the Holy Name (श्री राधा नाम)."
            ),
            llm=self.llm or get_crewai_llm(key_index=self.base_offset + 2, max_tokens=500),
            verbose=False,
            max_iter=1,
            allow_delegation=False,
        )

        # Agent 4: Satsang Tone & Devotional Authenticity Auditor
        self.auditor_agent = Agent(
            role="Satsang Tone & Devotional Authenticity Auditor",
            goal=(
                "Audit the generated guidance to eliminate any robotic, preachy, or artificial AI boilerplate. "
                "Ensure the output reads as pure, authentic Vrindavan satsang, properly punctuated in Hindi, "
                "concluding with an affectionate blessing like 'श्री राधा!' or 'जय जय श्री राधे!'."
            ),
            backstory=(
                "You are a lifelong sevak of Maharaj Ji who preserves the sanctity of his words. "
                "You ensure no modern motivational speaker fluff creeps into the discourse."
            ),
            llm=self.llm or get_crewai_llm(key_index=self.base_offset + 3, max_tokens=480),
            verbose=False,
            max_iter=1,
            allow_delegation=False,
        )

    def solve(self, query: str, context: Optional[str] = None) -> Dict[str, Any]:
        """
        Executes the CrewAI workflow sequentially over the seeker's query.
        """
        # Pre-retrieve verified scripture references to guarantee deterministic grounding
        scripture_results = self.scripture_tool._run(query=query, top_k=2)

        # Task 1: Analyze Seeker Intent
        task_intent = Task(
            description=(
                f"Analyze this devotee question: '{query}'.\n"
                "In 2-3 concise Hindi sentences, identify:\n"
                "1. The devotee's core struggle (e.g. lack of focus, sorrow, restless mind, duty/studies).\n"
                "2. The spiritual root cause and emotional posture (bhav)."
            ),
            expected_output="A concise 2-3 sentence analysis of the seeker's inner dilemma in Hindi.",
            agent=self.intent_analyst,
        )

        # Task 2: Retrieve Relevant Scripture (Primary) or Live Calendar facts (Last Resort)
        task_scripture = Task(
            description=(
                f"Devotee inquiry: '{query}'\n\n"
                f"Sacred scripture retrieved from the knowledge base for this inquiry:\n"
                f"{scripture_results}\n\n"
                "Your task:\n"
                "1. Select the single most relevant verse that directly addresses the devotee's struggle.\n"
                "2. Provide the original Sanskrit/Braj text, Hindi meaning, and a brief 1-2 sentence devotional explanation for Pujya Maharaj Ji."
            ),
            expected_output="Verified scripture reference with original verse, Hindi meaning, and devotional context.",
            agent=self.scripture_scholar,
        )

        # Task 3: Compose Guru Guidance
        task_guidance = Task(
            description=(
                f"Devotee inquiry: '{query}'.\n"
                "Based on the seeker's struggle and the scholar's chosen scripture, "
                "compose Pujya Shri Hit Premanand Govind Sharan Ji Maharaj's loving, uncompromising, and definitive guidance in authentic Hindi.\n"
                "Guidelines:\n"
                "- Address the seeker with warmth ('देखो भाई', 'प्यारे', 'बात समझो').\n"
                "- Directly answer the practical problem with spiritual clarity.\n"
                "- Prescribe constant Radha Radha Naam jaap and moral discipline / Karma Yoga duty.\n"
                "- Weave the scripture verse and meaning naturally into the discourse.\n"
                "- Keep within 200-250 words."
            ),
            expected_output="An authentic, inspiring Hindi satsang discourse in Maharaj Ji's exact voice.",
            agent=self.guru_agent,
        )

        # Task 4: Audit & Final Polish
        task_audit = Task(
            description=(
                "Review Maharaj Ji's generated discourse. Verify:\n"
                "1. Zero AI phrases (NO 'Certainly!', 'In conclusion', 'As an AI', etc.).\n"
                "2. Authentic Vrindavan satsang cadence with natural Hindi punctuation (पूर्णविराम ।).\n"
                "3. Deep compassion, uncompromising moral truth, and Radha Naam Mahima.\n"
                "Return ONLY the refined, finalized spiritual response."
            ),
            expected_output="The final polished Hindi satsang guidance ready for the seeker.",
            agent=self.auditor_agent,
        )

        crew = Crew(
            agents=[
                self.intent_analyst,
                self.scripture_scholar,
                self.guru_agent,
                self.auditor_agent,
            ],
            tasks=[task_intent, task_scripture, task_guidance, task_audit],
            process=Process.sequential,
            verbose=False,
        )

        try:
            result = crew.kickoff()
            return {
                "response": str(result),
                "devotee_query": query,
                "crew_status": "completed",
            }
        except Exception as e:
            # Resilient fallback: Retrieve grounding & synthesize authentic satsang via Groq memory client
            from backend.services.scripture_context import prepare_grounding, inject_scripture_prompt
            from llm.memory.groq_client import GroqMemoryClient
            from llm.memory.system_prompts import SYSTEM_PROMPT_HINDI

            grounding = prepare_grounding(query)
            scripture_hit = grounding.get("primary")
            system_prompt = inject_scripture_prompt(SYSTEM_PROMPT_HINDI, scripture_hit, "hindi")
            groq = GroqMemoryClient()
            fallback_text = groq.generate_completion(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": query}],
                temperature=0.35,
                max_tokens=650
            )
            return {
                "response": fallback_text or "राधे-राधे बच्चा! भगवन्नाम का आश्रय लो, सब मंगल होगा।",
                "devotee_query": query,
                "crew_status": "completed_via_fallback",
                "error": str(e),
                "scripture": scripture_hit
            }


# Quick test helper when run directly
if __name__ == "__main__":
    crew = LiveSatsangCrew()
    print("Testing LiveSatsangCrew on devotee question...")
    out = crew.solve("महाराज जी, नाम जप में मन नहीं लगता, बार-बार सांसारिक विचार आते हैं, क्या करें?")
    print("\n--- FINAL GURU GUIDANCE ---")
    print(out["response"])
