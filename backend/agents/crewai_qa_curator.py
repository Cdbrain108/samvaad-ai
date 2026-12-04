"""
CrewAI Multi-Agent Architecture for Samvaad QA Dataset Curation
Exported in backend.agents for standard importing and execution.
"""

from typing import Any, Dict, Optional
from crewai import Agent, Task, Crew, Process, LLM
from backend.agents.llm_factory import get_crewai_llm


class CrewAIDatasetCurationSystem:
    """
    CrewAI Orchestrator for High-Fidelity Dataset Generation from Raw YouTube ASR.
    """

    def __init__(self, llm: Optional[LLM] = None):
        self.llm = llm or get_crewai_llm()
        self._init_agents()

    def _init_agents(self):
        # 1. Transcript Segmenter Agent
        self.segmenter = Agent(
            role="ASR Spiritual Discourse Segmenter",
            goal=(
                "Parse continuous, unpunctuated raw ASR transcripts from YouTube satsangs to accurately identify "
                "the boundary between the seeker's problem turn and Pujya Maharaj Ji's comprehensive answer."
            ),
            backstory=(
                "You are an expert transcriber of Vrindavan Satsang sessions. You know precisely when a devotee "
                "finishes expressing their dilemma and when Pujya Maharaj Ji begins his loving response."
            ),
            llm=self.llm,
            verbose=False,
            allow_delegation=False,
        )

        # 2. Devotee Question Refiner
        self.question_refiner = Agent(
            role="Devotee Question Synthesizer & Grammatical Editor",
            goal=(
                "Transform the spoken devotee turn into a clean, respectful, standalone question in authentic Hindi. "
                "Strip repetitive greetings, resolve ASR homophone misspellings, and retain the authentic devotional emotion."
            ),
            backstory=(
                "You are an editor dedicated to preserving the seeker's true inquiry so future seekers can learn from it."
            ),
            llm=self.llm,
            verbose=False,
            allow_delegation=False,
        )

        # 3. Discourse Extractor Agent
        self.discourse_extractor = Agent(
            role="Maharaj Ji Discourse Formatter & Verbatim Preserver",
            goal=(
                "Extract the full, uncompromised discourse of Maharaj Ji. Apply proper Hindi punctuation (पूर्णविराम ।), "
                "retain Sanskrit shlokas and couplets without truncating them, and eliminate only initial mic testing or social banter."
            ),
            backstory=(
                "You are the chief archivist of Shri Hit Radha Kripa Kataksha Dham. Every word spoken by Maharaj Ji "
                "is sacred prasadam. You never paraphrase, truncate, or summarize his wisdom."
            ),
            llm=self.llm,
            verbose=False,
            allow_delegation=False,
        )

        # 4. Golden Rule Critic Agent
        self.critic = Agent(
            role="Dataset Quality Gatekeeper & Golden Rule Auditor",
            goal=(
                "Score and certify the extracted Question-Answer pair against the 4 Golden Rules:\n"
                "1. Question clarity & standalone understandability\n"
                "2. Maharaj Ji answer verbatim fidelity (no LLM hallucination)\n"
                "3. Scripture & Shloka completeness\n"
                "4. Proper Hindi syntax and punctuation."
            ),
            backstory=(
                "You are the rigorous quality gatekeeper. You ensure only 100% faithful, high-purity dataset pairs "
                "are added to the Samvaad fine-tuning corpus."
            ),
            llm=self.llm,
            verbose=False,
            allow_delegation=False,
        )

    def process_raw_transcript(self, raw_transcript: str) -> Dict[str, Any]:
        """
        Executes the 4-agent curation pipeline on a raw transcript turn.
        """
        task_segment = Task(
            description=(
                f"Analyze this raw transcript:\n```\n{raw_transcript}\n```\n"
                "Separate the Devotee's spoken inquiry from Maharaj Ji's guidance. "
                "Provide:\n- DEVOTEE_RAW: <words spoken by seeker>\n- MAHARAJ_RAW: <words spoken by Maharaj Ji>"
            ),
            expected_output="Clear delineation between devotee raw words and Maharaj Ji raw words.",
            agent=self.segmenter,
        )

        task_refine_question = Task(
            description=(
                "Take the DEVOTEE_RAW turn from the previous task. "
                "Formulate a pristine, concise, standalone question in Hindi. "
                "Remove boilerplate greetings ('महाराज जी कोटि कोटि प्रणाम', 'राधे राधे') and fix spoken ASR stutters."
            ),
            expected_output="A single standalone Hindi question representing the devotee's spiritual doubt.",
            agent=self.question_refiner,
        )

        task_extract_discourse = Task(
            description=(
                "Take the MAHARAJ_RAW turn from Task 1. "
                "Clean the spoken discourse by applying Hindi full stops (।) and question marks. "
                "CRITICAL: Do NOT summarize! Retain all examples, parables, and shlokas in their entirety."
            ),
            expected_output="Full verbatim Hindi discourse punctuated accurately.",
            agent=self.discourse_extractor,
        )

        task_audit = Task(
            description=(
                "Evaluate the refined question and the extracted discourse against the 4 Golden Rules.\n"
                "Output JSON format with:\n"
                "{\n"
                '  "approved": true/false,\n'
                '  "rule_scores": {"question_clarity": 1-5, "verbatim_fidelity": 1-5, "scripture_preservation": 1-5},\n'
                '  "final_question": "<refined question>",\n'
                '  "final_answer": "<punctuated answer>",\n'
                '  "curator_notes": "<brief explanation>"\n'
                "}"
            ),
            expected_output="JSON containing evaluation, scores, and finalized dataset pair.",
            agent=self.critic,
        )

        crew = Crew(
            agents=[self.segmenter, self.question_refiner, self.discourse_extractor, self.critic],
            tasks=[task_segment, task_refine_question, task_extract_discourse, task_audit],
            process=Process.sequential,
            verbose=True,
        )

        result = crew.kickoff()
        return {
            "curation_result": str(result),
            "status": "completed",
        }
