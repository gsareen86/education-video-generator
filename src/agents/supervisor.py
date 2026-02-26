"""Supervisor Agent - Orchestrates the multi-agent workflow."""
from typing import Literal
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import settings


class SupervisorDecision(BaseModel):
    """Decision made by the supervisor about which agent to call next."""
    next_agent: Literal["question_parser", "story_planner", "visual_script_writer", "video_generator", "FINISH"] = Field(
        description="Which agent to invoke next, or FINISH if done"
    )
    reasoning: str = Field(description="Brief explanation of why this agent is being called")


SUPERVISOR_PROMPT = """You are a supervisor agent orchestrating a multi-agent system to create educational math videos for children.

**AGENTS AVAILABLE:**
1. **question_parser** - Extracts structured information from math problems (text or images)
2. **story_planner** - Creates a scene-by-scene story plan with visual anchors
3. **visual_script_writer** - Generates optimized Veo 3 prompts for each scene
4. **video_generator** - Generates videos using Veo 3 API

**WORKFLOW ORDER:**
1. First, the question must be parsed (question_parser)
2. Then, the story must be planned (story_planner)  
3. Next, Veo prompts must be created (visual_script_writer)
4. Finally, videos are generated (video_generator)
5. When all videos are generated, respond with FINISH

**CURRENT STATE:**
{current_state}

Based on the current state, which agent should be called next?
If all steps are complete, respond with FINISH."""


class SupervisorAgent:
    """Agent that orchestrates the video generation workflow."""
    
    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=0
        )
    
    async def decide_next(self, state: dict) -> SupervisorDecision:
        """Decide which agent to call next based on current state."""
        
        # Build state description
        state_parts = []
        
        if state.get("parsed_question"):
            state_parts.append("✅ Question parsed")
        else:
            state_parts.append("❌ Question NOT parsed yet")
            
        if state.get("story_plan"):
            state_parts.append("✅ Story planned")
        else:
            state_parts.append("❌ Story NOT planned yet")
            
        if state.get("video_script"):
            state_parts.append("✅ Veo prompts created")
        else:
            state_parts.append("❌ Veo prompts NOT created yet")
            
        if state.get("generated_videos"):
            num_videos = len(state.get("generated_videos", []))
            total_scenes = state.get("video_script", {}).get("total_scenes", 0) if state.get("video_script") else 0
            if num_videos >= total_scenes and total_scenes > 0:
                state_parts.append(f"✅ All {num_videos} videos generated")
            else:
                state_parts.append(f"⏳ {num_videos}/{total_scenes} videos generated")
        else:
            state_parts.append("❌ Videos NOT generated yet")
        
        if state.get("final_video"):
            state_parts.append("✅ Final video stitched")
        else:
            state_parts.append("❌ Final video NOT stitched yet")
        
        state_description = "\n".join(state_parts)
        
        prompt = SUPERVISOR_PROMPT.format(current_state=state_description)
        
        response = await self.llm.with_structured_output(SupervisorDecision).ainvoke(prompt)
        return response
    
    def get_next_step(self, state: dict) -> str:
        """Synchronous version - determines next step based on state without LLM call."""
        
        if not state.get("parsed_question"):
            return "question_parser"
        
        if not state.get("story_plan"):
            return "story_planner"
        
        if not state.get("video_script"):
            return "visual_script_writer"
        
        video_script = state.get("video_script")
        generated_videos = state.get("generated_videos", [])
        
        if video_script and len(generated_videos) < video_script.get("total_scenes", 0):
            return "video_generator"
        
        if generated_videos and not state.get("final_video"):
            return "video_stitcher"
        
        return "FINISH"
