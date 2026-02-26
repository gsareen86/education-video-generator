"""Story Planner Agent - Creates scene-by-scene story breakdown for the video."""
from typing import Optional
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import settings
from src.agents.question_parser import ParsedQuestion


class SceneAnchor(BaseModel):
    """Anchor image description for visual consistency."""
    main_character_description: str = Field(description="Detailed visual description of the main character")
    setting_description: str = Field(description="Detailed description of the scene setting/background")
    key_props: list[str] = Field(description="Important objects that should appear consistently")
    color_palette: str = Field(description="Suggested color palette for visual consistency")


class Scene(BaseModel):
    """A single scene in the video story."""
    scene_number: int = Field(description="Scene number (1-4)")
    title: str = Field(description="Short title for this scene")
    duration_hint: str = Field(description="Approximately how long: 'short' (4s), 'medium' (6s), 'full' (8s)")
    
    # Visual Description
    visual_description: str = Field(description="What should be shown visually in cartoon style")
    character_actions: str = Field(description="What characters are doing in this scene")
    
    # Math Content
    math_shown: Optional[str] = Field(default=None, description="Math equation/calculation to display on screen")
    math_explanation: str = Field(description="How the math is being explained in this scene")
    
    # Audio/Narration
    narration_script: str = Field(description="Fun, engaging narration text (what the narrator says)")
    character_dialogue: Optional[str] = Field(default=None, description="Any dialogue between characters")
    sound_effects: list[str] = Field(description="Sound effects to include")
    
    # Scene Transition
    ends_with_conclusion: bool = Field(description="Does this scene conclude a math step?")
    transition_hint: str = Field(description="How to transition to the next scene")


class StoryPlan(BaseModel):
    """Complete story plan for the math video."""
    story_title: str = Field(description="Catchy title for the video")
    target_age: str = Field(description="Target age group (e.g., '6-8 years')")
    cartoon_style: str = Field(description="Style of animation: 'cute_animals', 'friendly_humans', 'colorful_fantasy'")
    
    # Anchor for visual consistency
    anchor: SceneAnchor = Field(description="Visual anchor descriptions for consistent character/setting generation")
    
    # Scenes (3-4 max)
    scenes: list[Scene] = Field(description="List of 3-4 scenes that tell the complete story")
    
    # Overall narrative
    opening_hook: str = Field(description="Engaging opening line to capture attention")
    closing_message: str = Field(description="Fun concluding message that reinforces learning")


STORY_PLANNER_PROMPT = """You are a creative children's educational content creator who specializes in making math fun!

Create an engaging animated story that teaches children how to solve this math problem through a visual narrative.

**IMPORTANT CONSTRAINTS:**
- Maximum 3-4 scenes (each scene = one 8-second video clip)
- Target audience: Primary school children (ages 6-10)
- Style: Fun, colorful cartoon animation
- Narration: Enthusiastic, storytelling voice (like a friendly teacher)
- Must show ALL mathematical steps visually

**PARSED MATH PROBLEM:**
{parsed_question}

**STORY PLANNING GUIDELINES:**

1. **Scene 1 - Introduction**: 
   - Introduce characters and the starting situation
   - Show initial values/quantities
   - Make it visually interesting!

2. **Middle Scenes (1-2 scenes)**:
   - Show each mathematical operation happening
   - Display the math equation on screen (e.g., "350 - 100 = 250")
   - Characters should react to what's happening
   - Use engaging narration to explain WHY we're doing each step

3. **Final Scene - Conclusion**:
   - Show the final answer clearly
   - Celebrate the solution!
   - Reinforce the learning

**VISUAL CONSISTENCY (ANCHOR):**
- Describe the main character in detail so they look the same across all scenes
- Describe the setting/location consistently
- List key props that should appear throughout

**NARRATION STYLE:**
- Use questions to engage: "Can you guess what happens next?"
- Use excitement: "Wow! Look at that!"
- Use simple language: Short sentences, clear words
- Make it sound like a story, not a lecture

Create a story plan that will make children excited about math!"""


class StoryPlannerAgent:
    """Agent that creates a scene-by-scene story plan for the math video."""
    
    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=0.7  # More creative
        )
    
    async def plan_story(self, parsed_question: ParsedQuestion) -> StoryPlan:
        """Create a story plan from the parsed math question."""
        
        # Convert parsed question to readable format for the prompt
        parsed_str = f"""
**Original Question:** {parsed_question.original_question}

**Story Summary:** {parsed_question.story_summary}

**Characters/Entities:**
{chr(10).join(f"- {e.name} ({e.role}): {e.initial_value} {e.unit or ''}" for e in parsed_question.entities)}

**Math Operations (in order):**
{chr(10).join(f"{op.step_order}. {op.context}: {op.operand1} {op.operation} {op.operand2} = {op.result}" for op in parsed_question.operations)}

**Final Answer:** {parsed_question.final_answer} {parsed_question.answer_unit}

**Suggested Character Type:** {parsed_question.suggested_character_type}
"""
        
        prompt = STORY_PLANNER_PROMPT.format(parsed_question=parsed_str)
        
        response = await self.llm.with_structured_output(StoryPlan).ainvoke(prompt)
        
        # Ensure we don't exceed max scenes
        if len(response.scenes) > settings.max_scenes:
            response.scenes = response.scenes[:settings.max_scenes]
        
        return response
