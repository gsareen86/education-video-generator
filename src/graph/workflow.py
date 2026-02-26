"""LangGraph Workflow - Orchestrates the complete video generation pipeline."""
from typing import TypedDict, Optional, Annotated
from pathlib import Path
import operator

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from src.config import settings
from src.agents.question_parser import QuestionParserAgent, ParsedQuestion
from src.agents.story_planner import StoryPlannerAgent, StoryPlan
from src.agents.visual_script_writer import VisualScriptWriterAgent, VideoScript
from src.video.anchor_generator import AnchorGenerator
from src.video.veo_generator import VeoGenerator
from src.video.video_processor import VideoProcessor


# Define the state that flows through the graph
class VideoGenerationState(TypedDict):
    """State that flows through the video generation workflow."""
    # Input
    question_text: Optional[str]
    question_image_path: Optional[str]
    
    # Progress tracking
    status: str
    progress_messages: Annotated[list[str], operator.add]
    current_step: str
    error: Optional[str]
    
    # Agent outputs
    parsed_question: Optional[dict]
    story_plan: Optional[dict]
    video_script: Optional[dict]
    
    # Video outputs
    anchor_images: Optional[dict]
    scene_video_paths: Optional[list[str]]
    final_video_path: Optional[str]
    
    # Job tracking
    job_id: str


class VideoGenerationWorkflow:
    """LangGraph workflow for generating math explanation videos."""
    
    def __init__(self):
        # Initialize agents
        self.question_parser = QuestionParserAgent()
        self.story_planner = StoryPlannerAgent()
        self.visual_script_writer = VisualScriptWriterAgent()
        
        # Initialize video generators
        self.anchor_generator = AnchorGenerator()
        self.veo_generator = VeoGenerator()
        self.video_processor = VideoProcessor()
        
        # Build the graph
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        
        # Create the graph
        workflow = StateGraph(VideoGenerationState)
        
        # Add nodes
        workflow.add_node("parse_question", self._parse_question)
        workflow.add_node("plan_story", self._plan_story)
        workflow.add_node("write_script", self._write_script)
        workflow.add_node("generate_anchors", self._generate_anchors)
        workflow.add_node("generate_videos", self._generate_videos)
        workflow.add_node("stitch_videos", self._stitch_videos)
        
        # Define edges (sequential workflow)
        workflow.set_entry_point("parse_question")
        workflow.add_edge("parse_question", "plan_story")
        workflow.add_edge("plan_story", "write_script")
        workflow.add_edge("write_script", "generate_anchors")
        workflow.add_edge("generate_anchors", "generate_videos")
        workflow.add_edge("generate_videos", "stitch_videos")
        workflow.add_edge("stitch_videos", END)
        
        # Compile with checkpointer for state persistence
        memory = MemorySaver()
        return workflow.compile(checkpointer=memory)
    
    async def _parse_question(self, state: VideoGenerationState) -> dict:
        """Parse the math question from text or image."""
        try:
            parsed = await self.question_parser.parse(
                question=state.get("question_text"),
                image_path=state.get("question_image_path")
            )
            
            return {
                "parsed_question": parsed.model_dump(),
                "current_step": "parse_question",
                "status": "Question parsed successfully",
                "progress_messages": [
                    f"✅ Parsed question: {parsed.story_summary}",
                    f"   Found {len(parsed.entities)} characters and {len(parsed.operations)} math operations"
                ]
            }
        except Exception as e:
            return {
                "error": f"Failed to parse question: {str(e)}",
                "status": "error",
                "progress_messages": [f"❌ Error parsing question: {str(e)}"]
            }
    
    async def _plan_story(self, state: VideoGenerationState) -> dict:
        """Create scene-by-scene story plan."""
        try:
            if state.get("error"):
                return {}
            
            parsed = ParsedQuestion(**state["parsed_question"])
            story = await self.story_planner.plan_story(parsed)
            
            return {
                "story_plan": story.model_dump(),
                "current_step": "plan_story",
                "status": "Story planned successfully",
                "progress_messages": [
                    f"✅ Created story: {story.story_title}",
                    f"   Style: {story.cartoon_style}, {len(story.scenes)} scenes planned"
                ]
            }
        except Exception as e:
            return {
                "error": f"Failed to plan story: {str(e)}",
                "status": "error",
                "progress_messages": [f"❌ Error planning story: {str(e)}"]
            }
    
    async def _write_script(self, state: VideoGenerationState) -> dict:
        """Generate Veo prompts for each scene."""
        try:
            if state.get("error"):
                return {}
            
            story = StoryPlan(**state["story_plan"])
            script = await self.visual_script_writer.create_video_script(story)
            
            return {
                "video_script": script.model_dump(),
                "current_step": "write_script",
                "status": "Video script created",
                "progress_messages": [
                    f"✅ Created {script.total_scenes} scene prompts",
                    "   Ready for video generation"
                ]
            }
        except Exception as e:
            return {
                "error": f"Failed to write script: {str(e)}",
                "status": "error",
                "progress_messages": [f"❌ Error writing script: {str(e)}"]
            }
    
    async def _generate_anchors(self, state: VideoGenerationState) -> dict:
        """Generate anchor images for visual consistency."""
        try:
            if state.get("error"):
                return {}
            
            script = VideoScript(**state["video_script"])
            output_dir = settings.output_dir / state["job_id"] / "anchors"
            
            anchors = await self.anchor_generator.generate_all_anchors(script, output_dir)
            
            return {
                "anchor_images": anchors,
                "current_step": "generate_anchors",
                "status": "Anchor images generated",
                "progress_messages": [
                    f"✅ Generated {len(anchors)} anchor images for visual consistency"
                ]
            }
        except Exception as e:
            # Anchor generation is optional, continue without them
            return {
                "anchor_images": {},
                "current_step": "generate_anchors",
                "status": "Continuing without anchor images",
                "progress_messages": [f"⚠️ Anchor generation skipped: {str(e)}"]
            }
    
    async def _generate_videos(self, state: VideoGenerationState) -> dict:
        """Generate video clips for each scene."""
        try:
            if state.get("error"):
                return {}
            
            script = VideoScript(**state["video_script"])
            output_dir = settings.output_dir / state["job_id"] / "clips"
            
            def progress_callback(msg):
                # Note: In async context, we'd use a more sophisticated progress system
                print(f"[Video Gen] {msg}")
            
            paths = await self.veo_generator.generate_all_videos(
                video_script=script,
                output_dir=output_dir,
                anchor_images=state.get("anchor_images"),
                progress_callback=progress_callback
            )
            
            return {
                "scene_video_paths": [str(p) for p in paths],
                "current_step": "generate_videos",
                "status": f"Generated {len(paths)} video clips",
                "progress_messages": [
                    f"✅ Generated {len(paths)} scene videos",
                    "   Ready for final stitching"
                ]
            }
        except Exception as e:
            return {
                "error": f"Failed to generate videos: {str(e)}",
                "status": "error",
                "progress_messages": [f"❌ Error generating videos: {str(e)}"]
            }
    
    async def _stitch_videos(self, state: VideoGenerationState) -> dict:
        """Stitch all scene clips into final video."""
        try:
            if state.get("error"):
                return {}
            
            if not state.get("scene_video_paths"):
                return {
                    "error": "No video clips to stitch",
                    "status": "error",
                    "progress_messages": ["❌ No video clips available for stitching"]
                }
            
            paths = [Path(p) for p in state["scene_video_paths"]]
            output_path = settings.output_dir / state["job_id"] / "final_video.mp4"
            
            def progress_callback(msg):
                print(f"[Stitch] {msg}")
            
            final_path = self.video_processor.stitch_videos_simple(
                video_paths=paths,
                output_path=output_path,
                progress_callback=progress_callback
            )
            
            duration = self.video_processor.get_video_duration(final_path)
            
            return {
                "final_video_path": str(final_path),
                "current_step": "complete",
                "status": "Video generation complete!",
                "progress_messages": [
                    f"🎉 Final video created: {duration:.1f} seconds",
                    f"   Saved to: {final_path}"
                ]
            }
        except Exception as e:
            return {
                "error": f"Failed to stitch videos: {str(e)}",
                "status": "error",
                "progress_messages": [f"❌ Error stitching videos: {str(e)}"]
            }
    
    async def run(
        self,
        question_text: Optional[str] = None,
        question_image_path: Optional[str] = None,
        job_id: Optional[str] = None
    ) -> dict:
        """Run the complete video generation workflow."""
        
        import uuid
        job_id = job_id or str(uuid.uuid4())[:8]
        
        initial_state = VideoGenerationState(
            question_text=question_text,
            question_image_path=question_image_path,
            status="starting",
            progress_messages=["🚀 Starting video generation..."],
            current_step="init",
            error=None,
            parsed_question=None,
            story_plan=None,
            video_script=None,
            anchor_images=None,
            scene_video_paths=None,
            final_video_path=None,
            job_id=job_id
        )
        
        config = {"configurable": {"thread_id": job_id}}
        
        # Run the graph
        final_state = None
        async for state in self.graph.astream(initial_state, config):
            final_state = state
            # Print progress for debugging
            for node_name, node_state in state.items():
                if isinstance(node_state, dict) and "progress_messages" in node_state:
                    for msg in node_state.get("progress_messages", []):
                        print(msg)
        
        return final_state


# Convenience function
async def generate_math_video(
    question_text: Optional[str] = None,
    question_image_path: Optional[str] = None
) -> str:
    """Generate a math explanation video from a question."""
    
    workflow = VideoGenerationWorkflow()
    result = await workflow.run(
        question_text=question_text,
        question_image_path=question_image_path
    )
    
    # Get the final state (last node output)
    final_state = list(result.values())[-1] if result else {}
    
    if final_state.get("error"):
        raise Exception(final_state["error"])
    
    return final_state.get("final_video_path", "")
