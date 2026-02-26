"""FastAPI Main Application - Web interface for Math Video Generator."""
import asyncio
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.requests import Request
import aiofiles

from src.config import settings
from src.graph.workflow import VideoGenerationWorkflow, VideoGenerationState


# Initialize FastAPI app
app = FastAPI(
    title="Math Video Generator",
    description="Generate animated math explanation videos for children",
    version="1.0.0"
)

# Mount static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/output", StaticFiles(directory=str(settings.output_dir)), name="output")
templates = Jinja2Templates(directory="templates")

# In-memory job storage (in production, use Redis or a database)
jobs: dict[str, dict] = {}


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Render the home page."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/generate")
async def generate_video(
    background_tasks: BackgroundTasks,
    question_text: Optional[str] = Form(None),
    question_image: Optional[UploadFile] = File(None)
):
    """Start video generation from text or image."""
    
    # Validate input
    if not question_text and not question_image:
        raise HTTPException(
            status_code=400,
            detail="Please provide either a text question or an image"
        )
    
    # Create job ID
    job_id = str(uuid.uuid4())[:8]
    
    # Save uploaded image if provided
    image_path = None
    if question_image:
        upload_dir = settings.output_dir / job_id / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        
        image_path = upload_dir / question_image.filename
        async with aiofiles.open(image_path, 'wb') as f:
            content = await question_image.read()
            await f.write(content)
        image_path = str(image_path)
    
    # Initialize job status
    jobs[job_id] = {
        "id": job_id,
        "status": "starting",
        "progress": [],
        "current_step": "init",
        "error": None,
        "video_path": None,
        "question_text": question_text,
        "question_image": image_path
    }
    
    # Start background task
    background_tasks.add_task(run_generation, job_id, question_text, image_path)
    
    return {"job_id": job_id, "status": "started"}


async def run_generation(job_id: str, question_text: Optional[str], image_path: Optional[str]):
    """Background task to run video generation."""
    
    try:
        jobs[job_id]["status"] = "processing"
        jobs[job_id]["progress"].append("🚀 Starting video generation...")
        
        workflow = VideoGenerationWorkflow()
        
        initial_state = VideoGenerationState(
            question_text=question_text,
            question_image_path=image_path,
            status="starting",
            progress_messages=[],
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
        
        # Run the graph and track progress
        async for state in workflow.graph.astream(initial_state, config):
            for node_name, node_state in state.items():
                if isinstance(node_state, dict):
                    # Update job status
                    if node_state.get("status"):
                        jobs[job_id]["status"] = node_state["status"]
                    
                    if node_state.get("current_step"):
                        jobs[job_id]["current_step"] = node_state["current_step"]
                    
                    for msg in node_state.get("progress_messages", []):
                        jobs[job_id]["progress"].append(msg)
                    
                    if node_state.get("error"):
                        jobs[job_id]["error"] = node_state["error"]
                        jobs[job_id]["status"] = "error"
                    
                    if node_state.get("final_video_path"):
                        jobs[job_id]["video_path"] = node_state["final_video_path"]
        
        # Mark as complete if no error
        if not jobs[job_id].get("error"):
            jobs[job_id]["status"] = "complete"
            jobs[job_id]["progress"].append("🎉 Video generation complete!")
            
    except Exception as e:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"] = str(e)
        jobs[job_id]["progress"].append(f"❌ Error: {str(e)}")


@app.get("/api/status/{job_id}")
async def get_status(job_id: str):
    """Get the status of a video generation job."""
    
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = jobs[job_id]
    
    response = {
        "id": job["id"],
        "status": job["status"],
        "current_step": job["current_step"],
        "progress": job["progress"],
        "error": job["error"]
    }
    
    # Include video URL if complete
    if job["video_path"]:
        video_path = Path(job["video_path"])
        if video_path.exists():
            response["video_url"] = f"/output/{job_id}/final_video.mp4"
    
    return response


@app.get("/api/download/{job_id}")
async def download_video(job_id: str):
    """Download the generated video."""
    
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = jobs[job_id]
    
    if not job.get("video_path"):
        raise HTTPException(status_code=404, detail="Video not ready")
    
    video_path = Path(job["video_path"])
    
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Video file not found")
    
    return FileResponse(
        video_path,
        media_type="video/mp4",
        filename=f"math_video_{job_id}.mp4"
    )


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "version": "1.0.0",
        "api_configured": bool(settings.google_api_key)
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
