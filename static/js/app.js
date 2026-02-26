/**
 * Math Video Generator - Frontend JavaScript
 * Handles UI interactions and API communication
 */

// DOM Elements
const elements = {
    // Input
    questionText: document.getElementById('question-text'),
    imageInput: document.getElementById('image-input'),
    uploadZone: document.getElementById('upload-zone'),
    imagePreview: document.getElementById('image-preview'),
    previewImg: document.getElementById('preview-img'),
    removeImage: document.getElementById('remove-image'),
    generateBtn: document.getElementById('generate-btn'),

    // Tabs
    tabBtns: document.querySelectorAll('.tab-btn'),
    textTab: document.getElementById('text-tab'),
    imageTab: document.getElementById('image-tab'),

    // Sections
    inputSection: document.getElementById('input-section'),
    progressSection: document.getElementById('progress-section'),
    resultSection: document.getElementById('result-section'),
    errorSection: document.getElementById('error-section'),

    // Progress
    progressLog: document.getElementById('progress-log'),
    progressBar: document.getElementById('progress-bar'),
    steps: document.querySelectorAll('.step'),

    // Result
    resultVideo: document.getElementById('result-video'),
    downloadBtn: document.getElementById('download-btn'),
    newVideoBtn: document.getElementById('new-video-btn'),

    // Error
    errorMessage: document.getElementById('error-message'),
    retryBtn: document.getElementById('retry-btn')
};

// State
let currentJobId = null;
let pollInterval = null;
let uploadedFile = null;

// ===== Tab Switching =====
elements.tabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
        // Update active tab button
        elements.tabBtns.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');

        // Show corresponding content
        const tabId = btn.dataset.tab;
        document.querySelectorAll('.tab-content').forEach(content => {
            content.classList.remove('active');
        });
        document.getElementById(`${tabId}-tab`).classList.add('active');
    });
});

// ===== Image Upload =====
elements.uploadZone.addEventListener('click', () => {
    elements.imageInput.click();
});

elements.imageInput.addEventListener('change', (e) => {
    handleFileSelect(e.target.files[0]);
});

// Drag and Drop
elements.uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    elements.uploadZone.classList.add('dragover');
});

elements.uploadZone.addEventListener('dragleave', () => {
    elements.uploadZone.classList.remove('dragover');
});

elements.uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    elements.uploadZone.classList.remove('dragover');

    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
        handleFileSelect(file);
    }
});

function handleFileSelect(file) {
    if (!file) return;

    uploadedFile = file;

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        elements.previewImg.src = e.target.result;
        elements.uploadZone.style.display = 'none';
        elements.imagePreview.style.display = 'block';
    };
    reader.readAsDataURL(file);
}

elements.removeImage.addEventListener('click', () => {
    uploadedFile = null;
    elements.imageInput.value = '';
    elements.imagePreview.style.display = 'none';
    elements.uploadZone.style.display = 'block';
});

// ===== Generate Video =====
elements.generateBtn.addEventListener('click', startGeneration);

async function startGeneration() {
    const questionText = elements.questionText.value.trim();
    const hasImage = uploadedFile !== null;

    if (!questionText && !hasImage) {
        showNotification('Please enter a question or upload an image', 'warning');
        return;
    }

    // Prepare form data
    const formData = new FormData();
    if (questionText) {
        formData.append('question_text', questionText);
    }
    if (hasImage) {
        formData.append('question_image', uploadedFile);
    }

    // Update UI
    showSection('progress');
    elements.generateBtn.disabled = true;
    resetProgress();

    try {
        // Start generation
        const response = await fetch('/api/generate', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Failed to start generation');
        }

        const data = await response.json();
        currentJobId = data.job_id;

        // Start polling for status
        startPolling();

    } catch (error) {
        showError(error.message);
    }
}

// ===== Status Polling =====
function startPolling() {
    pollInterval = setInterval(pollStatus, 2000);
}

function stopPolling() {
    if (pollInterval) {
        clearInterval(pollInterval);
        pollInterval = null;
    }
}

async function pollStatus() {
    if (!currentJobId) return;

    try {
        const response = await fetch(`/api/status/${currentJobId}`);

        if (!response.ok) {
            throw new Error('Failed to get status');
        }

        const data = await response.json();

        // Update progress UI
        updateProgress(data);

        // Check if complete or error
        if (data.status === 'complete') {
            stopPolling();
            showResult(data.video_url);
        } else if (data.status === 'error') {
            stopPolling();
            showError(data.error || 'Video generation failed');
        }

    } catch (error) {
        console.error('Polling error:', error);
    }
}

function updateProgress(data) {
    // Update steps
    const stepOrder = ['parse_question', 'plan_story', 'write_script', 'generate_anchors', 'generate_videos', 'complete'];
    const currentStepIndex = stepOrder.indexOf(data.current_step);

    elements.steps.forEach((step, index) => {
        const stepName = step.dataset.step;
        const stepIndex = stepOrder.indexOf(stepName);

        step.classList.remove('active', 'completed', 'error');

        if (data.status === 'error' && stepIndex === currentStepIndex) {
            step.classList.add('error');
            step.querySelector('.step-status').textContent = 'Failed';
        } else if (stepIndex < currentStepIndex) {
            step.classList.add('completed');
            step.querySelector('.step-status').textContent = 'Complete';
        } else if (stepIndex === currentStepIndex) {
            step.classList.add('active');
            step.querySelector('.step-status').textContent = 'In progress...';
        }
    });

    // Update progress log
    if (data.progress && data.progress.length > 0) {
        const lastMessage = data.progress[data.progress.length - 1];
        const existingEntries = elements.progressLog.querySelectorAll('.log-entry');

        if (existingEntries.length !== data.progress.length) {
            elements.progressLog.innerHTML = data.progress
                .map(msg => `<div class="log-entry">${msg}</div>`)
                .join('');

            // Scroll to bottom
            elements.progressLog.scrollTop = elements.progressLog.scrollHeight;
        }
    }

    // Update progress bar
    const progressPercent = ((currentStepIndex + 1) / stepOrder.length) * 100;
    elements.progressBar.style.width = `${progressPercent}%`;
}

function resetProgress() {
    elements.steps.forEach(step => {
        step.classList.remove('active', 'completed', 'error');
        step.querySelector('.step-status').textContent = 'Waiting...';
    });

    elements.progressLog.innerHTML = '<div class="log-entry">🚀 Starting video generation...</div>';
    elements.progressBar.style.width = '0%';
}

// ===== Section Management =====
function showSection(section) {
    const sections = ['input', 'progress', 'result', 'error'];

    sections.forEach(s => {
        const el = document.getElementById(`${s}-section`);
        if (el) {
            el.style.display = s === section ? 'block' : 'none';
        }
    });
}

// ===== Result =====
function showResult(videoUrl) {
    showSection('result');

    if (videoUrl) {
        elements.resultVideo.querySelector('source').src = videoUrl;
        elements.resultVideo.load();
        elements.downloadBtn.href = `/api/download/${currentJobId}`;
    }

    elements.generateBtn.disabled = false;
}

// ===== Error Handling =====
function showError(message) {
    showSection('error');
    elements.errorMessage.textContent = message;
    elements.generateBtn.disabled = false;
}

elements.retryBtn.addEventListener('click', () => {
    showSection('input');
});

// ===== New Video =====
elements.newVideoBtn.addEventListener('click', () => {
    // Reset state
    currentJobId = null;
    elements.questionText.value = '';
    uploadedFile = null;
    elements.imageInput.value = '';
    elements.imagePreview.style.display = 'none';
    elements.uploadZone.style.display = 'block';

    // Show input section
    showSection('input');
});

// ===== Notifications =====
function showNotification(message, type = 'info') {
    // Simple alert for now - could be enhanced with a toast library
    alert(message);
}

// ===== Initialize =====
document.addEventListener('DOMContentLoaded', () => {
    showSection('input');

    // Check API health
    fetch('/api/health')
        .then(res => res.json())
        .then(data => {
            if (!data.api_configured) {
                console.warn('API key not configured');
            }
        })
        .catch(err => console.error('Health check failed:', err));
});
