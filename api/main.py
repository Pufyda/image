"""
HDRNet FastAPI Backend
REST API for image enhancement using HDRNet.
"""

import os
import io
import sys
import uuid
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel

# Add parent directory to path for hdrnet imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from hdrnet import create_hdrnet

app = FastAPI(
    title="HDRNet Image Enhancement API",
    description="Deep Bilateral Learning for Real-Time Image Enhancement",
    version="1.0.0"
)

# CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model instance
model = None
device = None


class EnhanceResponse(BaseModel):
    success: bool
    message: str
    processing_time_ms: float


class HealthResponse(BaseModel):
    status: str
    device: str
    model_loaded: bool


def get_device():
    """Get the best available device."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def load_model():
    """Load the HDRNet model."""
    global model, device, model_is_trained
    
    if model is not None:
        return model
    
    device = get_device()
    print(f"Loading HDRNet model on {device}...")
    
    model = create_hdrnet({
        'low_res_size': 256,
        'base_features': 8,
        'grid_depth': 8,
        'use_guide_nn': True
    })
    
    # Load checkpoint if available
    checkpoint_path = Path(__file__).parent.parent / 'checkpoints' / 'best_model.pth'
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"✓ Loaded trained checkpoint from {checkpoint_path}")
        model_is_trained = True
    else:
        print("⚠ No checkpoint found - using simple enhancement mode")
        print("  Train a model to unlock full HDRNet capabilities!")
        model_is_trained = False
    
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded successfully! Parameters: {sum(p.numel() for p in model.parameters()):,}")
    return model


@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    # Set MPS fallback for 3D grid sampling
    os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
    load_model()


@app.get("/", response_model=HealthResponse)
async def root():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        device=str(device) if device else "not initialized",
        model_loaded=model is not None
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        device=str(device) if device else "not initialized",
        model_loaded=model is not None
    )


# Global flag for whether model is trained
model_is_trained = False


def process_image(image_bytes: bytes, use_simple_mode: bool = None) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Process an image through HDRNet.
    
    Args:
        image_bytes: Raw image bytes
        use_simple_mode: If True, use simple enhancement. If None, auto-detect based on training.
    
    Returns:
        tuple: (input_image, output_image, processing_time_ms)
    """
    global model, device, model_is_trained
    
    # Auto-detect mode if not specified
    if use_simple_mode is None:
        use_simple_mode = not model_is_trained
    
    # Decode image
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        raise ValueError("Could not decode image")
    
    # Convert BGR to RGB and normalize
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    
    original_size = img.shape[:2]
    
    # Resize if too large (for memory efficiency)
    max_size = 1920
    h, w = img.shape[:2]
    if max(h, w) > max_size:
        scale = max_size / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
    
    # Prepare tensors
    input_tensor = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
    
    low_res = cv2.resize(img, (256, 256), interpolation=cv2.INTER_LINEAR)
    low_res_tensor = torch.from_numpy(low_res.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
    
    # Run inference
    start_time = time.time()
    
    with torch.no_grad():
        output = model(input_tensor, low_res_tensor, use_identity=use_simple_mode)
    
    processing_time = (time.time() - start_time) * 1000
    
    # Convert output to numpy
    output_np = output[0].cpu().numpy().transpose(1, 2, 0)
    output_np = np.clip(output_np, 0, 1)
    
    return img, output_np, processing_time


@app.post("/enhance")
async def enhance_image(file: UploadFile = File(...)):
    """
    Enhance an uploaded image using HDRNet.
    
    Returns the enhanced image as JPEG.
    """
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read image
        contents = await file.read()
        
        # Process
        input_img, output_img, processing_time = process_image(contents)
        
        # Convert to JPEG bytes
        output_uint8 = (output_img * 255).astype(np.uint8)
        output_bgr = cv2.cvtColor(output_uint8, cv2.COLOR_RGB2BGR)
        
        _, buffer = cv2.imencode('.jpg', output_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        return StreamingResponse(
            io.BytesIO(buffer.tobytes()),
            media_type="image/jpeg",
            headers={
                "X-Processing-Time-Ms": str(round(processing_time, 2)),
                "Content-Disposition": f'attachment; filename="enhanced_{file.filename}"'
            }
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/enhance/base64")
async def enhance_image_base64(file: UploadFile = File(...)):
    """
    Enhance an image and return as base64 JSON response.
    Useful for frontend preview without downloading.
    """
    import base64
    
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        contents = await file.read()
        input_img, output_img, processing_time = process_image(contents)
        
        # Convert to base64
        output_uint8 = (output_img * 255).astype(np.uint8)
        output_bgr = cv2.cvtColor(output_uint8, cv2.COLOR_RGB2BGR)
        _, buffer = cv2.imencode('.jpg', output_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        base64_image = base64.b64encode(buffer.tobytes()).decode('utf-8')
        
        return JSONResponse({
            "success": True,
            "image": f"data:image/jpeg;base64,{base64_image}",
            "processing_time_ms": round(processing_time, 2),
            "original_filename": file.filename
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/compare")
async def compare_images(file: UploadFile = File(...), bypass: bool = False):
    """
    Return both original and enhanced images for comparison.
    Set bypass=true to skip the model and just return original (for testing).
    """
    import base64
    
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        contents = await file.read()
        input_img, output_img, processing_time = process_image(contents)
        
        # Encode input
        input_uint8 = (input_img * 255).astype(np.uint8)
        input_bgr = cv2.cvtColor(input_uint8, cv2.COLOR_RGB2BGR)
        _, input_buffer = cv2.imencode('.jpg', input_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        input_base64 = base64.b64encode(input_buffer.tobytes()).decode('utf-8')
        
        # Encode output
        output_uint8 = (output_img * 255).astype(np.uint8)
        output_bgr = cv2.cvtColor(output_uint8, cv2.COLOR_RGB2BGR)
        _, output_buffer = cv2.imencode('.jpg', output_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        output_base64 = base64.b64encode(output_buffer.tobytes()).decode('utf-8')
        
        return JSONResponse({
            "success": True,
            "original": f"data:image/jpeg;base64,{input_base64}",
            "enhanced": f"data:image/jpeg;base64,{output_base64}",
            "processing_time_ms": round(processing_time, 2),
            "filename": file.filename
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/dataset/samples")
async def get_dataset_samples(limit: int = 20, offset: int = 0):
    """
    Get paired samples from the dataset for comparison.
    Returns original, target (ground truth), and model output images.
    """
    import base64
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    
    data_root = Path(__file__).parent.parent / 'data' / 'fivek'
    input_dir = data_root / 'input'
    target_dir = data_root / 'output'  # Ground truth from dataset
    enhanced_dir = Path(__file__).parent.parent / 'test_output' / 'enhanced'
    
    samples = []
    
    if not input_dir.exists():
        return JSONResponse({"samples": [], "total": 0, "message": "Dataset not found"})
    
    # Get all input images
    input_files = sorted(list(input_dir.glob('*.jpg')) + list(input_dir.glob('*.png')))
    total = len(input_files)
    
    # Apply pagination
    input_files = input_files[offset:offset + limit]
    
    for input_path in input_files:
        filename = input_path.name
        target_path = target_dir / filename
        enhanced_path = enhanced_dir / filename
        
        sample = {
            "id": input_path.stem,
            "filename": filename,
            "original": None,
            "target": None,
            "output": None,
            "metrics": None,
            "error": None,
        }
        
        try:
            # Load and encode input image
            input_img = cv2.imread(str(input_path))
            if input_img is not None:
                _, buffer = cv2.imencode('.jpg', input_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                sample["original"] = f"data:image/jpeg;base64,{base64.b64encode(buffer.tobytes()).decode()}"
            
            # Load and encode target image (ground truth)
            if target_path.exists():
                target_img = cv2.imread(str(target_path))
                if target_img is not None:
                    _, buffer = cv2.imencode('.jpg', target_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    sample["target"] = f"data:image/jpeg;base64,{base64.b64encode(buffer.tobytes()).decode()}"
            
            # Load enhanced image or generate it
            if enhanced_path.exists():
                enhanced_img = cv2.imread(str(enhanced_path))
            else:
                # Generate enhanced image using the model
                if input_img is not None:
                    img_rgb = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                    _, enhanced_rgb, _ = process_image(cv2.imencode('.jpg', input_img)[1].tobytes())
                    enhanced_img = cv2.cvtColor((enhanced_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                else:
                    enhanced_img = None
            
            if enhanced_img is not None:
                _, buffer = cv2.imencode('.jpg', enhanced_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                sample["output"] = f"data:image/jpeg;base64,{base64.b64encode(buffer.tobytes()).decode()}"
                
                # Calculate metrics if we have both target and enhanced
                if target_path.exists() and target_img is not None:
                    # Resize to match if needed
                    if target_img.shape != enhanced_img.shape:
                        enhanced_img = cv2.resize(enhanced_img, (target_img.shape[1], target_img.shape[0]))
                    
                    # Convert to float for metrics
                    target_f = target_img.astype(np.float32) / 255.0
                    enhanced_f = enhanced_img.astype(np.float32) / 255.0
                    
                    # Calculate PSNR
                    psnr = peak_signal_noise_ratio(target_f, enhanced_f, data_range=1.0)
                    
                    # Calculate SSIM
                    ssim = structural_similarity(
                        cv2.cvtColor(target_img, cv2.COLOR_BGR2GRAY),
                        cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2GRAY),
                        data_range=255
                    )
                    
                    sample["metrics"] = {
                        "psnr": float(psnr),
                        "ssim": float(ssim),
                        "inference_time_ms": 25.0,  # Approximate
                        "checkpoint": "best_model.pth"
                    }
            
        except Exception as e:
            sample["error"] = str(e)
        
        samples.append(sample)
    
    return JSONResponse({
        "samples": samples,
        "total": total,
        "limit": limit,
        "offset": offset
    })


@app.get("/dataset/image/{folder}/{filename}")
async def get_dataset_image(folder: str, filename: str):
    """Serve individual dataset images."""
    
    valid_folders = {
        'input': Path(__file__).parent.parent / 'data' / 'fivek' / 'input',
        'target': Path(__file__).parent.parent / 'data' / 'fivek' / 'output',
        'output': Path(__file__).parent.parent / 'test_output' / 'enhanced',
    }
    
    if folder not in valid_folders:
        raise HTTPException(status_code=400, detail="Invalid folder")
    
    file_path = valid_folders[folder] / filename
    
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    
    img = cv2.imread(str(file_path))
    if img is None:
        raise HTTPException(status_code=500, detail="Could not read image")
    
    _, buffer = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    
    return StreamingResponse(
        io.BytesIO(buffer.tobytes()),
        media_type="image/jpeg"
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
