#!/bin/bash

# HDRNet Full Stack Start Script
# Starts both the FastAPI backend and Next.js frontend

echo "🚀 Starting HDRNet..."
echo ""

# Set MPS fallback for Apple Silicon
export PYTORCH_ENABLE_MPS_FALLBACK=1

# Check if running in the right directory
if [ ! -f "api/main.py" ]; then
    echo "❌ Error: Run this script from the project root directory"
    exit 1
fi

# Start FastAPI backend
echo "📡 Starting API server on http://localhost:8000..."
python3 api/main.py &
API_PID=$!

# Wait a bit for API to start
sleep 3

# Start Next.js frontend
echo "🌐 Starting web frontend on http://localhost:3000..."
cd web && npm run dev &
WEB_PID=$!

echo ""
echo "✨ HDRNet is running!"
echo "   - Frontend: http://localhost:3000"
echo "   - API:      http://localhost:8000"
echo "   - API Docs: http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop both servers"

# Wait for interrupt
trap "echo ''; echo 'Stopping servers...'; kill $API_PID $WEB_PID 2>/dev/null; exit 0" INT

# Keep script running
wait
