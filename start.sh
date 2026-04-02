#!/bin/bash
# Start Cosmo - backend + frontend
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

# Load env
export $(cat .env | xargs)

# Kill any previous instances
lsof -ti:8000 | xargs kill -9 2>/dev/null
lsof -ti:5199 | xargs kill -9 2>/dev/null

# Start backend
source .venv/bin/activate
cd backend && python server.py &
BACKEND_PID=$!
cd "$DIR"

# Start frontend
npx vite --open &
FRONTEND_PID=$!

# Wait and cleanup on exit
trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; exit" INT TERM EXIT
wait
