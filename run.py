import os
import sys
import time
import subprocess
import signal
from threading import Thread

def install_python_deps():
    print("🤖 Checking Python dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "backend/requirements.txt"])
        print("✅ Python dependencies verified/installed.")
    except Exception as e:
        print(f"❌ Failed to install Python dependencies: {e}")
        sys.exit(1)

def install_node_deps():
    print("🤖 Checking frontend node dependencies...")
    frontend_dir = os.path.join(os.getcwd(), "frontend")
    node_modules = os.path.join(frontend_dir, "node_modules")
    
    if not os.path.exists(node_modules):
        print("📦 node_modules not found. Installing package dependencies (this might take a minute)...")
        try:
            # shell=True is required on Windows for executing npm
            subprocess.check_call(["npm", "install"], cwd=frontend_dir, shell=True)
            print("✅ Node dependencies installed.")
        except Exception as e:
            print(f"❌ Failed to install Node dependencies. Ensure Node.js and npm are installed. Error: {e}")
            sys.exit(1)
    else:
        print("✅ Frontend dependencies already installed.")

def start_backend():
    print("🚀 Starting FastAPI backend on http://127.0.0.1:8000 ...")
    # Launch uvicorn
    return subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

def start_frontend():
    print("🚀 Starting Vite frontend on http://localhost:3000 ...")
    frontend_dir = os.path.join(os.getcwd(), "frontend")
    return subprocess.Popen(
        ["npm", "run", "dev"],
        cwd=frontend_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        shell=True
    )

def stream_output(process, name):
    for line in iter(process.stdout.readline, ''):
        if line:
            print(f"[{name}] {line.strip()}")
    process.stdout.close()

def main():
    # Make sure we are running in the correct root directory
    if not os.path.exists("backend") or not os.path.exists("frontend"):
        print("❌ Error: Run this script from the multi-pdf-chatbot root directory.")
        sys.exit(1)
        
    # Check environments
    install_python_deps()
    install_node_deps()
    
    backend_proc = None
    frontend_proc = None
    
    try:
        backend_proc = start_backend()
        # Wait a moment for port binding
        time.sleep(2)
        
        frontend_proc = start_frontend()
        
        # Start logging threads
        b_thread = Thread(target=stream_output, args=(backend_proc, "Backend"), daemon=True)
        f_thread = Thread(target=stream_output, args=(frontend_proc, "Frontend"), daemon=True)
        b_thread.start()
        f_thread.start()
        
        print("\n" + "="*50)
        print("🎉 SUCCESS: Multi-PDF Chatbot environment is running!")
        print("🔗 Frontend Dashboard: http://localhost:3000")
        print("🔗 API Documentation: http://127.0.0.1:8000/docs")
        print("💡 Hint: Input your Mistral API key in the UI settings panel to start querying.")
        print("Press Ctrl+C to terminate both servers.")
        print("="*50 + "\n")
        
        while True:
            time.sleep(1)
            # Check if any process has exited unexpectedly
            if backend_proc.poll() is not None:
                print("❌ Backend crashed unexpectedly.")
                break
            if frontend_proc.poll() is not None:
                print("❌ Frontend crashed unexpectedly.")
                break
                
    except KeyboardInterrupt:
        print("\n🛑 Shutting down development servers...")
    finally:
        # Gracefully terminate subprocesses
        if backend_proc:
            backend_proc.terminate()
            backend_proc.wait()
        if frontend_proc:
            frontend_proc.terminate()
            frontend_proc.wait()
        print("👋 Servers terminated. Goodbye!")

if __name__ == "__main__":
    main()
