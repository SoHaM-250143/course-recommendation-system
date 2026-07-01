import subprocess
import sys
import argparse
#run APi function
def run_api():
    """Run the FastAPI backend"""
    print("🚀 Starting FastAPI server on http://127.0.0.1:8000 ...")
    subprocess.run([sys.executable, "-m", "uvicorn", "api.app:app", "--reload"])

def run_ui():
    """Run the Streamlit UI"""
    print("💻 Starting Streamlit UI on http://localhost:8501 ...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", "ui/streamlit_app.py"])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Course Recommendation System")
    parser.add_argument("--mode", choices=["api", "ui", "both"], default="both",
                        help="Choose whether to run API, UI, or both")
    args = parser.parse_args()

    if args.mode == "api":
        run_api()
    elif args.mode == "ui":
        run_ui()
    else:  # both
        # Run API in background
        import threading
        api_thread = threading.Thread(target=run_api)
        api_thread.start()

        # Run UI
        run_ui()
