from waitress import serve
from app import app
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('waitress')

if __name__ == '__main__':
    print("🚀 Starting EduMind360 Production Server securely via Waitress...")
    print("👉 Serving on http://127.0.0.1:5000")
    serve(app, host='127.0.0.1', port=5000)
