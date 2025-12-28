import eventlet
eventlet.monkey_patch()

from flask import Flask
from flask_socketio import SocketIO
import sys, os

# Add paths so the Namespaces can find the Utils/DQN
sys.path.append(os.path.join(os.path.dirname(__file__), 'DQN'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'utils'))
sys.path.append(os.path.dirname(__file__))

# Import the Namespaces
from namespaces.FrozenLakeNS import FrozenLakeNS
from namespaces.MountainCarNS import MountainCarNS
from namespaces.CartPoleNS import CartPoleNS
from namespaces.BreakoutNS import BreakoutNS

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins='*', async_mode='eventlet')

# --- REGISTER NAMESPACES ---
# Pass 'socketio' so they can start background tasks
socketio.on_namespace(FrozenLakeNS('/frozenlake', socketio))
socketio.on_namespace(MountainCarNS('/mountaincar', socketio))
socketio.on_namespace(CartPoleNS('/cartpole', socketio))
socketio.on_namespace(BreakoutNS('/breakout', socketio))

@app.route('/')
def index():
    return "🚀 RL Master Server is Running!"

if __name__ == '__main__':
    print("🔥 Master Server running on http://localhost:5001")
    socketio.run(app, port=5001, debug=True)
