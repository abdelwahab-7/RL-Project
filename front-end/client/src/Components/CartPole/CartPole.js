import React, { useEffect, useRef, useState } from 'react';
import io from 'socket.io-client';
import './CartPole.css'; 

const SOCKET_URL = "http://localhost:5001";

const CartPole = () => {
  const canvasRef = useRef(null);
  const socketRef = useRef(null);
  
  const [isConnected, setIsConnected] = useState(false);
  const [stats, setStats] = useState({ episode: 0, score: 0 });
  const [isRunning, setIsRunning] = useState(false);
  
  // NEW: State for the dashboard image
  const [dashboardImage, setDashboardImage] = useState(null);

  // Reward State
  const [rewards, setRewards] = useState({
    angle: 1.0,
    pos: 1.0,
    fail: -10.0
  });

  useEffect(() => {
    socketRef.current = io(SOCKET_URL);

    socketRef.current.on('connect', () => setIsConnected(true));
    socketRef.current.on('disconnect', () => { setIsConnected(false); setIsRunning(false); });
    socketRef.current.on('update_stats', (data) => setStats(data));
    socketRef.current.on('render_frame', (data) => drawCartPole(data));
    
    // NEW: Listen for the dashboard image
    socketRef.current.on('dashboard_update', (data) => {
        setDashboardImage(data.image);
    });

    return () => { if (socketRef.current) socketRef.current.disconnect(); };
  }, []);

  const handleRewardChange = (e) => {
    const { name, value } = e.target;
    const newRewards = { ...rewards, [name]: parseFloat(value) };
    setRewards(newRewards);
    
    if (socketRef.current) {
      socketRef.current.emit('update_rewards', newRewards);
    }
  };

  const drawCartPole = (data) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const W = canvas.width;
    const H = canvas.height;
    const groundY = H - 50;
    const scale = 100; 
    
    ctx.clearRect(0, 0, W, H);

    // Ground
    ctx.beginPath();
    ctx.moveTo(0, groundY);
    ctx.lineTo(W, groundY);
    ctx.strokeStyle = "#333333"; 
    ctx.lineWidth = 2;
    ctx.stroke();

    const centerX = W / 2;
    const cartX = centerX + (data.x * scale);
    const cartW = 60;
    const cartH = 30;
    const poleLen = 120;
    const tipX = cartX + Math.sin(data.theta) * poleLen;
    const tipY = groundY - Math.cos(data.theta) * poleLen;

    // Cart
    ctx.fillStyle = "#2c3e50"; 
    ctx.fillRect(cartX - cartW / 2, groundY - cartH, cartW, cartH);

    // Pole
    const instability = Math.abs(data.theta) * 5; 
    ctx.strokeStyle = `rgba(231, 76, 60, ${0.5 + instability})`; 
    ctx.beginPath();
    ctx.moveTo(cartX, groundY - cartH);
    ctx.lineTo(tipX, tipY);
    ctx.lineWidth = 6;
    ctx.lineCap = "round";
    ctx.stroke();

    // Joint
    ctx.beginPath();
    ctx.arc(cartX, groundY - cartH, 5, 0, 2 * Math.PI);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
    ctx.strokeStyle = "#333";
    ctx.lineWidth = 1;
    ctx.stroke();
  };

  const handleStart = () => { socketRef.current.emit('start_sim'); setIsRunning(true); };
  const handleStop = () => { socketRef.current.emit('stop_sim'); setIsRunning(false); };

  return (
    <div className="cartpole-container">
      <div className="header">
        <h1>🧠 Interactive Reward Shaping</h1>
        <div className={`status-badge ${isConnected ? 'online' : 'offline'}`}>
          {isConnected ? 'SYSTEM ONLINE' : 'DISCONNECTED'}
        </div>
      </div>

      <div className="game-wrapper">
        <canvas ref={canvasRef} width={800} height={400} className="sim-canvas" />
        <div className="stats-panel">
          <div className="stat-box">
            <span className="label">EPISODE</span>
            <span className="value">{stats.episode}</span>
          </div>
          <div className="stat-box">
            <span className="label">SCORE</span>
            <span className="value">{stats.score}</span>
          </div>
        </div>
      </div>

      {/* CONTROL PANEL */}
      <div className="control-panel">
        <h3>🎛️ Live Reward Parameters</h3>
        
        <div className="slider-group">
          <label>Angle Stability Priority ({rewards.angle})</label>
          <input 
            type="range" min="0" max="5" step="0.1" 
            name="angle" value={rewards.angle} onChange={handleRewardChange} 
          />
        </div>

        <div className="slider-group">
          <label>Center Position Priority ({rewards.pos})</label>
          <input 
            type="range" min="0" max="5" step="0.1" 
            name="pos" value={rewards.pos} onChange={handleRewardChange} 
          />
        </div>

        <div className="slider-group">
          <label>Failure Penalty ({rewards.fail})</label>
          <input 
            type="range" min="-50" max="0" step="1" 
            name="fail" value={rewards.fail} onChange={handleRewardChange} 
          />
        </div>
      </div>

      <div className="controls">
        {!isRunning ? (
          <button className="btn start" onClick={handleStart}>INITIALIZE TRAINING</button>
        ) : (
          <button className="btn stop" onClick={handleStop}>ABORT SIMULATION</button>
        )}
      </div>

      {/* NEW: DASHBOARD SECTION */}
      <div className="dashboard-section" style={{marginTop: '30px', textAlign: 'center'}}>
          <h3>📊 Real-Time Neural Phase Portrait</h3>
          {dashboardImage ? (
              <img 
                src={`data:image/png;base64,${dashboardImage}`} 
                alt="Live Training Stats"
                style={{
                    maxWidth: '100%', 
                    borderRadius: '10px', 
                    border: '2px solid #333',
                    boxShadow: '0 4px 15px rgba(0,0,0,0.5)'
                }}
              />
          ) : (
              <div style={{
                  color: '#666', 
                  padding: '40px', 
                  border: '2px dashed #444', 
                  borderRadius: '10px',
                  margin: '0 auto',
                  maxWidth: '80%'
              }}>
                  System Initializing Visualizer...
              </div>
          )}
      </div>

    </div>
  );
};

export default CartPole;
