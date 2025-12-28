import React, { useEffect, useRef, useState } from 'react';
import io from 'socket.io-client';
import './CartPole.css'; 

const SOCKET_URL = "http://localhost:5001/cartpole";

const CartPole = () => {
  const canvasRef = useRef(null);
  const socketRef = useRef(null);
  
  const [isConnected, setIsConnected] = useState(false);
  const [stats, setStats] = useState({ episode: 0, score: 0 });
  const [isRunning, setIsRunning] = useState(false);
  const [dashboardImage, setDashboardImage] = useState(null);

  // --- NEW: Algo Selection ---
  const [algo, setAlgo] = useState('DQN');

  // Rewards State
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
    socketRef.current.on('dashboard_update', (data) => setDashboardImage(data.image));

    return () => { if (socketRef.current) socketRef.current.disconnect(); };
  }, []);

  const handleRewardChange = (e) => {
    const { name, value } = e.target;
    const val = value === '' ? 0.0 : parseFloat(value);
    const newRewards = { ...rewards, [name]: val };
    setRewards(newRewards);
    
    if (!isNaN(val) && socketRef.current) {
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

  const handleStart = () => { socketRef.current.emit('start_sim', { algo: algo }); setIsRunning(true); };
  const handleStop = () => { socketRef.current.emit('stop_sim'); setIsRunning(false); };

  return (
    <div className="cartpole-container">
      <div className="header">
        <h1>⚖️ {algo.replace('_', ' ')} vs CartPole</h1>
        <div className={`status-badge ${isConnected ? 'online' : 'offline'}`}>
          {isConnected ? 'SYSTEM ONLINE' : 'DISCONNECTED'}
        </div>
      </div>

      <div className="game-wrapper">
        <canvas ref={canvasRef} width={800} height={400} className="sim-canvas" />
        
        {/* OVERLAY STATS */}
        <div className="canvas-overlay">
            <div className="overlay-box">
                <span className="label">EPISODE</span>
                <span className="val">{stats.episode}</span>
            </div>
            <div className="overlay-box">
                <span className="label">SCORE</span>
                <span className="val">{stats.score}</span>
            </div>
        </div>

        {/* CONTROL PANEL */}
        <div className="control-panel">
            <h3>Configuration</h3>
            
            {/* --- ALGO SELECTOR --- */}
            <div className="input-group" style={{width: '100%', marginBottom: '15px'}}>
                <label className="brain-label">🧠 AI Strategy</label>
                <select 
                    value={algo} 
                    onChange={(e) => setAlgo(e.target.value)}
                    disabled={isRunning}
                >
                    <option value="DQN">Deep Q-Network (Neural Net)</option>
                    <option value="MC_FIRST">MC: First Visit Control</option>
                    <option value="MC_EVERY">MC: Every Visit Control</option>
                    <option value="TD_SARSA">TD: SARSA (On-Policy)</option>
                    <option value="TD_QLEARNING">TD: Q-Learning (Off-Policy)</option>
                </select>
            </div>

            <div className="input-group">
                <label>Angle Stability Priority</label>
                <input type="number" step="0.1" name="angle" value={rewards.angle} onChange={handleRewardChange} />
            </div>

            <div className="input-group">
                <label>Center Position Priority</label>
                <input type="number" step="0.1" name="pos" value={rewards.pos} onChange={handleRewardChange} />
            </div>

            <div className="input-group penalty-group">
                <label>Failure Penalty (Death)</label>
                <input type="number" step="1" name="fail" value={rewards.fail} onChange={handleRewardChange} />
            </div>
        </div>
      </div>

      <div className="controls">
        {!isRunning ? (
          <button className="btn start" onClick={handleStart}>INITIALIZE TRAINING</button>
        ) : (
          <button className="btn stop" onClick={handleStop}>ABORT SIMULATION</button>
        )}
      </div>

      <div className="dashboard-section">
          {dashboardImage ? (
              <img src={`data:image/png;base64,${dashboardImage}`} alt="Dashboard" className="dash-img"/>
          ) : (
             <div style={{color:'#666'}}>Dashboard Initializing...</div>
          )}
      </div>
    </div>
  );
};

export default CartPole;
