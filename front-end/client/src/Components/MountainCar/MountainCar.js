import React, { useEffect, useRef, useState } from 'react';
import io from 'socket.io-client';
import './MountainCar.css'; 

const SOCKET_URL = "http://localhost:5001/mountaincar";

const MountainCar = () => {
  const canvasRef = useRef(null);
  const socketRef = useRef(null);
  
  const [isConnected, setIsConnected] = useState(false);
  const [stats, setStats] = useState({ episode: 0, score: 0 });
  const [isRunning, setIsRunning] = useState(false);
  const [dashboardImage, setDashboardImage] = useState(null);

  // --- NEW: Algo Selection State ---
  const [algo, setAlgo] = useState('DQN');

  // Rewards State
  const [rewards, setRewards] = useState({
    height: 1.0,
    speed: 0.0,
    goal: 100.0,
    time_penalty: -1.0 
  });

  useEffect(() => {
    socketRef.current = io(SOCKET_URL);
    socketRef.current.on('connect', () => setIsConnected(true));
    socketRef.current.on('disconnect', () => { setIsConnected(false); setIsRunning(false); });
    socketRef.current.on('update_stats', (data) => setStats(data));
    socketRef.current.on('dashboard_update', (data) => setDashboardImage(data.image));
    socketRef.current.on('render_frame', (data) => drawScene(data));

    return () => { if (socketRef.current) socketRef.current.disconnect(); };
  }, []);

  const handleRewardChange = (e) => {
    const { name, value } = e.target;
    // Safety: If empty string, default to 0.0 to prevent NaNs
    const val = value === '' ? 0.0 : parseFloat(value);
    
    const newRewards = { ...rewards, [name]: val };
    setRewards(newRewards);
    
    // Only send valid numbers to backend
    if (!isNaN(val) && socketRef.current) {
        socketRef.current.emit('update_rewards', newRewards);
    }
  };

  const drawScene = (data) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const W = canvas.width;
    const H = canvas.height;

    // Clear
    ctx.fillStyle = "#222";
    ctx.fillRect(0, 0, W, H);

    // Draw Mountain Curve
    ctx.beginPath();
    ctx.strokeStyle = "#8d6e63"; 
    ctx.lineWidth = 3;
    
    const minPos = -1.2;
    const maxPos = 0.6;
    const scaleX = W / (maxPos - minPos);
    
    for (let x_px = 0; x_px <= W; x_px+=5) {
        const pos = minPos + (x_px / scaleX);
        const height = Math.sin(3 * pos) * 0.45 + 0.55;
        const y_px = H - (height * (H * 0.8)) - 20; 
        if (x_px === 0) ctx.moveTo(x_px, y_px);
        else ctx.lineTo(x_px, y_px);
    }
    ctx.stroke();
    
    ctx.lineTo(W, H);
    ctx.lineTo(0, H);
    ctx.fillStyle = "#3e2723";
    ctx.fill();

    // Draw Car
    const carPos = data.pos;
    const carHeight = Math.sin(3 * carPos) * 0.45 + 0.55;
    const carX = (carPos - minPos) * scaleX;
    const carY = H - (carHeight * (H * 0.8)) - 20;
    const slope = Math.cos(3 * carPos) * 1.35;
    const angle = Math.atan(slope);

    ctx.save();
    ctx.translate(carX, carY);
    ctx.rotate(-angle); 
    ctx.fillStyle = "#ffc107";
    ctx.fillRect(-15, -10, 30, 15);
    ctx.fillStyle = "#000";
    ctx.beginPath(); ctx.arc(-10, 5, 4, 0, Math.PI*2); ctx.fill();
    ctx.beginPath(); ctx.arc(10, 5, 4, 0, Math.PI*2); ctx.fill();
    ctx.restore();

    // Draw Flag
    const flagX = (0.5 - minPos) * scaleX;
    const flagY = H - ( (Math.sin(3*0.5)*0.45 + 0.55) * (H*0.8) ) - 20;
    ctx.strokeStyle = "#fff";
    ctx.beginPath(); ctx.moveTo(flagX, flagY); ctx.lineTo(flagX, flagY - 40); ctx.stroke();
    ctx.fillStyle = "#ef5350";
    ctx.beginPath(); ctx.moveTo(flagX, flagY-40); ctx.lineTo(flagX+20, flagY-30); ctx.lineTo(flagX, flagY-20); ctx.fill();
  };

  const handleStart = () => { 
      // --- UPDATE: Send Algo Choice ---
      socketRef.current.emit('start_sim', { algo: algo }); 
      setIsRunning(true); 
  };
  
  const handleStop = () => { socketRef.current.emit('stop_sim'); setIsRunning(false); };

  return (
    <div className="mountaincar-container">
      <div className="header">
        <h1>🏔️ {algo.replace('_', ' ')} vs MountainCar</h1>
        <div className={`status-badge ${isConnected ? 'online' : 'offline'}`}>
          {isConnected ? 'ONLINE' : 'OFFLINE'}
        </div>
      </div>

      <div className="game-wrapper">
        <canvas ref={canvasRef} width={700} height={350} className="sim-canvas" />
        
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
        
        <div className="control-panel">
            <h3>Configuration</h3>
            
            {/* --- NEW: ALGO SELECTOR --- */}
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
            
            <div className="input-group penalty-group">
                <label>Time Penalty (Cost)</label>
                <input 
                    type="number" 
                    step="0.1" 
                    name="time_penalty" 
                    value={rewards.time_penalty} 
                    onChange={handleRewardChange} 
                />
            </div>

            <div className="input-group">
                <label>Height Reward</label>
                <input 
                    type="number" 
                    step="0.1" 
                    name="height" 
                    value={rewards.height} 
                    onChange={handleRewardChange} 
                />
            </div>

            <div className="input-group">
                <label>Velocity Reward</label>
                <input 
                    type="number" 
                    step="0.1" 
                    name="speed" 
                    value={rewards.speed} 
                    onChange={handleRewardChange} 
                />
            </div>

            <div className="input-group goal-group">
                <label>Goal Reward</label>
                <input 
                    type="number" 
                    step="10" 
                    name="goal" 
                    value={rewards.goal} 
                    onChange={handleRewardChange} 
                />
            </div>
        </div>
      </div>

      <div className="controls">
        {!isRunning ? 
           <button className="btn start" onClick={handleStart}>START ENGINE</button> : 
           <button className="btn stop" onClick={handleStop}>CUT ENGINE</button>
        }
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

export default MountainCar;
